//! Writing B2ND arrays.
//!
//! A write streams the frame out: header (sizes patched at the end), chunks
//! in row-major order, chunk index, trailer. The unit of work is the block:
//! each compression thread copies its next block straight from the array
//! (no chunk is gathered whole, unless it is stored uncompressed) and
//! compresses it, taking blocks in order across chunk boundaries; the
//! calling thread writes each chunk once its blocks are in. Threads run at
//! most a few blocks ahead of the writer, so memory beyond the input stays
//! at about one compressed chunk and a few blocks per thread, whatever the
//! array's size.
//!
//! The blocks are compressed exactly as C-Blosc2 compresses them, so every
//! block decodes to the same bytes and, for the codecs Tesela links (LZ4
//! and Zstandard at the versions python-blosc2 bundles), is encoded to the
//! same bytes. Files are not byte-identical to python-blosc2's: blocks
//! always appear in order (C-Blosc2 with several threads stores them in
//! completion order), and the chunk index is compressed with LZ4 instead
//! of BloscLZ.

use std::collections::BTreeMap;
use std::collections::hash_map::RandomState;
use std::fs::{self, File, OpenOptions};
use std::hash::{BuildHasher, Hasher};
use std::io::{BufWriter, IoSlice, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError, mpsc};

use crate::b2nd::{B2ndMeta, MAX_DIM};
use crate::chunk::{self, Assembled, Compressor, EncodeOptions, EncodedBlock, Encoder, SplitMode, filter};
use crate::dtype::DType;
use crate::error::{Result, argument};
use crate::frame::{self, HeaderSpec};
use crate::geom::{BoxCopy, Dims, Geometry, Src};

/// How to store an array.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WriteOptions {
    /// Chunk shape.
    pub chunks: Vec<usize>,
    /// Block shape.
    pub blocks: Vec<usize>,
    /// Codec.
    pub compressor: Compressor,
    /// Compression level, 0 to 9.
    pub clevel: u8,
    /// Filter pipeline (Blosc2 filter ids), applied from slot 0.
    pub filters: [u8; chunk::MAX_FILTERS],
    /// Filter parameters.
    pub filters_meta: [u8; chunk::MAX_FILTERS],
    /// Stream splitting.
    pub split: SplitMode,
    /// Compression threads (0: one per CPU). Recorded in the frame header,
    /// as C-Blosc2 records its own.
    pub threads: usize,
}

impl WriteOptions {
    /// nnU-Net's settings for preprocessed images and segmentations: LZ4HC
    /// at level 5 with one filter (pick it with
    /// [`select_filter`](crate::nnunet::select_filter)).
    #[must_use]
    pub fn nnunet(chunks: &[usize], blocks: &[usize], filter_id: u8) -> Self {
        Self {
            chunks: chunks.to_vec(),
            blocks: blocks.to_vec(),
            compressor: Compressor::Lz4hc,
            clevel: 5,
            filters: [filter_id, 0, 0, 0, 0, 0],
            filters_meta: [0; chunk::MAX_FILTERS],
            split: SplitMode::Auto,
            threads: 4,
        }
    }

    /// python-blosc2's default compression parameters: Zstandard level 1,
    /// byte shuffle, automatic splitting.
    #[must_use]
    pub fn blosc2_defaults(chunks: &[usize], blocks: &[usize]) -> Self {
        Self {
            chunks: chunks.to_vec(),
            blocks: blocks.to_vec(),
            compressor: Compressor::Zstd,
            clevel: 1,
            filters: [filter::SHUFFLE, 0, 0, 0, 0, 0],
            filters_meta: [0; chunk::MAX_FILTERS],
            split: SplitMode::Auto,
            threads: 1,
        }
    }

    fn encode_options(&self, typesize: usize, blocksize: usize) -> EncodeOptions {
        EncodeOptions {
            compressor: self.compressor,
            clevel: self.clevel,
            filters: self.filters,
            filters_meta: self.filters_meta,
            split: self.split,
            typesize,
            blocksize,
        }
    }
}

/// What a write produced.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WriteStats {
    /// Bytes of the frame.
    pub frame_len: u64,
    /// Compressed bytes of the chunks (what python-blosc2 reports as `cbytes`).
    pub cbytes: u64,
    /// Uncompressed bytes of the chunks, padding included.
    pub nbytes: u64,
    /// Chunks.
    pub nchunks: usize,
    /// Chunks stored as special zero chunks (no data).
    pub zero_chunks: usize,
}

/// Checks geometry and options without requiring the full array buffer in memory.
fn plan_geometry(shape: &[usize], dtype: DType, opts: &WriteOptions) -> Result<Geometry> {
    let n = shape.len();
    if n == 0 || n > MAX_DIM {
        return Err(argument(format!("{n} dimensions (1 to {MAX_DIM} supported)")));
    }
    if opts.chunks.len() != n || opts.blocks.len() != n {
        return Err(argument(format!(
            "chunks {:?} and blocks {:?} must have {n} dimensions like the shape",
            opts.chunks, opts.blocks
        )));
    }
    if dtype.size() > 255 {
        return Err(argument("items larger than 255 bytes"));
    }
    let to_u32 = |v: &[usize], what: &str| -> Result<Vec<u32>> {
        v.iter()
            .map(|&x| {
                u32::try_from(x)
                    .ok()
                    .filter(|&x| x <= i32::MAX as u32)
                    .ok_or_else(|| argument(format!("{what} extent {x} too large")))
            })
            .collect()
    };
    let shape64: Vec<u64> = shape.iter().map(|&s| s as u64).collect();
    let g = Geometry::new(&shape64, &to_u32(&opts.chunks, "chunk")?, &to_u32(&opts.blocks, "block")?, dtype.size())?;
    if g.nchunks as u64 > frame::MAX_CHUNKS {
        return Err(argument(format!("{} chunks (at most {})", g.nchunks, frame::MAX_CHUNKS)));
    }
    opts.encode_options(dtype.size(), g.block_nbytes()).validate()?;
    Ok(g)
}

/// Checks the inputs of a write and builds the geometry.
fn plan(data: &[u8], shape: &[usize], dtype: DType, opts: &WriteOptions) -> Result<Geometry> {
    let g = plan_geometry(shape, dtype, opts)?;
    let need =
        shape.iter().try_fold(dtype.size(), |a, &s| a.checked_mul(s)).ok_or_else(|| argument("array too large"))?;
    if data.len() != need {
        return Err(argument(format!("{} bytes of data for a shape needing {need}", data.len())));
    }
    Ok(g)
}

/// Copies block `j` of chunk `ci` of the row-major `data` into `out`, in
/// B2ND layout: the block row-major, padding zeroed.
fn gather_block(g: &Geometry, data: &[u8], ci: usize, j: usize, out: &mut [u8]) {
    let n = g.ndim;
    let (gs, bgs) = (&g.grid_strides, &g.bgrid_strides);
    let (mut rc, mut rb) = (ci, j);
    let mut lo: Dims = [0; MAX_DIM];
    let mut hi: Dims = [1; MAX_DIM];
    let mut full = true;
    let mut empty = false;
    for d in 0..n {
        let origin = rc / gs[d] * g.chunk[d];
        rc %= gs[d];
        let q = rb / bgs[d] * g.block[d];
        rb %= bgs[d];
        // Valid part of this chunk: up to the chunk extent and the array edge.
        let valid = g.chunk[d].min(g.shape[d] - origin);
        let e = (q + g.block[d]).min(valid);
        lo[d] = origin + q;
        hi[d] = origin + e.max(q);
        full &= e == q + g.block[d];
        empty |= e <= q;
    }
    if !full {
        out.fill(0);
    }
    if !empty {
        let zero = [0; MAX_DIM];
        BoxCopy {
            ndim: n,
            itemsize: g.itemsize,
            src_shape: &g.shape,
            lo: &lo,
            hi: &hi,
            dst_shape: &g.block,
            dst_lo: &zero,
        }
        .run(Src::Plain(data), out);
    }
}

/// Copies block `j` of a single C-ordered chunk (of valid shape `valid_shape`)
/// into `out` in B2ND block layout, zeroing any block padding past `valid_shape`.
fn gather_chunk_block(g: &Geometry, valid_shape: &Dims, chunk_data: &[u8], j: usize, out: &mut [u8]) {
    let n = g.ndim;
    let bgs = &g.bgrid_strides;
    let mut rb = j;
    let mut lo: Dims = [0; MAX_DIM];
    let mut hi: Dims = [1; MAX_DIM];
    let mut full = true;
    let mut empty = false;
    for d in 0..n {
        let q = rb / bgs[d] * g.block[d];
        rb %= bgs[d];
        let e = (q + g.block[d]).min(valid_shape[d]);
        lo[d] = q;
        hi[d] = e.max(q);
        full &= e == q + g.block[d];
        empty |= e <= q;
    }
    if !full {
        out.fill(0);
    }
    if !empty {
        let zero = [0; MAX_DIM];
        BoxCopy {
            ndim: n,
            itemsize: g.itemsize,
            src_shape: valid_shape,
            lo: &lo,
            hi: &hi,
            dst_shape: &g.block,
            dst_lo: &zero,
        }
        .run(Src::Plain(chunk_data), out);
    }
}

/// Optional constant value shared by every element of a block (for `special_values` mode).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BlockConst {
    bytes: [u8; 16],
    len: u8,
}

impl BlockConst {
    fn of(block: &[u8], ts: usize) -> Option<Self> {
        if ts == 0 || ts > 16 {
            return None;
        }
        let pat = chunk::constant_element(block, ts)?;
        let mut bytes = [0u8; 16];
        bytes[..ts].copy_from_slice(pat);
        Some(Self { bytes, len: ts as u8 })
    }

    fn as_slice(&self) -> &[u8] {
        &self.bytes[..usize::from(self.len)]
    }
}

/// The frame body as it is written: chunks in order, and their index entries.
struct Body<'a, W> {
    w: &'a mut W,
    g: &'a Geometry,
    dtype: DType,
    data: &'a [u8],
    enc: Encoder,
    head: Vec<u8>,
    /// A chunk stored uncompressed, gathered whole only when one is.
    raw: Vec<u8>,
    offsets: Vec<i64>,
    stats: WriteStats,
    special_values: bool,
}

impl<W: Write> Body<'_, W> {
    /// Appends chunk `ci`, made of `blocks` (all of them, in order; none when
    /// the chunk is stored uncompressed without trying).
    fn put(&mut self, ci: usize, blocks: &[EncodedBlock], const_val: Option<BlockConst>) -> Result<()> {
        let nbytes = self.g.chunk_nbytes();
        if self.special_values
            && let Some(cv) = const_val
        {
            let pat = cv.as_slice();
            if pat.iter().all(|&b| b == 0) {
                self.offsets.push(frame::special_offset(chunk::Special::Zero));
                self.stats.zero_chunks += 1;
                return Ok(());
            }
            if matches!(self.dtype.kind(), crate::dtype::Kind::Float)
                && DType::nan_bytes(self.dtype.size()).as_deref() == Some(pat)
            {
                self.offsets.push(frame::special_offset(chunk::Special::Nan));
                return Ok(());
            }
            let vc = chunk::value_chunk(self.g.itemsize, nbytes, self.g.block_nbytes(), pat);
            self.w.write_all(&vc)?;
            self.offsets.push(self.stats.cbytes as i64);
            self.stats.cbytes += vc.len() as u64;
            return Ok(());
        }
        self.head.clear();
        let stored = match self.enc.assemble_head(nbytes, blocks, &mut self.head)? {
            Assembled::Zero => {
                self.offsets.push(frame::special_offset(chunk::Special::Zero));
                self.stats.zero_chunks += 1;
                return Ok(());
            }
            Assembled::Blocks => {
                let mut parts = Vec::with_capacity(blocks.len() + 1);
                parts.push(IoSlice::new(&self.head));
                parts.extend(blocks.iter().map(|b| IoSlice::new(&b.bytes)));
                write_all_vectored(self.w, &mut parts)?;
                self.head.len() + blocks.iter().map(|b| b.bytes.len()).sum::<usize>()
            }
            Assembled::Raw(how) => {
                self.enc.assemble_raw(nbytes, how, &mut self.head)?;
                self.raw.resize(nbytes, 0);
                for (j, block) in self.raw.chunks_exact_mut(self.g.block_nbytes()).enumerate() {
                    gather_block(self.g, self.data, ci, j, block);
                }
                self.w.write_all(&self.head)?;
                self.w.write_all(&self.raw)?;
                self.head.len() + nbytes
            }
        };
        self.offsets.push(self.stats.cbytes as i64);
        self.stats.cbytes += stored as u64;
        Ok(())
    }
}

/// Writes all of `parts`, in as few calls as the writer allows: a chunk's
/// blocks go to a file in one `writev`, past any `BufWriter` buffer, instead
/// of being copied together first.
fn write_all_vectored<W: Write>(w: &mut W, mut parts: &mut [IoSlice<'_>]) -> std::io::Result<()> {
    IoSlice::advance_slices(&mut parts, 0);
    while !parts.is_empty() {
        match w.write_vectored(parts) {
            Ok(0) => return Err(std::io::ErrorKind::WriteZero.into()),
            Ok(n) => IoSlice::advance_slices(&mut parts, n),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Compresses every chunk on this thread.
fn compress_serial<W: Write>(body: &mut Body<'_, W>, encode: bool, dont_split: bool) -> Result<()> {
    let g = body.g;
    let opts = *body.enc.options();
    let has_delta = opts.has_delta();
    let check_const = body.special_values;
    let mut enc = Encoder::new(opts)?;
    let mut block = vec![0; if encode || check_const { g.block_nbytes() } else { 0 }];
    let mut dref = vec![0; if encode && has_delta { g.block_nbytes() } else { 0 }];
    let mut blocks = Vec::new();
    blocks.resize_with(if encode { g.nblocks } else { 0 }, EncodedBlock::default);
    for ci in 0..g.nchunks {
        let mut chunk_const: Option<Option<BlockConst>> = None;
        if encode {
            for (j, eb) in blocks.iter_mut().enumerate() {
                gather_block(g, body.data, ci, j, &mut block);
                if check_const {
                    let bc = BlockConst::of(&block, g.itemsize);
                    chunk_const = Some(match chunk_const {
                        None => bc,
                        Some(prev) if prev == bc => prev,
                        Some(_) => None,
                    });
                }
                if has_delta && j == 0 {
                    dref.copy_from_slice(&block);
                }
                let r = if has_delta && j > 0 { Some(dref.as_slice()) } else { None };
                enc.encode_block_with_dref(&block, j, false, dont_split, r, eb)?;
            }
        } else if check_const {
            for j in 0..g.nblocks {
                gather_block(g, body.data, ci, j, &mut block);
                let bc = BlockConst::of(&block, g.itemsize);
                chunk_const = Some(match chunk_const {
                    None => bc,
                    Some(prev) if prev == bc => prev,
                    Some(_) => None,
                });
                if chunk_const == Some(None) {
                    break;
                }
            }
        }
        body.put(ci, &blocks, chunk_const.flatten())?;
    }
    Ok(())
}

/// The blocks of a parallel write, handed out in order (chunk by chunk) to
/// the compression threads.
struct Queue {
    /// Next block to hand out.
    next: usize,
    /// Blocks the writer has taken, all those before this one.
    consumed: usize,
    stop: bool,
    /// Buffers of written blocks, for reuse.
    spare: Vec<EncodedBlock>,
}

struct Shared {
    queue: Mutex<Queue>,
    wake: Condvar,
    total: usize,
    /// How far the compression threads may run ahead of the writer, in blocks.
    window: usize,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, Queue> {
        self.queue.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The next block to compress, and a buffer for it. Waits while the
    /// writer lags a window behind; `None` once all are handed out or the
    /// write stopped.
    fn take(&self) -> Option<(usize, EncodedBlock)> {
        let mut q = self.lock();
        loop {
            if q.stop || q.next >= self.total {
                return None;
            }
            if q.next < q.consumed + self.window {
                q.next += 1;
                let buf = q.spare.pop().unwrap_or_default();
                return Some((q.next - 1, buf));
            }
            q = self.wake.wait(q).unwrap_or_else(PoisonError::into_inner);
        }
    }

    fn consumed(&self, n: usize) {
        self.lock().consumed = n;
        self.wake.notify_all();
    }

    fn recycle(&self, blocks: &mut Vec<EncodedBlock>) {
        let mut q = self.lock();
        let room = self.window.saturating_sub(q.spare.len());
        q.spare.extend(blocks.drain(..).take(room));
    }

    fn stop(&self) {
        self.lock().stop = true;
        self.wake.notify_all();
    }
}

/// Stops the write when a compression thread panics, so that no thread
/// waits for its blocks forever.
struct StopOnPanic<'a>(&'a Shared);

impl Drop for StopOnPanic<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.stop();
        }
    }
}

/// Compresses blocks on `workers` threads, each gathering its blocks from
/// the array itself, while this thread writes the chunks out in order.
/// Threads take blocks in order across chunk boundaries, so they stay busy
/// on a few large chunks as on many small ones, as long as the writer keeps
/// up; no chunk is ever gathered whole unless it is stored uncompressed.
fn compress_parallel<W: Write>(body: &mut Body<'_, W>, workers: usize, dont_split: bool) -> Result<()> {
    let (g, data, opts) = (body.g, body.data, *body.enc.options());
    let nblocks = g.nblocks;
    let total = g.nchunks * nblocks;
    let has_delta = opts.has_delta();
    let check_const = body.special_values;
    let total_uncompressed = (g.nchunks as u64) * (g.chunk_nbytes() as u64);
    // Scale lookahead window with array size: tiny (<1 MiB) arrays keep a small
    // window to minimize peak RSS, while multi-MiB volumes use 8*workers so fast
    // zero/edge blocks never stall workers behind a single slow interior block.
    let mult = if total_uncompressed < (1 << 20) {
        2
    } else if total_uncompressed < (4 << 20) {
        4
    } else {
        8
    };
    let window = (mult * workers).min(total).max(workers);
    let shared = Shared {
        queue: Mutex::new(Queue { next: 0, consumed: 0, stop: false, spare: Vec::new() }),
        wake: Condvar::new(),
        total,
        window,
    };
    let (tx, rx) = mpsc::sync_channel::<(usize, Result<(EncodedBlock, Option<BlockConst>)>)>(shared.window + workers);
    std::thread::scope(|s| -> Result<()> {
        for _ in 0..workers {
            let tx = tx.clone();
            let shared = &shared;
            s.spawn(move || {
                let _guard = StopOnPanic(shared);
                let mut enc = match Encoder::new(opts) {
                    Ok(e) => e,
                    Err(e) => {
                        let _ = tx.send((usize::MAX, Err(e)));
                        return;
                    }
                };
                let mut block = vec![0; g.block_nbytes()];
                let mut dref = vec![0; if has_delta { g.block_nbytes() } else { 0 }];
                let mut cached_ci: Option<usize> = None;
                while let Some((t, mut eb)) = shared.take() {
                    let (ci, j) = (t / nblocks, t % nblocks);
                    gather_block(g, data, ci, j, &mut block);
                    let bc = check_const.then(|| BlockConst::of(&block, g.itemsize)).flatten();
                    let r = if has_delta && j > 0 {
                        if cached_ci != Some(ci) {
                            gather_block(g, data, ci, 0, &mut dref);
                            cached_ci = Some(ci);
                        }
                        Some(dref.as_slice())
                    } else {
                        if has_delta && j == 0 {
                            dref.copy_from_slice(&block);
                            cached_ci = Some(ci);
                        }
                        None
                    };
                    let r = enc.encode_block_with_dref(&block, j, false, dont_split, r, &mut eb).map(|()| (eb, bc));
                    if tx.send((t, r)).is_err() {
                        return;
                    }
                }
            });
        }
        drop(tx);
        let mut pending = BTreeMap::new();
        let mut chunk = Vec::with_capacity(nblocks);
        let mut chunk_const: Option<Option<BlockConst>> = None;
        let mut want = 0;
        let result = (|| -> Result<()> {
            for (t, r) in &rx {
                pending.insert(t, r?);
                while let Some((eb, bc)) = pending.remove(&want) {
                    if check_const {
                        chunk_const = Some(match chunk_const {
                            None => bc,
                            Some(prev) if prev == bc => prev,
                            Some(_) => None,
                        });
                    }
                    chunk.push(eb);
                    want += 1;
                    shared.consumed(want);
                    if chunk.len() == nblocks {
                        body.put(want / nblocks - 1, &chunk, chunk_const.take().flatten())?;
                        shared.recycle(&mut chunk);
                    }
                }
            }
            Ok(())
        })();
        if result.is_err() {
            shared.stop();
        }
        drop(rx);
        result
    })
}

/// Writes the compressed chunk index, trailer, and patches the frame header.
fn finish_frame<W: Write + Seek>(
    w: &mut W,
    start: u64,
    header: &mut [u8],
    offsets: &[i64],
    mut stats: WriteStats,
) -> Result<WriteStats> {
    // Chunk index: int64 offsets, compressed with LZ4 + [SHUFFLE, BYTEDELTA]
    // for compact encoding of monotonic chunk offsets (valid standard Blosc2).
    let raw: Vec<u8> = offsets.iter().flat_map(|o| o.to_le_bytes()).collect();
    let mut index = Vec::new();
    if !raw.is_empty() {
        let mut enc = Encoder::new(EncodeOptions {
            compressor: Compressor::Lz4,
            clevel: 5,
            filters: [0, 0, 0, 0, filter::SHUFFLE, filter::BYTEDELTA],
            filters_meta: [0, 0, 0, 0, 0, 8],
            split: SplitMode::Never,
            typesize: 8,
            blocksize: 16 * 1024,
        })?;
        enc.encode_chunk(&raw, &mut index)?;
    }
    w.write_all(&index)?;
    let trailer = frame::build_trailer();
    w.write_all(&trailer)?;
    let frame_len = header.len() as u64 + stats.cbytes + index.len() as u64 + trailer.len() as u64;
    frame::patch_header(header, frame_len, stats.nbytes, stats.cbytes);
    w.seek(SeekFrom::Start(start))?;
    w.write_all(header)?;
    w.seek(SeekFrom::Start(start + frame_len))?;
    w.flush()?;
    stats.frame_len = frame_len;
    Ok(stats)
}

/// Writes `data` (row-major, `shape`, `dtype`) as a B2ND frame to `w`.
///
/// # Errors
/// For invalid options and I/O errors.
pub fn write_to<W: Write + Seek>(
    w: W,
    data: &[u8],
    shape: &[usize],
    dtype: DType,
    opts: &WriteOptions,
) -> Result<WriteStats> {
    write_to_configured(w, data, shape, dtype, opts, false)
}

/// Like [`write_to`], with optional collapsing of constant non-zero and all-NaN
/// chunks into standard Blosc2 `Special::Value` / `Special::Nan` chunks when
/// `special_values` is `true`.
///
/// # Errors
/// For invalid options and I/O errors.
pub fn write_to_configured<W: Write + Seek>(
    mut w: W,
    data: &[u8],
    shape: &[usize],
    dtype: DType,
    opts: &WriteOptions,
    special_values: bool,
) -> Result<WriteStats> {
    let g = plan(data, shape, dtype, opts)?;
    let meta = B2ndMeta {
        version: 0,
        shape: shape.iter().map(|&s| s as u64).collect(),
        chunkshape: opts.chunks.iter().map(|&c| c as u32).collect(),
        blockshape: opts.blocks.iter().map(|&b| b as u32).collect(),
        dtype: Some(dtype.to_numpy()),
    }
    .encode()?;
    let threads = if opts.threads == 0 {
        std::thread::available_parallelism().map_or(1, std::num::NonZero::get)
    } else {
        opts.threads
    };
    let metalayers = [("b2nd", meta.as_slice())];
    let mut header = frame::build_header(&HeaderSpec {
        compcode: opts.compressor.code(),
        clevel: opts.clevel,
        splitmode: opts.split.code(),
        typesize: dtype.size(),
        blocksize: g.block_nbytes(),
        chunksize: g.chunk_nbytes(),
        nthreads_c: threads.min(i16::MAX as usize) as i16,
        nthreads_d: 1,
        filters: opts.filters,
        filters_meta: opts.filters_meta,
        metalayers: &metalayers,
    })?;
    let start = w.stream_position()?;
    w.write_all(&header)?;
    let enc = Encoder::new(opts.encode_options(dtype.size(), g.block_nbytes()))?;
    let nbytes = g.chunk_nbytes();
    let (bs, nblocks, dont_split) = enc.block_layout(nbytes);
    // Blocks tile the stored chunk, whose shape is rounded up to whole blocks.
    if bs != g.block_nbytes() || nblocks != g.nblocks {
        return Err(argument("blocks do not tile the chunk"));
    }
    let encode = !enc.memcpyed_upfront(nbytes);
    let total_uncompressed = (g.nchunks as u64) * (nbytes as u64);
    let stats = WriteStats { nchunks: g.nchunks, nbytes: total_uncompressed, ..WriteStats::default() };
    let mut body = Body {
        w: &mut w,
        g: &g,
        dtype,
        data,
        enc,
        head: Vec::new(),
        raw: Vec::new(),
        offsets: Vec::with_capacity(g.nchunks),
        stats,
        special_values,
    };
    // Never spawn more workers than there are blocks to compress.
    let total_blocks = g.nchunks * nblocks;
    let workers = if encode { threads.min(total_blocks) } else { 1 };
    if workers <= 1 {
        compress_serial(&mut body, encode, dont_split)?;
    } else {
        compress_parallel(&mut body, workers, dont_split)?;
    }
    let Body { offsets, stats, .. } = body;
    if offsets.len() != g.nchunks {
        return Err(argument("a compression worker stopped early"));
    }
    finish_frame(&mut w, start, &mut header, &offsets, stats)
}

/// Writes a B2ND frame into memory.
///
/// # Errors
/// As [`write_to`].
pub fn to_vec(data: &[u8], shape: &[usize], dtype: DType, opts: &WriteOptions) -> Result<(Vec<u8>, WriteStats)> {
    let mut cur = std::io::Cursor::new(Vec::new());
    let stats = write_to(&mut cur, data, shape, dtype, opts)?;
    Ok((cur.into_inner(), stats))
}

/// What a written file survives (see [`write_file_with`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Durability {
    /// Renamed into place: readers find the old file or the whole new one,
    /// never part of it. A crash soon after may lose the new file's data.
    Atomic,
    /// Also flushed to disk (`fsync`) before the rename, so that a crash
    /// leaves the old file or the whole new one too. nnU-Net 2.9's
    /// `write_b2nd` does this; python-blosc2 alone (nnU-Net 2.8) does not.
    #[default]
    Synced,
    /// Flushes both the file (`fsync`) before the rename and the parent
    /// directory afterward, guaranteeing the directory entry itself survives
    /// power loss on POSIX filesystems.
    SyncedDir,
}

/// Writes a B2ND file atomically and durably: to a temporary file next to
/// `path`, flushed to disk (`fsync`), then renamed onto `path`. A failed
/// write removes the temporary file and leaves `path` untouched, as
/// nnU-Net's `write_b2nd` does.
///
/// # Errors
/// As [`write_to`], and for file system errors.
pub fn write_file(
    path: impl AsRef<Path>,
    data: &[u8],
    shape: &[usize],
    dtype: DType,
    opts: &WriteOptions,
) -> Result<WriteStats> {
    write_file_with(path, data, shape, dtype, opts, Durability::Synced)
}

/// [`write_file`], flushing the file to disk before the rename only with
/// [`Durability::Synced`].
///
/// # Errors
/// As [`write_to`], and for file system errors.
pub fn write_file_with(
    path: impl AsRef<Path>,
    data: &[u8],
    shape: &[usize],
    dtype: DType,
    opts: &WriteOptions,
    durability: Durability,
) -> Result<WriteStats> {
    write_file_configured(path, data, shape, dtype, opts, durability, false)
}

/// Like [`write_file_with`], with optional collapsing of constant non-zero and
/// all-NaN chunks into standard Blosc2 `Special::Value` / `Special::Nan` chunks.
///
/// # Errors
/// As [`write_to_configured`], and for file system errors.
pub fn write_file_configured(
    path: impl AsRef<Path>,
    data: &[u8],
    shape: &[usize],
    dtype: DType,
    opts: &WriteOptions,
    durability: Durability,
    special_values: bool,
) -> Result<WriteStats> {
    let path = path.as_ref();
    // Validate before touching the filesystem so invalid calls never leave or create temp files.
    let _ = plan(data, shape, dtype, opts)?;
    let (tmp, file) = create_temp_file(path)?;
    let result = (|| -> Result<WriteStats> {
        // Right-size the BufWriter: large chunks bypass small buffers via writev, and tiny files
        // avoid a needless 1 MiB RSS allocation.
        let buf_cap = data.len().clamp(32 * 1024, 256 * 1024);
        let mut w = BufWriter::with_capacity(buf_cap, file);
        let stats = write_to_configured(&mut w, data, shape, dtype, opts, special_values)?;
        let file = w.into_inner().map_err(std::io::IntoInnerError::into_error)?;
        if matches!(durability, Durability::Synced | Durability::SyncedDir) {
            file.sync_all()?;
        }
        drop(file);
        fs::rename(&tmp, path)?;
        if durability == Durability::SyncedDir {
            sync_parent_dir(path);
        }
        Ok(stats)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

/// Incremental, constant-memory (`O(1 chunk)`) streaming B2ND frame writer.
///
/// Unlike [`write_to`] and [`write_file`], callers never need to materialize
/// the entire uncompressed array in memory: chunks are supplied one by one in
/// row-major chunk-grid order via [`write_chunk`](Self::write_chunk), encoded
/// immediately (across `opts.threads` workers), and streamed out to `W`.
pub struct StreamWriter<W: Write + Seek> {
    w: W,
    start: u64,
    header: Vec<u8>,
    g: Geometry,
    dtype: DType,
    enc: Encoder,
    encode: bool,
    dont_split: bool,
    threads: usize,
    special_values: bool,
    head: Vec<u8>,
    raw: Vec<u8>,
    block_buf: Vec<u8>,
    dref_buf: Vec<u8>,
    blocks: Vec<EncodedBlock>,
    offsets: Vec<i64>,
    stats: WriteStats,
    next_chunk: usize,
}

impl<W: Write + Seek> StreamWriter<W> {
    /// Starts streaming a B2ND frame of `shape` and `dtype` into `w`.
    ///
    /// # Errors
    /// For invalid geometry/options or I/O errors writing the placeholder header.
    pub fn new(mut w: W, shape: &[usize], dtype: DType, opts: &WriteOptions) -> Result<Self> {
        let g = plan_geometry(shape, dtype, opts)?;
        let meta = B2ndMeta {
            version: 0,
            shape: shape.iter().map(|&s| s as u64).collect(),
            chunkshape: opts.chunks.iter().map(|&c| c as u32).collect(),
            blockshape: opts.blocks.iter().map(|&b| b as u32).collect(),
            dtype: Some(dtype.to_numpy()),
        }
        .encode()?;
        let threads = if opts.threads == 0 {
            std::thread::available_parallelism().map_or(1, std::num::NonZero::get)
        } else {
            opts.threads
        };
        let metalayers = [("b2nd", meta.as_slice())];
        let header = frame::build_header(&HeaderSpec {
            compcode: opts.compressor.code(),
            clevel: opts.clevel,
            splitmode: opts.split.code(),
            typesize: dtype.size(),
            blocksize: g.block_nbytes(),
            chunksize: g.chunk_nbytes(),
            nthreads_c: threads.min(i16::MAX as usize) as i16,
            nthreads_d: 1,
            filters: opts.filters,
            filters_meta: opts.filters_meta,
            metalayers: &metalayers,
        })?;
        let start = w.stream_position()?;
        w.write_all(&header)?;
        let enc = Encoder::new(opts.encode_options(dtype.size(), g.block_nbytes()))?;
        let nbytes = g.chunk_nbytes();
        let (bs, nblocks, dont_split) = enc.block_layout(nbytes);
        if bs != g.block_nbytes() || nblocks != g.nblocks {
            return Err(argument("blocks do not tile the chunk"));
        }
        let encode = !enc.memcpyed_upfront(nbytes);
        let stats =
            WriteStats { nchunks: g.nchunks, nbytes: (g.nchunks as u64) * (nbytes as u64), ..WriteStats::default() };
        Ok(Self {
            w,
            start,
            header,
            g,
            dtype,
            enc,
            encode,
            dont_split,
            threads,
            special_values: false,
            head: Vec::new(),
            raw: Vec::new(),
            block_buf: Vec::new(),
            dref_buf: Vec::new(),
            blocks: Vec::new(),
            offsets: Vec::with_capacity(g.nchunks),
            stats,
            next_chunk: 0,
        })
    }

    /// Enables or disables collapsing constant non-zero / all-NaN chunks into
    /// standard Blosc2 `Special::Value` / `Special::Nan` chunks.
    #[must_use]
    pub fn with_special_values(mut self, enable: bool) -> Self {
        self.special_values = enable;
        self
    }

    /// Total number of chunks expected.
    #[must_use]
    pub fn nchunks(&self) -> usize {
        self.g.nchunks
    }

    /// Number of chunks written so far.
    #[must_use]
    pub fn chunks_written(&self) -> usize {
        self.next_chunk
    }

    /// Valid (edge-clamped) shape of the next chunk to pass to [`write_chunk`](Self::write_chunk),
    /// or `None` once all chunks have been written.
    #[must_use]
    pub fn next_chunk_shape(&self) -> Option<Vec<usize>> {
        if self.next_chunk >= self.g.nchunks {
            return None;
        }
        let (valid, _) = self.chunk_bounds(self.next_chunk);
        Some(valid[..self.g.ndim].to_vec())
    }

    /// Byte bounds `(lo, hi)` of chunk `ci` in the logical array.
    #[must_use]
    pub fn chunk_box(&self, ci: usize) -> Option<(Vec<usize>, Vec<usize>)> {
        if ci >= self.g.nchunks {
            return None;
        }
        let (valid, origin) = self.chunk_bounds(ci);
        let n = self.g.ndim;
        let lo = origin[..n].to_vec();
        let hi = (0..n).map(|d| origin[d] + valid[d]).collect();
        Some((lo, hi))
    }

    fn chunk_bounds(&self, ci: usize) -> (Dims, Dims) {
        let g = &self.g;
        let n = g.ndim;
        let gs = &g.grid_strides;
        let mut rc = ci;
        let mut origin = [0usize; MAX_DIM];
        let mut valid = [1usize; MAX_DIM];
        for d in 0..n {
            origin[d] = rc / gs[d] * g.chunk[d];
            rc %= gs[d];
            valid[d] = g.chunk[d].min(g.shape[d] - origin[d]);
        }
        (valid, origin)
    }

    /// Encodes and streams the next chunk in row-major chunk-grid order.
    ///
    /// `chunk_data` must hold C-ordered bytes matching [`next_chunk_shape`](Self::next_chunk_shape).
    ///
    /// # Errors
    /// If all chunks were already written, `chunk_data` has the wrong length,
    /// or encoding / I/O fails.
    pub fn write_chunk(&mut self, chunk_data: &[u8]) -> Result<()> {
        if self.next_chunk >= self.g.nchunks {
            return Err(argument("all chunks have already been written"));
        }
        let g = self.g;
        let n = g.ndim;
        let (valid, _) = self.chunk_bounds(self.next_chunk);
        let want_bytes: usize = valid[..n].iter().product::<usize>() * g.itemsize;
        if chunk_data.len() != want_bytes {
            return Err(argument(format!(
                "chunk {} expects {want_bytes} bytes for shape {:?}, got {}",
                self.next_chunk,
                &valid[..n],
                chunk_data.len()
            )));
        }
        let nbytes = g.chunk_nbytes();
        let bn = g.block_nbytes();
        let nblocks = g.nblocks;
        let opts = *self.enc.options();
        let has_delta = opts.has_delta();
        let check_const = self.special_values;

        // Fast check when the whole chunk is full (no edge padding) and constant.
        let full_chunk = (0..n).all(|d| valid[d] == g.ext[d]);
        let mut chunk_const: Option<BlockConst> =
            if check_const && full_chunk { BlockConst::of(chunk_data, g.itemsize) } else { None };

        if let Some(cv) = chunk_const {
            let pat = cv.as_slice();
            if pat.iter().all(|&b| b == 0) {
                self.offsets.push(frame::special_offset(chunk::Special::Zero));
                self.stats.zero_chunks += 1;
                self.next_chunk += 1;
                return Ok(());
            }
            if matches!(self.dtype.kind(), crate::dtype::Kind::Float)
                && DType::nan_bytes(self.dtype.size()).as_deref() == Some(pat)
            {
                self.offsets.push(frame::special_offset(chunk::Special::Nan));
                self.next_chunk += 1;
                return Ok(());
            }
            let vc = chunk::value_chunk(g.itemsize, nbytes, bn, pat);
            self.w.write_all(&vc)?;
            self.offsets.push(self.stats.cbytes as i64);
            self.stats.cbytes += vc.len() as u64;
            self.next_chunk += 1;
            return Ok(());
        }

        let workers = if self.encode { self.threads.min(nblocks) } else { 1 };
        if self.encode {
            if workers <= 1 {
                self.block_buf.resize(bn, 0);
                if has_delta {
                    self.dref_buf.resize(bn, 0);
                }
                self.blocks.resize_with(nblocks, EncodedBlock::default);
                let mut agg_const: Option<Option<BlockConst>> = None;
                for j in 0..nblocks {
                    gather_chunk_block(&g, &valid, chunk_data, j, &mut self.block_buf);
                    if check_const && !full_chunk {
                        let bc = BlockConst::of(&self.block_buf, g.itemsize);
                        agg_const = Some(match agg_const {
                            None => bc,
                            Some(p) if p == bc => p,
                            Some(_) => None,
                        });
                    }
                    if has_delta && j == 0 {
                        self.dref_buf.copy_from_slice(&self.block_buf);
                    }
                    let r = if has_delta && j > 0 { Some(self.dref_buf.as_slice()) } else { None };
                    self.enc.encode_block_with_dref(
                        &self.block_buf,
                        j,
                        false,
                        self.dont_split,
                        r,
                        &mut self.blocks[j],
                    )?;
                }
                if check_const && !full_chunk {
                    chunk_const = agg_const.flatten();
                }
            } else {
                let dref_block: Option<Vec<u8>> = if has_delta {
                    let mut d0 = vec![0u8; bn];
                    gather_chunk_block(&g, &valid, chunk_data, 0, &mut d0);
                    Some(d0)
                } else {
                    None
                };
                let next = AtomicUsize::new(0);
                type BlockSlot = Mutex<Option<Result<(EncodedBlock, Option<BlockConst>)>>>;
                let slots: Vec<BlockSlot> = (0..nblocks).map(|_| Mutex::new(None)).collect();
                let dont_split = self.dont_split;
                let dref_ref = dref_block.as_deref();
                std::thread::scope(|s| {
                    let work = || {
                        let mut enc = match Encoder::new(opts) {
                            Ok(e) => e,
                            Err(e) => {
                                let j = next.fetch_add(1, Ordering::Relaxed);
                                if let Some(slot) = slots.get(j) {
                                    *slot.lock().unwrap_or_else(PoisonError::into_inner) = Some(Err(e));
                                }
                                return;
                            }
                        };
                        let mut bbuf = vec![0u8; bn];
                        loop {
                            let j = next.fetch_add(1, Ordering::Relaxed);
                            if j >= nblocks {
                                return;
                            }
                            gather_chunk_block(&g, &valid, chunk_data, j, &mut bbuf);
                            let bc = (check_const && !full_chunk).then(|| BlockConst::of(&bbuf, g.itemsize)).flatten();
                            let mut eb = EncodedBlock::default();
                            let r = if has_delta && j > 0 { dref_ref } else { None };
                            let res =
                                enc.encode_block_with_dref(&bbuf, j, false, dont_split, r, &mut eb).map(|()| (eb, bc));
                            *slots[j].lock().unwrap_or_else(PoisonError::into_inner) = Some(res);
                        }
                    };
                    for _ in 1..workers {
                        s.spawn(work);
                    }
                    work();
                });
                self.blocks.clear();
                self.blocks.reserve(nblocks);
                let mut agg_const: Option<Option<BlockConst>> = None;
                for slot in slots {
                    let (eb, bc) = slot
                        .into_inner()
                        .unwrap_or_else(PoisonError::into_inner)
                        .unwrap_or_else(|| Err(argument("stream worker stopped early")))?;
                    if check_const && !full_chunk {
                        agg_const = Some(match agg_const {
                            None => bc,
                            Some(p) if p == bc => p,
                            Some(_) => None,
                        });
                    }
                    self.blocks.push(eb);
                }
                if check_const && !full_chunk {
                    chunk_const = agg_const.flatten();
                }
            }
        } else {
            self.blocks.clear();
        }

        if let Some(cv) = chunk_const {
            let pat = cv.as_slice();
            if pat.iter().all(|&b| b == 0) {
                self.offsets.push(frame::special_offset(chunk::Special::Zero));
                self.stats.zero_chunks += 1;
                self.next_chunk += 1;
                return Ok(());
            }
            if matches!(self.dtype.kind(), crate::dtype::Kind::Float)
                && DType::nan_bytes(self.dtype.size()).as_deref() == Some(pat)
            {
                self.offsets.push(frame::special_offset(chunk::Special::Nan));
                self.next_chunk += 1;
                return Ok(());
            }
            let vc = chunk::value_chunk(g.itemsize, nbytes, bn, pat);
            self.w.write_all(&vc)?;
            self.offsets.push(self.stats.cbytes as i64);
            self.stats.cbytes += vc.len() as u64;
            self.next_chunk += 1;
            return Ok(());
        }

        self.head.clear();
        let stored = match self.enc.assemble_head(nbytes, &self.blocks, &mut self.head)? {
            Assembled::Zero => {
                self.offsets.push(frame::special_offset(chunk::Special::Zero));
                self.stats.zero_chunks += 1;
                self.next_chunk += 1;
                return Ok(());
            }
            Assembled::Blocks => {
                let mut parts = Vec::with_capacity(self.blocks.len() + 1);
                parts.push(IoSlice::new(&self.head));
                parts.extend(self.blocks.iter().map(|b| IoSlice::new(&b.bytes)));
                write_all_vectored(&mut self.w, &mut parts)?;
                self.head.len() + self.blocks.iter().map(|b| b.bytes.len()).sum::<usize>()
            }
            Assembled::Raw(how) => {
                self.enc.assemble_raw(nbytes, how, &mut self.head)?;
                self.raw.resize(nbytes, 0);
                for (j, block) in self.raw.chunks_exact_mut(bn).enumerate() {
                    gather_chunk_block(&g, &valid, chunk_data, j, block);
                }
                self.w.write_all(&self.head)?;
                self.w.write_all(&self.raw)?;
                self.head.len() + nbytes
            }
        };
        self.offsets.push(self.stats.cbytes as i64);
        self.stats.cbytes += stored as u64;
        self.next_chunk += 1;
        Ok(())
    }

    /// Finalizes the frame (writes the chunk index and trailer, patches header
    /// sizes, flushes) and returns the inner writer and [`WriteStats`].
    ///
    /// # Errors
    /// If fewer than [`nchunks`](Self::nchunks) chunks were written or I/O fails.
    pub fn finish(mut self) -> Result<(W, WriteStats)> {
        if self.next_chunk != self.g.nchunks {
            return Err(argument(format!(
                "stream finished after {} chunks, expected {}",
                self.next_chunk, self.g.nchunks
            )));
        }
        let stats = finish_frame(&mut self.w, self.start, &mut self.header, &self.offsets, self.stats)?;
        Ok((self.w, stats))
    }
}

/// Atomic, durable file wrapper around [`StreamWriter`].
///
/// Writes to a temporary file next to the target path and renames it into place
/// only on [`finish`](Self::finish); dropping without finishing automatically
/// removes the temporary file.
pub struct FileStreamWriter {
    inner: Option<StreamWriter<BufWriter<File>>>,
    path: PathBuf,
    tmp: PathBuf,
    durability: Durability,
}

impl FileStreamWriter {
    /// Opens a streaming B2ND file writer at `path`.
    ///
    /// # Errors
    /// For invalid geometry/options or file system errors.
    pub fn create(
        path: impl AsRef<Path>,
        shape: &[usize],
        dtype: DType,
        opts: &WriteOptions,
        durability: Durability,
    ) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let g = plan_geometry(shape, dtype, opts)?;
        let (tmp, file) = create_temp_file(&path)?;
        let buf_cap = g.chunk_nbytes().clamp(32 * 1024, 256 * 1024);
        let bw = BufWriter::with_capacity(buf_cap, file);
        match StreamWriter::new(bw, shape, dtype, opts) {
            Ok(inner) => Ok(Self { inner: Some(inner), path, tmp, durability }),
            Err(e) => {
                let _ = fs::remove_file(&tmp);
                Err(e)
            }
        }
    }

    /// Enables or disables collapsing constant non-zero / all-NaN chunks into
    /// `Special::Value` / `Special::Nan` chunks.
    #[must_use]
    pub fn with_special_values(mut self, enable: bool) -> Self {
        if let Some(inner) = self.inner.take() {
            self.inner = Some(inner.with_special_values(enable));
        }
        self
    }

    /// Total number of chunks expected.
    #[must_use]
    pub fn nchunks(&self) -> usize {
        self.inner.as_ref().map_or(0, StreamWriter::nchunks)
    }

    /// Number of chunks written so far.
    #[must_use]
    pub fn chunks_written(&self) -> usize {
        self.inner.as_ref().map_or(0, StreamWriter::chunks_written)
    }

    /// Logical shape of the next chunk to pass to [`write_chunk`](Self::write_chunk).
    #[must_use]
    pub fn next_chunk_shape(&self) -> Option<Vec<usize>> {
        self.inner.as_ref().and_then(StreamWriter::next_chunk_shape)
    }

    /// Logical array box `(lo, hi)` of chunk `ci`.
    #[must_use]
    pub fn chunk_box(&self, ci: usize) -> Option<(Vec<usize>, Vec<usize>)> {
        self.inner.as_ref().and_then(|s| s.chunk_box(ci))
    }

    /// Encodes and streams the next chunk.
    ///
    /// # Errors
    /// As [`StreamWriter::write_chunk`].
    pub fn write_chunk(&mut self, chunk_data: &[u8]) -> Result<()> {
        let inner = self.inner.as_mut().ok_or_else(|| argument("writer already finished"))?;
        inner.write_chunk(chunk_data)
    }

    /// Finalizes, flushes (if [`Durability::Synced`]), and atomically renames
    /// the file into place.
    ///
    /// # Errors
    /// If chunks are missing or I/O fails.
    pub fn finish(mut self) -> Result<WriteStats> {
        let inner = self.inner.take().ok_or_else(|| argument("writer already finished"))?;
        let (bw, stats) = inner.finish()?;
        let file = bw.into_inner().map_err(std::io::IntoInnerError::into_error)?;
        if matches!(self.durability, Durability::Synced | Durability::SyncedDir) {
            file.sync_all()?;
        }
        drop(file);
        fs::rename(&self.tmp, &self.path)?;
        if self.durability == Durability::SyncedDir {
            sync_parent_dir(&self.path);
        }
        Ok(stats)
    }
}

impl Drop for FileStreamWriter {
    fn drop(&mut self) {
        if let Some(inner) = self.inner.take() {
            drop(inner);
            let _ = fs::remove_file(&self.tmp);
        }
    }
}

/// Creates a uniquely named temporary file next to `path`, retrying on name collisions.
fn create_temp_file(path: &Path) -> std::io::Result<(PathBuf, File)> {
    for _ in 0..32 {
        let tmp = temp_path(path);
        match OpenOptions::new().write(true).create_new(true).open(&tmp) {
            Ok(file) => return Ok((tmp, file)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
    let tmp = temp_path(path);
    let file = OpenOptions::new().write(true).create_new(true).open(&tmp)?;
    Ok((tmp, file))
}

/// Best-effort fsync of the parent directory after an atomic rename on Unix so the directory entry
/// survives sudden power loss. Ignored on filesystems/OSes where directories cannot be synced.
fn sync_parent_dir(path: &Path) {
    #[cfg(unix)]
    {
        let dir = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
        if let Ok(f) = File::open(dir) {
            let _ = f.sync_all();
        }
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
}

fn temp_path(path: &Path) -> PathBuf {
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    let rand = RandomState::new().build_hasher().finish();
    let mut name = path.file_name().map(std::ffi::OsStr::to_os_string).unwrap_or_default();
    name.push(format!(".{}.{}.{:016x}.tmp", std::process::id(), COUNTER.fetch_add(1, Ordering::Relaxed), rand));
    path.with_file_name(name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::array::{Array, ChunkKind};

    fn ramp(n: usize, ts: usize) -> Vec<u8> {
        (0..n).flat_map(|i| ((i as u64 * 2_654_435_761) % 1000).to_le_bytes()[..ts].to_vec()).collect()
    }

    #[test]
    fn output_does_not_depend_on_threads() {
        // One chunk (blocks shared by threads), fewer chunks than threads, many chunks.
        let shape = [1, 40, 64, 48];
        let data = ramp(shape.iter().product(), 4);
        for chunks in [vec![1, 40, 64, 48], vec![1, 20, 64, 48], vec![1, 8, 16, 16]] {
            for filter_id in [0, 1] {
                let frames: Vec<_> = [1, 2, 3, 8]
                    .into_iter()
                    .map(|threads| {
                        let mut opts = WriteOptions::nnunet(&chunks, &[1, 4, 16, 16], filter_id);
                        opts.threads = threads;
                        let (mut frame, _) = to_vec(&data, &shape, DType::F32, &opts).unwrap();
                        // The header records the thread count (nthreads_c, as C-Blosc2 does); nothing else may differ.
                        frame[frame::NTHREADS_C_OFFSET..frame::NTHREADS_C_OFFSET + 2].fill(0);
                        frame
                    })
                    .collect();
                assert!(frames.windows(2).all(|w| w[0] == w[1]), "chunks {chunks:?} filter {filter_id}");
                assert_eq!(Array::from_source(frames[0].clone()).unwrap().read_all(1).unwrap(), data);
            }
        }
    }

    #[test]
    fn every_chunk_layout_is_thread_independent() {
        // Chunks stored uncompressed after trying (noise), special zero chunks, chunks stored uncompressed upfront
        // (clevel 0, and blocks too small for their offset table), tiny blocks that keep the threads' window full:
        // the same frame on any number of threads, reading back the input.
        let shape = [2, 20, 70, 50];
        let n: usize = shape.iter().product();
        let mut x = 0x9E37_79B9_7F4A_7C15_u64;
        let noise: Vec<u8> = (0..n * 4)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x as u8
            })
            .collect();
        let mut half_zero = noise.clone();
        half_zero[..n * 2].fill(0);
        let ramp = ramp(n, 4);
        let bytes: Vec<u8> = noise[..n].iter().map(|b| b & 3).collect();
        fn kinds_memcpyed(a: &Array<Vec<u8>>) -> usize {
            (0..a.nchunks()).filter(|&i| a.chunk_kind(i).unwrap() == ChunkKind::Memcpyed).count()
        }
        type Case<'a> =
            (&'a [u8], &'a [usize], DType, [usize; 2], Compressor, u8, u8, fn(&WriteStats, &Array<Vec<u8>>) -> bool);
        let cases: [Case<'_>; 6] = [
            (&noise, &shape, DType::F32, [16, 16], Compressor::Lz4, 5, 0, |_, a| kinds_memcpyed(a) > 0),
            (&noise, &shape, DType::F32, [16, 16], Compressor::Lz4hc, 5, 1, |_, _| true),
            (&half_zero, &shape, DType::F32, [16, 16], Compressor::Lz4hc, 5, 1, |s, _| s.zero_chunks > 0),
            (&ramp, &shape, DType::F32, [16, 16], Compressor::Zstd, 0, 1, |_, a| kinds_memcpyed(a) == a.nchunks()),
            (&bytes, &[n], DType::U8, [4096, 2], Compressor::Lz4, 5, 0, |_, a| kinds_memcpyed(a) == a.nchunks()),
            (&bytes, &[n], DType::U8, [4096, 32], Compressor::Lz4hc, 5, 1, |_, a| a.nchunks() > 1),
        ];
        for (i, (data, shape, dtype, [c, b], compressor, clevel, filter_id, expect)) in cases.into_iter().enumerate() {
            let (chunks, blocks) =
                if shape.len() == 1 { (vec![c], vec![b]) } else { (vec![1, c, 64, 32], vec![1, 8, b, b]) };
            let frames: Vec<_> = [1, 2, 3, 8]
                .into_iter()
                .map(|threads| {
                    let mut opts = WriteOptions::nnunet(&chunks, &blocks, filter_id);
                    (opts.compressor, opts.clevel, opts.threads) = (compressor, clevel, threads);
                    let (mut frame, stats) = to_vec(data, shape, dtype, &opts).unwrap();
                    let a = Array::from_source(frame.clone()).unwrap();
                    assert!(expect(&stats, &a), "case {i}: unexpected chunk layout");
                    assert_eq!(a.read_all(3).unwrap(), data, "case {i}");
                    frame[frame::NTHREADS_C_OFFSET..frame::NTHREADS_C_OFFSET + 2].fill(0);
                    frame
                })
                .collect();
            assert!(frames.windows(2).all(|w| w[0] == w[1]), "case {i}: output depends on threads");
        }
    }

    #[test]
    fn round_trips_through_memory_and_files() {
        let shape = [2, 37, 50, 21];
        let data = ramp(shape.iter().product(), 4);
        for (chunks, blocks, threads) in [
            (vec![1, 16, 32, 21], vec![1, 8, 16, 8], 1),
            (vec![1, 37, 50, 21], vec![1, 16, 16, 16], 3),
            (vec![2, 10, 10, 10], vec![1, 3, 7, 5], 4),
        ] {
            for filter_id in [0, 1] {
                let mut opts = WriteOptions::nnunet(&chunks, &blocks, filter_id);
                opts.threads = threads;
                let (frame, stats) = to_vec(&data, &shape, DType::F32, &opts).unwrap();
                assert_eq!(stats.frame_len as usize, frame.len());
                let a = Array::from_source(frame).unwrap();
                assert_eq!(a.shape(), &shape);
                assert_eq!(a.read_all(1).unwrap(), data);
                assert_eq!(a.read_all(4).unwrap(), data);
                let c = a.verify().unwrap();
                assert_eq!(c.compressed + c.memcpyed + c.special, a.nchunks());
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("x.b2nd");
        let opts = WriteOptions::blosc2_defaults(&[1, 20, 20, 20], &[1, 10, 10, 10]);
        write_file(&p, &data, &shape, DType::F32, &opts).unwrap();
        let a = Array::open(&p).unwrap();
        assert_eq!(a.read_all(2).unwrap(), data);
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1, "no temporary file left");
        // Without fsync: the same bytes, replacing the file just written.
        let synced = fs::read(&p).unwrap();
        write_file_with(&p, &data, &shape, DType::F32, &opts, Durability::Atomic).unwrap();
        assert_eq!(fs::read(&p).unwrap(), synced);
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1, "no temporary file left");
    }

    #[test]
    fn zero_chunks_are_special() {
        let shape = [64, 64];
        let mut data = vec![0u8; 64 * 64 * 2];
        data[..2].copy_from_slice(&7i16.to_le_bytes());
        let opts = WriteOptions::nnunet(&[32, 32], &[16, 16], 1);
        let (frame, stats) = to_vec(&data, &shape, DType::I16, &opts).unwrap();
        assert_eq!(stats.zero_chunks, 3);
        let a = Array::from_source(frame).unwrap();
        assert_eq!(a.read_all(1).unwrap(), data);
    }

    #[test]
    fn rejects_bad_inputs() {
        let opts = WriteOptions::nnunet(&[4], &[2], 0);
        assert!(to_vec(&[0; 7], &[2], DType::F32, &opts).is_err());
        assert!(to_vec(&[0; 8], &[2, 1], DType::F32, &opts).is_err());
        let mut bad = opts;
        bad.filters[0] = 34; // pre-2.8 buggy bytedelta
        assert!(to_vec(&[0; 8], &[2], DType::F32, &bad).is_err());
    }

    #[test]
    fn stream_writer_matches_write_to_byte_for_byte() {
        let shape = [2, 37, 50, 21];
        let data = ramp(shape.iter().product(), 4);
        for filters in [[1, 0, 0, 0, 0, 0], [2, 0, 0, 0, 0, 0], [3, 1, 0, 0, 0, 0]] {
            let mut opts = WriteOptions::nnunet(&[1, 20, 32, 21], &[1, 8, 16, 8], filters[0]);
            opts.filters = filters;
            opts.threads = 3;
            let (expected, _) = to_vec(&data, &shape, DType::F32, &opts).unwrap();
            let cur = std::io::Cursor::new(Vec::new());
            let mut sw = StreamWriter::new(cur, &shape, DType::F32, &opts).unwrap();
            let arr_ref = Array::from_source(expected.clone()).unwrap();
            for ci in 0..sw.nchunks() {
                let (lo, hi) = sw.chunk_box(ci).unwrap();
                let chunk_bytes = arr_ref.read_box(&lo, &hi, 1).unwrap();
                sw.write_chunk(&chunk_bytes).unwrap();
            }
            let (cur, stats) = sw.finish().unwrap();
            let streamed = cur.into_inner();
            assert_eq!(streamed, expected, "streamed frame differs for filters {filters:?}");
            assert_eq!(stats.frame_len as usize, streamed.len());
        }
    }

    #[test]
    fn special_values_collapse_constant_and_nan_chunks() {
        let shape = [1, 32, 32, 32];
        let n: usize = shape.iter().product();
        let val = (-1024.0f32).to_le_bytes();
        let const_data: Vec<u8> = (0..n).flat_map(|_| val).collect();
        let opts = WriteOptions::nnunet(&[1, 16, 32, 32], &[1, 8, 16, 16], 1);
        let mut cur_std = std::io::Cursor::new(Vec::new());
        let st_std = write_to_configured(&mut cur_std, &const_data, &shape, DType::F32, &opts, false).unwrap();
        let mut cur_opt = std::io::Cursor::new(Vec::new());
        let st_opt = write_to_configured(&mut cur_opt, &const_data, &shape, DType::F32, &opts, true).unwrap();
        assert!(st_opt.cbytes < st_std.cbytes, "Special::Value should be strictly smaller");
        assert_eq!(Array::from_source(cur_opt.into_inner()).unwrap().read_all(1).unwrap(), const_data);

        let nan_b = f32::NAN.to_bits().to_le_bytes();
        let nan_data: Vec<u8> = (0..n).flat_map(|_| nan_b).collect();
        let mut cur_nan = std::io::Cursor::new(Vec::new());
        let st_nan = write_to_configured(&mut cur_nan, &nan_data, &shape, DType::F32, &opts, true).unwrap();
        assert_eq!(st_nan.cbytes, 0, "all-NaN chunks stored in index only");
        let back = Array::from_source(cur_nan.into_inner()).unwrap().read_all(1).unwrap();
        assert!(back.as_chunks::<4>().0.iter().all(|&c| f32::from_le_bytes(c).is_nan()));
    }
}
