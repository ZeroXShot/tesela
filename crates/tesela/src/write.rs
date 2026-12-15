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
use std::fs::{self, OpenOptions};
use std::io::{BufWriter, IoSlice, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError, mpsc};

use crate::b2nd::{B2ndMeta, MAX_DIM};
use crate::chunk::{self, Assembled, Compressor, EncodeOptions, EncodedBlock, Encoder, SplitMode, filter};
use crate::dtype::DType;
use crate::error::{Result, argument};
use crate::frame::{self, HeaderSpec};
use crate::geom::{BoxCopy, Dims, Geometry, Src, strides};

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

/// Checks the inputs of a write and builds the geometry.
fn plan(data: &[u8], shape: &[usize], dtype: DType, opts: &WriteOptions) -> Result<Geometry> {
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
    let need =
        shape.iter().try_fold(dtype.size(), |a, &s| a.checked_mul(s)).ok_or_else(|| argument("array too large"))?;
    if data.len() != need {
        return Err(argument(format!("{} bytes of data for a shape needing {need}", data.len())));
    }
    if g.nchunks as u64 > frame::MAX_CHUNKS {
        return Err(argument(format!("{} chunks (at most {})", g.nchunks, frame::MAX_CHUNKS)));
    }
    opts.encode_options(dtype.size(), g.block_nbytes()).validate()?;
    Ok(g)
}

/// Copies block `j` of chunk `ci` of the row-major `data` into `out`, in
/// B2ND layout: the block row-major, padding zeroed.
fn gather_block(g: &Geometry, data: &[u8], ci: usize, j: usize, out: &mut [u8]) {
    let n = g.ndim;
    let (gs, bgs) = (strides(&g.grid, n), strides(&g.bgrid, n));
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

/// The frame body as it is written: chunks in order, and their index entries.
struct Body<'a, W> {
    w: &'a mut W,
    g: &'a Geometry,
    data: &'a [u8],
    enc: Encoder,
    head: Vec<u8>,
    /// A chunk stored uncompressed, gathered whole only when one is.
    raw: Vec<u8>,
    offsets: Vec<i64>,
    stats: WriteStats,
}

impl<W: Write> Body<'_, W> {
    /// Appends chunk `ci`, made of `blocks` (all of them, in order; none when
    /// the chunk is stored uncompressed without trying).
    fn put(&mut self, ci: usize, blocks: &[EncodedBlock]) -> Result<()> {
        let nbytes = self.g.chunk_nbytes();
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
    let mut enc = Encoder::new(*body.enc.options())?;
    let mut block = vec![0; if encode { g.block_nbytes() } else { 0 }];
    let mut blocks = Vec::new();
    blocks.resize_with(if encode { g.nblocks } else { 0 }, EncodedBlock::default);
    for ci in 0..g.nchunks {
        for (j, eb) in blocks.iter_mut().enumerate() {
            gather_block(g, body.data, ci, j, &mut block);
            enc.encode_block(&block, false, dont_split, eb)?;
        }
        body.put(ci, &blocks)?;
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
    let shared = Shared {
        queue: Mutex::new(Queue { next: 0, consumed: 0, stop: false, spare: Vec::new() }),
        wake: Condvar::new(),
        total: g.nchunks * nblocks,
        window: 4 * workers,
    };
    let (tx, rx) = mpsc::sync_channel::<(usize, Result<EncodedBlock>)>(shared.window + workers);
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
                while let Some((t, mut eb)) = shared.take() {
                    gather_block(g, data, t / nblocks, t % nblocks, &mut block);
                    let r = enc.encode_block(&block, false, dont_split, &mut eb).map(|()| eb);
                    if tx.send((t, r)).is_err() {
                        return;
                    }
                }
            });
        }
        drop(tx);
        let mut pending = BTreeMap::new();
        let mut chunk = Vec::with_capacity(nblocks);
        let mut want = 0;
        let result = (|| -> Result<()> {
            for (t, r) in &rx {
                pending.insert(t, r?);
                while let Some(eb) = pending.remove(&want) {
                    chunk.push(eb);
                    want += 1;
                    shared.consumed(want);
                    if chunk.len() == nblocks {
                        body.put(want / nblocks - 1, &chunk)?;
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

/// Writes `data` (row-major, `shape`, `dtype`) as a B2ND frame to `w`.
///
/// # Errors
/// For invalid options and I/O errors.
pub fn write_to<W: Write + Seek>(
    mut w: W,
    data: &[u8],
    shape: &[usize],
    dtype: DType,
    opts: &WriteOptions,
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
    let stats = WriteStats { nchunks: g.nchunks, nbytes: (g.nchunks * nbytes) as u64, ..WriteStats::default() };
    let mut body = Body {
        w: &mut w,
        g: &g,
        data,
        enc,
        head: Vec::new(),
        raw: Vec::new(),
        offsets: Vec::with_capacity(g.nchunks),
        stats,
    };
    let workers = if encode { threads.min(g.nchunks * nblocks) } else { 1 };
    if workers <= 1 {
        compress_serial(&mut body, encode, dont_split)?;
    } else {
        compress_parallel(&mut body, workers, dont_split)?;
    }
    let Body { offsets, mut stats, .. } = body;
    if offsets.len() != g.nchunks {
        return Err(argument("a compression worker stopped early"));
    }

    // Chunk index: int64 offsets, compressed as C-Blosc2 does (bar the codec).
    let raw: Vec<u8> = offsets.iter().flat_map(|o| o.to_le_bytes()).collect();
    let mut index = Vec::new();
    if !raw.is_empty() {
        let mut enc = Encoder::new(EncodeOptions {
            compressor: Compressor::Lz4,
            clevel: 5,
            filters: [0, 0, 0, 0, 0, filter::SHUFFLE],
            filters_meta: [0; chunk::MAX_FILTERS],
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
    frame::patch_header(&mut header, frame_len, stats.nbytes, stats.cbytes);
    w.seek(SeekFrom::Start(start))?;
    w.write_all(&header)?;
    w.seek(SeekFrom::Start(start + frame_len))?;
    w.flush()?;
    stats.frame_len = frame_len;
    Ok(stats)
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
    let path = path.as_ref();
    let tmp = temp_path(path);
    let result = (|| -> Result<WriteStats> {
        let file = OpenOptions::new().write(true).create_new(true).open(&tmp)?;
        let mut w = BufWriter::with_capacity(1 << 20, file);
        let stats = write_to(&mut w, data, shape, dtype, opts)?;
        let file = w.into_inner().map_err(std::io::IntoInnerError::into_error)?;
        if durability == Durability::Synced {
            file.sync_all()?;
        }
        drop(file);
        fs::rename(&tmp, path)?;
        Ok(stats)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

fn temp_path(path: &Path) -> PathBuf {
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    let mut name = path.file_name().map(std::ffi::OsStr::to_os_string).unwrap_or_default();
    name.push(format!(".{}.{}.tmp", std::process::id(), COUNTER.fetch_add(1, Ordering::Relaxed)));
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
        bad.filters[0] = filter::BITSHUFFLE;
        assert!(to_vec(&[0; 8], &[2], DType::F32, &bad).is_err());
    }
}
