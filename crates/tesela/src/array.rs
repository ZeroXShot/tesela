//! Reading B2ND arrays.

use std::cell::RefCell;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::b2nd::{B2ndMeta, MAX_DIM};
use crate::chunk::{self, Block, ChunkHeader, Need, Pipeline, Scratch, Special};
use crate::dtype::DType;
use crate::error::{Result, argument, format_err};
use crate::frame::{self, ChunkRef, FrameHeader};
use crate::geom::{BoxCopy, Dims, Geometry, Src, next_index, strides};
use crate::source::{FileSource, Source};

/// Chunks at most this long are fetched with a single read.
const WHOLE_CHUNK_BYTES: usize = 64 * 1024;
/// Smallest first read of a larger chunk (header and block table).
const MIN_FIRST_READ: usize = 512;
/// Needed byte ranges closer than this are fetched with one read.
const COALESCE_GAP: usize = 16 * 1024;
/// Regions smaller than this are read on the calling thread alone.
const MIN_PARALLEL_BYTES: usize = 256 * 1024;
/// Frames up to this size are read whole when opened from a source that does
/// not hold its bytes in memory (a file read with `pread`): one read instead
/// of three (header, index, then chunks) when the file is not in the page
/// cache, and none for the reads that follow.
const SMALL_FRAME: u64 = 256 * 1024;

fn bad(detail: impl Into<String>) -> crate::Error {
    format_err("frame", detail)
}

/// How a chunk is stored, for [`Array::chunk_kind`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChunkKind {
    /// Compressed blocks.
    Compressed,
    /// Stored uncompressed.
    Memcpyed,
    /// No data: every element is the special value.
    Special(Special),
}

/// A B2ND array in a contiguous Blosc2 frame (a `.b2nd` file), open for reading.
///
/// Opening reads the frame header and the chunk index; every read then
/// fetches and decodes only the blocks it needs. Reads take `&self`, so one
/// array can serve any number of threads.
#[derive(Debug)]
pub struct Array<S = FileSource> {
    src: S,
    header: FrameHeader,
    meta: B2ndMeta,
    dtype: DType,
    geom: Geometry,
    index: Vec<ChunkRef>,
    /// Offset (from the end of the header) where the bytes after each stored chunk begin.
    ends: Vec<u64>,
    /// Whether any chunk reads as zeros without being stored (see [`reads_as_zero`]).
    zero_chunks: bool,
    vlmeta: Vec<String>,
    /// A small frame read whole at open from a source that does not hold its bytes in memory (a file read with
    /// `pread`): one request instead of several, and later reads are served from it.
    held: Option<Box<[u8]>>,
}

/// Computes the end offset of each stored chunk in `index`, using an $O(N)$
/// linear pass when offsets are strictly ascending (the common case) and
/// falling back to sort + binary search only for out-of-order frames.
fn compute_chunk_ends(index: &[ChunkRef], cbytes: u64) -> Vec<u64> {
    let mut ends = vec![0u64; index.len()];
    let mut prev_pos: Option<(usize, u64)> = None;
    let mut ascending = true;
    for (i, &r) in index.iter().enumerate() {
        if let ChunkRef::At(o) = r {
            if let Some((pi, po)) = prev_pos {
                if o <= po {
                    ascending = false;
                    break;
                }
                ends[pi] = o;
            }
            prev_pos = Some((i, o));
        }
    }
    if ascending {
        if let Some((pi, _)) = prev_pos {
            ends[pi] = cbytes;
        }
        return ends;
    }
    let mut starts: Vec<u64> = index
        .iter()
        .filter_map(|r| match r {
            ChunkRef::At(o) => Some(*o),
            ChunkRef::Special(_) => None,
        })
        .collect();
    starts.sort_unstable();
    starts.dedup();
    for (dst, &r) in ends.iter_mut().zip(index) {
        *dst = match r {
            ChunkRef::At(o) => {
                let idx = starts.partition_point(|&s| s <= o);
                starts.get(idx).copied().unwrap_or(cbytes)
            }
            ChunkRef::Special(_) => 0,
        };
    }
    ends
}

/// Whether an index entry reads as zeros without decoding anything.
fn reads_as_zero(r: ChunkRef) -> bool {
    matches!(r, ChunkRef::Special(Special::Zero | Special::Uninit))
}

impl Array<FileSource> {
    /// Opens a `.b2nd` file.
    ///
    /// # Errors
    /// If the file cannot be read, is not a valid B2ND frame, or uses
    /// features Tesela does not implement.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_source(FileSource::open(path)?)
    }
}

impl<S: Source> Array<S> {
    /// Opens a frame held by any [`Source`] (a file, a `Vec<u8>`, a slice).
    ///
    /// # Errors
    /// As [`Array::open`].
    pub fn from_source(src: S) -> Result<Self> {
        let len = src.len();
        // Mapped and in-memory sources hand out their bytes as they are; there, only what is parsed is read.
        let whole = len <= SMALL_FRAME && src.as_bytes().is_none();
        let first = if whole { len } else { len.min(4096) };
        let first = usize::try_from(first).map_err(|_| bad("source too large"))?;
        let mut head = vec![0u8; first];
        src.read_exact_at(&mut head, 0)?;
        let hl = FrameHeader::peek_len(&head)?;
        if hl as u64 > len {
            return Err(bad(format!("header of {hl} bytes in a source of {len}")));
        }
        if hl > head.len() {
            head.resize(hl, 0);
            src.read_exact_at(&mut head[first..], first as u64)?;
        }
        let header = FrameHeader::parse(&head[..hl])?;
        if header.frame_len > len {
            return Err(bad(format!("frame of {} bytes truncated to {len}", header.frame_len)));
        }
        if header.nchunks() > frame::MAX_CHUNKS {
            return Err(crate::error::unsupported(format!(
                "{} chunks (Tesela opens up to {})",
                header.nchunks(),
                frame::MAX_CHUNKS
            )));
        }
        let data_end = (hl as u64)
            .checked_add(header.cbytes)
            .filter(|&e| e <= header.frame_len)
            .ok_or_else(|| bad(format!("{} chunk bytes do not fit the frame", header.cbytes)))?;
        let tail_len_u64 = header.frame_len - data_end;
        let max_tail = (frame::MAX_INDEX_CBYTES + frame::MAX_TRAILER_LEN) as u64;
        if tail_len_u64 > max_tail {
            return Err(bad(format!("index and trailer of {tail_len_u64} bytes exceed limit of {max_tail}")));
        }
        let tail_len = usize::try_from(tail_len_u64).map_err(|_| bad("frame too large"))?;
        let owned_tail;
        let tail: &[u8] = match usize::try_from(data_end).ok().and_then(|s| head.get(s..s.checked_add(tail_len)?)) {
            Some(t) => t,
            None => {
                let mut t = vec![0u8; tail_len];
                src.read_exact_at(&mut t, data_end)?;
                owned_tail = t;
                &owned_tail
            }
        };
        let (index, index_cbytes) = with_ctx(|ctx| frame::parse_index(&header, tail, &mut ctx.scratch))?;
        let trailer = &tail[index_cbytes..];
        if frame::trailer_len(trailer)? != trailer.len() {
            return Err(bad("the trailer does not end the frame"));
        }
        let vlmeta = frame::parse_trailer(trailer)?;

        let raw = header
            .metalayer("b2nd")
            .ok_or_else(|| crate::error::unsupported("frames without a \"b2nd\" metalayer (plain super-chunks)"))?;
        let meta = B2ndMeta::parse(raw)?;
        let dtype = meta.dtype(header.typesize)?;
        if dtype.size() != header.typesize {
            return Err(crate::error::unsupported(format!(
                "items of {} bytes stored with typesize {}",
                dtype.size(),
                header.typesize
            )));
        }
        let geom = Geometry::new(&meta.shape, &meta.chunkshape, &meta.blockshape, dtype.size())?;
        if geom.nchunks as u64 != header.nchunks() || index.len() != geom.nchunks {
            return Err(bad(format!("{} chunks stored for a grid of {}", header.nchunks(), geom.nchunks)));
        }
        let expected_nbytes = (geom.nchunks as u64)
            .checked_mul(geom.chunk_nbytes() as u64)
            .ok_or_else(|| bad("total uncompressed frame size overflow"))?;
        if geom.nchunks > 0 && (header.chunksize != geom.chunk_nbytes() || header.nbytes != expected_nbytes) {
            return Err(bad(format!(
                "chunk size {} differs from the {} bytes of the chunk shape",
                header.chunksize,
                geom.chunk_nbytes()
            )));
        }

        // `ends` is only consulted for positional (`pread`) sources that do not hold their bytes in memory.
        // Skipping it for mapped and in-memory sources saves two allocations and a sort on every open.
        let ends =
            if src.as_bytes().is_some() || whole { Vec::new() } else { compute_chunk_ends(&index, header.cbytes) };
        let zero_chunks = index.iter().any(|&r| reads_as_zero(r));
        let held = whole.then(|| head.into_boxed_slice());
        Ok(Self { src, header, meta, dtype, geom, index, ends, zero_chunks, vlmeta, held })
    }

    /// The array shape.
    #[must_use]
    pub fn shape(&self) -> &[usize] {
        &self.geom.shape[..self.geom.ndim]
    }

    /// Number of dimensions.
    #[must_use]
    pub fn ndim(&self) -> usize {
        self.geom.ndim
    }

    /// The chunk shape.
    #[must_use]
    pub fn chunks(&self) -> &[usize] {
        &self.geom.chunk[..self.geom.ndim]
    }

    /// The block shape.
    #[must_use]
    pub fn blocks(&self) -> &[usize] {
        &self.geom.block[..self.geom.ndim]
    }

    /// The element type.
    #[must_use]
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Number of elements, or `None` if it overflows `u64`.
    #[must_use]
    pub fn checked_len(&self) -> Option<u64> {
        self.shape().iter().try_fold(1u64, |acc, &s| acc.checked_mul(s as u64))
    }

    /// Number of elements (saturates at `usize::MAX` if the shape product overflows).
    #[must_use]
    pub fn len(&self) -> usize {
        self.shape().iter().fold(1usize, |acc, &s| acc.saturating_mul(s))
    }

    /// Whether the array has no elements.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.geom.is_empty()
    }

    /// Size of the array in bytes, without chunk padding, or `None` on overflow.
    #[must_use]
    pub fn checked_nbytes(&self) -> Option<u64> {
        self.checked_len()?.checked_mul(self.dtype.size() as u64)
    }

    /// Size of the array in bytes, without chunk padding (saturates on overflow).
    #[must_use]
    pub fn nbytes(&self) -> usize {
        self.len().saturating_mul(self.dtype.size())
    }

    /// The frame header.
    #[must_use]
    pub fn frame(&self) -> &FrameHeader {
        &self.header
    }

    /// The `b2nd` metalayer.
    #[must_use]
    pub fn meta(&self) -> &B2ndMeta {
        &self.meta
    }

    /// Names of the variable-length metalayers (not interpreted by Tesela).
    #[must_use]
    pub fn vlmeta_names(&self) -> &[String] {
        &self.vlmeta
    }

    /// Number of chunks.
    #[must_use]
    pub fn nchunks(&self) -> usize {
        self.geom.nchunks
    }

    /// The source the array reads from.
    #[must_use]
    pub fn source(&self) -> &S {
        &self.src
    }

    /// The frame's bytes, when they are in memory: the source's own, or a small frame read whole at open.
    fn bytes(&self) -> Option<&[u8]> {
        self.src.as_bytes().or(self.held.as_deref())
    }

    /// Reads `buf.len()` bytes of the frame at `offset`.
    fn read_at(&self, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
        match &self.held {
            Some(bytes) => crate::source::slice_read(bytes, buf, offset),
            None => self.src.read_exact_at(buf, offset),
        }
    }

    /// How chunk `i` is stored. Reads the chunk header from the source.
    ///
    /// # Errors
    /// If `i` is out of range or the header cannot be read or parsed.
    pub fn chunk_kind(&self, i: usize) -> Result<ChunkKind> {
        match *self.index.get(i).ok_or_else(|| argument(format!("chunk {i} out of range")))? {
            ChunkRef::Special(s) => Ok(ChunkKind::Special(s)),
            ChunkRef::At(off) => {
                let abs = self.header.header_len as u64 + off;
                let n = usize::try_from(self.header.cbytes - off).unwrap_or(usize::MAX).min(chunk::EXT_HEADER_LEN);
                let mut b = [0u8; chunk::EXT_HEADER_LEN];
                self.read_at(&mut b[..n], abs)?;
                let h = ChunkHeader::parse(&b[..n])?;
                Ok(match h.special() {
                    Some(s) => ChunkKind::Special(s),
                    None if h.is_memcpyed() => ChunkKind::Memcpyed,
                    None => ChunkKind::Compressed,
                })
            }
        }
    }

    /// Reads the box `[lo, hi)` into a row-major buffer of shape `dst_shape`,
    /// placing element `lo` at `dst_lo`. `dst` holds the whole buffer, so a
    /// patch can be read straight into the interior of a padded array.
    ///
    /// `threads` reads in parallel (0 means one per CPU); every thread
    /// writes its own contiguous slab of `dst`.
    ///
    /// # Errors
    /// If the box or the buffer do not fit, or a chunk is corrupt.
    pub fn read_box_into(
        &self,
        lo: &[usize],
        hi: &[usize],
        dst: &mut [u8],
        dst_shape: &[usize],
        dst_lo: &[usize],
        threads: usize,
    ) -> Result<()> {
        self.read_box_into_inner(lo, hi, dst, dst_shape, dst_lo, threads, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn read_box_into_inner(
        &self,
        lo: &[usize],
        hi: &[usize],
        dst: &mut [u8],
        dst_shape: &[usize],
        dst_lo: &[usize],
        threads: usize,
        already_zeroed: bool,
    ) -> Result<()> {
        let g = &self.geom;
        let n = g.ndim;
        if lo.len() != n || hi.len() != n || dst_shape.len() != n || dst_lo.len() != n {
            return Err(argument(format!("a {n}-dimensional read needs {n} start, stop, shape and offset values")));
        }
        let mut blo = [0; MAX_DIM];
        let mut bhi = [1; MAX_DIM];
        let mut dshape = [1; MAX_DIM];
        let mut dlo = [0; MAX_DIM];
        let mut empty = false;
        for d in 0..n {
            if lo[d] > hi[d] || hi[d] > g.shape[d] {
                return Err(argument(format!(
                    "range {}..{} outside dimension {d} of extent {}",
                    lo[d], hi[d], g.shape[d]
                )));
            }
            if dst_lo[d].checked_add(hi[d] - lo[d]).is_none_or(|e| e > dst_shape[d]) {
                return Err(argument(format!(
                    "{} items at offset {} do not fit dimension {d} of extent {} of the destination",
                    hi[d] - lo[d],
                    dst_lo[d],
                    dst_shape[d]
                )));
            }
            empty |= lo[d] == hi[d];
            (blo[d], bhi[d], dshape[d], dlo[d]) = (lo[d], hi[d], dst_shape[d], dst_lo[d]);
        }
        let want = dst_shape
            .iter()
            .try_fold(g.itemsize, |a, &s| a.checked_mul(s))
            .ok_or_else(|| argument("destination too large"))?;
        if dst.len() != want {
            return Err(argument(format!("destination of {} bytes for a shape needing {want}", dst.len())));
        }
        if empty {
            return Ok(());
        }
        let threads = effective_threads(threads);
        let box_bytes: usize = (0..n).map(|d| bhi[d] - blo[d]).product::<usize>() * g.itemsize;
        if threads <= 1 || box_bytes < MIN_PARALLEL_BYTES {
            return with_ctx(|ctx| self.read_part(ctx, &blo, &bhi, dst, &dshape, &dlo, already_zeroed));
        }
        let mut tasks = Vec::new();
        self.split(&blo, &bhi, &blo, &dshape, &dlo, threads * 4, &mut tasks);
        if tasks.len() <= 1 {
            return with_ctx(|ctx| self.read_part(ctx, &blo, &bhi, dst, &dshape, &dlo, already_zeroed));
        }
        // Hand every task its own slice of the destination.
        let mut parts = Vec::with_capacity(tasks.len());
        let mut rest = dst;
        let mut consumed = 0;
        for t in tasks {
            let (_, r) = rest.split_at_mut(t.start - consumed);
            let (mine, r) = r.split_at_mut(t.len);
            consumed = t.start + t.len;
            rest = r;
            parts.push((t, mine));
        }
        let workers = threads.min(parts.len());
        let queue = Mutex::new(parts.into_iter());
        let failed = AtomicBool::new(false);
        let first_error = Mutex::new(None);
        let run_loop = |ctx: &mut Ctx| {
            loop {
                if failed.load(Ordering::Relaxed) {
                    return;
                }
                let next = queue.lock().unwrap_or_else(std::sync::PoisonError::into_inner).next();
                let Some((t, buf)) = next else { return };
                if let Err(e) = self.read_part(ctx, &t.lo, &t.hi, buf, &t.dst_shape, &t.dst_lo, already_zeroed) {
                    failed.store(true, Ordering::Relaxed);
                    first_error.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get_or_insert(e);
                    return;
                }
            }
        };
        std::thread::scope(|s| {
            for _ in 1..workers {
                s.spawn(|| with_pooled_ctx(run_loop));
            }
            with_ctx(run_loop);
        });
        match first_error.into_inner().unwrap_or_else(std::sync::PoisonError::into_inner) {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// Like [`read_box_into`](Self::read_box_into), and also sets every
    /// element of `dst` outside the box to `pad` (one item, or one byte
    /// repeated): a cropped and constant-padded patch in a single call.
    ///
    /// # Errors
    /// As [`read_box_into`](Self::read_box_into), or if `pad` is neither one
    /// byte nor one item long.
    #[allow(clippy::too_many_arguments)]
    pub fn read_box_padded_into(
        &self,
        lo: &[usize],
        hi: &[usize],
        dst: &mut [u8],
        dst_shape: &[usize],
        dst_lo: &[usize],
        pad: &[u8],
        threads: usize,
    ) -> Result<()> {
        let n = self.ndim();
        let ts = self.dtype.size();
        if pad.len() != 1 && pad.len() != ts {
            return Err(argument(format!("pad value of {} bytes for {ts}-byte items", pad.len())));
        }
        // Validate dimensions and buffer length up front so a fast pre-zero never
        // touches a mismatched destination before returning an error.
        if lo.len() != n || hi.len() != n || dst_shape.len() != n || dst_lo.len() != n {
            return Err(argument(format!("a {n}-dimensional read needs {n} start, stop, shape and offset values")));
        }
        let mut valid_items = 1usize;
        let mut total_items = 1usize;
        for d in 0..n {
            if lo[d] > hi[d] || hi[d] > self.geom.shape[d] {
                return Err(argument(format!(
                    "range {}..{} outside dimension {d} of extent {}",
                    lo[d], hi[d], self.geom.shape[d]
                )));
            }
            let ext = hi[d] - lo[d];
            if dst_lo[d].checked_add(ext).is_none_or(|e| e > dst_shape[d]) {
                return Err(argument(format!(
                    "{ext} items at offset {} do not fit dimension {d} of extent {} of the destination",
                    dst_lo[d], dst_shape[d]
                )));
            }
            valid_items = valid_items.saturating_mul(ext);
            total_items = total_items.checked_mul(dst_shape[d]).ok_or_else(|| argument("destination too large"))?;
        }
        let want = total_items.checked_mul(ts).ok_or_else(|| argument("destination too large"))?;
        if dst.len() != want {
            return Err(argument(format!("destination of {} bytes for a shape needing {want}", dst.len())));
        }
        // When padding with zero and at least half of the destination is padding,
        // one contiguous `dst.fill(0)` replaces every border fill AND allows
        // skipping all `Special::Zero` chunks and `Block::Zero` blocks inside the box
        // without paying extra DRAM write traffic on mostly-valid crops.
        let pad_zero = pad.iter().all(|&b| b == 0);
        if pad_zero && total_items.saturating_sub(valid_items) >= total_items / 2 {
            dst.fill(0);
            return self.read_box_into_inner(lo, hi, dst, dst_shape, dst_lo, threads, true);
        }
        // Otherwise decode the box first, then fill only the disjoint border slabs.
        self.read_box_into_inner(lo, hi, dst, dst_shape, dst_lo, threads, false)?;
        let mut shape: Dims = [1; MAX_DIM];
        shape[..n].copy_from_slice(dst_shape);
        let zero = [0; MAX_DIM];
        // Partition the padded complement into strictly disjoint slabs by narrowing
        // earlier dimensions to [before, after) after each axis is filled, so corner
        // and edge regions are never written more than once.
        let mut active_lo = zero;
        let mut active_hi = shape;
        for d in 0..n {
            let before = dst_lo[d];
            let after = dst_lo[d] + (hi[d] - lo[d]);
            for (a, b) in [(0, before), (after, dst_shape[d])] {
                if a < b {
                    let mut flo = active_lo;
                    let mut fhi = active_hi;
                    flo[d] = a;
                    fhi[d] = b;
                    let mut ext = [1; MAX_DIM];
                    for e in 0..n {
                        ext[e] = fhi[e] - flo[e];
                    }
                    if ext[..n].contains(&0) {
                        continue;
                    }
                    BoxCopy {
                        ndim: n,
                        itemsize: ts,
                        src_shape: &ext,
                        lo: &zero,
                        hi: &ext,
                        dst_shape: &shape,
                        dst_lo: &flo,
                    }
                    .run(Src::Fill(pad), dst);
                }
            }
            active_lo[d] = before;
            active_hi[d] = after;
        }
        Ok(())
    }

    /// Reads multiple boxes `[lo, hi)` into newly allocated buffers, reusing
    /// open metadata and distributing boxes across `threads` when `threads > 1`.
    ///
    /// # Errors
    /// On the first box that fails to validate or decode.
    pub fn read_boxes(&self, boxes: &[(Vec<usize>, Vec<usize>)], threads: usize) -> Result<Vec<Vec<u8>>> {
        let workers = effective_threads(threads).min(boxes.len().max(1));
        if workers <= 1 || boxes.len() <= 1 {
            return boxes.iter().map(|(lo, hi)| self.read_box(lo, hi, threads)).collect();
        }
        let next = std::sync::atomic::AtomicUsize::new(0);
        let failed = AtomicBool::new(false);
        let results: Vec<Mutex<Option<Result<Vec<u8>>>>> = (0..boxes.len()).map(|_| Mutex::new(None)).collect();
        std::thread::scope(|s| {
            let work = || {
                loop {
                    if failed.load(Ordering::Relaxed) {
                        return;
                    }
                    let idx = next.fetch_add(1, Ordering::Relaxed);
                    let Some((lo, hi)) = boxes.get(idx) else { return };
                    let r = self.read_box(lo, hi, 1);
                    if r.is_err() {
                        failed.store(true, Ordering::Relaxed);
                    }
                    *results[idx].lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(r);
                }
            };
            for _ in 1..workers {
                s.spawn(work);
            }
            work();
        });
        results
            .into_iter()
            .map(|m| {
                m.into_inner()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .unwrap_or_else(|| Err(argument("batch read aborted")))
            })
            .collect()
    }

    /// Reads the box `[lo, hi)` into a new row-major buffer.
    ///
    /// # Errors
    /// As [`read_box_into`](Self::read_box_into).
    pub fn read_box(&self, lo: &[usize], hi: &[usize], threads: usize) -> Result<Vec<u8>> {
        let n = self.ndim();
        if lo.len() != n || hi.len() != n {
            return Err(argument(format!("a {n}-dimensional read needs {n} start and stop values")));
        }
        let shape: Vec<usize> = lo.iter().zip(hi).map(|(&a, &b)| b.saturating_sub(a)).collect();
        let len = shape
            .iter()
            .try_fold(self.dtype.size(), |a, &s| a.checked_mul(s))
            .ok_or_else(|| argument("read too large"))?;
        let mut out = vec![0u8; len];
        self.read_box_into(lo, hi, &mut out, &shape, &vec![0; n], threads)?;
        Ok(out)
    }

    /// Reads the whole array into `dst` (row-major, `nbytes()` long).
    ///
    /// # Errors
    /// As [`read_box_into`](Self::read_box_into).
    pub fn read_all_into(&self, dst: &mut [u8], threads: usize) -> Result<()> {
        let n = self.ndim();
        let shape = self.shape().to_vec();
        self.read_box_into(&vec![0; n], &shape, dst, &shape, &vec![0; n], threads)
    }

    /// Reads the whole array.
    ///
    /// # Errors
    /// As [`read_box_into`](Self::read_box_into), or if the array's byte size overflows `usize`.
    pub fn read_all(&self, threads: usize) -> Result<Vec<u8>> {
        let len = self
            .checked_nbytes()
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| argument("array size overflows memory address space"))?;
        let mut out = vec![0u8; len];
        self.read_all_into(&mut out, threads)?;
        Ok(out)
    }

    /// Decodes every chunk in full and checks its structure, without
    /// keeping the data. Returns counts of each kind of chunk.
    ///
    /// # Errors
    /// On the first chunk that fails to decode.
    pub fn verify(&self) -> Result<ChunkCounts> {
        self.verify_with_threads(1)
    }

    /// Like [`verify`](Self::verify), distributing chunks across `threads`
    /// (0: one per CPU) to speed up verification of large files.
    ///
    /// # Errors
    /// On the first chunk that fails to decode.
    pub fn verify_with_threads(&self, threads: usize) -> Result<ChunkCounts> {
        let workers = effective_threads(threads).min(self.index.len().max(1));
        if workers <= 1 || self.index.len() <= 1 {
            return self.verify_range(0, self.index.len());
        }
        let next = std::sync::atomic::AtomicUsize::new(0);
        let failed = AtomicBool::new(false);
        let first_error = Mutex::new(None);
        let total = Mutex::new(ChunkCounts::default());
        std::thread::scope(|s| {
            let work = || {
                let mut local = ChunkCounts::default();
                let mut scratch = Scratch::new();
                let mut buf = Vec::new();
                let mut out = vec![0u8; self.geom.chunk_nbytes()];
                loop {
                    if failed.load(Ordering::Relaxed) {
                        return;
                    }
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= self.index.len() {
                        break;
                    }
                    match self.verify_one(i, &mut scratch, &mut buf, &mut out) {
                        Ok(c) => {
                            local.compressed += c.compressed;
                            local.memcpyed += c.memcpyed;
                            local.special += c.special;
                        }
                        Err(e) => {
                            failed.store(true, Ordering::Relaxed);
                            first_error.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get_or_insert(e);
                            return;
                        }
                    }
                }
                let mut t = total.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                t.compressed += local.compressed;
                t.memcpyed += local.memcpyed;
                t.special += local.special;
            };
            for _ in 1..workers {
                s.spawn(work);
            }
            work();
        });
        if let Some(e) = first_error.into_inner().unwrap_or_else(std::sync::PoisonError::into_inner) {
            return Err(e);
        }
        Ok(total.into_inner().unwrap_or_else(std::sync::PoisonError::into_inner))
    }

    fn verify_range(&self, start: usize, end: usize) -> Result<ChunkCounts> {
        let mut counts = ChunkCounts::default();
        let mut scratch = Scratch::new();
        let mut buf = Vec::new();
        let mut out = vec![0u8; self.geom.chunk_nbytes()];
        for i in start..end {
            let c = self.verify_one(i, &mut scratch, &mut buf, &mut out)?;
            counts.compressed += c.compressed;
            counts.memcpyed += c.memcpyed;
            counts.special += c.special;
        }
        Ok(counts)
    }

    fn verify_one(&self, i: usize, scratch: &mut Scratch, buf: &mut Vec<u8>, out: &mut [u8]) -> Result<ChunkCounts> {
        let mut c = ChunkCounts::default();
        match self.index[i] {
            ChunkRef::Special(_) => c.special = 1,
            ChunkRef::At(off) => {
                let abs = self.header.header_len as u64 + off;
                let cap = usize::try_from(self.header.cbytes - off).map_err(|_| bad("chunk too large"))?;
                let (h, slice): (ChunkHeader, &[u8]) = match self.bytes() {
                    Some(mem) => {
                        let s = usize::try_from(abs).map_err(|_| bad("chunk offset"))?;
                        let e = s.checked_add(cap).filter(|&e| e <= mem.len()).ok_or_else(|| bad("chunk offset"))?;
                        let avail = &mem[s..e];
                        let h = ChunkHeader::parse(avail)?;
                        if h.cbytes > cap {
                            return Err(bad(format!("chunk {i} runs past the chunk area")));
                        }
                        (h, &avail[..h.cbytes])
                    }
                    None => {
                        let mut first = [0u8; chunk::EXT_HEADER_LEN];
                        let n = cap.min(chunk::EXT_HEADER_LEN);
                        self.read_at(&mut first[..n], abs)?;
                        let h = ChunkHeader::parse(&first[..n])?;
                        if h.cbytes > cap {
                            return Err(bad(format!("chunk {i} runs past the chunk area")));
                        }
                        buf.resize(h.cbytes, 0);
                        self.read_at(buf, abs)?;
                        (h, &buf[..h.cbytes])
                    }
                };
                self.check_chunk_header(&h, i)?;
                chunk::decode_chunk(slice, out, scratch)?;
                match (h.special(), h.is_memcpyed()) {
                    (Some(_), _) => c.special = 1,
                    (None, true) => c.memcpyed = 1,
                    (None, false) => c.compressed = 1,
                }
            }
        }
        Ok(c)
    }

    fn check_chunk_header(&self, h: &ChunkHeader, i: usize) -> Result<()> {
        if h.nbytes != self.geom.chunk_nbytes() {
            return Err(bad(format!(
                "chunk {i} holds {} bytes, the chunk shape {}",
                h.nbytes,
                self.geom.chunk_nbytes()
            )));
        }
        if h.typesize != self.header.typesize {
            return Err(bad(format!("chunk {i} has typesize {}, the frame {}", h.typesize, self.header.typesize)));
        }
        Ok(())
    }

    /// Splits a read into tasks whose destinations are disjoint, contiguous
    /// and in order. `lo0` is the start of the whole read.
    #[allow(clippy::too_many_arguments)]
    fn split(
        &self,
        lo: &Dims,
        hi: &Dims,
        lo0: &Dims,
        dst_shape: &Dims,
        dst_lo: &Dims,
        want: usize,
        out: &mut Vec<Task>,
    ) {
        let g = &self.geom;
        let n = g.ndim;
        let ds = strides(dst_shape, n);
        let Some(k) = (0..n).find(|&d| hi[d] - lo[d] > 1) else {
            out.push(Task::new(lo, hi, lo0, dst_shape, dst_lo, &ds, n - 1, g.itemsize));
            return;
        };
        // Cut dimension k at block boundaries (which restart at every chunk).
        let mut cuts = Vec::new();
        let mut p = lo[k];
        while p < hi[k] {
            cuts.push(p);
            let chunk_start = p / g.chunk[k] * g.chunk[k];
            let in_chunk = p - chunk_start;
            let next_block = chunk_start + (in_chunk / g.block[k] + 1) * g.block[k];
            p = next_block.min(chunk_start + g.chunk[k]).min(hi[k]);
        }
        cuts.push(hi[k]);
        let units = cuts.len() - 1;
        if units >= want || want <= 1 {
            let groups = want.clamp(1, units);
            for i in 0..groups {
                let (a, b) = (cuts[i * units / groups], cuts[(i + 1) * units / groups]);
                let (mut tlo, mut thi) = (*lo, *hi);
                (tlo[k], thi[k]) = (a, b);
                out.push(Task::new(&tlo, &thi, lo0, dst_shape, dst_lo, &ds, k, g.itemsize));
            }
            return;
        }
        let per_unit = want.div_ceil(units);
        for w in cuts.windows(2) {
            let (mut tlo, mut thi) = (*lo, *hi);
            (tlo[k], thi[k]) = (w[0], w[1]);
            if w[1] - w[0] == 1 && (k + 1..n).any(|d| hi[d] - lo[d] > 1) {
                self.split(&tlo, &thi, lo0, dst_shape, dst_lo, per_unit, out);
            } else {
                out.push(Task::new(&tlo, &thi, lo0, dst_shape, dst_lo, &ds, k, g.itemsize));
            }
        }
    }

    /// Reads `[lo, hi)` into `dst` (shape `dst_shape`, `lo` landing at `dst_lo`) on this thread.
    #[allow(clippy::too_many_arguments)]
    fn read_part(
        &self,
        ctx: &mut Ctx,
        lo: &Dims,
        hi: &Dims,
        dst: &mut [u8],
        dst_shape: &Dims,
        dst_lo: &Dims,
        already_zeroed: bool,
    ) -> Result<()> {
        let g = &self.geom;
        let n = g.ndim;
        let gs = &g.grid_strides;
        let mut clo = [0; MAX_DIM];
        let mut chi = [1; MAX_DIM];
        for d in 0..n {
            clo[d] = lo[d] / g.chunk[d];
            chi[d] = (hi[d] - 1) / g.chunk[d] + 1;
        }
        // The part of chunk `c` inside the box, and the chunk's index.
        let part = |c: &Dims| {
            let mut ci = 0;
            let mut ilo = [0; MAX_DIM];
            let mut ihi = [1; MAX_DIM];
            for d in 0..n {
                ci += c[d] * gs[d];
                let o = c[d] * g.chunk[d];
                ilo[d] = lo[d].max(o);
                ihi[d] = hi[d].min(o + g.chunk[d]);
            }
            (ci, ilo, ihi)
        };
        // Chunks of zeros (the background of sparse data, such as most of a
        // segmentation) filled one by one are many short rows. When they make
        // up a quarter of the box or more, zero the box in one pass instead
        // and skip them, as C-Blosc2 does.
        let mut zeroed = already_zeroed;
        if !zeroed && self.zero_chunks {
            let mut zero_items = 0usize;
            let mut c = clo;
            loop {
                let (ci, ilo, ihi) = part(&c);
                if reads_as_zero(self.index[ci]) {
                    zero_items += (0..n).map(|d| ihi[d] - ilo[d]).product::<usize>();
                }
                if !next_index(&mut c, &clo, &chi, n) {
                    break;
                }
            }
            let mut ext = [1; MAX_DIM];
            for d in 0..n {
                ext[d] = hi[d] - lo[d];
            }
            let total_items: usize = ext[..n].iter().product();
            if zero_items >= total_items.div_ceil(4) {
                let zero = [0; MAX_DIM];
                BoxCopy { ndim: n, itemsize: g.itemsize, src_shape: &ext, lo: &zero, hi: &ext, dst_shape, dst_lo }
                    .run(Src::Fill(&[0]), dst);
                zeroed = true;
            }
        }
        let mut c = clo;
        loop {
            let (ci, ilo, ihi) = part(&c);
            if !(zeroed && reads_as_zero(self.index[ci])) {
                self.read_chunk_part(ctx, ci, &c, &ilo, &ihi, lo, dst, dst_shape, dst_lo, zeroed)?;
            }
            if !next_index(&mut c, &clo, &chi, n) {
                return Ok(());
            }
        }
    }

    /// Reads the part `[ilo, ihi)` of chunk `ci` (grid position `c`).
    #[allow(clippy::too_many_arguments)]
    fn read_chunk_part(
        &self,
        ctx: &mut Ctx,
        ci: usize,
        c: &Dims,
        ilo: &Dims,
        ihi: &Dims,
        lo: &Dims,
        dst: &mut [u8],
        dst_shape: &Dims,
        dst_lo: &Dims,
        dst_zeroed: bool,
    ) -> Result<()> {
        let g = &self.geom;
        let n = g.ndim;
        let ts = g.itemsize;
        // Where [ilo, ihi) lands in the destination.
        let mut dlo = [0; MAX_DIM];
        let mut ext = [1; MAX_DIM];
        let zero = [0; MAX_DIM];
        for d in 0..n {
            dlo[d] = ilo[d] - lo[d] + dst_lo[d];
            ext[d] = ihi[d] - ilo[d];
        }
        let fill = |pattern: &[u8], dst: &mut [u8]| {
            BoxCopy { ndim: n, itemsize: ts, src_shape: &ext, lo: &zero, hi: &ext, dst_shape, dst_lo: &dlo }
                .run(Src::Fill(pattern), dst);
        };
        let off = match self.index[ci] {
            ChunkRef::Special(s) => {
                let pattern = special_pattern(s, ts)?;
                fill(&pattern, dst);
                return Ok(());
            }
            ChunkRef::At(off) => off,
        };

        // The blocks needed, with the part of each and where it goes.
        let bgs = &g.bgrid_strides;
        let bstr = &g.block_strides;
        let mut blo = [0; MAX_DIM];
        let mut bhi = [1; MAX_DIM];
        let mut origin = [0; MAX_DIM];
        for d in 0..n {
            origin[d] = c[d] * g.chunk[d];
            blo[d] = (ilo[d] - origin[d]) / g.block[d];
            bhi[d] = (ihi[d] - 1 - origin[d]) / g.block[d] + 1;
        }
        ctx.needs.clear();
        let mut b = blo;
        loop {
            let mut nb = NeedBlock {
                j: 0,
                lo: [0; MAX_DIM],
                hi: [1; MAX_DIM],
                dst_lo: [0; MAX_DIM],
                first: 0,
                end: 1,
                copied: 1,
            };
            let mut first = 0;
            let mut last = 0;
            let mut copied = 1;
            for d in 0..n {
                nb.j += b[d] * bgs[d];
                let q = origin[d] + b[d] * g.block[d];
                let a = ilo[d].max(q);
                let e = ihi[d].min(q + g.block[d]);
                nb.lo[d] = a - q;
                nb.hi[d] = e - q;
                nb.dst_lo[d] = a - lo[d] + dst_lo[d];
                first += nb.lo[d] * bstr[d];
                last += (nb.hi[d] - 1) * bstr[d];
                copied *= nb.hi[d] - nb.lo[d];
            }
            nb.first = first;
            nb.end = last + 1;
            nb.copied = copied;
            ctx.needs.push(nb);
            if !next_index(&mut b, &blo, &bhi, n) {
                break;
            }
        }

        let abs = self.header.header_len as u64 + off;
        let cap = usize::try_from(self.header.cbytes - off).map_err(|_| bad("chunk too large"))?;
        let Ctx { scratch, io, needs, extents, ranges, whole, dref } = ctx;
        let (h, chunk_bytes): (ChunkHeader, &[u8]) = match self.bytes() {
            Some(mem) => {
                let start = usize::try_from(abs).map_err(|_| bad("chunk offset"))?;
                let end = start.checked_add(cap).filter(|&e| e <= mem.len()).ok_or_else(|| bad("chunk offset"))?;
                let avail = &mem[start..end];
                let h = ChunkHeader::parse(avail)?;
                if h.cbytes > cap {
                    return Err(bad(format!("chunk {ci} runs past the chunk area")));
                }
                (h, &avail[..h.cbytes])
            }
            None => {
                let hint = self
                    .ends
                    .get(ci)
                    .and_then(|&end| usize::try_from(end.saturating_sub(off)).ok())
                    .unwrap_or(cap)
                    .min(cap);
                let h = self.fetch(ci, abs, hint, cap, needs, io, extents, ranges)?;
                (h, &io[..h.cbytes])
            }
        };
        self.check_chunk_header(&h, ci)?;
        let bn = g.block_nbytes();
        if let Some(s) = h.special() {
            if dst_zeroed && matches!(s, Special::Zero | Special::Uninit) {
                return Ok(());
            }
            let pattern = match s {
                Special::Value => chunk_bytes[chunk::EXT_HEADER_LEN..].to_vec(),
                other => special_pattern(other, ts)?,
            };
            if s == Special::Value && pattern.len() != ts {
                return Err(bad(format!("value chunk {ci} holds a {}-byte value for {ts}-byte items", pattern.len())));
            }
            fill(&pattern, dst);
            return Ok(());
        }
        let copy_of = |nb| block_copy(g, nb, dst_shape);
        if h.is_memcpyed() {
            let hl = h.header_len();
            if h.cbytes != h.nbytes + hl {
                return Err(bad(format!("memcpyed chunk {ci} with inconsistent sizes")));
            }
            for nb in needs.iter() {
                let s = hl + nb.j * bn;
                copy_of(nb).run(Src::Plain(&chunk_bytes[s..s + bn]), dst);
            }
            return Ok(());
        }
        if h.blocksize != bn {
            // Blosc blocks that do not match the B2ND blocks: decode the whole chunk.
            whole.resize(h.nbytes, 0);
            chunk::decode_chunk(chunk_bytes, whole, scratch)?;
            for nb in needs.iter() {
                let s = nb.j * bn;
                copy_of(nb).run(Src::Plain(&whole[s..s + bn]), dst);
            }
            return Ok(());
        }
        let pipeline = Pipeline::of(&h)?;
        if self.bytes().is_some() {
            chunk::block_extents(&h, chunk_bytes, extents)?;
        }
        let has_delta = pipeline.has_delta();
        let need_dref = has_delta && needs.iter().any(|nb| nb.j > 0);
        if need_dref {
            let (s0, e0) = extents[0];
            let b0_len = h.block_len(0);
            grow(dref, b0_len);
            match chunk::decode_block(&h, &pipeline, 0, &chunk_bytes[s0..e0], Need::All, true, None, scratch)? {
                Block::Zero => dref[..b0_len].fill(0),
                Block::Plain(p) => dref[..b0_len].copy_from_slice(p),
                Block::Shuffled { bytes, ts, .. } => {
                    tesela_codec::shuffle::unshuffle(ts, bytes, &mut dref[..b0_len]);
                }
            }
        }
        let dref_slice = need_dref.then(|| &dref[..h.block_len(0)]);
        for nb in needs.iter() {
            let (s, e) = extents[nb.j];
            let need = if nb.first == 0 && nb.end == g.block_items {
                Need::All
            } else {
                Need::Range { first: nb.first, end: nb.end }
            };
            let copy = copy_of(nb);
            // Fuse unshuffling directly into `dst` only when the copy is a single
            // contiguous run (no strided multi-stream cache thrashing) or when the
            // needed items are sparse (< 1/3 of `[first..end)`). Dense multi-row
            // 3D blocks run faster with a contiguous `[first..end)` unshuffle into
            // L1-hot `scratch.b` followed by row copies.
            let span = nb.end - nb.first;
            let prefer_fused = nb.copied.saturating_mul(3) <= span || copy.is_single_run();
            let r = if nb.j > 0 { dref_slice } else { None };
            match chunk::decode_block(&h, &pipeline, nb.j, &chunk_bytes[s..e], need, prefer_fused, r, scratch)? {
                Block::Zero => {
                    if !dst_zeroed {
                        copy.run(Src::Fill(&[0]), dst);
                    }
                }
                Block::Plain(p) => copy.run(Src::Plain(p), dst),
                Block::Shuffled { bytes, ts, n } => copy.run(Src::Shuffled { block: bytes, ts, n }, dst),
            }
        }
        Ok(())
    }

    /// Reads from a file the parts of chunk `ci` that `needs` touch: the
    /// header, the block table and the needed blocks. Small chunks, and
    /// chunks mostly needed, are read whole. On return, `extents` holds the
    /// block extents of a compressed chunk.
    #[allow(clippy::too_many_arguments)]
    fn fetch(
        &self,
        ci: usize,
        abs: u64,
        hint: usize,
        cap: usize,
        needs: &[NeedBlock],
        io: &mut Vec<u8>,
        extents: &mut Vec<(usize, usize)>,
        ranges: &mut Vec<(usize, usize)>,
    ) -> Result<ChunkHeader> {
        let g = &self.geom;
        let table = chunk::EXT_HEADER_LEN + 4 * g.nblocks;
        let first = if hint <= WHOLE_CHUNK_BYTES { hint } else { hint.min(table.max(MIN_FIRST_READ)) };
        let first = first.max(chunk::MIN_HEADER_LEN.min(cap));
        grow(io, first);
        self.read_at(&mut io[..first], abs)?;
        let h = ChunkHeader::parse(&io[..first])?;
        if h.cbytes > cap {
            return Err(bad(format!("chunk {ci} runs past the chunk area")));
        }
        grow(io, h.cbytes);
        let mut have = first.min(h.cbytes);
        let read_to = |io: &mut Vec<u8>, have: &mut usize, end: usize| -> Result<()> {
            if end > *have {
                self.read_at(&mut io[*have..end], abs + *have as u64)?;
                *have = end;
            }
            Ok(())
        };
        if h.special().is_some() {
            read_to(io, &mut have, h.cbytes)?;
            return Ok(h);
        }
        let bn = g.block_nbytes();
        ranges.clear();
        if h.is_memcpyed() {
            let hl = h.header_len();
            for nb in needs {
                let s = hl + nb.j * bn;
                ranges.push((s.min(h.cbytes), (s + bn).min(h.cbytes)));
            }
        } else if h.blocksize != bn || h.nbytes != g.chunk_nbytes() {
            read_to(io, &mut have, h.cbytes)?;
            return Ok(h);
        } else {
            read_to(io, &mut have, h.table_end().min(h.cbytes))?;
            chunk::block_extents(&h, &io[..have], extents)?;
            let has_delta = h.filters.contains(&chunk::filter::DELTA);
            if has_delta && !extents.is_empty() && needs.iter().any(|nb| nb.j > 0) && needs.iter().all(|nb| nb.j != 0) {
                ranges.push(extents[0]);
            }
            for nb in needs {
                ranges.push(extents[nb.j]);
            }
        }
        let needed: usize = ranges.iter().map(|&(s, e)| e - s).sum();
        if needed * 2 >= h.cbytes {
            read_to(io, &mut have, h.cbytes)?;
            return Ok(h);
        }
        // Bytes [0, have) are in; fetch the rest of each run of nearby ranges.
        ranges.sort_unstable();
        let mut i = 0;
        while i < ranges.len() {
            let (s, mut e) = ranges[i];
            i += 1;
            while i < ranges.len() && ranges[i].0 <= e + COALESCE_GAP {
                e = e.max(ranges[i].1);
                i += 1;
            }
            let s = s.max(have);
            if s < e {
                self.read_at(&mut io[s..e], abs + s as u64)?;
            }
        }
        Ok(h)
    }
}

/// Shape, element type, chunk and block shapes of a B2ND file, read from
/// its header alone (no chunk index, no data).
///
/// # Errors
/// If the file cannot be read or its header is invalid.
pub fn read_meta(path: impl AsRef<Path>) -> Result<(B2ndMeta, DType)> {
    let src = FileSource::open(path)?;
    let first = usize::try_from(src.len().min(4096)).map_err(|_| bad("source too large"))?;
    let mut head = vec![0u8; first];
    src.read_exact_at(&mut head, 0)?;
    let hl = FrameHeader::peek_len(&head)?;
    if hl > head.len() {
        if hl as u64 > src.len() {
            return Err(bad(format!("header of {hl} bytes in a source of {}", src.len())));
        }
        head.resize(hl, 0);
        src.read_exact_at(&mut head[first..], first as u64)?;
    }
    let header = FrameHeader::parse(&head[..hl])?;
    let raw = header
        .metalayer("b2nd")
        .ok_or_else(|| crate::error::unsupported("frames without a \"b2nd\" metalayer (plain super-chunks)"))?;
    let meta = B2ndMeta::parse(raw)?;
    let dtype = meta.dtype(header.typesize)?;
    Ok((meta, dtype))
}

/// Counts of chunk kinds, from [`Array::verify`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ChunkCounts {
    /// Chunks with compressed blocks.
    pub compressed: usize,
    /// Chunks stored uncompressed.
    pub memcpyed: usize,
    /// Chunks without data (zeros, NaN, a repeated value, uninitialised).
    pub special: usize,
}

/// The copy of the needed part of a block into the destination.
fn block_copy<'a>(g: &'a Geometry, nb: &'a NeedBlock, dst_shape: &'a Dims) -> BoxCopy<'a> {
    BoxCopy {
        ndim: g.ndim,
        itemsize: g.itemsize,
        src_shape: &g.block,
        lo: &nb.lo,
        hi: &nb.hi,
        dst_shape,
        dst_lo: &nb.dst_lo,
    }
}

fn special_pattern(s: Special, itemsize: usize) -> Result<Vec<u8>> {
    match s {
        Special::Zero | Special::Uninit => Ok(vec![0]),
        Special::Nan => {
            DType::nan_bytes(itemsize).ok_or_else(|| bad(format!("NaN chunk in an array of {itemsize}-byte items")))
        }
        Special::Value => Err(bad("value chunk referenced from the index")),
    }
}

fn grow(v: &mut Vec<u8>, len: usize) {
    if v.len() < len {
        v.resize(len, 0);
    }
}

fn effective_threads(threads: usize) -> usize {
    if threads == 0 { std::thread::available_parallelism().map_or(1, std::num::NonZero::get) } else { threads }
}

/// A block a read needs: its index, the part of it, and where that goes.
#[derive(Clone, Copy, Debug)]
struct NeedBlock {
    j: usize,
    lo: Dims,
    hi: Dims,
    dst_lo: Dims,
    /// First needed item index in block order.
    first: usize,
    /// One past the last needed item index in block order.
    end: usize,
    /// Total items copied from this block.
    copied: usize,
}

/// Per-thread buffers, kept between reads.
#[derive(Debug, Default)]
struct Ctx {
    scratch: Scratch,
    io: Vec<u8>,
    needs: Vec<NeedBlock>,
    extents: Vec<(usize, usize)>,
    ranges: Vec<(usize, usize)>,
    whole: Vec<u8>,
    dref: Vec<u8>,
}

thread_local! {
    static CTX: RefCell<Ctx> = RefCell::new(Ctx::default());
}

/// Fork-safe pool of warm `Ctx` scratch buffers reused by scoped worker threads
/// (no background threads are kept alive between calls).
const MAX_POOLED_CTX: usize = 8;
static CTX_POOL: Mutex<Vec<Ctx>> = Mutex::new(Vec::new());

fn with_ctx<R>(f: impl FnOnce(&mut Ctx) -> R) -> R {
    CTX.with(|c| match c.try_borrow_mut() {
        Ok(mut ctx) => f(&mut ctx),
        Err(_) => f(&mut Ctx::default()),
    })
}

fn with_pooled_ctx<R>(f: impl FnOnce(&mut Ctx) -> R) -> R {
    let mut ctx = CTX_POOL.lock().unwrap_or_else(std::sync::PoisonError::into_inner).pop().unwrap_or_default();
    let r = f(&mut ctx);
    let mut pool = CTX_POOL.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if pool.len() < MAX_POOLED_CTX {
        pool.push(ctx);
    }
    r
}

/// One slab of a parallel read.
#[derive(Debug)]
struct Task {
    lo: Dims,
    hi: Dims,
    /// Byte range of the slab in the whole destination.
    start: usize,
    len: usize,
    dst_shape: Dims,
    dst_lo: Dims,
}

impl Task {
    /// The slab of `[lo, hi)`, which spans the whole read in dimensions after
    /// `k` and one index before it.
    #[allow(clippy::too_many_arguments)]
    fn new(
        lo: &Dims,
        hi: &Dims,
        lo0: &Dims,
        dst_shape: &Dims,
        dst_lo: &Dims,
        ds: &Dims,
        k: usize,
        itemsize: usize,
    ) -> Self {
        let mut base = 0;
        for d in 0..k {
            base += (lo[d] - lo0[d] + dst_lo[d]) * ds[d];
        }
        let r0 = lo[k] - lo0[k] + dst_lo[k];
        let r1 = hi[k] - lo0[k] + dst_lo[k];
        base += r0 * ds[k];
        let mut shape = *dst_shape;
        let mut local_lo = *dst_lo;
        for d in 0..k {
            shape[d] = 1;
            local_lo[d] = 0;
        }
        shape[k] = r1 - r0;
        local_lo[k] = 0;
        Self {
            lo: *lo,
            hi: *hi,
            start: base * itemsize,
            len: (r1 - r0) * ds[k] * itemsize,
            dst_shape: shape,
            dst_lo: local_lo,
        }
    }
}
