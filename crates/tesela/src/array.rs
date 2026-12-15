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
        let data_end = (hl as u64)
            .checked_add(header.cbytes)
            .filter(|&e| e <= header.frame_len)
            .ok_or_else(|| bad(format!("{} chunk bytes do not fit the frame", header.cbytes)))?;
        let tail_len = usize::try_from(header.frame_len - data_end).map_err(|_| bad("frame too large"))?;
        let tail = match usize::try_from(data_end).ok().and_then(|s| head.get(s..s.checked_add(tail_len)?)) {
            Some(t) => t.to_vec(),
            None => {
                let mut t = vec![0u8; tail_len];
                src.read_exact_at(&mut t, data_end)?;
                t
            }
        };
        let (index, index_cbytes) = frame::parse_index(&header, &tail, &mut Scratch::new())?;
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
        if geom.nchunks > 0
            && (header.chunksize != geom.chunk_nbytes() || header.nbytes != (geom.nchunks * geom.chunk_nbytes()) as u64)
        {
            return Err(bad(format!(
                "chunk size {} differs from the {} bytes of the chunk shape",
                header.chunksize,
                geom.chunk_nbytes()
            )));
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
        let ends = index
            .iter()
            .map(|r| match r {
                ChunkRef::At(o) => {
                    let i = starts.partition_point(|&s| s <= *o);
                    starts.get(i).copied().unwrap_or(header.cbytes)
                }
                ChunkRef::Special(_) => 0,
            })
            .collect();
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

    /// Number of elements.
    #[must_use]
    pub fn len(&self) -> usize {
        self.shape().iter().product()
    }

    /// Whether the array has no elements.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.geom.is_empty()
    }

    /// Size of the array in bytes, without chunk padding.
    #[must_use]
    pub fn nbytes(&self) -> usize {
        self.len() * self.dtype.size()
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
            return with_ctx(|ctx| self.read_part(ctx, &blo, &bhi, dst, &dshape, &dlo));
        }
        let mut tasks = Vec::new();
        self.split(&blo, &bhi, &blo, &dshape, &dlo, threads * 4, &mut tasks);
        if tasks.len() <= 1 {
            return with_ctx(|ctx| self.read_part(ctx, &blo, &bhi, dst, &dshape, &dlo));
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
        let work = || {
            with_ctx(|ctx| {
                loop {
                    if failed.load(Ordering::Relaxed) {
                        return;
                    }
                    let next = queue.lock().unwrap_or_else(std::sync::PoisonError::into_inner).next();
                    let Some((t, buf)) = next else { return };
                    if let Err(e) = self.read_part(ctx, &t.lo, &t.hi, buf, &t.dst_shape, &t.dst_lo) {
                        failed.store(true, Ordering::Relaxed);
                        first_error.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get_or_insert(e);
                        return;
                    }
                }
            });
        };
        std::thread::scope(|s| {
            for _ in 1..workers {
                s.spawn(work);
            }
            work();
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
        // Validates everything, then fills around the box.
        self.read_box_into(lo, hi, dst, dst_shape, dst_lo, threads)?;
        if dst_shape.len() != n {
            return Ok(());
        }
        let mut shape: Dims = [1; MAX_DIM];
        shape[..n].copy_from_slice(dst_shape);
        let zero = [0; MAX_DIM];
        for d in 0..n {
            let before = dst_lo[d];
            let after = dst_lo[d] + (hi[d] - lo[d]);
            for (a, b) in [(0, before), (after, dst_shape[d])] {
                if a < b {
                    let mut flo = zero;
                    let mut fhi = shape;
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
        }
        Ok(())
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
    /// As [`read_box_into`](Self::read_box_into).
    pub fn read_all(&self, threads: usize) -> Result<Vec<u8>> {
        let mut out = vec![0u8; self.nbytes()];
        self.read_all_into(&mut out, threads)?;
        Ok(out)
    }

    /// Decodes every chunk in full and checks its structure, without
    /// keeping the data. Returns counts of each kind of chunk.
    ///
    /// # Errors
    /// On the first chunk that fails to decode.
    pub fn verify(&self) -> Result<ChunkCounts> {
        let mut counts = ChunkCounts::default();
        let mut scratch = Scratch::new();
        let mut buf = Vec::new();
        let mut out = vec![0u8; self.geom.chunk_nbytes()];
        for (i, r) in self.index.iter().enumerate() {
            match *r {
                ChunkRef::Special(_) => counts.special += 1,
                ChunkRef::At(off) => {
                    let abs = self.header.header_len as u64 + off;
                    let cap = usize::try_from(self.header.cbytes - off).map_err(|_| bad("chunk too large"))?;
                    let mut first = [0u8; chunk::EXT_HEADER_LEN];
                    let n = cap.min(chunk::EXT_HEADER_LEN);
                    self.read_at(&mut first[..n], abs)?;
                    let h = ChunkHeader::parse(&first[..n])?;
                    if h.cbytes > cap {
                        return Err(bad(format!("chunk {i} runs past the chunk area")));
                    }
                    buf.resize(h.cbytes, 0);
                    self.read_at(&mut buf, abs)?;
                    self.check_chunk_header(&h, i)?;
                    chunk::decode_chunk(&buf, &mut out, &mut scratch)?;
                    match (h.special(), h.is_memcpyed()) {
                        (Some(_), _) => counts.special += 1,
                        (None, true) => counts.memcpyed += 1,
                        (None, false) => counts.compressed += 1,
                    }
                }
            }
        }
        Ok(counts)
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
    fn read_part(
        &self,
        ctx: &mut Ctx,
        lo: &Dims,
        hi: &Dims,
        dst: &mut [u8],
        dst_shape: &Dims,
        dst_lo: &Dims,
    ) -> Result<()> {
        let g = &self.geom;
        let n = g.ndim;
        let gs = strides(&g.grid, n);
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
        let mut zeroed = false;
        if self.zero_chunks {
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
            if 4 * zero_items >= ext[..n].iter().product::<usize>() {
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
                self.read_chunk_part(ctx, ci, &c, &ilo, &ihi, lo, dst, dst_shape, dst_lo)?;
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
        let bgs = strides(&g.bgrid, n);
        let bstr = strides(&g.block, n);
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
            let mut nb = NeedBlock { j: 0, lo: [0; MAX_DIM], hi: [1; MAX_DIM], dst_lo: [0; MAX_DIM], prefix: 1 };
            let mut last = 0;
            for d in 0..n {
                nb.j += b[d] * bgs[d];
                let q = origin[d] + b[d] * g.block[d];
                let a = ilo[d].max(q);
                let e = ihi[d].min(q + g.block[d]);
                nb.lo[d] = a - q;
                nb.hi[d] = e - q;
                nb.dst_lo[d] = a - lo[d] + dst_lo[d];
                last += (nb.hi[d] - 1) * bstr[d];
            }
            nb.prefix = last + 1;
            ctx.needs.push(nb);
            if !next_index(&mut b, &blo, &bhi, n) {
                break;
            }
        }

        let abs = self.header.header_len as u64 + off;
        let cap = usize::try_from(self.header.cbytes - off).map_err(|_| bad("chunk too large"))?;
        let hint = usize::try_from(self.ends[ci] - off).unwrap_or(cap).min(cap);
        let Ctx { scratch, io, needs, extents, ranges, whole } = ctx;
        let (h, chunk_bytes): (ChunkHeader, &[u8]) = match self.bytes() {
            Some(mem) => {
                let start = usize::try_from(abs).map_err(|_| bad("chunk offset"))?;
                let avail = &mem[start..start + cap];
                let h = ChunkHeader::parse(avail)?;
                if h.cbytes > cap {
                    return Err(bad(format!("chunk {ci} runs past the chunk area")));
                }
                (h, &avail[..h.cbytes])
            }
            None => {
                let h = self.fetch(ci, abs, hint, cap, needs, io, extents, ranges)?;
                (h, &io[..h.cbytes])
            }
        };
        self.check_chunk_header(&h, ci)?;
        let bn = g.block_nbytes();
        if let Some(s) = h.special() {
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
        for nb in needs.iter() {
            let (s, e) = extents[nb.j];
            let need = if nb.prefix < g.block_items { Need::Prefix(nb.prefix) } else { Need::All };
            match chunk::decode_block(&h, &pipeline, nb.j, &chunk_bytes[s..e], need, scratch)? {
                Block::Zero => copy_of(nb).run(Src::Fill(&[0]), dst),
                Block::Plain(p) => copy_of(nb).run(Src::Plain(p), dst),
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
    /// Items up to and including the last needed one, in block order.
    prefix: usize,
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
}

thread_local! {
    static CTX: RefCell<Ctx> = RefCell::new(Ctx::default());
}

fn with_ctx<R>(f: impl FnOnce(&mut Ctx) -> R) -> R {
    CTX.with(|c| match c.try_borrow_mut() {
        Ok(mut ctx) => f(&mut ctx),
        Err(_) => f(&mut Ctx::default()),
    })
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
