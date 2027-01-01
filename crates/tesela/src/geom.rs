//! N-dimensional geometry: chunk and block grids, and strided box copies.
//!
//! Every routine works on fixed-size arrays of [`MAX_DIM`] entries so the
//! per-block paths never allocate.

use crate::b2nd::MAX_DIM;
use crate::chunk::fill_pattern;
use crate::error::{Result, format_err};

/// A small fixed-capacity index vector.
pub(crate) type Dims = [usize; MAX_DIM];

/// Shape of a B2ND array and its chunk and block grids.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Geometry {
    pub ndim: usize,
    /// Element size in bytes.
    pub itemsize: usize,
    pub shape: Dims,
    pub chunk: Dims,
    pub block: Dims,
    /// Chunk shape rounded up to whole blocks: the stored chunk.
    pub ext: Dims,
    /// Chunks per dimension.
    pub grid: Dims,
    /// Blocks per chunk, per dimension.
    pub bgrid: Dims,
    /// Precomputed row-major strides for `shape`, `grid`, `bgrid`, and `block`.
    pub shape_strides: Dims,
    pub grid_strides: Dims,
    pub bgrid_strides: Dims,
    pub block_strides: Dims,
    /// Items per block.
    pub block_items: usize,
    /// Items per stored chunk.
    pub chunk_items: usize,
    /// Number of chunks.
    pub nchunks: usize,
    /// Blocks per chunk.
    pub nblocks: usize,
}

fn bad(detail: impl Into<String>) -> crate::Error {
    format_err("array geometry", detail)
}

impl Geometry {
    /// Builds and checks the geometry. Sizes must fit C-Blosc2's limits:
    /// blocks and chunks under 2 GiB.
    pub fn new(shape: &[u64], chunk: &[u32], block: &[u32], itemsize: usize) -> Result<Self> {
        let ndim = shape.len();
        if ndim == 0 || ndim > MAX_DIM || chunk.len() != ndim || block.len() != ndim {
            return Err(bad("shape, chunk shape and block shape need 1 to 8 equal-length dimensions"));
        }
        if itemsize == 0 {
            return Err(bad("zero-sized items"));
        }
        let mut g = Self {
            ndim,
            itemsize,
            shape: [1; MAX_DIM],
            chunk: [1; MAX_DIM],
            block: [1; MAX_DIM],
            ext: [1; MAX_DIM],
            grid: [1; MAX_DIM],
            bgrid: [1; MAX_DIM],
            shape_strides: [0; MAX_DIM],
            grid_strides: [0; MAX_DIM],
            bgrid_strides: [0; MAX_DIM],
            block_strides: [0; MAX_DIM],
            block_items: 1,
            chunk_items: 1,
            nchunks: 1,
            nblocks: 1,
        };
        let limit = i32::MAX as usize;
        for d in 0..ndim {
            let s = usize::try_from(shape[d]).map_err(|_| bad("shape too large"))?;
            let (c, b) = (chunk[d] as usize, block[d] as usize);
            if c == 0 || b == 0 {
                if s == 0 {
                    // Empty arrays may carry zero chunk shapes; nothing is stored.
                    g.shape[d] = 0;
                    g.chunk[d] = c.max(1);
                    g.block[d] = b.max(1);
                    g.ext[d] = g.chunk[d];
                    g.grid[d] = 0;
                    continue;
                }
                return Err(bad(format!("zero chunk or block extent in dimension {d}")));
            }
            if b > c {
                return Err(bad(format!("block extent {b} exceeds chunk extent {c} in dimension {d}")));
            }
            let ext = c.div_ceil(b).checked_mul(b).ok_or_else(|| bad("extended chunk extent overflow"))?;
            g.shape[d] = s;
            g.chunk[d] = c;
            g.block[d] = b;
            g.ext[d] = ext;
            g.grid[d] = s.div_ceil(c);
            g.bgrid[d] = ext / b;
        }
        let checked = |v: &[usize]| -> Option<usize> { v.iter().try_fold(1usize, |acc, &x| acc.checked_mul(x)) };
        g.block_items = checked(&g.block[..ndim]).ok_or_else(|| bad("block too large"))?;
        g.chunk_items = checked(&g.ext[..ndim]).ok_or_else(|| bad("chunk too large"))?;
        g.nchunks = checked(&g.grid[..ndim]).ok_or_else(|| bad("too many chunks"))?;
        g.nblocks = checked(&g.bgrid[..ndim]).ok_or_else(|| bad("too many blocks"))?;
        if g.chunk_items.checked_mul(itemsize).is_none_or(|n| n > limit) {
            return Err(bad("chunks of 2 GiB or more"));
        }
        g.shape_strides = strides(&g.shape, ndim);
        g.grid_strides = strides(&g.grid, ndim);
        g.bgrid_strides = strides(&g.bgrid, ndim);
        g.block_strides = strides(&g.block, ndim);
        Ok(g)
    }

    /// Bytes per block.
    pub fn block_nbytes(&self) -> usize {
        self.block_items * self.itemsize
    }

    /// Bytes per stored chunk.
    pub fn chunk_nbytes(&self) -> usize {
        self.chunk_items * self.itemsize
    }

    /// Whether the array holds no elements.
    pub fn is_empty(&self) -> bool {
        self.shape[..self.ndim].contains(&0)
    }
}

/// Row-major strides, in items.
pub(crate) fn strides(shape: &Dims, ndim: usize) -> Dims {
    let mut s = [0; MAX_DIM];
    let mut acc = 1;
    for d in (0..ndim).rev() {
        s[d] = acc;
        acc *= shape[d];
    }
    s
}

/// Advances `idx` over `[lo, hi)` in row-major order; false when done.
#[inline]
pub(crate) fn next_index(idx: &mut Dims, lo: &Dims, hi: &Dims, ndim: usize) -> bool {
    for d in (0..ndim).rev() {
        idx[d] += 1;
        if idx[d] < hi[d] {
            return true;
        }
        idx[d] = lo[d];
    }
    false
}

/// Where the items of a box come from.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Src<'a> {
    /// A row-major block of items.
    Plain(&'a [u8]),
    /// Every item equals this pattern (one item long, or one byte).
    Fill(&'a [u8]),
    /// A byte-shuffled block (`ts` planes of `n` bytes each), unshuffled straight into `dst`.
    Shuffled { block: &'a [u8], n: usize, ts: usize },
}

/// A box copy: items `[lo, hi)` of a row-major source of shape `src_shape`
/// land at `dst_lo ..` in a row-major destination of shape `dst_shape`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BoxCopy<'g> {
    pub ndim: usize,
    pub itemsize: usize,
    pub src_shape: &'g Dims,
    pub lo: &'g Dims,
    pub hi: &'g Dims,
    pub dst_shape: &'g Dims,
    pub dst_lo: &'g Dims,
}

/// The rows of a box copy, in bytes: contiguous inner dimensions merged
/// into one run, the remaining `outer` dimensions iterated.
#[derive(Clone, Copy, Debug)]
struct Rows {
    run: usize,
    outer: usize,
    ext: Dims,
    ss: Dims,
    ds: Dims,
    s0: usize,
    d0: usize,
}

impl Rows {
    /// Calls `f(src_byte_offset, dst_byte_offset)` for every row.
    #[inline(always)]
    fn for_each(&self, mut f: impl FnMut(usize, usize)) {
        if self.outer == 0 {
            f(self.s0, self.d0);
            return;
        }
        let k = self.outer - 1;
        let (e, sk, dk) = (self.ext[k], self.ss[k], self.ds[k]);
        let mut idx = [0usize; MAX_DIM];
        let (mut s, mut d) = (self.s0, self.d0);
        loop {
            let (mut si, mut di) = (s, d);
            for _ in 0..e {
                f(si, di);
                si += sk;
                di += dk;
            }
            // Odometer over dimensions k-1 .. 0.
            let mut j = k;
            loop {
                if j == 0 {
                    return;
                }
                j -= 1;
                idx[j] += 1;
                s += self.ss[j];
                d += self.ds[j];
                if idx[j] < self.ext[j] {
                    break;
                }
                s -= self.ss[j] * self.ext[j];
                d -= self.ds[j] * self.ext[j];
                idx[j] = 0;
            }
        }
    }

    /// Calls `f(src_band_start, dst_band_start, count, src_stride, dst_stride)`
    /// once per innermost band, allowing callers to hoist slice bounds checks
    /// outside the inner row loop.
    #[inline(always)]
    fn for_each_band(&self, mut f: impl FnMut(usize, usize, usize, usize, usize)) {
        if self.outer == 0 {
            f(self.s0, self.d0, 1, self.run, self.run);
            return;
        }
        let k = self.outer - 1;
        let (e, sk, dk) = (self.ext[k], self.ss[k], self.ds[k]);
        let mut idx = [0usize; MAX_DIM];
        let (mut s, mut d) = (self.s0, self.d0);
        loop {
            f(s, d, e, sk, dk);
            let mut j = k;
            loop {
                if j == 0 {
                    return;
                }
                j -= 1;
                idx[j] += 1;
                s += self.ss[j];
                d += self.ds[j];
                if idx[j] < self.ext[j] {
                    break;
                }
                s -= self.ss[j] * self.ext[j];
                d -= self.ds[j] * self.ext[j];
                idx[j] = 0;
            }
        }
    }
}

impl BoxCopy<'_> {
    /// Returns true if the entire copy collapses into a single contiguous byte run.
    #[inline]
    pub fn is_single_run(&self) -> bool {
        self.rows().is_none_or(|r| r.outer == 0)
    }

    fn rows(&self) -> Option<Rows> {
        let n = self.ndim;
        let ts = self.itemsize;
        let ss = strides(self.src_shape, n);
        let ds = strides(self.dst_shape, n);
        let mut ext = [1usize; MAX_DIM];
        for (d, e) in ext.iter_mut().enumerate().take(n) {
            *e = self.hi[d] - self.lo[d];
            if *e == 0 {
                return None;
            }
        }
        // Merge from the innermost dimension outwards while both sides stay contiguous.
        let mut run = ext[n - 1];
        let mut outer = n - 1;
        while outer > 0 && run == ss[outer - 1] && run == ds[outer - 1] {
            outer -= 1;
            run *= ext[outer];
        }
        let mut r = Rows { run: run * ts, outer, ext, ss: [0; MAX_DIM], ds: [0; MAX_DIM], s0: 0, d0: 0 };
        for d in 0..n {
            r.s0 += self.lo[d] * ss[d] * ts;
            r.d0 += self.dst_lo[d] * ds[d] * ts;
            r.ss[d] = ss[d] * ts;
            r.ds[d] = ds[d] * ts;
        }
        Some(r)
    }

    /// Runs the copy.
    pub fn run(&self, src: Src<'_>, dst: &mut [u8]) {
        let Some(rows) = self.rows() else { return };
        let rb = rows.run;
        match src {
            Src::Plain(s) => {
                if rows.outer == 0 {
                    dst[rows.d0..rows.d0 + rb].copy_from_slice(&s[rows.s0..rows.s0 + rb]);
                } else {
                    rows.for_each_band(|so, d0, e, sk, dk| {
                        let s_band = &s[so..so + (e - 1) * sk + rb];
                        let d_band = &mut dst[d0..d0 + (e - 1) * dk + rb];
                        for (dr, sr) in d_band.chunks_mut(dk).zip(s_band.chunks(sk)) {
                            dr[..rb].copy_from_slice(&sr[..rb]);
                        }
                    });
                }
            }
            Src::Shuffled { block, n, ts } => match ts {
                2 => {
                    let (p0, p1) = block[..2 * n].split_at(n);
                    let count = rb >> 1;
                    rows.for_each(|so, d0| {
                        let first = so >> 1;
                        let (s0, s1) = (&p0[first..first + count], &p1[first..first + count]);
                        for (i, d) in dst[d0..d0 + rb].as_chunks_mut::<2>().0.iter_mut().enumerate() {
                            d[0] = s0[i];
                            d[1] = s1[i];
                        }
                    });
                }
                4 => {
                    let (p0, rest) = block[..4 * n].split_at(n);
                    let (p1, rest) = rest.split_at(n);
                    let (p2, p3) = rest.split_at(n);
                    let count = rb >> 2;
                    rows.for_each(|so, d0| {
                        let first = so >> 2;
                        let (s0, s1, s2, s3) = (
                            &p0[first..first + count],
                            &p1[first..first + count],
                            &p2[first..first + count],
                            &p3[first..first + count],
                        );
                        for (i, d) in dst[d0..d0 + rb].as_chunks_mut::<4>().0.iter_mut().enumerate() {
                            d[0] = s0[i];
                            d[1] = s1[i];
                            d[2] = s2[i];
                            d[3] = s3[i];
                        }
                    });
                }
                _ => rows.for_each(|so, d0| {
                    tesela_codec::shuffle::unshuffle_items(ts, block, n, so / ts, &mut dst[d0..d0 + rb]);
                }),
            },
            Src::Fill(p) if !p.is_empty() && p.iter().all(|&b| b == p[0]) => {
                let v = p[0];
                if rows.outer == 0 {
                    dst[rows.d0..rows.d0 + rb].fill(v);
                } else {
                    rows.for_each_band(|_, d0, e, _, dk| {
                        let d_band = &mut dst[d0..d0 + (e - 1) * dk + rb];
                        for dr in d_band.chunks_mut(dk) {
                            dr[..rb].fill(v);
                        }
                    });
                }
            }
            Src::Fill(p) if !p.is_empty() => {
                if rows.outer == 0 {
                    fill_pattern(&mut dst[rows.d0..rows.d0 + rb], p);
                } else {
                    rows.for_each_band(|_, d0, e, _, dk| {
                        let d_band = &mut dst[d0..d0 + (e - 1) * dk + rb];
                        for dr in d_band.chunks_mut(dk) {
                            fill_pattern(&mut dr[..rb], p);
                        }
                    });
                }
            }
            Src::Fill(_) => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dims(v: &[usize]) -> Dims {
        let mut d = [1; MAX_DIM];
        d[..v.len()].copy_from_slice(v);
        d
    }

    #[test]
    fn geometry_of_an_nnunet_array() {
        let g = Geometry::new(&[1, 70, 150, 130], &[1, 48, 128, 64], &[1, 16, 64, 32], 4).unwrap();
        assert_eq!(&g.ext[..4], &[1, 48, 128, 64]);
        assert_eq!(&g.grid[..4], &[1, 2, 2, 3]);
        assert_eq!(g.nchunks, 12);
        assert_eq!(g.nblocks, 3 * 2 * 2);
        assert_eq!(g.block_nbytes(), 16 * 64 * 32 * 4);
        let g = Geometry::new(&[10, 10], &[5, 7], &[2, 3], 1).unwrap();
        assert_eq!(&g.ext[..2], &[6, 9]);
        assert!(Geometry::new(&[10], &[5], &[6], 1).is_err());
        assert!(Geometry::new(&[10], &[0], &[0], 1).is_err());
        let empty = Geometry::new(&[0, 4], &[0, 4], &[0, 2], 2).unwrap();
        assert!(empty.is_empty());
        assert_eq!(empty.nchunks, 0);
    }

    #[test]
    fn box_copies_match_a_naive_loop() {
        let src_shape = dims(&[3, 4, 5]);
        let src: Vec<u8> = (0..60u8).collect();
        for (lo, hi, dst_shape, dst_lo) in [
            (dims(&[0, 0, 0]), dims(&[3, 4, 5]), dims(&[3, 4, 5]), dims(&[0, 0, 0])),
            (dims(&[1, 1, 1]), dims(&[3, 3, 4]), dims(&[4, 4, 6]), dims(&[1, 0, 2])),
            (dims(&[0, 1, 0]), dims(&[2, 3, 5]), dims(&[2, 2, 5]), dims(&[0, 0, 0])),
            (dims(&[2, 3, 4]), dims(&[3, 4, 5]), dims(&[1, 1, 1]), dims(&[0, 0, 0])),
        ] {
            let len: usize = dst_shape[..3].iter().product();
            let mut dst = vec![0xffu8; len];
            BoxCopy {
                ndim: 3,
                itemsize: 1,
                src_shape: &src_shape,
                lo: &lo,
                hi: &hi,
                dst_shape: &dst_shape,
                dst_lo: &dst_lo,
            }
            .run(Src::Plain(&src), &mut dst);
            let mut expect = vec![0xffu8; len];
            for i in lo[0]..hi[0] {
                for j in lo[1]..hi[1] {
                    for k in lo[2]..hi[2] {
                        let d = ((i - lo[0] + dst_lo[0]) * dst_shape[1] + (j - lo[1] + dst_lo[1])) * dst_shape[2]
                            + (k - lo[2] + dst_lo[2]);
                        expect[d] = src[(i * 4 + j) * 5 + k];
                    }
                }
            }
            assert_eq!(dst, expect);
        }
    }

    #[test]
    fn fill_sources() {
        let shape = dims(&[4, 6]);
        let (lo, hi) = (dims(&[1, 2]), dims(&[3, 5]));
        let dst_shape = dims(&[3, 4]);
        let at = dims(&[1, 1]);
        let copy =
            BoxCopy { ndim: 2, itemsize: 4, src_shape: &shape, lo: &lo, hi: &hi, dst_shape: &dst_shape, dst_lo: &at };
        let mut b = vec![0u8; 48];
        copy.run(Src::Fill(&[1, 2, 3, 4]), &mut b);
        for (i, c) in b.chunks(4).enumerate() {
            let (r, k) = (i / 4, i % 4);
            let inside = (1..3).contains(&r) && (1..4).contains(&k);
            assert_eq!(c, if inside { [1, 2, 3, 4] } else { [0; 4] }, "item {i}");
        }
        copy.run(Src::Fill(&[9]), &mut b);
        assert_eq!(b.iter().filter(|&&x| x == 9).count(), 6 * 4);
    }
}
