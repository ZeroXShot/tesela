//! nnU-Net's storage decisions, ported exactly.
//!
//! [`comp_blosc2_params`] chooses block and chunk shapes for a case from the
//! patch size (`nnunetv2.training.dataloading.nnunet_dataset.comp_blosc2_params`),
//! and [`select_filter`] picks byte shuffle or no filter by compressing a
//! central slab both ways (`nnUNetDatasetBlosc2._select_filter`). Both give
//! the same answers as nnU-Net 2.9 for every input; the tests pin cases
//! computed with nnU-Net itself.

use crate::b2nd::MAX_DIM;
use crate::chunk::filter;
use crate::dtype::DType;
use crate::error::{Result, argument};
use crate::geom::{BoxCopy, Dims, Src};
use crate::write::{self, WriteOptions};

/// Limits of [`comp_blosc2_params`], with nnU-Net's defaults.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParamLimits {
    /// Bytes per voxel.
    pub bytes_per_pixel: u64,
    /// Largest block, in bytes.
    pub max_block_nbytes: u64,
    /// Largest chunk, in bytes.
    pub max_chunk_nbytes: u64,
    /// Largest chunk extent per axis, relative to the patch size (`None`: the image).
    pub max_chunk_to_patch_ratio_per_axis: Option<f64>,
    /// Whether chunks also grow along patch axes of extent 1.
    pub grow_singleton_patch_axes: bool,
}

impl Default for ParamLimits {
    fn default() -> Self {
        Self {
            bytes_per_pixel: 4,
            max_block_nbytes: 128 * 1024,
            max_chunk_nbytes: 1536 * 1024,
            max_chunk_to_patch_ratio_per_axis: Some(1.5),
            grow_singleton_patch_axes: false,
        }
    }
}

fn ceil_pow2(n: u64) -> u64 {
    if n <= 1 { 1 } else { 1 << (64 - (n - 1).leading_zeros()) }
}

fn prev_pow2_below(n: u64) -> u64 {
    if n <= 1 { 1 } else { 1 << (64 - (n - 1).leading_zeros() - 1) }
}

/// Block and chunk shapes for a case of shape `(c, x, y, z)` and a 2-D or
/// 3-D patch, as nnU-Net computes them. Returns `(blocks, chunks)`.
///
/// # Errors
/// For the inputs nnU-Net rejects.
pub fn comp_blosc2_params(
    image_size: [u64; 4],
    patch_size: &[u64],
    limits: &ParamLimits,
) -> Result<([u64; 4], [u64; 4])> {
    let l = limits;
    if !matches!(patch_size.len(), 2 | 3) {
        return Err(argument(format!("patch_size must be 2D or 3D spatial shape. Got {patch_size:?}.")));
    }
    if l.bytes_per_pixel == 0 || l.max_block_nbytes == 0 || l.max_chunk_nbytes == 0 {
        return Err(argument("bytes_per_pixel, max_block_nbytes and max_chunk_nbytes must be positive."));
    }
    if l.max_chunk_to_patch_ratio_per_axis.is_some_and(|r| r.is_nan() || r < 1.0) {
        return Err(argument("max_chunk_to_patch_ratio_per_axis must be >= 1.0 or None."));
    }
    if image_size.contains(&0) {
        return Err(argument(format!("All image_size entries must be positive. Got {image_size:?}.")));
    }
    let is_2d = patch_size.len() == 2;
    let patch: [u64; 3] =
        if is_2d { [1, patch_size[0], patch_size[1]] } else { [patch_size[0], patch_size[1], patch_size[2]] };
    if patch.contains(&0) {
        return Err(argument(format!("All patch_size entries must be positive. Got {patch_size:?}.")));
    }
    let image = [image_size[1], image_size[2], image_size[3]];
    let mut target = [0u64; 3];
    for ax in 0..3 {
        let t = match l.max_chunk_to_patch_ratio_per_axis {
            None => image[ax],
            Some(r) => image[ax].min((r * patch[ax] as f64).floor() as u64),
        };
        target[ax] = t.max(1);
    }
    let nbytes = |s: &[u64; 4]| -> Result<u64> {
        s.iter().try_fold(l.bytes_per_pixel, |a, &x| a.checked_mul(x)).ok_or_else(|| argument("shape too large"))
    };

    let mut block = [1, 0, 0, 0];
    for ax in 0..3 {
        block[ax + 1] = ceil_pow2(patch[ax]).min(image[ax]);
    }
    let cap = l.max_block_nbytes.min(l.max_chunk_nbytes);
    while nbytes(&block)? > cap {
        // The axis most over-represented relative to its target; ties go to later axes.
        let mut picked: Option<(f64, usize)> = None;
        for ax in (0..3).filter(|&ax| block[ax + 1] > 1) {
            let key = (block[ax + 1] as f64 / target[ax] as f64, ax);
            if picked.is_none_or(|p| key.0.total_cmp(&p.0).then(key.1.cmp(&p.1)).is_gt()) {
                picked = Some(key);
            }
        }
        let Some((_, ax)) = picked else {
            return Err(argument(format!(
                "Cannot fit minimum block {block:?} into {cap} bytes with bytes_per_pixel={}.",
                l.bytes_per_pixel
            )));
        };
        block[ax + 1] = prev_pow2_below(block[ax + 1]).max(1);
    }

    let mut chunk = block;
    loop {
        // (coverage ratio, -image extent, axis, -candidate bytes) -> smallest wins.
        type Key = (f64, i128, usize, i128);
        let mut best: Option<(Key, [u64; 4])> = None;
        for ax in 0..3 {
            if (is_2d && ax == 0)
                || (patch[ax] == 1 && !l.grow_singleton_patch_axes)
                || chunk[ax + 1] >= image[ax]
                || chunk[ax + 1] >= target[ax]
            {
                continue;
            }
            let mut cand = chunk;
            cand[ax + 1] = (cand[ax + 1] + block[ax + 1]).min(image[ax]).min(target[ax]);
            if cand[ax + 1] == chunk[ax + 1] {
                continue;
            }
            let cand_nbytes = nbytes(&cand)?;
            if cand_nbytes > l.max_chunk_nbytes {
                continue;
            }
            let key = (chunk[ax + 1] as f64 / target[ax] as f64, -i128::from(image[ax]), ax, -i128::from(cand_nbytes));
            let better = match &best {
                None => true,
                Some((b, _)) => key.0.total_cmp(&b.0).then((key.1, key.2, key.3).cmp(&(b.1, b.2, b.3))).is_lt(),
            };
            if better {
                best = Some((key, cand));
            }
        }
        match best {
            Some((_, c)) => chunk = c,
            None => break,
        }
    }
    Ok((block, chunk))
}

/// A writer that keeps only its position: the trials of [`select_filter`]
/// need the compressed size, not the bytes.
struct Discard(u64);

impl std::io::Write for Discard {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0 += buf.len() as u64;
        Ok(buf.len())
    }

    fn write_vectored(&mut self, bufs: &[std::io::IoSlice<'_>]) -> std::io::Result<usize> {
        let n = bufs.iter().map(|b| b.len()).sum::<usize>();
        self.0 += n as u64;
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl std::io::Seek for Discard {
    fn seek(&mut self, pos: std::io::SeekFrom) -> std::io::Result<u64> {
        self.0 = match pos {
            std::io::SeekFrom::Start(p) => Some(p),
            std::io::SeekFrom::Current(d) => self.0.checked_add_signed(d),
            std::io::SeekFrom::End(_) => None,
        }
        .ok_or_else(|| std::io::Error::from(std::io::ErrorKind::InvalidInput))?;
        Ok(self.0)
    }
}

/// Picks the filter for an array, as nnU-Net does: compress a central slab
/// of at most one chunk with no filter and with byte shuffle, keep the
/// smaller (no filter on ties). Returns the Blosc2 filter id (0 or 1).
///
/// `data` is row-major with `shape`. nnU-Net falls back to no filter when
/// the trial fails; callers that want the same do so on `Err`.
///
/// # Errors
/// If the shapes are invalid or compression fails.
pub fn select_filter(
    data: &[u8],
    shape: &[usize],
    dtype: DType,
    blocks: &[usize],
    chunks: &[usize],
    compressor: crate::Compressor,
    clevel: u8,
) -> Result<u8> {
    let n = shape.len();
    if n == 0 || n > MAX_DIM || blocks.len() != n || chunks.len() != n {
        return Err(argument("shape, blocks and chunks must have the same 1 to 8 dimensions"));
    }
    let ts = dtype.size();
    if shape.iter().try_fold(ts, |a, &s| a.checked_mul(s)) != Some(data.len()) {
        return Err(argument("data does not match the shape"));
    }
    // Centred slab of at most one chunk.
    let mut slab = [1usize; MAX_DIM];
    let mut lo: Dims = [0; MAX_DIM];
    let mut hi: Dims = [1; MAX_DIM];
    let mut src_shape: Dims = [1; MAX_DIM];
    let mut trial_blocks = vec![0; n];
    for d in 0..n {
        slab[d] = chunks[d].min(shape[d]);
        lo[d] = (shape[d] - slab[d]) / 2;
        hi[d] = lo[d] + slab[d];
        src_shape[d] = shape[d];
        trial_blocks[d] = blocks[d].min(slab[d]).max(1);
    }
    let slab_items: usize = slab[..n].iter().product();
    let mut slab_data = vec![0u8; slab_items * ts];
    let zero = [0; MAX_DIM];
    BoxCopy { ndim: n, itemsize: ts, src_shape: &src_shape, lo: &lo, hi: &hi, dst_shape: &slab, dst_lo: &zero }
        .run(Src::Plain(data), &mut slab_data);
    // The two trials run side by side, each on two threads (nnU-Net runs
    // them one after the other on four).
    let trial = |f: u8| -> Result<u64> {
        let opts = WriteOptions {
            chunks: slab[..n].to_vec(),
            blocks: trial_blocks.clone(),
            compressor,
            clevel,
            filters: [f, 0, 0, 0, 0, 0],
            filters_meta: [0; 6],
            split: crate::SplitMode::Auto,
            threads: 2,
        };
        Ok(write::write_to(&mut Discard(0), &slab_data, &slab[..n], dtype, &opts)?.cbytes)
    };
    let (plain, shuffled) = std::thread::scope(|s| {
        let h = s.spawn(|| trial(filter::SHUFFLE));
        let plain = trial(filter::NOFILTER);
        (plain, h.join().unwrap_or_else(|p| std::panic::resume_unwind(p)))
    });
    // Strictly smaller wins; ties keep no filter, as in nnU-Net.
    Ok(if shuffled? < plain? { filter::SHUFFLE } else { filter::NOFILTER })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn powers_of_two() {
        assert_eq!([0, 1, 2, 3, 5, 64, 65].map(ceil_pow2), [1, 1, 2, 4, 8, 64, 128]);
        assert_eq!([0, 1, 2, 3, 5, 64, 65].map(prev_pow2_below), [1, 1, 1, 2, 4, 32, 64]);
    }

    #[test]
    fn rejects_what_nnunet_rejects() {
        let d = ParamLimits::default();
        assert!(comp_blosc2_params([1, 10, 10, 10], &[4], &d).is_err());
        assert!(comp_blosc2_params([1, 0, 10, 10], &[4, 4, 4], &d).is_err());
        let r = ParamLimits { max_chunk_to_patch_ratio_per_axis: Some(0.5), ..d };
        assert!(comp_blosc2_params([1, 10, 10, 10], &[4, 4, 4], &r).is_err());
        let tiny = ParamLimits { max_block_nbytes: 2, ..d };
        assert!(comp_blosc2_params([1, 10, 10, 10], &[4, 4, 4], &tiny).is_err());
    }
}
