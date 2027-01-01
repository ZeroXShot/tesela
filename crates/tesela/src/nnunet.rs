//! nnU-Net's storage decisions, ported exactly.
//!
//! [`comp_blosc2_params`] chooses block and chunk shapes for a case from the
//! patch size (`nnunetv2.training.dataloading.nnunet_dataset.comp_blosc2_params`),
//! and [`select_filter`] picks byte shuffle or no filter by compressing a
//! central slab both ways (`nnUNetDatasetBlosc2._select_filter`). Both give
//! the same answers as nnU-Net 2.9 for every input; the tests pin cases
//! computed with nnU-Net itself.

use std::sync::atomic::{AtomicUsize, Ordering};

use crate::b2nd::MAX_DIM;
use crate::chunk::{self, Assembled, Compressor, EncodeOptions, EncodedBlock, Encoder, SplitMode, filter};
use crate::dtype::DType;
use crate::error::{Result, argument};
use crate::geom::{BoxCopy, Dims, Geometry, Src, strides};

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

/// Result of [`select_optimal_filter`], reporting the best filter pipeline
/// found on the central slab and its exact trial size against the nnU-Net
/// baseline (`NOFILTER` vs `SHUFFLE`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OptimalFilter {
    /// Winning Blosc2 filter pipeline.
    pub filters: [u8; chunk::MAX_FILTERS],
    /// Per-filter parameters matching `filters`.
    pub filters_meta: [u8; chunk::MAX_FILTERS],
    /// Compressed bytes of the trial slab with the winning pipeline.
    pub trial_cbytes: u64,
    /// Compressed bytes of the trial slab with nnU-Net's best of `{NOFILTER, SHUFFLE}`.
    pub baseline_cbytes: u64,
    /// Which filter nnU-Net's `{NOFILTER, SHUFFLE}` rule would have picked (0 or 1).
    pub nnunet_filter: u8,
}

/// Geometry of the central trial slab inside `data`.
struct SlabPlan {
    src_shape: Dims,
    lo: Dims,
    slab: Dims,
    geom: Geometry,
    gs: Dims,
}

impl SlabPlan {
    fn new(data: &[u8], shape: &[usize], dtype: DType, blocks: &[usize], chunks: &[usize]) -> Result<Self> {
        let n = shape.len();
        if n == 0 || n > MAX_DIM || blocks.len() != n || chunks.len() != n {
            return Err(argument("shape, blocks and chunks must have the same 1 to 8 dimensions"));
        }
        let ts = dtype.size();
        if shape.iter().try_fold(ts, |a, &s| a.checked_mul(s)) != Some(data.len()) {
            return Err(argument("data does not match the shape"));
        }
        let mut slab = [1usize; MAX_DIM];
        let mut lo = [0usize; MAX_DIM];
        let mut src_shape = [1usize; MAX_DIM];
        let mut slab_u64 = Vec::with_capacity(n);
        let mut slab_u32 = Vec::with_capacity(n);
        let mut trial_blocks = Vec::with_capacity(n);
        for d in 0..n {
            slab[d] = chunks[d].min(shape[d]);
            lo[d] = (shape[d] - slab[d]) / 2;
            src_shape[d] = shape[d];
            slab_u64.push(slab[d] as u64);
            let sc = u32::try_from(slab[d])
                .ok()
                .filter(|&v| v <= i32::MAX as u32)
                .ok_or_else(|| argument("slab extent too large"))?;
            slab_u32.push(sc);
            let tb = blocks[d].min(slab[d]).max(1);
            let tb_u32 = u32::try_from(tb)
                .ok()
                .filter(|&v| v <= i32::MAX as u32)
                .ok_or_else(|| argument("block extent too large"))?;
            trial_blocks.push(tb_u32);
        }
        let geom = Geometry::new(&slab_u64, &slab_u32, &trial_blocks, ts)?;
        let gs = strides(&geom.bgrid, n);
        Ok(Self { src_shape, lo, slab, geom, gs })
    }

    /// Gathers block `j` of the central slab directly from `data` without
    /// allocating or copying the whole slab first.
    fn gather_block(&self, data: &[u8], j: usize, out: &mut [u8]) {
        let g = &self.geom;
        let n = g.ndim;
        let mut rb = j;
        let mut blo = [0usize; MAX_DIM];
        let mut bhi = [1usize; MAX_DIM];
        let mut full = true;
        let mut empty = false;
        for d in 0..n {
            let q = rb / self.gs[d] * g.block[d];
            rb %= self.gs[d];
            let valid = self.slab[d];
            let e = (q + g.block[d]).min(valid);
            blo[d] = self.lo[d] + q;
            bhi[d] = self.lo[d] + e.max(q);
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
                src_shape: &self.src_shape,
                lo: &blo,
                hi: &bhi,
                dst_shape: &g.block,
                dst_lo: &zero,
            }
            .run(Src::Plain(data), out);
        }
    }
}

/// Computes the exact chunk `cbytes` (matching `write_to` / C-Blosc2) for a
/// single trial pipeline over `plan`, without allocating the whole slab or
/// writing a frame header/index/trailer.
#[allow(clippy::too_many_arguments)]
fn trial_cbytes(
    plan: &SlabPlan,
    data: &[u8],
    dtype: DType,
    compressor: Compressor,
    clevel: u8,
    filters: [u8; chunk::MAX_FILTERS],
    filters_meta: [u8; chunk::MAX_FILTERS],
    threads: usize,
) -> Result<u64> {
    let g = &plan.geom;
    if g.nchunks == 0 {
        return Ok(0);
    }
    let nbytes = g.chunk_nbytes();
    let opts = EncodeOptions {
        compressor,
        clevel,
        filters,
        filters_meta,
        split: SplitMode::Auto,
        typesize: dtype.size(),
        blocksize: g.block_nbytes(),
    };
    let enc = Encoder::new(opts)?;
    let (bs, nblocks, dont_split) = enc.block_layout(nbytes);
    if bs != g.block_nbytes() || nblocks != g.nblocks {
        return Err(argument("blocks do not tile the slab"));
    }
    if enc.memcpyed_upfront(nbytes) {
        return Ok((chunk::EXT_HEADER_LEN + nbytes) as u64);
    }
    let has_delta = opts.has_delta();
    let dref_block: Option<Vec<u8>> = if has_delta {
        let mut d0 = vec![0u8; bs];
        plan.gather_block(data, 0, &mut d0);
        Some(d0)
    } else {
        None
    };
    let workers = threads.max(1).min(nblocks);
    let blocks: Vec<EncodedBlock> = if workers <= 1 {
        let mut enc = Encoder::new(opts)?;
        let mut buf = vec![0u8; bs];
        let mut out = Vec::with_capacity(nblocks);
        for j in 0..nblocks {
            plan.gather_block(data, j, &mut buf);
            let mut eb = EncodedBlock::default();
            let r = if j > 0 { dref_block.as_deref() } else { None };
            enc.encode_block_with_dref(&buf, j, false, dont_split, r, &mut eb)?;
            out.push(eb);
        }
        out
    } else {
        let next = AtomicUsize::new(0);
        let slots: Vec<std::sync::Mutex<Option<Result<EncodedBlock>>>> =
            (0..nblocks).map(|_| std::sync::Mutex::new(None)).collect();
        let dref_ref = dref_block.as_deref();
        std::thread::scope(|s| {
            let work = || {
                let mut enc = match Encoder::new(opts) {
                    Ok(e) => e,
                    Err(e) => {
                        let idx = next.fetch_add(1, Ordering::Relaxed);
                        if let Some(slot) = slots.get(idx) {
                            *slot.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Err(e));
                        }
                        return;
                    }
                };
                let mut buf = vec![0u8; bs];
                loop {
                    let j = next.fetch_add(1, Ordering::Relaxed);
                    if j >= nblocks {
                        return;
                    }
                    plan.gather_block(data, j, &mut buf);
                    let mut eb = EncodedBlock::default();
                    let r = if j > 0 { dref_ref } else { None };
                    let res = enc.encode_block_with_dref(&buf, j, false, dont_split, r, &mut eb).map(|()| eb);
                    *slots[j].lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(res);
                }
            };
            for _ in 1..workers {
                s.spawn(work);
            }
            work();
        });
        slots
            .into_iter()
            .map(|m| {
                m.into_inner()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .unwrap_or_else(|| Err(argument("trial worker stopped early")))
            })
            .collect::<Result<Vec<_>>>()?
    };
    let mut head = Vec::with_capacity(chunk::EXT_HEADER_LEN + 4 * nblocks);
    let stored = match enc.assemble_head(nbytes, &blocks, &mut head)? {
        Assembled::Zero => 0,
        Assembled::Blocks => head.len() + blocks.iter().map(|b| b.bytes.len()).sum::<usize>(),
        Assembled::Raw(_) => chunk::EXT_HEADER_LEN + nbytes,
    };
    Ok(stored as u64)
}

/// Picks the filter for an array, as nnU-Net does: compress a central slab
/// of at most one chunk with no filter and with byte shuffle, keep the
/// smaller (no filter on ties). Returns the Blosc2 filter id (0 or 1).
///
/// `data` is row-major with `shape`. Blocks are gathered directly from `data`
/// without copying the whole slab into a temporary buffer, reducing peak RAM
/// by up to one full chunk (1.5–6 MiB) while producing the exact same choice
/// as nnU-Net's `_select_filter`.
///
/// # Errors
/// If the shapes are invalid or compression fails.
pub fn select_filter(
    data: &[u8],
    shape: &[usize],
    dtype: DType,
    blocks: &[usize],
    chunks: &[usize],
    compressor: Compressor,
    clevel: u8,
) -> Result<u8> {
    let plan = SlabPlan::new(data, shape, dtype, blocks, chunks)?;
    let nblocks = plan.geom.nblocks;
    // Run the two trials side by side (1 thread each when a single block suffices,
    // 2 threads each on multi-block slabs) so tiny cases stay fast without spawning
    // idle worker threads.
    let per_trial_threads = if nblocks <= 1 { 1 } else { 2 };
    let (plain, shuffled) = std::thread::scope(|s| {
        let h = s.spawn(|| {
            trial_cbytes(
                &plan,
                data,
                dtype,
                compressor,
                clevel,
                [filter::SHUFFLE, 0, 0, 0, 0, 0],
                [0; 6],
                per_trial_threads,
            )
        });
        let plain = trial_cbytes(
            &plan,
            data,
            dtype,
            compressor,
            clevel,
            [filter::NOFILTER, 0, 0, 0, 0, 0],
            [0; 6],
            per_trial_threads,
        );
        (plain, h.join().unwrap_or_else(|p| std::panic::resume_unwind(p)))
    });
    // Strictly smaller wins; ties keep no filter, as in nnU-Net.
    Ok(if shuffled? < plain? { filter::SHUFFLE } else { filter::NOFILTER })
}

/// Evaluates standard Blosc2 filter pipelines (`NOFILTER`, `SHUFFLE`,
/// `BITSHUFFLE`, `SHUFFLE+BYTEDELTA`, and `DELTA+SHUFFLE` on multi-block
/// chunks) over up to 4 stratified, grid-aligned chunks spanning all channels
/// and spatial regions (or every chunk when `nchunks <= 4`), returning the
/// pipeline achieving the minimum compressed size.
///
/// To prevent sampling noise from choosing slower filters when gains are
/// negligible, non-baseline filters (`BITSHUFFLE`, `SHUFFLE+BYTEDELTA`) must
/// beat the `{NOFILTER, SHUFFLE}` baseline by at least 1.5% on the sample,
/// and `DELTA` (which adds a block-0 read dependency) must beat the best
/// non-delta pipeline by at least 2%.
///
/// # Errors
/// If the shapes are invalid or compression fails.
pub fn select_optimal_filter(
    data: &[u8],
    shape: &[usize],
    dtype: DType,
    blocks: &[usize],
    chunks: &[usize],
    compressor: Compressor,
    clevel: u8,
) -> Result<OptimalFilter> {
    let n = shape.len();
    if n == 0 || n > MAX_DIM || blocks.len() != n || chunks.len() != n {
        return Err(argument("shape, blocks and chunks must have the same 1 to 8 dimensions"));
    }
    let ts = dtype.size();
    if shape.iter().try_fold(ts, |a, &s| a.checked_mul(s)) != Some(data.len()) {
        return Err(argument("data does not match the shape"));
    }
    let to_u32 = |v: &[usize], what: &str| -> Result<Vec<u32>> {
        v.iter()
            .map(|&x| {
                u32::try_from(x)
                    .ok()
                    .filter(|&v| v <= i32::MAX as u32)
                    .ok_or_else(|| argument(format!("{what} extent {x} too large")))
            })
            .collect()
    };
    let shape64: Vec<u64> = shape.iter().map(|&s| s as u64).collect();
    let full_g = Geometry::new(&shape64, &to_u32(chunks, "chunk")?, &to_u32(blocks, "block")?, ts)?;
    if full_g.nchunks == 0 {
        return Ok(OptimalFilter {
            filters: [filter::NOFILTER, 0, 0, 0, 0, 0],
            filters_meta: [0; 6],
            trial_cbytes: 0,
            baseline_cbytes: 0,
            nnunet_filter: filter::NOFILTER,
        });
    }
    // Pick up to 4 stratified grid-aligned chunks spanning all channels and axes.
    // For small arrays (<= 4 chunks), evaluate every chunk for zero sampling error.
    // For larger arrays, scan up to 8 stratified grid positions and prefer up to
    // 4 non-empty (non-all-zero) chunks so sparse segmentations are not judged on
    // empty background chunks.
    let mut candidate_cis: Vec<usize> = if full_g.nchunks <= 8 {
        (0..full_g.nchunks).collect()
    } else {
        (0..8).map(|k| ((2 * k + 1) * full_g.nchunks) / 16).collect()
    };
    candidate_cis.sort_unstable();
    candidate_cis.dedup();

    let mut src_shape = [1usize; MAX_DIM];
    src_shape[..n].copy_from_slice(shape);
    let make_plan = |ci: usize| -> Result<SlabPlan> {
        let mut rc = ci;
        let mut lo = [0usize; MAX_DIM];
        let mut slab = [1usize; MAX_DIM];
        let mut slab_u64 = Vec::with_capacity(n);
        let mut slab_u32 = Vec::with_capacity(n);
        let mut b_u32 = Vec::with_capacity(n);
        for d in 0..n {
            let origin = rc / full_g.grid_strides[d] * full_g.chunk[d];
            rc %= full_g.grid_strides[d];
            lo[d] = origin;
            slab[d] = full_g.chunk[d].min(full_g.shape[d] - origin);
            slab_u64.push(slab[d] as u64);
            slab_u32.push(full_g.chunk[d] as u32);
            b_u32.push(full_g.block[d] as u32);
        }
        let geom = Geometry::new(&slab_u64, &slab_u32, &b_u32, ts)?;
        let gs = geom.bgrid_strides;
        Ok(SlabPlan { src_shape, lo, slab, geom, gs })
    };
    let mut plans = Vec::with_capacity(4);
    if candidate_cis.len() <= 4 {
        for ci in candidate_cis {
            plans.push(make_plan(ci)?);
        }
    } else {
        let mut all_plans = Vec::with_capacity(candidate_cis.len());
        let mut non_zero = Vec::with_capacity(candidate_cis.len());
        let mut probe = vec![0u8; full_g.block_nbytes()];
        for ci in candidate_cis {
            let p = make_plan(ci)?;
            let mut has_nz = false;
            for j in 0..p.geom.nblocks {
                p.gather_block(data, j, &mut probe);
                if probe.iter().any(|&b| b != 0) {
                    has_nz = true;
                    break;
                }
            }
            if has_nz {
                non_zero.push(all_plans.len());
            }
            all_plans.push(p);
        }
        let chosen: Vec<usize> = if non_zero.len() <= 4 {
            non_zero
        } else {
            // Evenly subsample 4 indices from the non-zero candidates to span all channels.
            let m = non_zero.len();
            vec![non_zero[0], non_zero[m / 3], non_zero[(2 * m) / 3], non_zero[m - 1]]
        };
        if chosen.is_empty() {
            plans.push(all_plans.swap_remove(0));
        } else {
            // Extract chosen plans in descending index order so `swap_remove` keeps indices valid.
            let mut idxs = chosen;
            idxs.sort_unstable();
            idxs.dedup();
            for idx in idxs.into_iter().rev() {
                plans.push(all_plans.swap_remove(idx));
            }
        }
    }
    let candidates = candidate_pipelines(ts, full_g.nblocks);
    let sizes = eval_candidates_over_plans(&plans, data, dtype, compressor, clevel, &candidates)?;
    pick_optimal(&candidates, &sizes)
}

/// A candidate filter pipeline `(filters, filters_meta)` together with its
/// compressed byte size on a trial chunk/slab.
pub type FilterTrial = ([u8; chunk::MAX_FILTERS], [u8; chunk::MAX_FILTERS], u64);

/// Evaluates all standard candidate filter pipelines on a single chunk/slab,
/// returning `(candidates, compressed_sizes)`. Useful for streaming multi-chunk
/// selection (e.g. `tesela repack --filter optimal`) in `O(1 chunk)` memory.
///
/// # Errors
/// If the shapes are invalid or compression fails.
pub fn trial_filter_candidates(
    data: &[u8],
    shape: &[usize],
    dtype: DType,
    blocks: &[usize],
    chunks: &[usize],
    compressor: Compressor,
    clevel: u8,
) -> Result<Vec<FilterTrial>> {
    let plan = SlabPlan::new(data, shape, dtype, blocks, chunks)?;
    let candidates = candidate_pipelines(dtype.size(), plan.geom.nblocks);
    let sizes = eval_candidates_over_plans(std::slice::from_ref(&plan), data, dtype, compressor, clevel, &candidates)?;
    Ok(candidates.into_iter().zip(sizes).map(|((f, fm), sz)| (f, fm, sz)).collect())
}

fn candidate_pipelines(ts: usize, nblocks: usize) -> Vec<([u8; 6], [u8; 6])> {
    let ts_meta = u8::try_from(ts).unwrap_or(0);
    let mut candidates: Vec<([u8; 6], [u8; 6])> = vec![
        ([filter::NOFILTER, 0, 0, 0, 0, 0], [0; 6]),
        ([filter::SHUFFLE, 0, 0, 0, 0, 0], [0; 6]),
        ([filter::BITSHUFFLE, 0, 0, 0, 0, 0], [0; 6]),
    ];
    if ts > 1 {
        candidates.push(([filter::SHUFFLE, filter::BYTEDELTA, 0, 0, 0, 0], [0, ts_meta, 0, 0, 0, 0]));
    }
    if nblocks > 1 {
        candidates.push(([filter::DELTA, filter::SHUFFLE, 0, 0, 0, 0], [0; 6]));
    }
    candidates
}

fn eval_candidates_over_plans(
    plans: &[SlabPlan],
    data: &[u8],
    dtype: DType,
    compressor: Compressor,
    clevel: u8,
    candidates: &[([u8; 6], [u8; 6])],
) -> Result<Vec<u64>> {
    let results: Vec<Result<u64>> = std::thread::scope(|s| {
        let handles: Vec<_> = candidates
            .iter()
            .map(|&(f, fm)| {
                s.spawn(move || {
                    let mut total = 0u64;
                    for plan in plans {
                        total = total.saturating_add(trial_cbytes(plan, data, dtype, compressor, clevel, f, fm, 1)?);
                    }
                    Ok(total)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap_or_else(|p| std::panic::resume_unwind(p))).collect()
    });
    results.into_iter().collect()
}

fn pick_optimal(candidates: &[([u8; 6], [u8; 6])], sizes: &[u64]) -> Result<OptimalFilter> {
    let (plain_cbytes, shuf_cbytes) = (sizes[0], sizes[1]);
    let nnunet_filter = if shuf_cbytes < plain_cbytes { filter::SHUFFLE } else { filter::NOFILTER };
    let baseline_idx = if shuf_cbytes < plain_cbytes { 1 } else { 0 };
    let baseline_cbytes = sizes[baseline_idx];
    // Variance-guarded selection: non-baseline filters (BITSHUFFLE, SHUFFLE+BYTEDELTA)
    // must beat the `{NOFILTER, SHUFFLE}` baseline by at least 1.5% on the stratified
    // sample, and DELTA (which adds a block-0 read dependency on random crops) must
    // beat the best non-delta pipeline by at least 2%.
    let mut best_non_delta = baseline_idx;
    for (i, (&(f, _), &sz)) in candidates.iter().zip(sizes).enumerate().skip(2) {
        if !f.contains(&filter::DELTA)
            && sz.saturating_mul(1000) < baseline_cbytes.saturating_mul(985)
            && sz < sizes[best_non_delta]
        {
            best_non_delta = i;
        }
    }
    let mut best_idx = best_non_delta;
    for (i, (&(f, _), &sz)) in candidates.iter().zip(sizes).enumerate() {
        if f.contains(&filter::DELTA) && sz.saturating_mul(100) < sizes[best_idx].saturating_mul(98) {
            best_idx = i;
        }
    }
    let (filters, filters_meta) = candidates[best_idx];
    Ok(OptimalFilter { filters, filters_meta, trial_cbytes: sizes[best_idx], baseline_cbytes, nnunet_filter })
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
