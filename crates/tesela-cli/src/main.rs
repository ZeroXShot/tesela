//! `tesela`: inspect, verify, import, export, crop, repack and diff Blosc2 B2ND arrays.

mod npy;

use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand, ValueEnum};
use tesela::chunk::filter;
use tesela::nnunet::{self, ParamLimits};
use tesela::{Array, ChunkKind, Compressor, Durability, FileStreamWriter, SplitMode, WriteOptions};

#[derive(Parser)]
#[command(
    name = "tesela",
    version,
    about = "Inspect, verify, import, export, crop, repack and diff Blosc2 B2ND arrays (.b2nd)"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Show the geometry, codec and chunk layout of .b2nd files.
    Info {
        files: Vec<PathBuf>,
        /// Emit machine-readable JSON (one JSON object per file, or an array when multiple).
        #[arg(long)]
        json: bool,
    },
    /// Decode every chunk of .b2nd files and report failures.
    Verify {
        files: Vec<PathBuf>,
        /// Compare the decoded array with this .npy file (one input file only).
        #[arg(long, value_name = "NPY")]
        against: Option<PathBuf>,
        /// Decoding threads (0: one per CPU).
        #[arg(long, default_value_t = 0)]
        threads: usize,
        /// Emit machine-readable JSON output.
        #[arg(long)]
        json: bool,
    },
    /// Write the array of a .b2nd file to a .npy file.
    Export {
        input: PathBuf,
        output: PathBuf,
        /// Decoding threads (0: one per CPU).
        #[arg(long, default_value_t = 0)]
        threads: usize,
    },
    /// Extract an N-D sub-box [lo, hi) from a .b2nd file to a .npy file without
    /// decoding untouched blocks.
    Crop {
        input: PathBuf,
        output: PathBuf,
        /// Inclusive lower bounds per axis, e.g. 0,10,20,30.
        #[arg(long, value_delimiter = ',')]
        lo: Vec<usize>,
        /// Exclusive upper bounds per axis, e.g. 1,74,148,158.
        #[arg(long, value_delimiter = ',')]
        hi: Vec<usize>,
        /// Decoding threads (0: one per CPU).
        #[arg(long, default_value_t = 0)]
        threads: usize,
    },
    /// Store a .npy array as a .b2nd file.
    Import {
        input: PathBuf,
        output: PathBuf,
        /// Chunk shape, e.g. 1,48,128,128.
        #[arg(long, value_delimiter = ',', requires = "blocks")]
        chunks: Vec<usize>,
        /// Block shape, e.g. 1,16,64,64.
        #[arg(long, value_delimiter = ',', requires = "chunks")]
        blocks: Vec<usize>,
        /// Choose chunks and blocks as nnU-Net does for this patch size
        /// (2 or 3 values; the array must be 4-D: c, x, y, z).
        #[arg(long, value_delimiter = ',', conflicts_with_all = ["chunks", "blocks"])]
        patch: Vec<u64>,
        /// Codec.
        #[arg(long, value_enum, default_value_t = Codec::Lz4hc)]
        codec: Codec,
        /// Compression level (0-9).
        #[arg(long, default_value_t = 5)]
        clevel: u8,
        /// Filter: none, shuffle, bitshuffle, bytedelta, delta, auto (nnU-Net), or optimal.
        #[arg(long, value_enum, default_value_t = FilterChoice::Auto)]
        filter: FilterChoice,
        /// Collapse constant non-zero and all-NaN chunks into standard Blosc2 special chunks.
        #[arg(long)]
        special_values: bool,
        /// Compression threads (0: one per CPU).
        #[arg(long, default_value_t = 4)]
        threads: usize,
    },
    /// Streamingly recompress and/or rechunk a .b2nd file in O(1 chunk) memory.
    Repack {
        input: PathBuf,
        output: PathBuf,
        /// New chunk shape (defaults to input chunks).
        #[arg(long, value_delimiter = ',', requires = "blocks")]
        chunks: Vec<usize>,
        /// New block shape (defaults to input blocks).
        #[arg(long, value_delimiter = ',', requires = "chunks")]
        blocks: Vec<usize>,
        /// Recompute chunks/blocks for this nnU-Net patch size (4-D arrays).
        #[arg(long, value_delimiter = ',', conflicts_with_all = ["chunks", "blocks"])]
        patch: Vec<u64>,
        /// Target codec (defaults to input codec if writable, else lz4hc).
        #[arg(long, value_enum)]
        codec: Option<Codec>,
        /// Target compression level (0-9; defaults to input clevel).
        #[arg(long)]
        clevel: Option<u8>,
        /// Target filter pipeline (default: optimal).
        #[arg(long, value_enum, default_value_t = RepackFilter::Optimal)]
        filter: RepackFilter,
        /// Collapse constant non-zero and all-NaN chunks into special chunks.
        #[arg(long)]
        special_values: bool,
        /// Threads (0: one per CPU).
        #[arg(long, default_value_t = 0)]
        threads: usize,
        /// Verify bit-exact equality between input and repacked output after writing.
        #[arg(long)]
        verify: bool,
    },
    /// Compare two .b2nd files (or a .b2nd file and a .npy file) for exact equality.
    Diff {
        a: PathBuf,
        b: PathBuf,
        /// Decoding threads (0: one per CPU).
        #[arg(long, default_value_t = 0)]
        threads: usize,
    },
}

#[derive(Clone, Copy, ValueEnum)]
enum Codec {
    Lz4,
    Lz4hc,
    Zstd,
}

impl Codec {
    fn to_compressor(self) -> Compressor {
        match self {
            Self::Lz4 => Compressor::Lz4,
            Self::Lz4hc => Compressor::Lz4hc,
            Self::Zstd => Compressor::Zstd,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum FilterChoice {
    None,
    Shuffle,
    Bitshuffle,
    Bytedelta,
    Delta,
    Auto,
    Optimal,
}

#[derive(Clone, Copy, ValueEnum)]
enum RepackFilter {
    Keep,
    None,
    Shuffle,
    Bitshuffle,
    Bytedelta,
    Delta,
    Auto,
    Optimal,
}

fn filter_name(filters: [u8; 6]) -> String {
    let names: Vec<&str> = filters
        .iter()
        .filter_map(|&f| match f {
            0 => None,
            1 => Some("shuffle"),
            2 => Some("bitshuffle"),
            3 => Some("delta"),
            4 => Some("trunc_prec"),
            35 => Some("bytedelta"),
            _ => Some("other"),
        })
        .collect();
    if names.is_empty() { "none".to_owned() } else { names.join("+") }
}

fn codec_name(code: u8) -> &'static str {
    match code {
        0 => "blosclz",
        1 => "lz4",
        2 => "lz4hc",
        4 => "zlib",
        5 => "zstd",
        _ => "other",
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let mut out = io::stdout().lock();
    match cli.command {
        Command::Info { files, json } => {
            if json {
                if files.len() > 1 {
                    writeln!(out, "[")?;
                }
                for (idx, f) in files.iter().enumerate() {
                    let obj = info_json(f).with_context(|| format!("{}", f.display()))?;
                    let comma = if files.len() > 1 && idx + 1 < files.len() { "," } else { "" };
                    writeln!(out, "{obj}{comma}")?;
                }
                if files.len() > 1 {
                    writeln!(out, "]")?;
                }
            } else {
                for f in &files {
                    info(&mut out, f).with_context(|| format!("{}", f.display()))?;
                }
            }
        }
        Command::Verify { files, against, threads, json } => {
            if against.is_some() && files.len() != 1 {
                bail!("--against needs exactly one input file");
            }
            let mut failed = 0;
            let mut json_rows = Vec::new();
            for f in &files {
                match verify(f, against.as_deref(), threads) {
                    Ok((counts, msg)) => {
                        if json {
                            json_rows.push(format!(
                                "{{\"path\":{},\"ok\":true,\"compressed\":{},\"memcpyed\":{},\"special\":{},\"detail\":{}}}",
                                json_escape(&f.display().to_string()),
                                counts.compressed,
                                counts.memcpyed,
                                counts.special,
                                json_escape(&msg),
                            ));
                        } else {
                            writeln!(out, "ok    {}  {msg}", f.display())?;
                        }
                    }
                    Err(e) => {
                        failed += 1;
                        if json {
                            json_rows.push(format!(
                                "{{\"path\":{},\"ok\":false,\"error\":{}}}",
                                json_escape(&f.display().to_string()),
                                json_escape(&format!("{e:#}")),
                            ));
                        } else {
                            writeln!(out, "FAIL  {}  {e:#}", f.display())?;
                        }
                    }
                }
            }
            if json {
                if json_rows.len() == 1 {
                    writeln!(out, "{}", json_rows[0])?;
                } else {
                    writeln!(out, "[{}]", json_rows.join(","))?;
                }
            }
            if failed > 0 {
                bail!("{failed} of {} files failed", files.len());
            }
        }
        Command::Export { input, output, threads } => {
            let a = Array::open(&input).with_context(|| format!("{}", input.display()))?;
            let t = Instant::now();
            let data = a.read_all(threads)?;
            let dt = t.elapsed();
            npy::write(&output, a.dtype(), a.shape(), &data)?;
            writeln!(
                out,
                "{} -> {}: {:?} {} in {:.1} ms",
                input.display(),
                output.display(),
                a.shape(),
                a.dtype(),
                dt.as_secs_f64() * 1e3
            )?;
        }
        Command::Crop { input, output, lo, hi, threads } => {
            let a = Array::open(&input).with_context(|| format!("{}", input.display()))?;
            if lo.len() != a.ndim() || hi.len() != a.ndim() {
                bail!("--lo ({}) and --hi ({}) must match array ndim ({})", lo.len(), hi.len(), a.ndim());
            }
            let crop_shape: Vec<usize> = lo.iter().zip(&hi).map(|(&a, &b)| b.saturating_sub(a)).collect();
            let t = Instant::now();
            let data = a.read_box(&lo, &hi, threads)?;
            let dt = t.elapsed();
            npy::write(&output, a.dtype(), &crop_shape, &data)?;
            writeln!(
                out,
                "{} [{lo:?}..{hi:?}] -> {}: {crop_shape:?} {} in {:.1} ms",
                input.display(),
                output.display(),
                a.dtype(),
                dt.as_secs_f64() * 1e3
            )?;
        }
        Command::Import { input, output, chunks, blocks, patch, codec, clevel, filter, special_values, threads } => {
            let arr = npy::read(&input)?;
            let (chunks, blocks) = resolve_shapes(&arr.shape, arr.dtype.size(), chunks, blocks, &patch)?;
            let compressor = codec.to_compressor();
            let (filters, filters_meta) =
                resolve_import_filter(filter, &arr.data, &arr.shape, arr.dtype, &blocks, &chunks, compressor, clevel)?;
            let opts = WriteOptions {
                chunks: chunks.clone(),
                blocks: blocks.clone(),
                compressor,
                clevel,
                filters,
                filters_meta,
                split: SplitMode::Auto,
                threads,
            };
            let t = Instant::now();
            let stats = tesela::write_file_configured(
                &output,
                &arr.data,
                &arr.shape,
                arr.dtype,
                &opts,
                Durability::Synced,
                special_values,
            )?;
            writeln!(
                out,
                "{} -> {}: chunks {chunks:?} blocks {blocks:?} filter {} ratio {:.2}x in {:.1} ms",
                input.display(),
                output.display(),
                filter_name(filters),
                arr.data.len() as f64 / stats.frame_len.max(1) as f64,
                t.elapsed().as_secs_f64() * 1e3
            )?;
        }
        Command::Repack {
            input,
            output,
            chunks,
            blocks,
            patch,
            codec,
            clevel,
            filter,
            special_values,
            threads,
            verify,
        } => {
            repack(
                &mut out,
                &input,
                &output,
                chunks,
                blocks,
                &patch,
                codec,
                clevel,
                filter,
                special_values,
                threads,
                verify,
            )?;
        }
        Command::Diff { a, b, threads } => {
            diff(&mut out, &a, &b, threads)?;
        }
    }
    Ok(())
}

fn resolve_shapes(
    shape: &[usize],
    itemsize: usize,
    chunks: Vec<usize>,
    blocks: Vec<usize>,
    patch: &[u64],
) -> Result<(Vec<usize>, Vec<usize>)> {
    if !patch.is_empty() {
        let shape4: [u64; 4] = shape
            .iter()
            .map(|&s| s as u64)
            .collect::<Vec<_>>()
            .try_into()
            .map_err(|_| anyhow::anyhow!("--patch needs a 4-D array (c, x, y, z), got {shape:?}"))?;
        let limits = ParamLimits { bytes_per_pixel: itemsize as u64, ..ParamLimits::default() };
        let (b, c) = nnunet::comp_blosc2_params(shape4, patch, &limits)?;
        Ok((c.map(|v| v as usize).to_vec(), b.map(|v| v as usize).to_vec()))
    } else if chunks.is_empty() {
        bail!("give --chunks and --blocks, or --patch");
    } else {
        Ok((chunks, blocks))
    }
}

#[allow(clippy::too_many_arguments)]
fn resolve_import_filter(
    choice: FilterChoice,
    data: &[u8],
    shape: &[usize],
    dtype: tesela::DType,
    blocks: &[usize],
    chunks: &[usize],
    compressor: Compressor,
    clevel: u8,
) -> Result<([u8; 6], [u8; 6])> {
    let ts_meta = u8::try_from(dtype.size()).unwrap_or(0);
    Ok(match choice {
        FilterChoice::None => ([0; 6], [0; 6]),
        FilterChoice::Shuffle => ([filter::SHUFFLE, 0, 0, 0, 0, 0], [0; 6]),
        FilterChoice::Bitshuffle => ([filter::BITSHUFFLE, 0, 0, 0, 0, 0], [0; 6]),
        FilterChoice::Bytedelta => {
            if dtype.size() == 1 {
                ([0; 6], [0; 6])
            } else {
                ([filter::SHUFFLE, filter::BYTEDELTA, 0, 0, 0, 0], [0, ts_meta, 0, 0, 0, 0])
            }
        }
        FilterChoice::Delta => ([filter::DELTA, filter::SHUFFLE, 0, 0, 0, 0], [0; 6]),
        FilterChoice::Auto => {
            let f = nnunet::select_filter(data, shape, dtype, blocks, chunks, compressor, clevel).unwrap_or(0);
            ([f, 0, 0, 0, 0, 0], [0; 6])
        }
        FilterChoice::Optimal => {
            let best = nnunet::select_optimal_filter(data, shape, dtype, blocks, chunks, compressor, clevel)?;
            (best.filters, best.filters_meta)
        }
    })
}

#[allow(clippy::too_many_arguments)]
fn repack(
    out: &mut impl Write,
    input: &Path,
    output: &Path,
    chunks: Vec<usize>,
    blocks: Vec<usize>,
    patch: &[u64],
    codec: Option<Codec>,
    clevel: Option<u8>,
    filter_choice: RepackFilter,
    special_values: bool,
    threads: usize,
    verify_after: bool,
) -> Result<()> {
    let src = Array::open(input).with_context(|| format!("{}", input.display()))?;
    let h = src.frame();
    let (new_chunks, new_blocks) = if !patch.is_empty() || !chunks.is_empty() {
        resolve_shapes(src.shape(), src.dtype().size(), chunks, blocks, patch)?
    } else {
        (src.chunks().to_vec(), src.blocks().to_vec())
    };
    let compressor = match codec {
        Some(c) => c.to_compressor(),
        None => Compressor::from_code(h.compcode).unwrap_or(Compressor::Lz4hc),
    };
    let clevel = clevel.unwrap_or(h.clevel);
    let ts_meta = u8::try_from(src.dtype().size()).unwrap_or(0);
    // Select filter on the central slab only (O(1 chunk) memory — never loads the full array!).
    let (filters, filters_meta) = match filter_choice {
        RepackFilter::Keep => (h.filters, h.filters_meta),
        RepackFilter::None => ([0; 6], [0; 6]),
        RepackFilter::Shuffle => ([filter::SHUFFLE, 0, 0, 0, 0, 0], [0; 6]),
        RepackFilter::Bitshuffle => ([filter::BITSHUFFLE, 0, 0, 0, 0, 0], [0; 6]),
        RepackFilter::Bytedelta => {
            if src.dtype().size() == 1 {
                ([0; 6], [0; 6])
            } else {
                ([filter::SHUFFLE, filter::BYTEDELTA, 0, 0, 0, 0], [0, ts_meta, 0, 0, 0, 0])
            }
        }
        RepackFilter::Delta => ([filter::DELTA, filter::SHUFFLE, 0, 0, 0, 0], [0; 6]),
        RepackFilter::Auto => {
            let mut slab_lo = Vec::with_capacity(src.ndim());
            let mut slab_hi = Vec::with_capacity(src.ndim());
            let mut slab_shape = Vec::with_capacity(src.ndim());
            let mut slab_blocks = Vec::with_capacity(src.ndim());
            for d in 0..src.ndim() {
                let s = new_chunks[d].min(src.shape()[d]);
                let lo = (src.shape()[d] - s) / 2;
                slab_lo.push(lo);
                slab_hi.push(lo + s);
                slab_shape.push(s);
                slab_blocks.push(new_blocks[d].min(s).max(1));
            }
            let slab = src.read_box(&slab_lo, &slab_hi, threads)?;
            let f =
                nnunet::select_filter(&slab, &slab_shape, src.dtype(), &slab_blocks, &slab_shape, compressor, clevel)
                    .unwrap_or(0);
            ([f, 0, 0, 0, 0, 0], [0; 6])
        }
        RepackFilter::Optimal => select_repack_filter(&src, &new_chunks, &new_blocks, compressor, clevel, threads)?,
    };
    let opts = WriteOptions {
        chunks: new_chunks,
        blocks: new_blocks,
        compressor,
        clevel,
        filters,
        filters_meta,
        split: SplitMode::Auto,
        threads,
    };
    let t = Instant::now();
    let mut writer = FileStreamWriter::create(output, src.shape(), src.dtype(), &opts, Durability::Synced)?
        .with_special_values(special_values);
    let mut chunk_buf = Vec::new();
    let n = src.ndim();
    let zeros = vec![0usize; n];
    for ci in 0..writer.nchunks() {
        let (lo, hi) = writer.chunk_box(ci).context("invalid chunk box")?;
        let cshape: Vec<usize> = lo.iter().zip(&hi).map(|(&a, &b)| b - a).collect();
        let cbytes: usize = cshape.iter().product::<usize>() * src.dtype().size();
        chunk_buf.resize(cbytes, 0);
        src.read_box_into(&lo, &hi, &mut chunk_buf, &cshape, &zeros, threads)?;
        writer.write_chunk(&chunk_buf)?;
    }
    let stats = writer.finish()?;
    let dt = t.elapsed();
    if verify_after {
        let dst = Array::open(output)?;
        dst.verify_with_threads(threads)?;
        let mut a_buf = Vec::new();
        let mut b_buf = Vec::new();
        compare_arrays_streaming(&src, &dst, threads, &mut a_buf, &mut b_buf)?;
    }
    let old_len = h.frame_len;
    let pct = (1.0 - stats.frame_len as f64 / old_len.max(1) as f64) * 100.0;
    writeln!(
        out,
        "{} -> {}: {} bytes -> {} bytes ({pct:+.1}%)  filter {}  ratio {:.2}x in {:.1} ms",
        input.display(),
        output.display(),
        old_len,
        stats.frame_len,
        filter_name(filters),
        src.nbytes() as f64 / stats.frame_len.max(1) as f64,
        dt.as_secs_f64() * 1e3
    )?;
    Ok(())
}

/// Selects the optimal Blosc2 filter pipeline over up to 3 evenly spaced
/// grid-aligned target chunks (strictly O(1 chunk) memory), eliminating
/// misaligned boundary-slab bias.
fn select_repack_filter(
    src: &Array,
    new_chunks: &[usize],
    new_blocks: &[usize],
    compressor: Compressor,
    clevel: u8,
    threads: usize,
) -> Result<([u8; 6], [u8; 6])> {
    let n = src.ndim();
    let shape = src.shape();
    let grid: Vec<usize> = (0..n).map(|d| shape[d].div_ceil(new_chunks[d])).collect();
    let total_chunks: usize = grid.iter().product();
    if total_chunks == 0 {
        return Ok(([0; 6], [0; 6]));
    }
    let sample_indices: Vec<usize> = if total_chunks <= 4 {
        (0..total_chunks).collect()
    } else {
        vec![total_chunks / 8, (3 * total_chunks) / 8, (5 * total_chunks) / 8, (7 * total_chunks) / 8]
    };
    let mut strides = vec![1usize; n];
    for d in (0..n).rev() {
        if d + 1 < n {
            strides[d] = strides[d + 1] * grid[d + 1];
        }
    }
    let mut totals: Vec<([u8; 6], [u8; 6], u64)> = Vec::new();
    let mut buf = Vec::new();
    let zeros = vec![0usize; n];
    for ci in sample_indices {
        let mut rc = ci;
        let mut lo = Vec::with_capacity(n);
        let mut hi = Vec::with_capacity(n);
        let mut cshape = Vec::with_capacity(n);
        let mut cblocks = Vec::with_capacity(n);
        for d in 0..n {
            let origin = (rc / strides[d]) * new_chunks[d];
            rc %= strides[d];
            let s = new_chunks[d].min(shape[d] - origin);
            lo.push(origin);
            hi.push(origin + s);
            cshape.push(s);
            cblocks.push(new_blocks[d].min(s).max(1));
        }
        let len: usize = cshape.iter().product::<usize>() * src.dtype().size();
        buf.resize(len, 0);
        src.read_box_into(&lo, &hi, &mut buf, &cshape, &zeros, threads)?;
        let res = nnunet::trial_filter_candidates(&buf, &cshape, src.dtype(), &cblocks, &cshape, compressor, clevel)?;
        if totals.is_empty() {
            totals = res;
        } else {
            for (t, (_, _, sz)) in totals.iter_mut().zip(res) {
                t.2 = t.2.saturating_add(sz);
            }
        }
    }
    // Match `select_optimal_filter`: non-baseline filters must beat {NOFILTER, SHUFFLE}
    // by >= 1.5%, and DELTA must beat the best non-delta pipeline by >= 2%.
    let baseline_idx = if totals.len() >= 2 && totals[1].2 < totals[0].2 { 1 } else { 0 };
    let baseline_sz = totals[baseline_idx].2;
    let mut best_non_delta = baseline_idx;
    for (i, &(f, _, sz)) in totals.iter().enumerate().skip(2) {
        if !f.contains(&filter::DELTA)
            && sz.saturating_mul(1000) < baseline_sz.saturating_mul(985)
            && sz < totals[best_non_delta].2
        {
            best_non_delta = i;
        }
    }
    let mut best_idx = best_non_delta;
    for (i, &(f, _, sz)) in totals.iter().enumerate() {
        if f.contains(&filter::DELTA) && sz.saturating_mul(100) < totals[best_idx].2.saturating_mul(98) {
            best_idx = i;
        }
    }
    Ok((totals[best_idx].0, totals[best_idx].1))
}

fn compare_arrays_streaming(
    a: &Array,
    b: &Array,
    threads: usize,
    buf_a: &mut Vec<u8>,
    buf_b: &mut Vec<u8>,
) -> Result<()> {
    if a.shape() != b.shape() || a.dtype() != b.dtype() {
        bail!("shape/dtype mismatch: {:?} {} vs {:?} {}", a.shape(), a.dtype(), b.shape(), b.dtype());
    }
    let n = a.ndim();
    let shape = a.shape();
    let chunks = a.chunks();
    let ts = a.dtype().size();
    let grid: Vec<usize> = (0..n).map(|d| shape[d].div_ceil(chunks[d])).collect();
    let mut idx = vec![0usize; n];
    let zeros = vec![0usize; n];
    if shape.contains(&0) {
        return Ok(());
    }
    loop {
        let lo: Vec<usize> = (0..n).map(|d| idx[d] * chunks[d]).collect();
        let hi: Vec<usize> = (0..n).map(|d| (lo[d] + chunks[d]).min(shape[d])).collect();
        let cshape: Vec<usize> = (0..n).map(|d| hi[d] - lo[d]).collect();
        let len: usize = cshape.iter().product::<usize>() * ts;
        buf_a.resize(len, 0);
        buf_b.resize(len, 0);
        a.read_box_into(&lo, &hi, buf_a, &cshape, &zeros, threads)?;
        b.read_box_into(&lo, &hi, buf_b, &cshape, &zeros, threads)?;
        if let Some(pos) = buf_a.iter().zip(buf_b.iter()).position(|(x, y)| x != y) {
            bail!("first difference in chunk box {lo:?}..{hi:?} at byte {pos}");
        }
        let mut d = n;
        while d > 0 {
            d -= 1;
            idx[d] += 1;
            if idx[d] < grid[d] {
                break;
            }
            idx[d] = 0;
            if d == 0 {
                return Ok(());
            }
        }
    }
}

fn diff(out: &mut impl Write, a_path: &Path, b_path: &Path, threads: usize) -> Result<()> {
    let a = Array::open(a_path).with_context(|| format!("{}", a_path.display()))?;
    if b_path.extension().is_some_and(|e| e == "npy") {
        let n = npy::read(b_path)?;
        if a.shape() != n.shape || a.dtype() != n.dtype {
            bail!(
                "{:?} {} in {}, {:?} {} in {}",
                a.shape(),
                a.dtype(),
                a_path.display(),
                n.shape,
                n.dtype,
                b_path.display()
            );
        }
        let data = a.read_all(threads)?;
        if let Some(i) = data.iter().zip(&n.data).position(|(x, y)| x != y) {
            bail!("arrays differ at byte {i} (item {})", i / a.dtype().size());
        }
        writeln!(out, "identical: {:?} {} ({} bytes)", a.shape(), a.dtype(), data.len())?;
        return Ok(());
    }
    let b = Array::open(b_path).with_context(|| format!("{}", b_path.display()))?;
    let mut ba = Vec::new();
    let mut bb = Vec::new();
    compare_arrays_streaming(&a, &b, threads, &mut ba, &mut bb)?;
    let sa = a.frame().frame_len;
    let sb = b.frame().frame_len;
    let delta = (sb as f64 / sa.max(1) as f64 - 1.0) * 100.0;
    writeln!(out, "bit-identical: {:?} {}  size {} vs {} bytes ({delta:+.1}%)", a.shape(), a.dtype(), sa, sb)?;
    Ok(())
}

fn info(out: &mut impl Write, path: &Path) -> Result<()> {
    let a = Array::open(path)?;
    let h = a.frame();
    let mut kinds = [0usize; 3];
    let mut specials = 0;
    for i in 0..a.nchunks() {
        match a.chunk_kind(i)? {
            ChunkKind::Compressed => kinds[0] += 1,
            ChunkKind::Memcpyed => kinds[1] += 1,
            ChunkKind::Special(_) => specials += 1,
        }
    }
    let codec = codec_name(h.compcode);
    writeln!(out, "{}", path.display())?;
    writeln!(out, "  shape      {:?}  {}", a.shape(), a.dtype())?;
    writeln!(out, "  chunks     {:?}", a.chunks())?;
    writeln!(out, "  blocks     {:?}", a.blocks())?;
    writeln!(
        out,
        "  codec      {codec} clevel {}  filters {:?} ({})  splitmode {}",
        h.clevel,
        h.filters,
        filter_name(h.filters),
        h.splitmode
    )?;
    writeln!(
        out,
        "  size       {} bytes stored for {} ({:.2}x)",
        h.frame_len,
        a.nbytes(),
        a.nbytes() as f64 / h.frame_len.max(1) as f64
    )?;
    writeln!(out, "  chunks     {} compressed, {} memcpyed, {} special", kinds[0], kinds[1], specials)?;
    Ok(())
}

fn info_json(path: &Path) -> Result<String> {
    let a = Array::open(path)?;
    let h = a.frame();
    let mut compressed = 0usize;
    let mut memcpyed = 0usize;
    let mut special = 0usize;
    for i in 0..a.nchunks() {
        match a.chunk_kind(i)? {
            ChunkKind::Compressed => compressed += 1,
            ChunkKind::Memcpyed => memcpyed += 1,
            ChunkKind::Special(_) => special += 1,
        }
    }
    let fmt_vec = |v: &[usize]| format!("[{}]", v.iter().map(ToString::to_string).collect::<Vec<_>>().join(","));
    let fmt_u8 = |v: &[u8]| format!("[{}]", v.iter().map(ToString::to_string).collect::<Vec<_>>().join(","));
    Ok(format!(
        "{{\"path\":{},\"shape\":{},\"dtype\":{},\"chunks\":{},\"blocks\":{},\"codec\":{},\"clevel\":{},\"filters\":{},\"filter_name\":{},\"splitmode\":{},\"frame_len\":{},\"cbytes\":{},\"nbytes\":{},\"ratio\":{:.4},\"chunk_counts\":{{\"compressed\":{},\"memcpyed\":{},\"special\":{}}}}}",
        json_escape(&path.display().to_string()),
        fmt_vec(a.shape()),
        json_escape(&a.dtype().to_numpy()),
        fmt_vec(a.chunks()),
        fmt_vec(a.blocks()),
        json_escape(codec_name(h.compcode)),
        h.clevel,
        fmt_u8(&h.filters),
        json_escape(&filter_name(h.filters)),
        h.splitmode,
        h.frame_len,
        h.cbytes,
        a.nbytes(),
        a.nbytes() as f64 / h.frame_len.max(1) as f64,
        compressed,
        memcpyed,
        special,
    ))
}

fn verify(path: &Path, against: Option<&Path>, threads: usize) -> Result<(tesela::ChunkCounts, String)> {
    let a = Array::open(path)?;
    let counts = a.verify_with_threads(threads)?;
    let mut msg = format!("{} chunks ({} special)", a.nchunks(), counts.special);
    if let Some(npy_path) = against {
        let n = npy::read(npy_path)?;
        if n.shape != a.shape() || n.dtype != a.dtype() {
            bail!("{:?} {} in the .npy, {:?} {} in the .b2nd", n.shape, n.dtype, a.shape(), a.dtype());
        }
        let data = a.read_all(threads)?;
        if let Some(i) = data.iter().zip(&n.data).position(|(x, y)| x != y) {
            bail!("first difference at byte {i}");
        }
        msg.push_str(", bit-identical to the .npy");
    }
    Ok((counts, msg))
}
