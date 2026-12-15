//! `tesela`: inspect, verify, import and export Blosc2 B2ND arrays.

mod npy;

use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand, ValueEnum};
use tesela::nnunet::{self, ParamLimits};
use tesela::{Array, ChunkKind, Compressor, WriteOptions};

#[derive(Parser)]
#[command(name = "tesela", version, about = "Inspect, verify, import and export Blosc2 B2ND arrays (.b2nd)")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Show the geometry, codec and chunk layout of .b2nd files.
    Info { files: Vec<PathBuf> },
    /// Decode every chunk of .b2nd files and report failures.
    Verify {
        files: Vec<PathBuf>,
        /// Compare the decoded array with this .npy file (one input file only).
        #[arg(long, value_name = "NPY")]
        against: Option<PathBuf>,
    },
    /// Write the array of a .b2nd file to a .npy file.
    Export {
        input: PathBuf,
        output: PathBuf,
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
        /// Filter: none, shuffle, or auto (nnU-Net's trial of both).
        #[arg(long, value_enum, default_value_t = FilterChoice::Auto)]
        filter: FilterChoice,
        /// Compression threads (0: one per CPU).
        #[arg(long, default_value_t = 4)]
        threads: usize,
    },
}

#[derive(Clone, Copy, ValueEnum)]
enum Codec {
    Lz4,
    Lz4hc,
    Zstd,
}

#[derive(Clone, Copy, ValueEnum)]
enum FilterChoice {
    None,
    Shuffle,
    Auto,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let mut out = io::stdout().lock();
    match cli.command {
        Command::Info { files } => {
            for f in &files {
                info(&mut out, f).with_context(|| format!("{}", f.display()))?;
            }
        }
        Command::Verify { files, against } => {
            if against.is_some() && files.len() != 1 {
                bail!("--against needs exactly one input file");
            }
            let mut failed = 0;
            for f in &files {
                match verify(f, against.as_deref()) {
                    Ok(msg) => writeln!(out, "ok    {}  {msg}", f.display())?,
                    Err(e) => {
                        failed += 1;
                        writeln!(out, "FAIL  {}  {e:#}", f.display())?;
                    }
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
        Command::Import { input, output, chunks, blocks, patch, codec, clevel, filter, threads } => {
            let arr = npy::read(&input)?;
            let (chunks, blocks) =
                if !patch.is_empty() {
                    let shape: [u64; 4] =
                        arr.shape.iter().map(|&s| s as u64).collect::<Vec<_>>().try_into().map_err(|_| {
                            anyhow::anyhow!("--patch needs a 4-D array (c, x, y, z), got {:?}", arr.shape)
                        })?;
                    let limits = ParamLimits { bytes_per_pixel: arr.dtype.size() as u64, ..ParamLimits::default() };
                    let (b, c) = nnunet::comp_blosc2_params(shape, &patch, &limits)?;
                    (c.map(|v| v as usize).to_vec(), b.map(|v| v as usize).to_vec())
                } else if chunks.is_empty() {
                    bail!("give --chunks and --blocks, or --patch");
                } else {
                    (chunks, blocks)
                };
            let compressor = match codec {
                Codec::Lz4 => Compressor::Lz4,
                Codec::Lz4hc => Compressor::Lz4hc,
                Codec::Zstd => Compressor::Zstd,
            };
            let filter_id = match filter {
                FilterChoice::None => 0,
                FilterChoice::Shuffle => 1,
                FilterChoice::Auto => {
                    nnunet::select_filter(&arr.data, &arr.shape, arr.dtype, &blocks, &chunks, compressor, clevel)
                        .unwrap_or(0)
                }
            };
            let mut opts = WriteOptions::nnunet(&chunks, &blocks, filter_id);
            opts.compressor = compressor;
            opts.clevel = clevel;
            opts.threads = threads;
            let t = Instant::now();
            let stats = tesela::write_file(&output, &arr.data, &arr.shape, arr.dtype, &opts)?;
            writeln!(
                out,
                "{} -> {}: chunks {chunks:?} blocks {blocks:?} filter {} ratio {:.2} in {:.1} ms",
                input.display(),
                output.display(),
                if filter_id == 1 { "shuffle" } else { "none" },
                arr.data.len() as f64 / stats.frame_len.max(1) as f64,
                t.elapsed().as_secs_f64() * 1e3
            )?;
        }
    }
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
    let codec = match h.compcode {
        0 => "blosclz",
        1 => "lz4",
        2 => "lz4hc",
        4 => "zlib",
        5 => "zstd",
        _ => "other",
    };
    writeln!(out, "{}", path.display())?;
    writeln!(out, "  shape      {:?}  {}", a.shape(), a.dtype())?;
    writeln!(out, "  chunks     {:?}", a.chunks())?;
    writeln!(out, "  blocks     {:?}", a.blocks())?;
    writeln!(out, "  codec      {codec} clevel {}  filters {:?}  splitmode {}", h.clevel, h.filters, h.splitmode)?;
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

fn verify(path: &Path, against: Option<&Path>) -> Result<String> {
    let a = Array::open(path)?;
    let counts = a.verify()?;
    let mut msg = format!("{} chunks ({} special)", a.nchunks(), counts.special);
    if let Some(npy_path) = against {
        let n = npy::read(npy_path)?;
        if n.shape != a.shape() || n.dtype != a.dtype() {
            bail!("{:?} {} in the .npy, {:?} {} in the .b2nd", n.shape, n.dtype, a.shape(), a.dtype());
        }
        let data = a.read_all(0)?;
        if let Some(i) = data.iter().zip(&n.data).position(|(x, y)| x != y) {
            bail!("first difference at byte {i}");
        }
        msg.push_str(", bit-identical to the .npy");
    }
    Ok(msg)
}
