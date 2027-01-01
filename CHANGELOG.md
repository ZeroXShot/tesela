# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Security

- Fixed a 32-byte → 32 GiB OOM bomb in `chunk::decode_chunk` by validating `checked_table_end() <= cbytes` before allocating the block-offset table.
- Enforced strict upper bounds on frame headers (`MAX_HEADER_LEN` = 16 MiB), trailers (`MAX_TRAILER_LEN` = 16 MiB), and compressed chunk indexes (`MAX_INDEX_CBYTES` = 64 MiB), validated `nchunks <= MAX_CHUNKS` before tail allocation, and rejected metalayer offsets aliasing inside the fixed frame header.
- Fixed an `.npy` OOM bomb in `tesela-cli` by verifying declared payload size fits in the file before allocation; made `.npy` export atomic via temp-file-and-rename.
- Fixed a potential panic on invalid `splitmode` (`0` or `> 4`) in `frame::build_header`, enforced exact `cbytes` on special zero/NaN/uninit chunks, checked `i64`/`i32` casts in `B2ndMeta::encode`, added overflow-safe `Array::checked_len()` / `checked_nbytes()`, validated `bbox` bounds in Python `crop_and_pad`, and removed the non-atomic pre-delete in `tesela.nnunet._save_seg`.
- Replaced predictable temporary filenames with randomized `create_new` retry loops, pre-validated writes before creating temp files, and added `Durability::SyncedDir` for explicit parent-directory `fsync`.
- Added adversarial regression suite (`crates/tesela/tests/security.rs`).

### Added

- Full safe-Rust `BITSHUFFLE` and `DELTA` filter pipelines (read and write, including partial-crop `dref` handling and byte-exact parity with `python-blosc2`).
- Constant-memory (`O(1 chunk)` RAM) streaming writers: `StreamWriter` / `FileStreamWriter` in Rust and `tesela.Writer` context manager in Python (byte-identical to full-array writes; cuts 256 MiB volume write `VmHWM` by ~76%).
- Opt-in `special_values` writing (`write_to_configured` / `write_file_configured` / `tesela.write(..., special_values=True)`) collapsing constant non-zero and all-NaN chunks into standard Blosc2 `Special::Value` and `Special::Nan` chunks.
- Stratified, non-empty multi-chunk `select_optimal_filter` (evaluating `NOFILTER`, `SHUFFLE`, `BITSHUFFLE`, `SHUFFLE+BYTEDELTA`, `DELTA+SHUFFLE` with variance-guarded thresholds; reduces real MSD medical segmentation storage by ~34% with 0 image regressions and 100% `python-blosc2` compatibility).
- Zero-copy `Array.crop_and_pad_into` (targeting preallocated NumPy arrays or pinned PyTorch tensor views), `Array.crop_and_pad_batch`, `Array::read_boxes`, and multi-threaded `Array::verify_with_threads` / `Array.verify(threads=...)`.
- CLI subcommands `repack` (streaming `O(1 chunk)` RAM with `--filter optimal`, `--special-values`, `--verify`), `crop`, and `diff`, plus `--json` output on `info`/`verify` and `--threads` on `verify`.
- Reusable `lz4::HcEncoder` and `lz4::FastEncoder` contexts with `lz4::compress_bound` (`notLimited` fast path) and 16-byte shuffle specialization (`complex128` / `|V16`).

### Performance

- Faster file opens (-27% in-memory Criterion, +6% warm MSD) via skipping `ends` on mmap/memory sources, linear $O(N)$ `compute_chunk_ends`, zero-copy tail borrowing, and scratch reuse.
- Faster region and whole-array reads (+9.8% geomean on real nnU-Net `DataLoader`, beating `python-blosc2` on 8/8 MSD configurations; -4.2% `crop-padded`, -3.9% `read-all/1`, -5.0% `read-all/4`) via `[first..end)` range unshuffling, selective fused unshuffle, band-hoisted `BoxCopy`, precomputed geometry strides, disjoint padding slabs, fork-safe `CTX_POOL` scratch reuse, and zero-alloc Python pad encoding.
- Faster parallel writes (-6.0% Criterion `case/write/4`, -1.9% `case/write/1`) and **-25.4% lower peak added RAM** across all 8 real MSD `save_case` configurations (up to -40.6% on Spleen 3D: 6.5 MiB vs 135 MiB for `python-blosc2`) via reusable `HcEncoder`/`FastEncoder` (`notLimited`), zero-copy `select_filter` block gathering, right-sized `BufWriter`, adaptive lookahead window, and lazy filter scratch buffers.
- Faster `unshuffle/8` (-6.0%) and `lz4-decompress/shuffle4` (-1.5%) with zero kernel regressions.

### Changed

- Chunk index encoding now uses `[SHUFFLE, BYTEDELTA]` over LZ4 for more compact monotonic offset tables (100% standard Blosc2, decoded by `python-blosc2`).
- The crate packages and the Python wheel and sdist include `LICENSE` and `NOTICE`. `NOTICE` reproduces the
  licences of LZ4 and Zstandard, which are compiled into the binaries, and nnU-Net's copyright for the two
  functions ported from it.
- The documentation says which python-blosc2 releases write byte-identical blocks: fast-LZ4 blocks differ from
  those of releases up to 4.15.0, which bundle LZ4 1.10.0; LZ4HC and Zstandard blocks do not.

## [0.1.0] - 2026-12-15

First release.

### Added

- `tesela` crate: reads B2ND arrays in Blosc2 contiguous frames (frame versions 1 to 3, chunk versions 1 to 6;
  LZ4, LZ4HC, Zstandard, BloscLZ; byte shuffle and bytedelta; special chunks), whole or by box, with optional
  padding and in parallel; writes them with LZ4, LZ4HC or Zstandard: the same compressed blocks as
  python-blosc2, compressed block by block on any number of threads and streamed to the file with memory that
  does not grow with the array, deterministically and atomically, flushed to disk unless asked not to
  (`write_file_with`, `Durability`).
- `tesela-codec` crate: vendored LZ4 1.11.1, Zstandard, BloscLZ decoding, shuffle and bytedelta kernels.
- `tesela` command-line tool: `info`, `verify`, `export` and `import` (NumPy `.npy`).
- `tesela` Python package: `Array` (NumPy indexing, `read_into`, `crop_and_pad`), `write`, and
  `tesela.nnunet`, which switches nnU-Net v2 (2.8 and 2.9) over to Tesela for reading, cropping and writing
  its preprocessed data.
- Reference files written by python-blosc2, fuzz targets, benchmarks (`benches/`, `bench/`) and the evaluation
  in `docs/evaluation.md`.
