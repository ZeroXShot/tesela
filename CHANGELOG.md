# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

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
