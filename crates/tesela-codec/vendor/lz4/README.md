# LZ4 1.11.1 (block format only)

`lz4.c`, `lz4.h`, `lz4hc.c`, `lz4hc.h` and `LICENSE` from the `lib/` directory of
the LZ4 release tagged `v1.11.1`, unmodified:

- source: https://github.com/lz4/lz4/archive/refs/tags/v1.11.1.tar.gz
- SHA-256 of that archive: `683fed08a844ad012196381e40badf80c0bbe4962959761416d41c9e67d77ec7`
- licence: BSD 2-Clause (`LICENSE`), Copyright (c) 2011-2020, Yann Collet

This is the LZ4 version C-Blosc2 3.8 builds (`BLOSC_LZ4_VERSION` in its
`CMakeLists.txt`) and python-blosc2 4.16.1 and later bundle, so Tesela
compresses with the same code as python-blosc2 and decodes with the same,
faster decoder. python-blosc2 4.0.0 to 4.15.0 bundle LZ4 1.10.0, whose LZ4HC
writes the same blocks and whose fast compressor does not
(`eval/blosc2-releases-2026-12-15.txt`). `build.rs` compiles it with hidden
symbol visibility, so it never clashes with another LZ4 in the same process.

To update LZ4, replace the five files and the hash above, then update the
version in `src/lz4.rs`'s tests and `TESELA_LZ4` in
`crates/tesela-python/tests/conftest.py` (a Python test checks it against
`lz4.h`), and rerun `bench/compat_write.py`.
