# Security policy

## Reporting a vulnerability

Please report vulnerabilities privately through GitHub's "Report a vulnerability" button (Security → Advisories)
on this repository, not in public issues. Include the version or commit and, if you can, the file that triggers
the problem. You should get an acknowledgement within a week.

## What counts

Tesela reads `.b2nd` files, which may come from anywhere. Any input must give an error, never a crash, a hang,
undefined behaviour or an allocation beyond the bounds below. Writing takes arrays and options from the caller
and must reject bad options with an error.

### Guards on untrusted files

| What the file declares | Guard |
|---|---|
| Header, trailer, and index lengths | Capped before allocation (`MAX_HEADER_LEN` = 16 MiB, `MAX_TRAILER_LEN` = 16 MiB, `MAX_INDEX_CBYTES` = 64 MiB); checked against the file length and each other with checked arithmetic |
| Metalayer offsets | Must lie at or after the end of the fixed frame header and metalayer map (rejecting offsets that alias header bytes) |
| Number of chunks | At most 2²² (`frame::MAX_CHUNKS`); checked before reading or allocating the chunk index |
| Chunk and block sizes | Chunks under 2 GiB, as in C-Blosc2; blocks at most 512 MiB (`chunk::MAX_BLOCKSIZE`, C-Blosc2's own limit); `checked_table_end() <= cbytes` is enforced *before* allocating the block table (blocking 32-byte → 32 GiB OOM bombs); special chunks must carry exact expected `cbytes` |
| Array extents and `.npy` inputs | `Array::checked_len()` / `checked_nbytes()` prevent silent overflow; `tesela import` verifies declared `.npy` byte count fits within the actual file size before allocating |
| Block offsets and compressed streams | Must lie inside their chunk; every stream must decode to exactly its declared size |
| Atomic file writes | Temporary files use unpredictable random names with `create_new` retry (no predictable PID-only race), validate inputs before touching disk, clean up on error, and support `Durability::Synced` (`fsync`) and `Durability::SyncedDir` (`fsync` file + parent directory) |
| Codecs and filters | Only those listed in [docs/format.md](docs/format.md); anything else is refused with `Error::Unsupported` |

LZ4 streams are decoded with `LZ4_decompress_safe` and `LZ4_decompress_safe_partial` (bounded by the output
buffer), Zstandard through `zstd-safe`, and BloscLZ by safe Rust.

### Memory a reader may use

- **Opening**: the frame header, the trailer and the chunk index (bounded by the file size and `MAX_CHUNKS`).
- **Reading**: the output, plus at most two scratch buffers of one block per decoding thread. The output size
  follows from the declared shape, which a small hostile file can make huge (chunks of zeros take no space):
  check `Array::nbytes()` before `read_all`, or read boxes into buffers you size. The Python package allocates
  outputs through NumPy, which raises `MemoryError` for impossible sizes.

### Memory-mapped files

`MmapSource::open` is `unsafe` because a mapped file that is truncated or rewritten in place while mapped makes
reads fault (SIGBUS) or change under the reader. Replacing it by renaming another file over it is safe: the
mapping keeps the old file. The Python package maps only when asked (`tesela.Array(path, mmap=True)`); the
nnU-Net integration maps, as nnU-Net itself does, because files there are replaced by renaming.

### Unsafe code

Three places, each with its safety argument next to it: the LZ4 FFI (`tesela-codec/src/lz4.rs`),
`MmapSource::open`, and the Python bindings (PyO3's generated module glue, and their call to
`MmapSource::open`); NumPy buffers are reached through the `numpy` crate's checked, safe API. Everything else is
`#![deny(unsafe_code)]`.

## Fuzzing

`fuzz/` has three cargo-fuzz targets (opening and reading frames, decoding chunks, writing then reading back
arbitrary arrays), run weekly in CI with the address sanitizer. The same target bodies run on the stable
toolchain over thousands of deterministic mutations of the reference files:
`cargo test --release --manifest-path fuzz/Cargo.toml`.
