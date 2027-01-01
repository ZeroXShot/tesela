# Architecture

Tesela is four crates and a Python package:

```
tesela-codec      byte-level codecs and filters: LZ4/LZ4HC (vendored LZ4 1.11.1, with
                  reusable streaming contexts), Zstandard (zstd-safe), BloscLZ decoder,
                  byte shuffle, bitshuffle, delta, bytedelta
tesela            the formats and the I/O: frame, chunk, B2ND metalayer, region & batch
                  reads, block-pipeline and streaming O(1-chunk) writers, chunk/block-shape
                  and optimal filter rules (`nnunet`)
tesela-cli        `tesela info | verify | export | import | repack | crop | diff`
tesela-python     the `tesela` Python package (PyO3 + NumPy): `tesela.Array` (with
                  zero-copy `crop_and_pad_into`), `tesela.Writer`, `tesela.write`,
                  `select_optimal_filter`, and `tesela.nnunet`
```

`tesela` depends only on `tesela-codec`, `thiserror` and, for the optional
`mmap` feature, `memmap2`. There is no async runtime, no thread-pool crate
and no global state: parallel work uses `std::thread::scope`, so every
thread a call starts has finished when the call returns.

## Reading

`Array::open` reads the frame header (first 4 KiB, then the rest if the
metalayers are longer) and the end of the file (index chunk and trailer), and
checks that they agree with each other and with the B2ND metalayer: element
size against typesize, chunk count against shape and chunk shape, chunk size
against the extended chunk, frame and trailer lengths. Nothing else is read
until data is asked for. Opening a Spleen case takes 0.03–0.04 ms warm,
7–11× less than `blosc2.open` ([evaluation](evaluation.md)).

`read_box_into(lo, hi, dst, dst_shape, dst_lo, threads)` decodes the box
`[lo, hi)` into an arbitrary box of a caller-owned C-ordered buffer; this is
what lets the Python layer crop and pad in one pass into the NumPy array it
returns. For each chunk that intersects the box:

1. **Plan.** The blocks of the chunk that intersect the box, and for each the
   item range `[first..end)` needed and where it lands. When `end < block_items`,
   LZ4 stops early (`LZ4_decompress_safe_partial`), and a trailing byte shuffle
   unshuffles only `[first..end)` — or fuses straight into `dst` when the copy
   is a single contiguous run or sparse (< 1/3 of `[first..end)`). For `DELTA`
   chunks, block 0 is decoded once as the reference (`dref`) when any `j > 0`
   block is touched.
2. **Fetch.** Memory sources and memory maps hand out the chunk without a
   copy. Files are read with `pread`: chunks of up to 64 KiB in one read;
   larger ones read their block table first, then only the byte ranges of
   the needed blocks, merged across gaps of up to 16 KiB, or the whole chunk
   if that is at least half of it. A crop near the edge of a large chunk
   reads a fraction of it.
3. **Decode** each block into a per-thread scratch buffer the size of one
   block (128 KiB in the evaluated files), then **scatter** its rows into the
   destination. Geometry strides are precomputed once on `Geometry`, contiguous
   dimensions are merged, slice bounds checks are hoisted per band, and
   multi-axis padding fills strictly disjoint border slabs (never double-writing
   corners or edges).

Special chunks (zeros, NaN) are filled without decoding. When chunks that
read as zeros make up a quarter of the box or more — the background of a
segmentation, typically — the box is zeroed in one pass first and those
chunks are skipped, which is much faster than filling them row by row (the
same rule as C-Blosc2's `b2nd_get_slice`).

**Threads.** A read of more than 256 KiB with `threads > 1` is cut along
its outermost dimension of extent > 1, at block boundaries, into contiguous
slabs of the destination. The slabs are handed out from a queue to scoped
threads; each owns a disjoint `&mut` part of the buffer, so the parallel
path needs no `unsafe` and no locking of the output. Scoped worker threads
reuse warm scratch buffers from a small, fork-safe `CTX_POOL` (with zero
background threads alive between calls), while the calling thread keeps its
buffers in a thread-local context.

**Memory.** A read allocates its output (or writes into the caller's) plus,
per thread, one block of scratch for decoding, one for unshuffling, and the
compressed bytes of the chunk being decoded. No chunk-sized decode buffer is
needed, except for files whose Blosc blocks do not follow the B2ND block
shape, which no known writer produces; those are decoded whole, correctly.

### Sources

The `Source` trait abstracts positional reads (`len`, `read_exact_at`,
optionally `as_bytes`). `FileSource` uses `pread` (`seek_read` on Windows):
reads touch only the ranges they need, any number of threads can read one
file, and a truncated file is an error, not a crash. `MmapSource` (feature
`mmap`, on by default) maps the file and decodes chunks straight from the
page cache, as python-blosc2 does with `mmap_mode="r"`; it saves one copy of
the compressed bytes, 3–13 % of a large 3D crop. Its constructor is
`unsafe`: the file must not be truncated or rewritten in place while mapped
([ADR 0002](decisions/0002-reading-files.md)). The header and index of a
mapped file are still read with `pread`: touching them through the map
makes the kernel read around the faulting pages, which costs milliseconds
on a cold file. `Vec<u8>` and `&[u8]` are sources too.

A frame of up to 256 KiB opened from a source that does not hold its bytes
in memory (`FileSource`) is read whole, in one request, and kept: reads are
then served from memory. On a cold cache that is one I/O instead of three;
mapped and in-memory sources skip it, as they already have the bytes.

## Writing

`write_file(path, data, shape, dtype, options)` writes to a fresh
temporary file next to `path` (`create_new`, randomized unique name), flushes
it with `fsync`, renames it over `path` and removes it on any error — the
guarantees of nnU-Net 2.9's own writer (`write_b2nd`), without holding the
compressed array in memory twice. `write_file_with(..., Durability::Atomic)`
skips the `fsync`, while `Durability::SyncedDir` additionally `fsync`s the
parent directory after rename. For arrays that do not fit in memory,
`StreamWriter` / `FileStreamWriter` (`tesela.Writer` in Python) encode and
stream chunks one at a time in `O(1 chunk)` memory, producing frames
byte-identical to `write_to`.

1. A placeholder frame header is written; its sizes are patched at the end.
2. The unit of work is the **block** ([ADR 0008](decisions/0008-block-pipeline-writer.md)).
   Threads take blocks in order, across chunk boundaries, from a shared
   counter.
   - Each copies its block straight from the C-ordered input into the B2ND
     layout (padding zeroed) in a block-sized buffer of its own, then
     compresses it as C-Blosc2 does: filters, stream split, runs of one
     byte, codec, raw streams.
   - A bounded channel brings the blocks back. Threads may run ahead up to an
     adaptive window (2×, 4× or 8× threads depending on array size) so fast
     zero/edge blocks never stall workers behind a single slow interior block,
     while tiny arrays keep minimal peak RSS. Each thread reuses its LZ4/LZ4HC
     encoding state (`HcEncoder` / `FastEncoder`) on the `notLimited` path and
     allocates filter scratch buffers lazily.
3. The calling thread puts the blocks back in order. As each chunk
   completes, it **assembles** the chunk exactly as C-Blosc2 does: special
   zero chunks (and opt-in `Special::Value` / `Special::Nan` when
   `special_values` is enabled), the memcpyed fallback (the only case in which
   a chunk is gathered whole, into one reused buffer), otherwise header and
   block offsets. It then writes these and the blocks with one vectored write.
   Blocks and chunks are stored in order, so the output is identical for
   any number of threads.
4. The chunk index is written as an LZ4-compressed index chunk (`[SHUFFLE,
   BYTEDELTA]`), then the trailer, then the header is patched in place.

Peak memory beyond the input is about one compressed chunk, plus the
blocks in flight (bounded by the window) and lazily allocated per-thread
buffers. It does not grow with the array. Writing a Spleen case (487 MiB)
added 6.5 MiB at peak, against 135 MiB for nnU-Net 2.9's `write_b2nd`
([evaluation](evaluation.md)).

## Integration

`tesela::nnunet` ports the two functions of nnU-Net v2 that decide what is
written: `comp_blosc2_params` (block and chunk shapes from the image and
patch sizes) and `_select_filter` (trial compression of a central slab with
and without byte shuffle). The Python module `tesela.nnunet` replaces the
methods of `nnUNetDatasetBlosc2` and the data loader's `crop_and_pad_nd`; see
[nnunet.md](nnunet.md).

## Where `unsafe` is

The workspace denies `unsafe_code`. It is allowed in exactly three places:

| Where | Why |
|---|---|
| `tesela-codec/src/lz4.rs` | calls into the vendored LZ4 C library; each call checks lengths first |
| `tesela/src/source.rs`, `MmapSource::open` | `memmap2::Mmap::map`, with the contract above |
| `tesela-python/src/lib.rs` | PyO3's generated glue, and the call to `MmapSource::open` when Python asks for `mmap=True` |

Zstandard goes through the safe API of `zstd-safe`, which wraps libzstd.

Everything that parses or decodes file contents — headers, indexes, block
tables, streams, filters, geometry — is safe Rust and treats the file as
untrusted: every offset and length is checked before use. Property tests
feed the chunk decoder arbitrary bytes; the fuzz targets in `fuzz/` open,
read and decode arbitrary frames and chunks and round-trip arbitrary
arrays, and run on stable over mutated reference files as part of the test
suite ([SECURITY.md](../SECURITY.md)).

## What is deliberately not here

- No hand-written SIMD. The shuffle kernels are written so that LLVM
  vectorises them (2-byte unshuffle runs at 35 GB/s, 4-byte at 24 GB/s on a
  128 KiB block on Neoverse-N1, against 41 GB/s for `memcpy`), and LZ4 and
  Zstandard bring their own.
- No general Blosc2 API: no super-chunk editing, no appends, no sparse
  frames, no lazy expressions. The target workload writes each file once
  and reads it many times; Tesela does that.
- No BloscLZ encoder: no file of the target workload is compressed with
  it. The decoder is there so that files with BloscLZ-compressed indexes
  (all of C-Blosc2's) can be opened.
