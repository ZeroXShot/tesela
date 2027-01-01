# The subset of Blosc2 that Tesela implements

Tesela reads and writes **B2ND arrays stored as contiguous Blosc2 frames**
(`.b2nd` files), such as those nnU-Net v2 writes in preprocessing and reads
in training and inference. It is an independent implementation of the
published formats ([C-Blosc2 frame format][frame], [chunk format][chunk],
[B2ND metalayer][b2nd]), checked against C-Blosc2 3.8 through
python-blosc2 4.17 on every file of four preprocessed datasets
([evaluation](evaluation.md)).

Anything outside the subset is refused with `Error::Unsupported`
(`NotImplementedError` in Python), never decoded approximately.

[frame]: https://github.com/Blosc/c-blosc2/blob/main/README_CFRAME_FORMAT.rst
[chunk]: https://github.com/Blosc/c-blosc2/blob/main/README_CHUNK_FORMAT.rst
[b2nd]: https://github.com/Blosc/c-blosc2/blob/main/README_B2ND_METALAYER.rst

## What is supported

| Layer | Read | Write |
|---|---|---|
| Frame | contiguous frames, format versions 1–3, 64-bit chunk offsets, fixed-size chunks, metalayers, variable-length metalayer names, empty or non-empty trailer | contiguous frame, format version 2 with 64-bit offsets (what C-Blosc2 3.x writes), one `b2nd` metalayer, no variable-length metalayers |
| Index | the index chunk, compressed or not; special offsets (zeros, NaN, uninitialised) | the index chunk compressed with LZ4 + `[SHUFFLE, BYTEDELTA]` (valid standard Blosc2, decoded by C-Blosc2) |
| Chunk | format versions 1–6 (and later ones that set no unknown flag); memcpyed chunks; special chunks (zeros, NaN, uninitialised, repeated value); split and unsplit streams; zero runs and value runs | the same chunks as C-Blosc2: run detection, special zero chunks (plus opt-in `Special::Value` and `Special::Nan` via `special_values`), raw fallback for incompressible streams and chunks |
| Codecs | LZ4, LZ4HC, Zstandard, BloscLZ | LZ4 (acceleration `10 − clevel`), LZ4HC (`clevel`), Zstandard (C-Blosc2's level mapping) |
| Filters | byte shuffle (any size, via `filters_meta`), bitshuffle, delta, bytedelta (id 35), truncation (id 4, nothing to undo), any pipeline of these in the six slots | byte shuffle, bitshuffle, delta, bytedelta (any combination in the six slots) |
| Split modes | all | always, never, auto (C-Blosc2's rule), forward-compatible |
| Element types | NumPy little-endian `b1`, `i1`–`i8`, `u1`–`u8`, `f2`–`f8`, `c8`, `c16`, `V<n>` | the same |
| Dimensions | 1 to 8; shape, chunk and block shapes from the metalayer; chunks up to 2 GiB | same |

## What is refused

Frames: sparse (directory) frames; 32-bit offsets; variable-size chunks;
variable-length blocks; frames without a `b2nd` metalayer (plain
super-chunks); more than 2²² (4 194 304) chunks.
Chunks: dictionaries; big-endian chunks; instrumented chunks; lazy chunks
inside a frame; codecs other than the four above (zlib, NDLZ, ZFP, the
JPEG 2000 and OpenZL plugins); chunk format versions newer than 6 that set
unknown flags.
Filters: the pre-2.8 bytedelta (id 34), user-defined filters and codecs. Element types: big-endian, structured
and object dtypes; zero-dimensional arrays.

None of these appear in the files of the target workload. `tesela verify` and the Python
`Array.verify()` decode every chunk of a file, so a file can be checked
before it is relied on.

## Byte-level compatibility of writes

For the same array, shapes and parameters, every **chunk** Tesela writes is
byte-identical to the one python-blosc2 writes with `nthreads=1`: same
headers, same block streams, same zero runs, special chunks and raw
fallbacks. This was checked on 7 127 chunks of 128 real files, and on
reference files covering every codec, filter and split mode Tesela writes
(`crates/tesela/tests/golden.rs`). Three things differ, all by design:

- **Block order.** With several threads, C-Blosc2 stores the blocks of a chunk
  in the order its threads finish them; its files differ from run to run
  (four runs of one case with `nthreads=4` gave four different files).
  Tesela always stores blocks in order, so its output does not depend on the
  number of threads or on scheduling. The block offsets in the chunk header
  say where each block is, so both orders are valid and decode the same way.
- **Index chunk codec.** C-Blosc2 compresses the chunk offsets with BloscLZ;
  Tesela has no BloscLZ encoder and uses LZ4 with `[SHUFFLE, BYTEDELTA]`
  filters (16 KiB blocks). Any Blosc2 reader decodes either. Arrays of up to
  3 chunks have an index too small to compress, which both store raw (only
  the codec byte of its header differs).
- **Frame header bytes** that record the writer: `nthreads_c` is the number
  of threads requested (as in C-Blosc2) and `nthreads_d` is 1.

The block streams are those of the LZ4 and Zstandard libraries, so identity
also depends on their versions. Tesela vendors LZ4 1.11.1, as python-blosc2
4.16.1 and later bundle; 4.0.0 to 4.15.0 bundle LZ4 1.10.0. Against 12
python-blosc2 releases from 4.0.0 to 4.17.0, LZ4HC and Zstandard blocks were
identical with every release, and fast-LZ4 blocks only with those bundling
1.11.1: the fast compressors of the two LZ4 versions write different, valid
blocks (`eval/blosc2-releases-2026-12-15.txt`). Preprocessed images are
written with LZ4HC.

python-blosc2 reads every file Tesela writes and decodes the same arrays.

## Layout reminders

A frame is: header (msgpack, `header_len` bytes, metalayers included) ·
chunks · index chunk · trailer (variable-length metalayers, `trailer_len`
stored 22 bytes before the end of the frame).

Index offsets are little-endian `i64`, relative to the end of the header;
a negative offset `(1 << 63) | (code << 56)` marks a special chunk that
occupies no space (code 1: zeros, 2: NaN, 4: uninitialised).

A B2ND chunk holds one *extended* chunk of the array (chunk shape, padded
with zeros at the array's edges) laid out **block by block**: blocks in C
order inside the chunk, items in C order inside each block. A chunk's
`nbytes` is therefore the same for every chunk. Each block is compressed
independently and indexed from the chunk header (`bstarts`), so a reader
decodes only the blocks that intersect what it reads.

The C-Blosc2 rules Tesela reproduces for writing are documented next to the
code that implements them: the block size adjustment
(`blosc_stune_next_blocksize`), the split decision (`split_block`), the
Zstandard level mapping (`clevel < 9 ? 2·clevel − 1 : max`), run detection
and the memcpyed fallback (`crates/tesela/src/chunk.rs`), and the header
fields (`crates/tesela/src/frame.rs`).
