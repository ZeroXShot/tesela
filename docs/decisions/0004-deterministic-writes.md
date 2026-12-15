# 0004 — Writes are deterministic; compatibility is checked per block

## Context

C-Blosc2 compresses the blocks of a chunk on several threads and appends each
compressed block to the chunk when its thread finishes, recording its offset
in the block table. nnU-Net compresses with `nthreads=4`. Writing the same
case four times with python-blosc2 gave four different files: same blocks,
different order. Byte-for-byte comparison with the reference is therefore not
a meaningful test, and nnU-Net's preprocessed datasets are not reproducible
at the byte level.

## Decision

- Tesela stores blocks in block order and chunks in chunk order, whatever the
  number of threads or the scheduling: the same input gives the same bytes.
  A test writes with 1, 2, 3 and 8 threads and compares the frames.
- Compatibility with python-blosc2 is checked by comparing every chunk header
  and the compressed bytes of every block by block number
  (`bench/write.py`), and, with `nthreads=1` on the reference side, whole
  chunks byte for byte (7 127 chunks of 128 real files, and the reference
  files of `crates/tesela/tests/golden.rs`).

## Consequences

- A preprocessed dataset written by Tesela can be checksummed and its
  checksums reproduced.
- Keeping blocks in order costs a reorder buffer when chunks are compressed
  in parallel; its memory is bounded by the channel between workers and
  writer.
