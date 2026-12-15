# 0001 — Implement the subset of Blosc2 that nnU-Net uses, not Blosc2

## Context

C-Blosc2 is a general compression library: super-chunks that grow and shrink,
sparse frames, lazy chunks, dictionaries, user-defined codecs and filters,
plugins (ZFP, JPEG 2000, OpenZL), lazy expressions, network access.
python-blosc2 adds a NumPy-like array API on top. nnU-Net v2 uses a sliver of
this: it writes each case once, as one contiguous B2ND frame with LZ4HC and
either no filter or byte shuffle (ZSTD with shuffle for exported
segmentations); it then opens each file many times and reads boxes out of it.

Rewriting Blosc2 would take years and compete with a mature project. Wrapping
C-Blosc2 would inherit its costs (per-open allocation of contexts, frame
parsing in Python, chunk-sized intermediate buffers, nondeterministic
multithreaded output) without being able to change them.

## Decision

Tesela is an independent implementation of exactly the formats nnU-Net's files
use, read and write, plus what is cheap to accept on read because it is the
same machinery (BloscLZ and Zstandard decoding, bytedelta, split streams, all
special chunks). It refuses everything else with a distinct error
(`Unsupported`) instead of approximating it. The writer reproduces C-Blosc2's
encoding decisions (block size adjustment, split rule, run detection, raw
fallbacks, special zero chunks, Zstandard level mapping) so that its chunks are
byte-identical to python-blosc2's.

## Consequences

- The library is small and every feature is exercised by nnU-Net's real
  files.
- Files outside the subset cannot be read. `tesela verify` tells, before
  training, whether a dataset is readable.
- Supporting a new nnU-Net storage choice (another codec or filter) requires
  work here; the refusal is explicit, never silent corruption.

## Alternatives

- **FFI bindings to C-Blosc2.** Rejected: the costs measured in
  [evaluation](../evaluation.md) (open latency, crop path, memory on write)
  live inside C-Blosc2 and python-blosc2.
- **A general Blosc2 reader in Rust.** Rejected as out of proportion: most of
  the format would be untested by any real workload this project has.
