# 0006 — No hand-written SIMD; `unsafe` only at FFI and mmap boundaries

## Context

The decoding hot path is LZ4 or Zstandard (C, with their own SIMD), byte
unshuffling and copying rows into the destination. Unshuffling and row
copies could be written with NEON/AVX2 intrinsics, which in Rust means
`unsafe` code per architecture.

## Decision

Kernels are written in safe Rust shaped for auto-vectorisation (fixed plane
counts, `chunks_exact`, no bounds checks in inner loops), and measured. On a
128 KiB block on Neoverse-N1: unshuffle of 2-byte items 35 GB/s, 4-byte
24 GB/s, 8-byte 6.3 GB/s; shuffle of 8-byte items 8.6 GB/s after a
specialised path; `memcpy` 41 GB/s. A blocked variant meant to help the
vectoriser was 8× slower and was dropped. The format code is
`#![deny(unsafe_code)]`; `unsafe` is confined to LZ4 FFI, the memory map, and
PyO3.

## Consequences

- 8-byte unshuffling is slower than a NEON version would be. nnU-Net's data
  is 4-byte (`float32`) and 2-byte (`int16`), where the safe kernels are
  within a factor of two of `memcpy` and not the bottleneck.
- One implementation for every architecture (measured so far on AArch64
  only).
