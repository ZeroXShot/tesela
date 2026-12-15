# 0008 — The writer's unit of parallel work is the block, copied from the input by the thread that compresses it

## Context

The first writer parallelised over chunks. Each worker gathered a whole chunk
from the input into a chunk-sized buffer, compressed it and handed the
compressed chunk to the writing thread (with fewer chunks than threads, the
blocks of one chunk at a time were shared instead). That suits nnU-Net 2.9,
whose chunks hold at most 1.5 MiB (12 blocks of 128 KiB for a float32 3D
image), but not nnU-Net 2.8.1, the current release, whose
`comp_blosc2_params` allows 6 MiB. A Prostate case (2×20×320×320 float32)
then has eight chunks of 5 MiB, half of them mostly padding: four threads
finish unevenly, and each holds a chunk and its compressed copy. In the
evaluation run, Tesela's `save_case` under nnU-Net 2.8.1 was slower than
python-blosc2's on 3d_fullres (Prostate ×0.77, Heart ×0.98) and used about
three times its memory (51 MiB against 16, 61 against 19).

Timing the single-threaded path on that case, with fast LZ4 so that
everything but compression shows, found three costs that C-Blosc2 does not
have or spreads over its threads:

- **Runs of equal bytes.** Before compressing a stream, both libraries check
  whether it is one repeated byte. C-Blosc2 compares 8 bytes at a time;
  Tesela compared one: 1.4 GB/s, against 11.3 GB/s 64 bytes at a time.
  Padding blocks, all zeros, are 53 % of this case's blocks.
- **Fresh buffers.** Every chunk was assembled into a new chunk-sized
  vector: 2 400 to 3 600 page faults per write of this case.
- **Serial gather.** A chunk's blocks could only be compressed once one
  thread had copied the whole chunk.

## Decision

- The unit of work is the block. Threads take blocks in order across chunk
  boundaries from a shared counter. Each copies its block straight from the
  input into a block-sized buffer of its own, with no chunk buffer, and
  compresses it.
- The calling thread puts a chunk together once its blocks are in. It writes
  the header, block offsets and blocks with one vectored write, so they are
  not copied together first.
- Threads run at most 4 × threads blocks ahead of the writer (a mutex and a
  condition variable), and block buffers go back to them for reuse. Memory
  beyond the input stays at about one compressed chunk plus a few blocks per
  thread, whatever the chunk size.
- A chunk is gathered whole only if it is stored uncompressed (C-Blosc2's
  memcpyed fallback), into one buffer reused for the whole write.
- Runs are checked 64 bytes at a time. The compiler vectorises the
  comparison (no intrinsics, [ADR 0006](0006-no-intrinsics.md)).

## Consequences

- On the Prostate case, single-threaded and in memory, the write takes:
  - fast LZ4 without filter: 26.8 ms, against 47.2 ms before;
  - fast LZ4 with shuffle: 20.0 ms, against 38.3 ms;
  - no compression: 7.7 ms, against 14.4 ms.

  Compressed writes no longer page-fault (none, against 3 644 and 2 438).
  With four threads and nnU-Net 2.8.1's chunks, compressing and writing the
  case takes 109–113 ms against 127 ms before, and python-blosc2's
  112–114 ms. The evaluation run's numbers are in
  [evaluation.md](../evaluation.md).
- The stored bytes did not change:
  - frames are identical for any number of threads (unit test);
  - every chunk header and block equals python-blosc2's in edge cases with
    1 to 8 threads: incompressible data, clevel 0, block tables too large
    for the chunk, zero chunks, Zstandard, 1-byte items;
  - the same holds for every file of the compatibility sweep and of the
    nnU-Net 2.8.1 end-to-end comparison.
- The cost is synchronisation per block: a lock and a channel message, which
  take microseconds against the milliseconds of LZ4HC on a 128 KiB block.
  With tiny blocks and a fast codec it would show; nnU-Net uses neither.
  The scheme is also more code than whole chunks per thread.
- This replaces the parallel scheme that
  [ADR 0004](0004-deterministic-writes.md)'s consequences assume. Blocks,
  not chunks, are now put back in order, and the window bounds the reorder
  buffer.

## Alternatives

- **Keep chunks per thread, but share the blocks of one chunk at a time
  above a block count.** Tried: Prostate 3d went from ×0.77 to ×0.93 and
  51 to 35 MiB. Balance improves, but the serial gather, the buffers and
  the idle threads at the end of each chunk remain.
- **C-Blosc2's own scheme**: threads share the blocks of one chunk and meet
  at its end, after one thread has copied it. It has the same idle time and
  serial copy.
