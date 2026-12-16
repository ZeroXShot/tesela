# Evaluation

What Tesela is compared with, how, on what, and what came out — including where it is not faster. Every number
here comes from the CSV files in [`eval/`](../eval/), produced by the scripts in [`bench/`](../bench/); the
tables are generated from them by `bench/report.py`.

## Setup

| | |
|---|---|
| Machine | Oracle Cloud VM, 4 Arm Neoverse-N1 cores, 23 GiB RAM, network block volume (ext4); Ubuntu 24.04.5, Linux 7.0 |
| Reference | python-blosc2 4.17.0 (C-Blosc2 3.8.1.dev of 2026-11-23, LZ4 1.11.1, Zstd 1.6.0), NumPy 2.5.5, acvl-utils 0.2.8, PyTorch 2.15.0, Python 3.12.3 |
| nnU-Net | 2.9.0 development branch (commit `3a1662f`, 2026-12-07), and the 2.8.1 release for the [2.8 section](#nnu-net-281) |
| Tesela | 0.1.0, Rust 1.98.1, release build (`maturin develop --release`), LZ4 1.11.1 |
| Data | Medical Segmentation Decathlon: Task02 Heart (20 cases), Task04 Hippocampus (260), Task05 Prostate (32), Task09 Spleen (41), preprocessed by nnU-Net itself (python-blosc2) for `2d` and `3d_fullres`: 1 412 case files and 8 foreground-location stores, 3.8 GB (`scripts/prepare-data.sh`) |

The four datasets span the range of nnU-Net's inputs: tiny MR crops (Hippocampus, 0.2 MiB per case), mid-size MR
(Prostate, 2 channels, ~10 MiB), and large CT and MR volumes (Heart ~25 MiB, Spleen up to 490 MiB per case).

Both libraries run with the settings nnU-Net gives them: python-blosc2 opens files with `mmap_mode="r"` and one
decompression thread and, in nnU-Net 2.9, reads ahead with 4 I/O threads; it writes with 4 compression threads.
Tesela maps files, decodes on the calling thread in the data loader, and writes with 4 threads. Neither is tuned
beyond that.

## Correctness

Speed is only reported for configurations where the results are identical; every benchmark checks this first.

**Reads.** `bench/compat_read.py` opens every `.b2nd` file of the four datasets with both libraries and compares
shape, dtype, chunk and block shapes, the whole array (1 to 4 threads), 6 random boxes per file (biased towards the
edges), 4 nnU-Net crops with padding per file (against acvl_utils' `crop_and_pad_nd` on the python-blosc2 array,
including the `int16` cast the data loader asks for) and a stepped index, alternating positional reads and memory
maps from file to file:

```text
files 1420  boxes 8520  crops 5680  failures 0  (213 s)
```

The Rust test suite reads reference files written by python-blosc2 with each supported codec (LZ4, LZ4HC,
Zstandard, BloscLZ) and filter (none, shuffle, bytedelta), forced and automatic stream splitting, 1- to 8-byte
items and uncompressed (`clevel=0`) chunks, and writes the same chunks again, except BloscLZ, which Tesela only
reads (`crates/tesela/tests/data`). The Python tests compare reads with python-blosc2 over 3 shapes × 5 dtypes ×
5 compression settings, and crops with acvl_utils over 200 random boxes. Unit tests write frames with 1, 2, 3 and
8 threads, covering every way a chunk can be stored, and require identical bytes.

**Writes.** `bench/compat_write.py` takes the first 8 cases (data and segmentation) of every configuration,
writes each array again with its recorded parameters with Tesela (4 threads) and python-blosc2 (1 thread, so that
its blocks are stored in order), and compares every chunk byte for byte; python-blosc2 must read Tesela's file
back to the same array, and Tesela's filter choice must equal nnU-Net's `_select_filter`:

| Configuration | Files | Chunks | Identical | Of which special | Filter as nnU-Net's | Failures |
|---|---:|---:|---:|---:|---:|---:|
| Heart 2d | 16 | 1 900 | 1 900 | 0 | 16 | 0 |
| Heart 3d_fullres | 16 | 459 | 459 | 1 | 16 | 0 |
| Hippocampus 2d | 16 | 586 | 586 | 73 | 16 | 0 |
| Hippocampus 3d_fullres | 16 | 16 | 16 | 0 | 16 | 0 |
| Prostate 2d | 16 | 462 | 462 | 3 | 16 | 0 |
| Prostate 3d_fullres | 16 | 256 | 256 | 3 | 16 | 0 |
| Spleen 2d | 16 | 1 505 | 1 505 | 405 | 16 | 0 |
| Spleen 3d_fullres | 16 | 1 943 | 1 943 | 406 | 16 | 0 |
| **Total** | **128** | **7 127** | **7 127** | **891** | **128** | **0** |

The bytes outside the chunks differ by design: Tesela compresses the chunk index with LZ4 (C-Blosc2 uses
BloscLZ), stores blocks in order where C-Blosc2 with several threads stores them in completion order (so that
its own files change from run to run), and records its own thread count. All three are valid Blosc2; python-blosc2
reads the files ([format.md](format.md)).

**nnU-Net.** The data loader benchmark builds nnU-Net's own `nnUNetDataLoader` and requires bit-identical batches
from both backends (3 batches with the same seeds) before timing anything, in all 8 configurations under nnU-Net
2.9 and 6 under 2.8.1. Under nnU-Net 2.8.1, `nnUNetv2_plan_and_preprocess` (python-blosc2) and
`tesela-nnunet nnUNetv2_preprocess` with the same plans were compared file by file with
`bench/compare_preprocessed.py` ([eval/nnunet-2.8.1](../eval/nnunet-2.8.1/preprocess-compare-2026-12-15.txt)):

| Dataset | Files | `.b2nd` (same blocks, array, parameters) | Other files (byte-identical) | Differing |
|---|---:|---:|---:|---:|
| Hippocampus | 1 823 | 1 040 | 783 | 0 |
| Prostate | 227 | 128 | 99 | 0 |
| Heart | 143 | 80 | 63 | 0 |

## Results

Speed-ups are python-blosc2's time divided by Tesela's: above 1, Tesela is faster. The page cache is warm unless
a table says otherwise; the datasets (3.8 GB) fit in memory.

### nnU-Net's data loader

`bench/loader.py` builds `nnUNetDataLoader` exactly as `nnUNetTrainer` does:
- the initial patch size enlarged for rotation and scaling;
- foreground oversampling 0.33;
- the batch size from the plans;
- `transforms=None`, so that only reading cases and cropping patches is timed.

Both backends draw the same patches. Their first three batches must be bit-identical before anything is timed.
Rounds of 4 s alternate between the backends, five per backend. The table gives the median time per batch, and
the speed-up with a 95 % bootstrap confidence interval over the rounds.

| Configuration | Batch | python-blosc2 | Tesela | Speed-up (95 % CI) |
|---|---:|---:|---:|---|
| Hippocampus 3d_fullres | 9 | 13.3 ms | 8.6 ms | **×1.56** [1.55, 1.62] |
| Hippocampus 2d | 366 | 322.8 ms | 156.3 ms | **×2.07** [2.03, 2.12] |
| Prostate 3d_fullres | 2 | 35.2 ms | 33.5 ms | **×1.05** [1.04, 1.07] |
| Prostate 2d | 32 | 51.2 ms | 38.6 ms | **×1.33** [1.26, 1.39] |
| Heart 3d_fullres | 2 | 78.8 ms | 77.0 ms | **×1.02** [1.01, 1.06] |
| Heart 2d | 40 | 48.2 ms | 31.9 ms | **×1.51** [1.47, 1.58] |
| Spleen 3d_fullres | 2 | 47.0 ms | 45.3 ms | **×1.04** [1.01, 1.05] |
| Spleen 2d | 12 | 17.8 ms | 13.0 ms | **×1.36** [1.33, 1.39] |

Every confidence interval lies above 1. The speed-up depends on how much of a batch is fixed cost per case and how
much is decoding:

- **Small cases and 2D slices (×1.33–×2.07).** A 2D patch is one slice, a Hippocampus case 0.2 MiB: each case
  decodes a few blocks, and the cost is in opening the file and handling the crop. Opening costs python-blosc2
  0.15–0.30 ms and Tesela 0.02–0.04 ms (below). python-blosc2 decodes the crop into a temporary array that
  `crop_and_pad_nd` then pads and copies; Tesela decodes straight into the padded patch, in one call that
  releases the GIL. A 2D Hippocampus batch opens 366 cases.
- **Large 3D patches (×1.02–×1.05).** A Prostate, Heart or Spleen 3D patch decodes megabytes. Both libraries
  spend that time in the same LZ4 1.11.1 on the same blocks and in copying memory. The saved temporary and copy
  are worth a few per cent, no more.

### Writing: `save_case`

`bench/write.py` times nnU-Net's `nnUNetDatasetBlosc2.save_case` with each backend. That covers filter
selection, compression, the file write, the properties file and, under nnU-Net 2.9, `fsync` and rename. Each
configuration uses 4 cases spread over the range of file sizes, smallest and largest included. Each case is
repeated 3 times with the backends' order alternating, and the table sums the per-case medians.

Both backends' files must hold the same chunk headers and compressed blocks, and Tesela's must decode to the
input. *Peak added* is the resident memory that `save_case` adds on top of its inputs, measured on the largest
case of each configuration with each backend in a fresh process.

| Configuration | Cases (MiB in) | python-blosc2 | Tesela | Speed-up | Same blocks | Peak added, largest case: python-blosc2 / Tesela |
|---|---:|---:|---:|---|---|---|
| Hippocampus 3d_fullres | 4 (1.5) | 0.06 s | 0.05 s | **×1.18** | True | 4.4 / 4.7 MiB (0.5 MiB in) |
| Hippocampus 2d | 4 (1.4) | 0.04 s | 0.03 s | **×1.53** | True | 1.2 / 2.0 MiB (0.5 MiB in) |
| Prostate 3d_fullres | 4 (80) | 0.68 s | 0.58 s | **×1.16** | True | 28 / 7.7 MiB (20 MiB in) |
| Prostate 2d | 4 (78) | 0.67 s | 0.51 s | **×1.31** | True | 26 / 7.4 MiB (20 MiB in) |
| Heart 3d_fullres | 4 (186) | 1.52 s | 1.23 s | **×1.24** | True | 52 / 8.8 MiB (56 MiB in) |
| Heart 2d | 4 (186) | 2.05 s | 1.17 s | **×1.75** | True | 49 / 6.3 MiB (56 MiB in) |
| Spleen 3d_fullres | 4 (1246) | 3.64 s | 2.40 s | **×1.52** | True | 135 / 10 MiB (487 MiB in) |
| Spleen 2d | 4 (561) | 2.26 s | 1.85 s | **×1.22** | True | 131 / 8.8 MiB (273 MiB in) |

nnU-Net 2.9's `write_b2nd` compresses the whole case into a Blosc2 frame in memory, then copies it into a
`bytes` object before writing it. Its memory therefore grows with the compressed case: 135 MiB for a 487 MiB
Spleen case. Tesela streams the frame out as it is compressed ([ADR 0008](decisions/0008-block-pipeline-writer.md)).
Its threads take blocks, not chunks, in order across chunk boundaries, and copy each block from the array
themselves. Memory beyond the input stays at about one compressed chunk plus a few blocks per thread: 2–10 MiB
for every case here.

It is also 1.16–1.75× faster. Compression itself is the same LZ4HC 1.11.1 on the same blocks. The time saved is
everything around it:
- the in-memory frame and its copy;
- chunk-sized buffers;
- threads idling at chunk ends;
- nnU-Net's filter selection, whose two trial compressions Tesela runs side by side, where nnU-Net runs them one
  after the other.

The smallest cases (Hippocampus) are the exception for memory: python-blosc2 needs 1–4 MiB and Tesela up to
1 MiB more, for its per-thread buffers.

### Reads: opening a file, decoding a whole array

`bench/read.py` times opening a file and decoding the whole array into a new NumPy array, on 6 files per
configuration spread over the range of sizes. Each figure is the median of 5 repetitions, with the backends
interleaved. Tesela reads either through positional reads (`pread`, its default) or through a memory map (the
nnU-Net integration's default, as nnU-Net maps files itself). Each cell gives python-blosc2 / Tesela / Tesela
mmap.

| Configuration | MiB per file | Open: python-blosc2 / Tesela / Tesela mmap | Read, 1 thread | Read, 4 threads |
|---|---:|---|---|---|
| Hippocampus 3d_fullres | 0.2 | 0.15 / 0.03 / 0.02 ms | 0.33 / 0.17 / 0.17 ms | 0.30 / 0.17 / 0.17 ms |
| Prostate 3d_fullres | 9.1 | 0.22 / 0.03 / 0.02 ms | 6.39 / 6.47 / 6.20 ms | 3.01 / 2.31 / 2.27 ms |
| Heart 3d_fullres | 24.1 | 0.26 / 0.04 / 0.02 ms | 18.43 / 18.86 / 18.40 ms | 7.11 / 5.85 / 5.83 ms |
| Spleen 3d_fullres | 162.1 | 0.30 / 0.04 / 0.03 ms | 54.93 / 57.70 / 55.55 ms | 23.63 / 18.90 / 18.09 ms |
| Spleen 2d | 71.5 | 0.28 / 0.03 / 0.03 ms | 28.34 / 29.29 / 27.61 ms | 13.10 / 8.66 / 8.55 ms |

- **Opening is 5–11× faster.** It is 0.02–0.04 ms against 0.15–0.30 ms. Tesela reads the frame header and the
  chunk index, and for small files the whole frame, with one or two system calls; python-blosc2 builds its
  schunk and NDArray objects.
- **Decoding a whole array on one thread takes the same time** (within ±5 %), as it should: the same LZ4 on the
  same blocks. Tesela's positional reads are up to 5 % slower on the largest files (one copy more than a map),
  its memory maps level.
- **With 4 threads Tesela is 1.2–1.5× faster** on the larger files. It cuts the output into slabs, one per
  thread, which decode straight into the result. C-Blosc2 parallelises the blocks of one chunk at a time and
  then copies the chunk into place.

With a cold page cache, the files' pages are dropped (`posix_fadvise(DONTNEED)`) before every repetition, and
python-blosc2 reads ahead with 4 I/O threads, as nnU-Net 2.9 configures it. 4 files per configuration, median
of 3:

| Configuration | MiB per file | Open: python-blosc2 / Tesela / Tesela mmap | Read, 1 thread | Read, 4 threads |
|---|---:|---|---|---|
| Hippocampus 3d_fullres | 0.2 | 0.89 / 0.82 / 0.79 ms | 1.16 / 0.99 / 1.40 ms | 1.11 / 1.09 / 1.35 ms |
| Prostate 3d_fullres | 10.1 | 1.09 / 0.84 / 0.88 ms | 17.38 / 17.90 / 15.59 ms | 36.47 / 34.92 / 36.44 ms |
| Heart 3d_fullres | 24.3 | 1.55 / 1.08 / 0.97 ms | 98.72 / 101.48 / 99.72 ms | 103.65 / 103.17 / 101.75 ms |
| Spleen 3d_fullres | 139.3 | 1.06 / 0.79 / 0.94 ms | 245.38 / 239.77 / 190.87 ms | 246.98 / 240.96 / 229.46 ms |
| Spleen 2d | 71.1 | 1.19 / 0.83 / 0.91 ms | 214.18 / 214.54 / 206.43 ms | 240.92 / 239.03 / 233.89 ms |

From the network block volume, the storage dominates. Opening is a little faster with Tesela (0.8–1.1 ms
against 0.9–1.6 ms). Whole-array reads take the same time within the noise of this storage. One exception is the
memory-mapped Spleen 3D read (191 against 245 ms), which the other columns do not confirm. On the larger
files, four threads are slower than one for every reader: this volume serves one sequential stream better than
four. Tesela adds no read-ahead of its own.

### nnU-Net 2.8.1

The current release differs from the 2.9 branch in four ways that matter here ([nnunet.md](nnunet.md)):
- properties are pickles;
- there is no `get_shape`;
- `save_case` lets python-blosc2 write the file in place, without `fsync`;
- `comp_blosc2_params` allows chunks of up to 6 MiB instead of 1.5 MiB.

Tesela detects the installed version and follows it, `fsync` included
([ADR 0007](decisions/0007-durability-follows-nnunet.md)). The same benchmarks were run on Hippocampus, Prostate
and Heart preprocessed by nnU-Net 2.8.1 itself.

Data loader (bit-identical batches checked first, as above):

| Configuration | Batch | python-blosc2 | Tesela | Speed-up (95 % CI) |
|---|---:|---:|---:|---|
| Hippocampus 3d_fullres | 9 | 17.5 ms | 12.7 ms | **×1.38** [1.36, 1.41] |
| Hippocampus 2d | 366 | 272.3 ms | 139.5 ms | **×1.95** [1.94, 1.97] |
| Prostate 3d_fullres | 2 | 37.7 ms | 35.8 ms | **×1.06** [1.02, 1.09] |
| Prostate 2d | 32 | 58.3 ms | 44.7 ms | **×1.30** [1.29, 1.31] |
| Heart 3d_fullres | 2 | 89.0 ms | 87.9 ms | **×1.01** [1.00, 1.04] |
| Heart 2d | 40 | 55.3 ms | 38.7 ms | **×1.43** [1.41, 1.45] |

`save_case`:

| Configuration | Cases (MiB in) | python-blosc2 | Tesela | Speed-up | Same blocks | Peak added, largest case: python-blosc2 / Tesela |
|---|---:|---:|---:|---|---|---|
| Hippocampus 3d_fullres | 4 (1.5) | 0.05 s | 0.04 s | **×1.20** | True | 4.2 / 4.6 MiB (0.5 MiB in) |
| Hippocampus 2d | 4 (1.4) | 0.03 s | 0.01 s | **×2.92** | True | 0.9 / 1.9 MiB (0.5 MiB in) |
| Prostate 3d_fullres | 4 (80) | 0.69 s | 0.72 s | **×0.97** | True | 15 / 15 MiB (20 MiB in) |
| Prostate 2d | 4 (78) | 0.54 s | 0.37 s | **×1.46** | True | 4.5 / 7.5 MiB (20 MiB in) |
| Heart 3d_fullres | 4 (186) | 1.33 s | 1.22 s | **×1.09** | True | 19 / 18 MiB (56 MiB in) |
| Heart 2d | 4 (186) | 1.78 s | 0.87 s | **×2.06** | True | 4.1 / 6.5 MiB (56 MiB in) |

The data loader gains as much as under 2.9 (×1.01–×1.95), with the same split between small or 2D cases and
large 3D ones.

For `save_case`, nnU-Net 2.8's own writer already streams the file and does not `fsync`. On large 3D cases little
is left to gain beyond compression, which is the same LZ4HC in both. Prostate 3d_fullres ends at ×0.97 and Heart
at ×1.09 (×1.02–×1.05 and ×1.05–×1.10 in repeated runs), with the same peak memory as python-blosc2 (15 and
18 MiB). The 2D and small cases are 1.20–2.92× faster. On them python-blosc2 needs less memory, 0.9–4.5 MiB
against Tesela's 1.9–7.5 MiB.

These large chunks are why the writer works block by block
([ADR 0008](decisions/0008-block-pipeline-writer.md)). An earlier writer compressed whole chunks per thread and
measured ×0.77 on Prostate 3d_fullres with three times python-blosc2's memory (51 against 16 MiB). That writer was
replaced before this evaluation; the earlier numbers are not in `eval/`.

### Kernels

Criterion (`cargo bench`) on in-memory data, no Python. The block kernels work on one 128 KiB block (nnU-Net's
block size) of float32 values: a smooth signal with noisy low bytes, like a normalised image. Throughput counts
the bytes a kernel produces or consumes uncompressed; the `block-prefix` rows decode the first half of a block
only, as a crop that needs a block's leading rows does. The case benchmarks use a synthetic float32 volume of
1×120×256×224 (27.6 MiB), chunked by `comp_blosc2_params` for a 96×160×160 patch.

| Benchmark | Median time | Throughput |
|---|---:|---:|
| `block/shuffle/2` | 3.92 µs | 31.12 GiB/s |
| `block/unshuffle/2` | 3.68 µs | 33.18 GiB/s |
| `block/shuffle/4` | 5.96 µs | 20.48 GiB/s |
| `block/unshuffle/4` | 5.62 µs | 21.72 GiB/s |
| `block/shuffle/8` | 14.49 µs | 8.43 GiB/s |
| `block/unshuffle/8` | 19.63 µs | 6.22 GiB/s |
| `block/lz4hc5-compress/nofilter` | 3.09 ms | 40 MiB/s |
| `block/lz4hc5-compress/shuffle4` | 1.95 ms | 64 MiB/s |
| `block/lz4-decompress/nofilter` | 5.59 µs | 21.85 GiB/s |
| `block/lz4-decompress/shuffle4` | 14.75 µs | 8.27 GiB/s |
| `block-prefix/lz4-decompress-half/nofilter` | 2.62 µs | 23.33 GiB/s |
| `block-prefix/lz4-decompress-half/shuffle4` | 2.68 µs | 22.76 GiB/s |
| `case/open` | 1.71 µs |  |
| `case/crop-padded` | 2.24 ms | 4.09 GiB/s |
| `case/read-all/1` | 8.41 ms | 3.05 GiB/s |
| `case/read-all/4` | 2.63 ms | 9.75 GiB/s |
| `case/write/1` | 174.26 ms | 151 MiB/s |
| `case/write/4` | 51.52 ms | 509 MiB/s |

## Discussion

**Where Tesela is faster, and why.** These are fixed costs that a general-purpose library pays per call and per
file, and that Tesela does not pay or pays once:
- opening a file (5–11× faster);
- the temporary array and the copies of a padded crop;
- the in-memory frame that nnU-Net 2.9's writer builds;
- the chunk-at-a-time parallelism of C-Blosc2.

They dominate wherever the amount of data per call is small: 2D configurations, small 3D cases, nnU-Net's file
writes, and reads with several threads. There, nnU-Net's data loader assembles batches
1.3–2.1× faster. `save_case` runs 1.09–2.92× faster in 13 of the 14 configurations measured (nnU-Net 2.9 and
2.8.1).

**Where it is not.** Both libraries decompress and compress with the same LZ4 1.11.1 on the same blocks, and
Tesela adds no codec of its own. Where codec time dominates, both run at the same speed, with ±5 % differences:
- large 3D patches;
- whole-array decoding on one thread;
- compression in nnU-Net 2.8.1's `save_case`, which, unlike 2.9's, already streams the file without an extra
  copy. On Prostate 3d_fullres the published run measured ×0.97, the only value below 1. Repeated runs gave
  ×1.02–×1.05 ([threats to validity](#threats-to-validity)), so it is a tie, at the same peak memory (15 MiB).

From a cold page cache, the storage dominates and both read at its speed.

**What it means for training.** nnU-Net's data loader runs in background workers alongside data augmentation,
which for 3D configurations usually costs more CPU time than loading. A faster loader shortens training only
where loading is the bottleneck. That is most likely with 2D configurations, small cases, or few CPU cores per
GPU, and least likely with large 3D cases, where the loader gains least. End-to-end training time was not
measured (no GPU). Preprocessing is a one-off cost. Tesela shortens it and makes its output deterministic
([ADR 0004](decisions/0004-deterministic-writes.md)). Under nnU-Net 2.9 it also lowers the writer's peak memory
3.5–15× on the larger cases.

## Threats to validity

- **One machine, one storage.** All numbers come from one 4-core Neoverse-N1 VM with network block storage. Other
  CPUs (x86-64 with AVX2, Apple silicon), more cores or local NVMe change both libraries' costs; Tesela has no
  hand-written SIMD ([ADR 0006](decisions/0006-no-intrinsics.md)) and relies on the compiler, C-Blosc2 has
  hand-written shuffle kernels.
- **Loading, not training.** The data loader runs without augmentation to isolate reading and cropping. In a real
  run, augmentation and the GPU take most of the time for 3D configurations, and loader workers run in parallel
  with training; how much of the loading speed-up shortens an epoch depends on which one is the bottleneck. That
  was not measured here (no GPU).
- **Warm cache.** The loader and warm-read numbers assume the dataset fits in the page cache, as it does for these
  four datasets on this machine (3.8 GB in 23 GiB). Cold-cache reads are dominated by the storage, are noisier,
  and are reported separately; `posix_fadvise(DONTNEED)` drops the page cache only, not caches below it.
- **Sampling.** `bench/write.py` and `bench/read.py` time a sample of files per configuration (4 to 6, spread
  evenly over the range of file sizes, smallest and largest included), not every file; the loader draws its
  cases at random as nnU-Net does; the correctness sweeps cover every file.
- **Write timings carry no confidence interval.** `bench/write.py` reports totals of per-case medians over 3
  runs. The two configurations closest to parity were repeated
  ([write-repeats](../eval/nnunet-2.8.1/write-repeats-2026-12-15.txt)). Against ×0.97 and ×1.09 in the table,
  Prostate 3d_fullres gave ×1.02–×1.05 and Heart 3d_fullres ×1.05–×1.10. A write speed-up within about ±5 % of 1
  is therefore a tie.
- **Tuned on the same data.** Two design decisions were measured on these datasets and are evaluated on the same
  ones:
  - reading small frames whole ([ADR 0002](decisions/0002-reading-files.md));
  - the block-level writer ([ADR 0008](decisions/0008-block-pipeline-writer.md)).

  Neither fits a parameter to them: the limits are round numbers (frames up to 256 KiB; 4 blocks per thread). Other
  datasets were not tried.
- **Versions.** Performance was measured against python-blosc2 4.17.0 and nnU-Net 2.8.1/2.9 only; other versions
  may be faster or slower (C-Blosc2 changed its read path over time; nnU-Net changed how it writes in 2.9). Byte
  identity of writes was also tested against 12 python-blosc2 releases, 4.0.0 to 4.17.0
  ([blosc2-releases](../eval/blosc2-releases-2026-12-15.txt)): LZ4HC and Zstandard blocks are identical with all of
  them, fast-LZ4 blocks only with those that bundle LZ4 1.11.1 (4.16.1 and later).

## Reproducing

Every figure above comes from these commands, run in this order on an otherwise idle machine. Results are
written to [`eval/`](../eval/), together with the environment they were measured in
([`environment-2026-12-15.txt`](../eval/environment-2026-12-15.txt)). The tables come from
`python -I bench/report.py <loader.csv> <write.csv> <read-warm.csv> <read-cold.csv>`.

```bash
scripts/prepare-data.sh data           # MSD Heart, Hippocampus, Prostate, Spleen; nnU-Net 2d and 3d_fullres
P=data/nnunet/preprocessed
python -I bench/loader.py $P --seconds 4 --rounds 5 --csv eval/loader-2026-12-15.csv
python -I bench/write.py  $P --cases 4 --reps 3 --memory --csv eval/write-2026-12-15.csv
python -I bench/read.py   $P --cases 6 --reps 5 --csv eval/read-warm-2026-12-15.csv
python -I bench/read.py   $P --cases 4 --reps 3 --cold --csv eval/read-cold-2026-12-15.csv
python -I bench/compat_read.py $P      > eval/compat-read-2026-12-15.txt
python -I bench/compat_write.py $P 8   > eval/compat-write-2026-12-15.txt
cargo bench -p tesela-codec --bench kernels && cargo bench -p tesela --bench read
```

For nnU-Net 2.8.1, use a second environment with `nnunetv2==2.8.1` and Tesela installed. Then:
- `scripts/compare-preprocessing.sh OUT 4 5 2` preprocesses Hippocampus, Prostate and Heart with and without
  Tesela and compares the results file by file;
- `bench/loader.py OUT/blosc2` and `bench/write.py OUT/blosc2 --memory` produce the 2.8.1 tables
  ([`eval/nnunet-2.8.1/`](../eval/nnunet-2.8.1/)).
