<p align="center"><b>Tesela</b></p>

<p align="center">
  <b>Fast, verified reading and writing of Blosc2 B2ND arrays, in Rust.</b><br>
  Region reads that decode only what they touch · streaming, deterministic writes · compatible with python-blosc2
</p>

<p align="center">
  <a href="https://github.com/ZeroXShot/tesela/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/ZeroXShot/tesela/actions/workflows/ci.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-1d1b16"></a>
</p>

---

Blosc2's B2ND format stores an N-dimensional array as compressed chunks split into blocks, so that a reader can
decode only the region it needs. [nnU-Net v2](https://github.com/MIC-DKFZ/nnUNet), a framework for medical image
segmentation, keeps every preprocessed case in this format and crops patches out of cases in every training
iteration. Through [python-blosc2](https://github.com/Blosc/python-blosc2), a general-purpose library, opening a
file costs more than reading a small patch, a crop decodes into a temporary that is then padded and copied, and a
write compresses the whole array into memory before copying it out.

Tesela implements the core Blosc2 B2ND format — contiguous frames, LZ4/LZ4HC and Zstandard (plus BloscLZ
decoding), byte shuffle, bitshuffle, delta and bytedelta, and constant/NaN special chunks — in Rust, with a
Python package, a command-line tool and a drop-in nnU-Net v2 integration that changes neither the training code,
nor its default files, nor its results:

- **Reads** parse only the header and chunk index at open, decode only the blocks and item ranges a region
  touches, and write them straight into the padded output (or a caller-owned NumPy / pinned PyTorch buffer via
  `crop_and_pad_into`), in one native call that releases the GIL.
- **Writes** stream chunks to the file (both from full arrays and incrementally in `O(1 chunk)` memory via
  `StreamWriter` / `tesela.Writer`), produce **the same compressed blocks as python-blosc2** for the same
  parameters (for fast LZ4, with python-blosc2 4.16.1 or later), and are deterministic and atomic. Opt-in
  `select_optimal_filter` + `special_values=True` cuts medical segmentation storage by ~34% while staying 100%
  readable by `python-blosc2`.
- **Verified**: Tesela reads all 1 420 files python-blosc2 wrote in the evaluation bit for bit (0 failures),
  python-blosc2 reads Tesela's, and training batches are bit-identical with either library.

## Results

python-blosc2 against Tesela on the workload Tesela was built for: four datasets of the Medical Segmentation
Decathlon, preprocessed by nnU-Net 2.9, on a 4-core Arm Neoverse-N1 with a warm page cache. Two operations are
measured:
- the training data loader (`nnUNetDataLoader`, built as the trainer builds it but without augmentation), so that
  only reading and cropping are timed;
- writing preprocessed cases (`save_case`): the total over 4 cases with the median of 3 runs each, and the peak
  added memory on the largest case.

| Configuration | Data loader, per batch | Speed-up (95 % CI) | Write speed-up | Write peak memory |
|---|---:|---|---:|---:|
| Hippocampus 3d_fullres | 13.0 → 7.2 ms | **×1.81** [1.78, 1.88] | **×1.23** | 4.3 → 3.6 MiB |
| Hippocampus 2d | 308.4 → 144.6 ms | **×2.13** [2.07, 2.23] | **×1.27** | 1.2 → 1.4 MiB |
| Prostate 3d_fullres | 33.8 → 31.5 ms | **×1.07** [1.06, 1.09] | **×1.15** | 28.1 → 6.6 MiB |
| Prostate 2d | 50.1 → 37.5 ms | **×1.34** [1.32, 1.37] | **×1.30** | 25.8 → 5.8 MiB |
| Heart 3d_fullres | 77.0 → 74.6 ms | **×1.03** [1.02, 1.06] | **×1.20** | 51.9 → 6.8 MiB |
| Heart 2d | 47.4 → 31.0 ms | **×1.53** [1.47, 1.56] | **×1.68** | 48.8 → 4.7 MiB |
| Spleen 3d_fullres | 50.0 → 47.3 ms | **×1.06** [1.02, 1.06] | **×1.46** | 135.0 → 6.5 MiB |
| Spleen 2d | 17.7 → 12.9 ms | **×1.37** [1.34, 1.40] | **×1.20** | 130.6 → 5.9 MiB |

The gains are in fixed costs per file and per call: opening a file takes 0.02–0.04 ms instead of 0.15–0.30 ms, a
crop decodes straight into the padded patch, and a write streams instead of building the file in memory. Large
3D patches decode at the same speed with both libraries (the same LZ4). With nnU-Net 2.8.1 the loader gains are
similar (×1.01–×1.95), and writes range from ×0.97 (Prostate 3D, a tie within run-to-run variation) to ×2.92.
Protocol, reads with a cold cache and all tables are in [docs/evaluation.md](docs/evaluation.md).

## Quick start

```bash
pip install ./crates/tesela-python          # needs Rust 1.98+ and a C compiler; not on PyPI yet
```

**Python**

```python
import tesela

a = tesela.open("case.b2nd")                  # header and chunk index only
patch = a[0, 10:74, 20:180, 30:190]           # decodes only the blocks it touches
padded = a.crop_and_pad([[-8, 120], [0, 160], [30, 190]], pad_value=0)
a.crop_and_pad_into(buf, [[-8, 120], [0, 160], [30, 190]], pad_value=0)  # zero-copy into NumPy / pinned PyTorch buffer
tesela.write("out.b2nd", patch, chunks=(64, 80, 80), blocks=(16, 40, 40), codec="lz4hc", filters=["shuffle"])

# Streaming O(1 chunk)-RAM writer (byte-identical to tesela.write):
with tesela.Writer("stream.b2nd", shape, np.float32, chunks, blocks, codec="lz4hc", threads=4) as w:
    for ci in range(w.nchunks):
        lo, hi = w.chunk_box(ci)
        w.write_chunk(make_chunk(lo, hi))
```

**Command line** (`cargo install --path crates/tesela-cli`)

```bash
tesela info case.b2nd --json                         # geometry, codec, filters and chunk layout
tesela verify case.b2nd --threads 4 --against case.npy
tesela export case.b2nd case.npy
tesela import case.npy new.b2nd --patch 128,128,128 --filter optimal --special-values
tesela repack case.b2nd compact.b2nd --filter optimal --special-values --verify
tesela crop case.b2nd 0:1,10:74,20:180,30:190 patch.npy
tesela diff a.b2nd b.b2nd                            # streaming bit-exact comparison
```

**Rust**

```rust
let a = tesela::Array::open("case.b2nd")?;
let data: Vec<u8> = a.read_box(&[0, 10, 20, 30], &[1, 74, 180, 190], 4)?;   // [lo, hi), 4 threads
```

**nnU-Net v2** — prefix any command with `tesela-nnunet`, or call `tesela.nnunet.enable()` before it touches
data ([integration](docs/nnunet.md)):

```bash
tesela-nnunet nnUNetv2_plan_and_preprocess -d 4 -c 3d_fullres
tesela-nnunet nnUNetv2_train 4 3d_fullres 0
```

## How it works

- **Reading** ([architecture](docs/architecture.md)): the frame header and chunk index are parsed and
  cross-checked at open; a read plans, per chunk, which blocks intersect the box and which part of each is
  needed, fetches only those bytes (from a memory map, or with `pread`), decodes into a per-thread block-sized
  scratch buffer — only the leading part when that is all that is needed — and scatters rows into the
  destination. Large reads are split across scoped threads that each own a disjoint slab of the output.
- **Writing**: threads take blocks in order across chunk boundaries, copy each straight from the input and compress
  it exactly as C-Blosc2 does (vendored LZ4 1.11.1, as in python-blosc2 4.16.1 and later). The calling thread
  streams each chunk to a temporary file as soon as its blocks are in, then renames the file into place. Memory
  beyond the input stays at about one compressed chunk, and the output does not depend on the number of threads.
- **Integration** ([nnU-Net](docs/nnunet.md)): `enable()` replaces a few methods of the dataset class and the crop
  function of the data loader; the chunk/block rule and the filter choice are ported exactly. Versions 2.8 and 2.9
  are both supported.

## Correctness and robustness

- **Reads are bit-exact**: all 1 420 files of the four datasets, 8 520 random boxes and 5 680 padded crops,
  compared with python-blosc2 through positional reads and memory maps; reference files written by
  python-blosc2 for every supported codec, filter and split mode are part of the Rust test suite.
- **Writes match python-blosc2**: on 128 real files (8 cases of each configuration, image and segmentation), 7 127
  of 7 127 chunks hold byte-identical blocks and the filter chosen is the same every time; preprocessing a dataset
  with nnU-Net 2.8.1 gives the same files with and without Tesela (see
  [evaluation](docs/evaluation.md#correctness)). The test suite holds LZ4HC and Zstandard blocks byte-identical to
  every python-blosc2 release tested, 4.0.0 to 4.17.0 ([eval](eval/blosc2-releases-2026-12-15.txt)).
- **Batches are bit-identical**: every loader benchmark first checks that the data loader returns the same
  tensors with both libraries.
- **Untrusted files** fail with an error, never a crash: checked offsets and sizes, bounded allocations, fuzz
  targets for opening, decoding and round trips ([security](SECURITY.md)). `unsafe` is confined to three places.

## Reproducing the results

```bash
scripts/prepare-data.sh data                 # download and preprocess four MSD tasks, ~6 GB
P=data/nnunet/preprocessed
python -I bench/loader.py $P --seconds 4 --rounds 5 --csv eval/loader.csv
python -I bench/write.py  $P --cases 4 --reps 3 --memory --csv eval/write.csv
python -I bench/read.py   $P --cases 6 --reps 5 --csv eval/read-warm.csv
python -I bench/read.py   $P --cases 4 --reps 3 --cold --csv eval/read-cold.csv
python -I bench/report.py eval/loader.csv eval/write.csv eval/read-warm.csv eval/read-cold.csv
python -I bench/compat_read.py $P            # every file read by both libraries
python -I bench/compat_write.py $P 8         # 8 cases per configuration written by both
scripts/compare-preprocessing.sh /tmp/cmp 4  # preprocessing with and without Tesela, file by file
cargo bench                                  # kernels and in-memory case reads and writes (Criterion)
```

The published results are in [`eval/`](eval/), with the environment they were measured in; the protocol is in
[docs/evaluation.md](docs/evaluation.md).

## Repository

```text
crates/
  tesela-codec    LZ4/LZ4HC (vendored 1.11.1), Zstandard, BloscLZ decoder, shuffle, bytedelta
  tesela          frames, chunks, B2ND, region reads, the writer, chunk-shape and filter rules
  tesela-cli      the `tesela` command
  tesela-python   the `tesela` Python package and `tesela.nnunet`
fuzz/             fuzz targets (cargo fuzz), also run on stable over mutated reference files
bench/            benchmarks and compatibility sweeps against python-blosc2
eval/             published benchmark results (CSV)
docs/             architecture, format support, integration, evaluation, design decisions
scripts/          data preparation
```

## Documentation

[Architecture](docs/architecture.md) ·
[Supported format](docs/format.md) ·
[nnU-Net integration](docs/nnunet.md) ·
[Evaluation](docs/evaluation.md) ·
[Design decisions](docs/decisions/README.md) ·
[Security](SECURITY.md) ·
[Contributing](CONTRIBUTING.md) ·
[Changelog](CHANGELOG.md)

## Limitations

- **One machine.** Every measurement comes from one 4-core Arm Neoverse-N1 VM. The tests also run in CI on Linux
  x86-64, macOS and Windows, but those platforms have not been benchmarked.
- **Faster loading is not faster training.** On large 3D cases Tesela and python-blosc2 are within a few per
  cent: both are bound by LZ4 decoding and memory bandwidth. In a 3D training pipeline, data augmentation usually
  costs more than loading. End-to-end training time (on a GPU) was not measured.
- **A subset of Blosc2.** Reads B2ND arrays in contiguous frames with LZ4, LZ4HC, Zstandard or BloscLZ and byte
  shuffle, bitshuffle, delta or bytedelta; refuses everything else (dictionaries, other codecs, sparse frames)
  with `NotImplementedError`. Writes LZ4, LZ4HC and Zstandard with any pipeline of shuffle, bitshuffle, delta
  and bytedelta.
- **Compatible files, not identical files.** Chunk headers and compressed blocks equal python-blosc2's; the index
  chunk's codec, the order in which several threads store blocks, and the recorded thread count may differ. All are
  valid Blosc2 ([format](docs/format.md)). Fast-LZ4 blocks also differ from those of python-blosc2 4.15.0 and
  earlier, which bundle LZ4 1.10.0; LZ4HC blocks do not.
- **Run-time patching.** The nnU-Net integration replaces methods of its classes when enabled. It is tested with
  2.8.1 and the 2.9 development branch; a future version may need an update.
- **Not packaged.** Not on PyPI or crates.io yet; building needs Rust 1.98 and a C compiler.
- **Not faster everywhere.** Decoding and compressing large arrays run at python-blosc2's speed (the same LZ4),
  and so do reads from a cold cache (the storage dominates). With nnU-Net 2.8.1, whose own writer already
  streams, writes are level on large 3D cases (×0.97 Prostate, ×1.09 Heart). Writing a case of under 1 MiB
  takes up to 1 MiB more peak memory than python-blosc2 (per-thread buffers).

## Licence

Apache-2.0. Tesela contains LZ4 (BSD-2-Clause) and links Zstandard (BSD-3-Clause); see [NOTICE](NOTICE). It is
not affiliated with the Blosc or nnU-Net projects.
