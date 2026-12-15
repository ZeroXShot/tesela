# Using Tesela with nnU-Net v2

nnU-Net v2 stores every preprocessed case as two B2ND files (`<case>.b2nd`,
`<case>_seg.b2nd`) through python-blosc2, and its data loader crops one patch
per sample out of them, in every iteration of every epoch. Tesela takes over
those reads and writes without changing nnU-Net's code, its files or its
results.

## Switching it on

```bash
pip install ./crates/tesela-python     # builds the extension; needs Rust 1.98+ (not on PyPI yet)

# any nnU-Net command, with Tesela:
tesela-nnunet nnUNetv2_plan_and_preprocess -d 4 -c 3d_fullres
tesela-nnunet nnUNetv2_train 4 3d_fullres 0
python -m tesela.nnunet nnUNetv2_predict -i in -o out -d 4 -c 3d_fullres
```

or, in your own script, before nnU-Net touches data:

```python
import tesela.nnunet
tesela.nnunet.enable()      # tesela.nnunet.disable() restores nnU-Net's own functions
```

## What changes

`enable()` replaces methods of nnU-Net's own `nnUNetDatasetBlosc2` class and
one function of its data loader. nnU-Net still picks its dataset class with
`infer_dataset_class`, and every `isinstance` or equality check sees the
same class as before.

| nnU-Net | With Tesela |
|---|---|
| `load_case`: `blosc2.open(..., mmap_mode="r")` for data, segmentation and previous-stage segmentation (2.8: also loads the case properties) | `tesela.Array(..., mmap=True)` (unmapped on Windows, as in nnU-Net): header and index only, 7–13× faster (warm); properties loaded as nnU-Net does |
| `get_shape` (2.9): opens the file | reads the header only |
| data loader `crop_and_pad_nd(image, bbox, pad_value)` (acvl_utils): reads the part of the box inside the image, allocates, pads | one native call: decodes only the blocks the box touches, straight into the padded output, cast as asked, GIL released |
| `save_case`: chooses the filter by trial compression; 2.9 compresses into memory, copies the frame, writes, fsyncs and renames (`write_b2nd`), 2.8 lets python-blosc2 write the file in place | same chunk and block shapes, codec (LZ4HC 5) and filter choice; streams chunks into a temporary file renamed into place, with `fsync` where nnU-Net has one (2.9) |
| `save_seg` (exported predictions): ZSTD 1 + shuffle | the same parameters, written by Tesela the same way |

Everything else — planning, resampling, normalisation, augmentation,
training, inference — is nnU-Net's own code. Patches whose padding is not a
constant scalar (never the case in nnU-Net's loader) fall back to reading the
array and calling acvl_utils' function; `save_seg` without chunk and block
shapes falls back to python-blosc2.

Worker processes: datasets pickled to `spawn` or `forkserver` workers enable
Tesela there as well; `fork` workers inherit it.

## What stays the same

- **Batches.** `bench/loader.py` builds nnU-Net's `nnUNetDataLoader` as the
  trainer does and checks that both backends return bit-identical batches
  (same keys, same tensors) before timing them, on four datasets in 2D and
  3D. The read path is additionally checked against python-blosc2 on all
  1 420 files of those datasets: 8 520 random boxes and 5 680 crops with
  padding, through both positional reads and memory maps.
- **Files.** Tesela writes the same compressed blocks as python-blosc2 for
  every chunk (see [format.md](format.md) for the three header-level
  differences, all valid Blosc2), python-blosc2 reads Tesela's files and
  Tesela reads python-blosc2's. A dataset can be preprocessed by one and
  trained on with the other, or mix files from both.
- **Choices.** `comp_blosc2_params` and `_select_filter` are ported exactly;
  on 128 real files the filter chosen by Tesela equals nnU-Net's every time,
  and randomised tests compare the chunk and block shapes with nnU-Net's own
  function (`crates/tesela-python/tests/test_nnunet.py`).

## What it buys

On the reference machine (4-core Arm Neoverse-N1), from
[evaluation.md](evaluation.md), with nnU-Net 2.9:

- Training batches are assembled faster where opening files and per-call
  overheads dominate:
  - 1.33–2.07× in the four 2D configurations;
  - 1.56× for small 3D cases (Hippocampus).

  For large 3D cases the two are within a few per cent, both bound by LZ4
  decoding and memory bandwidth: Prostate 1.05×, Spleen 1.04×, Heart 1.02×
  (95 % interval 1.01–1.06).
- `save_case` is 1.16–1.75× faster. For cases of 20 MiB and more it adds
  3.5–15× less memory: 10 MiB instead of 135 MiB for a Spleen case of
  487 MiB. For the tiny Hippocampus cases it adds up to 1 MiB more.

With nnU-Net 2.8.1:

- The loader gains are about the same: 1.01–1.95×.
- `save_case` is 1.20–2.92× faster on 2D and small cases, and level on
  large 3D cases (Prostate 0.97×, Heart 1.09×). nnU-Net 2.8's own writer
  already streams the file and does not `fsync`, which leaves compression,
  the same LZ4HC in both. Peak memory is within a few MiB of
  python-blosc2's.

Data augmentation, not loading, usually dominates nnU-Net's 3D data
pipeline; faster loading shortens epochs only where loading is the
bottleneck (fast GPUs, few CPU cores, 2D configurations, large patches).
Tesela does not make the model train or predict differently.

## Requirements and limits

- An nnU-Net v2 version that stores data with `nnUNetDatasetBlosc2`.
  Tested with nnU-Net 2.8.1 (the current release) and the 2.9 development
  branch (commit `3a1662f`, 2026-12-07), python-blosc2 4.17 and acvl-utils
  0.2.8. The two nnU-Net versions hand out and store case properties
  differently (2.8: `load_case` returns them, pickled; 2.9:
  `get_properties`, JSON); Tesela detects which one is installed and does
  the same. python-blosc2 stays installed: nnU-Net imports it.
- Tesela replaces existing files when it writes (atomically); nnU-Net 2.8's
  python-blosc2 writer refuses to. nnU-Net empties its output folder before
  preprocessing, so this only matters to code that calls `save_case` twice
  on one path.
- Memory maps: nnU-Net replaces files by renaming new ones over them, which
  is safe for mapped readers. Do not truncate or rewrite a `.b2nd` file in
  place while training reads it (the same holds for python-blosc2's
  `mmap_mode="r"`).
- Files that use Blosc2 features outside Tesela's subset (bitshuffle, delta,
  dictionaries, other codecs; see [format.md](format.md)) raise
  `NotImplementedError` instead of being read; nnU-Net never writes them.
