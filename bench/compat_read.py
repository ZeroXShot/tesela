"""Tesela reads every .b2nd file under a folder exactly as python-blosc2 does.

For each file: shape, dtype, chunk and block shapes; the whole array (1 to 4 threads); 6 random boxes (biased to
the edges); 4 nnU-Net crops with padding, compared with acvl_utils' crop_and_pad_nd on the python-blosc2 array; and
a stepped index. Files alternate between positional reads and memory maps. Any difference is reported and counted.

Usage: python -I bench/compat_read.py <folder>      e.g. data/nnunet/preprocessed
"""
import glob
import os
import sys
import time

import blosc2
import numpy as np
from acvl_utils.cropping_and_padding.bounding_boxes import crop_and_pad_nd

import tesela

root = sys.argv[1]
files = sorted(glob.glob(os.path.join(root, "**", "*.b2nd"), recursive=True))
rng = np.random.default_rng(0)
blosc2.set_nthreads(1)
n_box = n_crop = 0
bad = []
t0 = time.time()
for k, f in enumerate(files):
    b = blosc2.open(f, mode="r")
    t = tesela.Array(f, mmap=(k % 2 == 1))
    try:
        assert t.shape == b.shape, (t.shape, b.shape)
        assert t.dtype == b.dtype, (t.dtype, b.dtype)
        assert t.chunks == tuple(b.chunks) and t.blocks == tuple(b.blocks)
        full_b = b[...]
        full_t = t.read(threads=1 + k % 4)
        assert full_t.tobytes() == full_b.tobytes(), "full read differs"
        # random boxes, biased to edges
        for _ in range(6):
            lo, hi = [], []
            for n in t.shape:
                a = int(rng.integers(0, n))
                c = int(rng.integers(a + 1, n + 1))
                if rng.random() < 0.3:
                    a = 0
                if rng.random() < 0.3:
                    c = n
                lo.append(a); hi.append(c)
            sl = tuple(slice(a, c) for a, c in zip(lo, hi))
            assert t[sl].tobytes() == full_b[sl].tobytes(), f"box {sl} differs"
            n_box += 1
        # nnU-Net crops with padding (trailing 3 or 1 axes)
        nb = min(3, t.ndim)
        for _ in range(4):
            bbox = []
            for n in t.shape[t.ndim - nb:]:
                size = int(rng.integers(1, 2 * n + 2))
                a = int(rng.integers(-size, n + 1))
                bbox.append([a, a + size])
            pad = -1 if t.dtype.kind in "iu" else 0
            cast = np.int16 if t.dtype == np.int16 else None
            ref = crop_and_pad_nd(b, bbox, pad, cast_cropped_to=cast)
            got = t.crop_and_pad(bbox, pad, cast)
            assert got.dtype == ref.dtype and got.shape == ref.shape and got.tobytes() == ref.tobytes(), f"crop {bbox} differs"
            n_crop += 1
        # integer + stepped indexing
        if t.ndim >= 2:
            i = int(rng.integers(0, t.shape[0]))
            key = (i, slice(None, None, 2))
            assert np.array_equal(t[key].view(np.uint8), full_b[key].view(np.uint8)), "stepped index differs"
    except AssertionError as e:
        bad.append((f, str(e)))
        print("FAIL", f, e, flush=True)
    if k % 200 == 0:
        print(f"{k}/{len(files)} files, {time.time() - t0:.0f} s", flush=True)
print(f"files {len(files)}  boxes {n_box}  crops {n_crop}  failures {len(bad)}  ({time.time() - t0:.0f} s)")
