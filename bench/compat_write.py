"""Tesela writes the chunks python-blosc2 writes, on real nnU-Net cases.

For the first N cases (data and segmentation files) of every configuration folder: decodes the file, writes the
array again with its own chunk and block shapes, codec, level and filters, once with Tesela (4 threads) and once
with python-blosc2 (1 thread, so that its blocks are stored in order), and compares every chunk byte for byte
(header and blocks; the index chunk differs by design, see docs/format.md). Also checks that python-blosc2 reads
Tesela's file back to the same array with the same compressed size, and that Tesela's filter choice equals
nnU-Net's _select_filter on the array.

Usage: python -I bench/compat_write.py <nnUNet_preprocessed> <N>
"""
import glob
import os
import struct
import sys
import tempfile
import time

import blosc2
import numpy as np
from nnunetv2.training.dataloading.nnunet_dataset import nnUNetDatasetBlosc2

import tesela

def chunks_of(frame: bytes):
    hl = struct.unpack(">i", frame[11:15])[0]
    cbytes = struct.unpack(">q", frame[39:47])[0]
    nbytes = struct.unpack(">q", frame[30:38])[0]
    chunksize = struct.unpack(">i", frame[58:62])[0]
    nchunks = -(-nbytes // chunksize)
    idx_at = hl + cbytes
    idx_cb = struct.unpack("<i", frame[idx_at + 12: idx_at + 16])[0]
    offs = np.frombuffer(blosc2.decompress(frame[idx_at: idx_at + idx_cb]), dtype="<i8")
    assert len(offs) == nchunks
    out = []
    for o in offs:
        if o < 0:
            out.append(("special", (int(o) >> 56) & 7))
        else:
            a = hl + int(o)
            cb = struct.unpack("<i", frame[a + 12: a + 16])[0]
            out.append(("chunk", frame[a: a + cb]))
    return out

root = sys.argv[1]
per_dir = int(sys.argv[2])
CODEC = {1: blosc2.Codec.LZ4, 2: blosc2.Codec.LZ4HC, 5: blosc2.Codec.ZSTD}
dirs = sorted(d for d in glob.glob(os.path.join(root, "Dataset*", "nnUNetPlans_*")) if os.path.isdir(d))
tmp = tempfile.mkdtemp(dir=os.environ.get("TMPDIR"))
stats = dict(files=0, chunks=0, identical=0, specials=0, filter_match=0, bad=0)
t0 = time.time()
for d in dirs:
    files = sorted(glob.glob(os.path.join(d, "*.b2nd")))[: 2 * per_dir]
    for f in files:
        b = blosc2.open(f, mode="r")
        arr = b[...]
        cp = b.schunk.cparams
        codec_id = int(cp.codec.value)
        filters = [int(x.value) if hasattr(x, "value") else int(x) for x in cp.filters]
        chunks, blocks = tuple(b.chunks), tuple(b.blocks)
        # Tesela
        p = os.path.join(tmp, "t.b2nd")
        tesela.write(p, arr, chunks, blocks, codec=codec_id, clevel=cp.clevel, filters=filters, threads=4)
        with open(p, "rb") as fh:
            ft = fh.read()
        # python-blosc2, one thread: blocks in order
        cparams = {"codec": CODEC[codec_id], "clevel": cp.clevel, "filters": [blosc2.Filter(x) for x in filters], "nthreads": 1}
        fb = blosc2.asarray(np.ascontiguousarray(arr), chunks=chunks, blocks=blocks, cparams=cparams, contiguous=True).to_cframe()
        ct, cb = chunks_of(ft), chunks_of(fb)
        ok = len(ct) == len(cb)
        for x, y in zip(ct, cb):
            stats["chunks"] += 1
            if x == y:
                stats["identical"] += 1
                stats["specials"] += x[0] == "special"
            else:
                ok = False
        # python-blosc2 reads Tesela's file
        back = blosc2.open(p, mode="r")[...]
        ok &= back.tobytes() == arr.tobytes()
        ok &= tesela.Array(p).cbytes == blosc2.open(p, mode="r").schunk.cbytes
        # filter selection (data and seg alike)
        sel_ref = int(nnUNetDatasetBlosc2._select_filter(arr, blocks, chunks, CODEC[codec_id], cp.clevel).value)
        sel_t = tesela.select_filter(arr, blocks, chunks, codec_id, cp.clevel)
        stats["filter_match"] += sel_ref == sel_t
        if codec_id == 2 and sel_ref != filters[0]:
            print("note: stored filter", filters, "but selection now gives", sel_ref, f)
        stats["files"] += 1
        if not ok or sel_ref != sel_t:
            stats["bad"] += 1
            print("MISMATCH", f, ok, sel_ref, sel_t, flush=True)
    print(d, stats, f"{time.time() - t0:.0f} s", flush=True)
print(stats)
