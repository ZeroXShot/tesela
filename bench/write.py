"""nnU-Net's save_case, python-blosc2 against Tesela.

For each case, loads the data and segmentation arrays nnU-Net preprocessed, computes chunks and blocks exactly as
DefaultPreprocessor.run_case_save does, and times nnUNetDatasetBlosc2.save_case (filter selection, compression,
file write, properties; in nnU-Net 2.9 also fsync and rename) with each backend. Backends alternate within each repetition. The two
backends' files must hold the same chunk headers and the same compressed bytes for every block (C-Blosc2 with
several threads stores a chunk's blocks in completion order, so its files are not byte-reproducible; see
chunk_blocks), and Tesela's must decode to the input.

With --memory, the peak resident memory that save_case adds on top of its inputs is measured for the largest case of
each configuration, each backend in a fresh process (VmHWM after resetting it through /proc/self/clear_refs).

Usage: python -I bench/write.py <nnUNet_preprocessed> [--cases N] [--reps R] [--tmp DIR] [--csv out.csv]
                                [--memory] [--only DS:CFG ...]
"""
import argparse
import csv
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

os.environ.setdefault("nnUNet_raw", "/nonexistent")
os.environ.setdefault("nnUNet_results", "/nonexistent")

from batchgenerators.utilities.file_and_folder_operations import join  # noqa: E402
from nnunetv2.training.dataloading.nnunet_dataset import comp_blosc2_params, nnUNetDatasetBlosc2  # noqa: E402
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager  # noqa: E402
try:  # nnU-Net 2.9 keeps case properties in JSON files
    from nnunetv2.utilities.serialization import load_properties  # noqa: E402

    PROPERTIES = "_properties.json"
except ImportError:  # nnU-Net 2.8: pickles
    from batchgenerators.utilities.file_and_folder_operations import load_pickle  # noqa: E402

    def load_properties(truncated):
        return load_pickle(truncated + ".pkl")

    PROPERTIES = ".pkl"

import tesela  # noqa: E402
import tesela.nnunet  # noqa: E402

CASES = [("Dataset004_Hippocampus", "3d_fullres"), ("Dataset004_Hippocampus", "2d"),
         ("Dataset005_Prostate", "3d_fullres"), ("Dataset005_Prostate", "2d"),
         ("Dataset002_Heart", "3d_fullres"), ("Dataset002_Heart", "2d"),
         ("Dataset009_Spleen", "3d_fullres"), ("Dataset009_Spleen", "2d")]


def backend(name):
    (tesela.nnunet.enable if name == "tesela" else tesela.nnunet.disable)()


def load(folder, ident):
    data = tesela.open(join(folder, ident + ".b2nd")).read()
    seg = tesela.open(join(folder, ident + "_seg.b2nd")).read()
    props = load_properties(join(folder, ident))
    return data, seg, props


def params(data, seg, patch_size):
    """As DefaultPreprocessor.run_case_save."""
    bd, cd = comp_blosc2_params(data.shape, tuple(patch_size), data.itemsize)
    bs, cs = comp_blosc2_params(seg.shape, tuple(patch_size), seg.itemsize)
    return dict(chunks=cd, blocks=bd, chunks_seg=cs, blocks_seg=bs)


def save(be, data, seg, props, out, kw):
    backend(be)
    # Each save writes new files, as in nnU-Net's preprocessing (which empties its output folder first);
    # nnU-Net 2.8's python-blosc2 writer would refuse to replace them.
    for suffix in (".b2nd", "_seg.b2nd", PROPERTIES):
        if os.path.exists(out + suffix):
            os.remove(out + suffix)
    t = time.perf_counter()
    nnUNetDatasetBlosc2.save_case(data, seg, props, out, **kw)
    return time.perf_counter() - t


def chunk_blocks(path):
    """The stored chunks of a frame as (header, {block number: compressed bytes}), in file order (special chunks
    live in the index only).

    C-Blosc2 compressing with several threads stores the blocks of a chunk in the order its threads finish them
    (so its files differ from run to run); Tesela stores them in order. Comparing blocks by number makes the two
    comparable: equal results mean the same headers and the same compressed bytes for every block."""
    with open(path, "rb") as f:
        buf = f.read()
    pos = int.from_bytes(buf[11:15], "big")  # header_len
    assert buf[38] == 0xd3, "frame header: cbytes"
    end = pos + int.from_bytes(buf[39:47], "big")
    out = []
    while pos < end:
        h = buf[pos:pos + 32]
        nbytes, bsize, cbytes = (int.from_bytes(h[k:k + 4], "little") for k in (4, 8, 12))
        if h[2] & 0x02 or h[31] & 0x70 or cbytes == 32:  # memcpyed or special: no block table
            out.append((h, {0: buf[pos + 32:pos + cbytes]}))
        else:
            nblocks = -(-nbytes // bsize)
            starts = [int.from_bytes(buf[pos + 32 + 4 * j:pos + 36 + 4 * j], "little") for j in range(nblocks)]
            ends = sorted(starts) + [cbytes]
            nxt = {s: ends[ends.index(s) + 1] for s in starts}
            out.append((h, {j: buf[pos + s:pos + nxt[s]] for j, s in enumerate(starts)}))
        pos += cbytes
    return out


def rss_kib(field):
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(field + ":"):
                return int(line.split()[1])
    raise RuntimeError(field)


def child(args):
    """--child: one save_case in this process; prints time and the peak memory it added."""
    folder, ident, patch, be, out = args
    data, seg, props = load(folder, ident)
    kw = params(data, seg, json.loads(patch))
    backend(be)
    base = rss_kib("VmRSS")
    with open("/proc/self/clear_refs", "w") as f:
        f.write("5")  # resets VmHWM to the current RSS
    t = save(be, data, seg, props, out, kw)
    print(json.dumps(dict(seconds=t, peak_added_mib=(rss_kib("VmHWM") - base) / 1024,
                          input_mib=(data.nbytes + seg.nbytes) / 2 ** 20)))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        return child(sys.argv[2:])
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--cases", type=int, default=4, help="cases per configuration (evenly spaced)")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--tmp", default=None, help="where to write (default: a new temporary directory)")
    ap.add_argument("--csv")
    ap.add_argument("--memory", action="store_true")
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    tmp = tempfile.mkdtemp(prefix="tesela-write-", dir=args.tmp)
    rows = []
    try:
        for ds_name, cfg in CASES:
            if args.only and f"{ds_name}:{cfg}" not in args.only:
                continue
            folder = join(args.root, ds_name, "nnUNetPlans_" + cfg)
            if not os.path.isdir(folder):
                continue
            cm = PlansManager(join(args.root, ds_name, "nnUNetPlans.json")).get_configuration(cfg)
            idents = nnUNetDatasetBlosc2.get_identifiers(folder)
            sizes = sorted(idents, key=lambda i: os.path.getsize(join(folder, i + ".b2nd")))
            pick = [sizes[int(round(k))] for k in np.linspace(0, len(sizes) - 1, min(args.cases, len(sizes)))]
            times = {"blosc2": [], "tesela": []}
            nbytes = 0
            identical = True
            for ident in pick:
                data, seg, props = load(folder, ident)
                nbytes += data.nbytes + seg.nbytes
                kw = params(data, seg, cm.patch_size)
                best = {}
                for r in range(args.reps):
                    for be in (("blosc2", "tesela") if r % 2 == 0 else ("tesela", "blosc2")):
                        out = join(tmp, f"{be}_{ident}")
                        t = save(be, data, seg, props, out, kw)
                        best.setdefault(be, []).append(t)
                for suffix, arr in ((".b2nd", data), ("_seg.b2nd", seg)):
                    fb, ft = join(tmp, f"blosc2_{ident}{suffix}"), join(tmp, f"tesela_{ident}{suffix}")
                    identical &= chunk_blocks(fb) == chunk_blocks(ft)
                    identical &= tesela.open(fb).verify() == tesela.open(ft).verify()
                    identical &= np.array_equal(tesela.open(ft).read(), arr) and np.array_equal(tesela.open(fb).read(), arr)
                for be in times:
                    times[be].append(float(np.median(best[be])))
                    for suffix in (".b2nd", "_seg.b2nd", PROPERTIES):
                        os.remove(join(tmp, f"{be}_{ident}{suffix}"))
            tb, tt = sum(times["blosc2"]), sum(times["tesela"])
            row = dict(dataset=ds_name, config=cfg, cases=len(pick), input_mib=nbytes / 2 ** 20,
                       blosc2_s=tb, tesela_s=tt, speedup=tb / tt, blosc2_mib_s=nbytes / 2 ** 20 / tb,
                       tesela_mib_s=nbytes / 2 ** 20 / tt, same_blocks=identical, reps=args.reps)
            if args.memory:
                ident = sizes[-1]
                for be in ("blosc2", "tesela"):
                    out = join(tmp, f"mem_{be}_{ident}")
                    r = subprocess.run([sys.executable, "-I", os.path.abspath(__file__), "--child", folder, ident,
                                        json.dumps(list(cm.patch_size)), be, out],
                                       check=True, capture_output=True, text=True)
                    m = json.loads(r.stdout.strip().splitlines()[-1])
                    row[f"{be}_peak_added_mib"] = m["peak_added_mib"]
                    row["memory_case_input_mib"] = m["input_mib"]
                    for suffix in (".b2nd", "_seg.b2nd", PROPERTIES):
                        os.remove(out + suffix)
            rows.append(row)
            mem = ""
            if args.memory:
                mem = (f" | peak added (largest case, {row['memory_case_input_mib']:.0f} MiB in): blosc2 "
                       f"{row['blosc2_peak_added_mib']:.0f} MiB, tesela {row['tesela_peak_added_mib']:.0f} MiB")
            print(f"{ds_name:24s} {cfg:10s} {len(pick)} cases {nbytes / 2 ** 20:7.0f} MiB  blosc2 {tb:6.2f} s  "
                  f"tesela {tt:6.2f} s  x{tb / tt:5.2f}  same blocks={identical}{mem}", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if args.csv and rows:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            w.writeheader()
            w.writerows(rows)
        print("wrote", args.csv, "on", platform.machine(), platform.processor() or "")


if __name__ == "__main__":
    main()
