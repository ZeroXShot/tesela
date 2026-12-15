"""Whole-array reads and file opens, python-blosc2 against Tesela.

For a sample of cases of each configuration, times: opening a file (header and chunk index), and decoding the whole
array into a new NumPy array with 1 and with 4 threads (blosc2: dparams nthreads; Tesela: read(threads=...)),
Tesela through positional reads and through a memory map. Each measurement is the median of --reps repetitions,
backends interleaved. Results are checked to be identical.

With --cold, the file's pages are dropped from the page cache before every repetition (posix_fadvise DONTNEED,
which needs no privileges but only drops clean, unmapped pages), so reads come from the storage device; python-blosc2
then reads ahead with 4 I/O threads (blosc2.set_prefetch(4)), as nnU-Net enables it.

Usage: python -I bench/read.py <nnUNet_preprocessed> [--cases N] [--reps R] [--cold] [--csv out.csv]
                               [--only DS:CFG ...]
"""
import argparse
import csv
import os
import platform
import time

import blosc2
import numpy as np

import tesela

CASES = [("Dataset004_Hippocampus", "3d_fullres"), ("Dataset005_Prostate", "3d_fullres"),
         ("Dataset002_Heart", "3d_fullres"), ("Dataset009_Spleen", "3d_fullres"), ("Dataset009_Spleen", "2d")]


def drop(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def timed(fn, path, cold):
    if cold:
        drop(path)
    t = time.perf_counter()
    r = fn()
    return time.perf_counter() - t, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--cases", type=int, default=6)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--cold", action="store_true")
    ap.add_argument("--csv")
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    if args.cold:
        blosc2.set_prefetch(4)
    rows = []
    for ds_name, cfg in CASES:
        if args.only and f"{ds_name}:{cfg}" not in args.only:
            continue
        folder = os.path.join(args.root, ds_name, "nnUNetPlans_" + cfg)
        if not os.path.isdir(folder):
            continue
        files = sorted(os.path.join(folder, f) for f in os.listdir(folder) if f.endswith(".b2nd"))
        files = sorted(files, key=os.path.getsize)
        files = [files[int(round(k))] for k in np.linspace(0, len(files) - 1, min(args.cases, len(files)))]
        variants = {
            "open blosc2": lambda p, t: blosc2.open(p, mode="r", mmap_mode="r", dparams={"nthreads": 1}),
            "open tesela": lambda p, t: tesela.open(p),
            "open tesela-mmap": lambda p, t: tesela.open(p, mmap=True),
            "read blosc2": lambda p, t: blosc2.open(p, mode="r", mmap_mode="r", dparams={"nthreads": t})[...],
            "read tesela": lambda p, t: tesela.open(p).read(threads=t),
            "read tesela-mmap": lambda p, t: tesela.open(p, mmap=True).read(threads=t),
        }
        totals = {}
        nbytes = 0
        for path in files:
            ref = blosc2.open(path, mode="r")[...]
            nbytes += ref.nbytes
            for threads in (1, 4):
                times = {}
                for rep in range(args.reps):
                    order = list(variants.items())
                    if rep % 2:
                        order.reverse()
                    for name, fn in order:
                        if name.startswith("open") and threads != 1:
                            continue
                        dt, r = timed(lambda: fn(path, threads), path, args.cold)
                        if name.startswith("read") and rep == 0:
                            assert r.dtype == ref.dtype and np.array_equal(r, ref), (name, path)
                        times.setdefault(name, []).append(dt)
                        del r
                for name, ts in times.items():
                    key = name if name.startswith("open") else f"{name} x{threads}"
                    totals[key] = totals.get(key, 0.0) + float(np.median(ts))
        row = dict(dataset=ds_name, config=cfg, files=len(files), mib=nbytes / 2 ** 20, cold=args.cold,
                   reps=args.reps)
        row.update({k.replace(" ", "_") + "_ms": v * 1e3 / len(files) for k, v in totals.items()})
        rows.append(row)
        print(f"{ds_name:24s} {cfg:10s} {len(files)} files, {nbytes / 2 ** 20 / len(files):6.1f} MiB each, "
              f"{'cold' if args.cold else 'warm'} (ms per file)")
        for k in sorted(totals):
            print(f"    {k:26s} {totals[k] * 1e3 / len(files):9.2f}")
    if args.csv and rows:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            w.writeheader()
            w.writerows(rows)
        print("wrote", args.csv, "on", platform.machine(), platform.processor() or "")


if __name__ == "__main__":
    main()
