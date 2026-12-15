"""nnU-Net's own training data loader, python-blosc2 against Tesela.

Builds nnUNetDataLoader exactly as nnUNetTrainer does (initial patch size enlarged for rotation and scaling,
foreground oversampling 0.33, batch size from the plans) with transforms=None, so the time measured is that of
reading cases and cropping patches. Both backends draw the same patches (same seeds); the script checks that
they return bit-identical batches before timing them.

Rounds alternate between the backends (A B A B ...) so that drift in machine state affects both alike. Reported:
median time per batch per backend and the speed-up with a 95% bootstrap confidence interval over rounds.

Usage: python -I bench/loader.py <nnUNet_preprocessed> [--seconds S] [--rounds R] [--csv out.csv] [--only DS:CFG ...]
"""
import argparse
import csv
import os
import platform
import sys
import time

import numpy as np

os.environ.setdefault("nnUNet_raw", "/nonexistent")
os.environ.setdefault("nnUNet_results", "/nonexistent")

import torch  # noqa: E402
from batchgenerators.utilities.file_and_folder_operations import join, load_json  # noqa: E402
from nnunetv2.configuration import ANISO_THRESHOLD  # noqa: E402
from nnunetv2.training.data_augmentation.compute_initial_patch_size import get_patch_size  # noqa: E402
from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader  # noqa: E402
from nnunetv2.training.dataloading.nnunet_dataset import nnUNetDatasetBlosc2  # noqa: E402
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager  # noqa: E402

import tesela.nnunet  # noqa: E402

CASES = [("Dataset004_Hippocampus", "3d_fullres"), ("Dataset004_Hippocampus", "2d"),
         ("Dataset005_Prostate", "3d_fullres"), ("Dataset005_Prostate", "2d"),
         ("Dataset002_Heart", "3d_fullres"), ("Dataset002_Heart", "2d"),
         ("Dataset009_Spleen", "3d_fullres"), ("Dataset009_Spleen", "2d")]


def initial_patch_size(patch_size):
    """nnUNetTrainer.configure_rotation_dummyDA_mirroring_and_inital_patch_size, without the mirroring."""
    dim = len(patch_size)
    if dim == 2:
        rot = (-15. / 360 * 2. * np.pi, 15. / 360 * 2. * np.pi) if max(patch_size) / min(patch_size) > 1.5 else \
            (-np.pi, np.pi)
        dummy = False
    else:
        dummy = (max(patch_size) / patch_size[0]) > ANISO_THRESHOLD
        rot = (-np.pi, np.pi) if dummy else (-30. / 360 * 2. * np.pi, 30. / 360 * 2. * np.pi)
    ips = get_patch_size(patch_size[-dim:] if not dummy else patch_size[1:], rot, rot, rot, (0.85, 1.25))
    if dummy:
        ips = [patch_size[0], *ips]
    return [int(i) for i in ips]


def backend(name):
    if name == "tesela":
        tesela.nnunet.enable()
    else:
        tesela.nnunet.disable()


def batches(dl, n, seed):
    np.random.seed(seed)
    return [dl.generate_train_batch() for _ in range(n)]


def bootstrap_ratio(a, b, n=10000, seed=0):
    """95% CI of median(a) / median(b) by resampling rounds."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)
    r = [np.median(rng.choice(a, a.size)) / np.median(rng.choice(b, b.size)) for _ in range(n)]
    return np.percentile(r, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--seconds", type=float, default=4.0, help="time per round and backend")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--csv")
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    torch.set_num_threads(1)
    rows = []
    for ds_name, cfg in CASES:
        if args.only and f"{ds_name}:{cfg}" not in args.only:
            continue
        folder = join(args.root, ds_name, "nnUNetPlans_" + cfg)
        if not os.path.isdir(folder):
            continue
        pm = PlansManager(join(args.root, ds_name, "nnUNetPlans.json"))
        cm = pm.get_configuration(cfg)
        lm = pm.get_label_manager(load_json(join(args.root, ds_name, "dataset.json")))
        ds = nnUNetDatasetBlosc2(folder)
        ips = initial_patch_size(cm.patch_size)
        dl = nnUNetDataLoader(ds, cm.batch_size, ips, cm.patch_size, lm, oversample_foreground_percent=0.33,
                              transforms=None)
        # Same patches, same bytes.
        out = {}
        for be in ("blosc2", "tesela"):
            backend(be)
            out[be] = batches(dl, 3, 1234)
        for x, y in zip(out["blosc2"], out["tesela"]):
            assert list(x["keys"]) == list(y["keys"])
            assert torch.equal(x["data"], y["data"]) and torch.equal(x["target"], y["target"]), "batches differ"
        times = {"blosc2": [], "tesela": []}
        for r in range(args.rounds):
            for be in (("blosc2", "tesela") if r % 2 == 0 else ("tesela", "blosc2")):
                backend(be)
                np.random.seed(100 + r)
                dl.generate_train_batch()  # warm
                n, t0 = 0, time.perf_counter()
                while time.perf_counter() - t0 < args.seconds:
                    dl.generate_train_batch()
                    n += 1
                times[be].append((time.perf_counter() - t0) / n)
        mb, mt = np.median(times["blosc2"]), np.median(times["tesela"])
        lo, hi = bootstrap_ratio(times["blosc2"], times["tesela"])
        row = dict(dataset=ds_name, config=cfg, patch=cm.patch_size, initial_patch=ips, batch_size=cm.batch_size,
                   blosc2_ms_per_batch=mb * 1e3, tesela_ms_per_batch=mt * 1e3, speedup=mb / mt, ci_low=lo, ci_high=hi,
                   rounds=args.rounds)
        rows.append(row)
        print(f"{ds_name:24s} {cfg:10s} bs={cm.batch_size:3d} blosc2 {mb * 1e3:8.2f} ms  tesela {mt * 1e3:8.2f} ms  "
              f"x{mb / mt:5.2f} [{lo:.2f}, {hi:.2f}]", flush=True)
    backend("blosc2")
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print("wrote", args.csv, "on", platform.machine(), platform.processor() or "")


if __name__ == "__main__":
    main()
