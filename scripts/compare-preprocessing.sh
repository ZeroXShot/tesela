#!/usr/bin/env bash
# Preprocesses datasets twice with the installed nnU-Net, once with its own writer (python-blosc2) and once
# through Tesela with the same plans, and compares the two folders file by file (bench/compare_preprocessed.py).
# This is how docs/evaluation.md checks nnU-Net 2.8.1 end to end; it works with any nnU-Net version Tesela
# supports.
#
# Usage: scripts/compare-preprocessing.sh OUT_DIR DATASET_ID...    e.g. scripts/compare-preprocessing.sh /tmp/cmp 4 5 2
#
# Needs nnunetv2 and tesela installed in the active Python environment, and nnUNet_raw pointing at converted
# datasets (scripts/prepare-data.sh). Writes OUT_DIR/blosc2, OUT_DIR/tesela and OUT_DIR/compare.txt; exits 1 if
# any file differs. NP sets the preprocessing processes per configuration (default 4).
set -euo pipefail

OUT=$(realpath -m "${1:?usage: $0 OUT_DIR DATASET_ID...}")
shift
[ $# -gt 0 ] || { echo "usage: $0 OUT_DIR DATASET_ID..." >&2; exit 2; }
: "${nnUNet_raw:?set nnUNet_raw to the converted datasets}"
HERE=$(dirname "$(realpath "$0")")
export nnUNet_results="$OUT/results"
NP=${NP:-4}
mkdir -p "$OUT/blosc2" "$OUT/tesela" "$nnUNet_results"
exec > >(tee "$OUT/compare.txt") 2>&1
status=0
python -I -c "import importlib.metadata as m; print('nnunetv2', m.version('nnunetv2'), '| blosc2', m.version('blosc2'), '| tesela', m.version('tesela'))"
for id in "$@"; do
    # The reference: nnU-Net's own planning and preprocessing.
    export nnUNet_preprocessed="$OUT/blosc2"
    nnUNetv2_plan_and_preprocess -d "$id" -c 2d 3d_fullres -np "$NP" "$NP" > "$OUT/blosc2_$id.log" 2>&1
    ds=$(basename "$(ls -d "$OUT/blosc2/$(printf 'Dataset%03d' "$id")"_*)")
    # Tesela: the same plans, fingerprint and ground truth; only the preprocessing runs again.
    mkdir -p "$OUT/tesela/$ds"
    cp "$OUT/blosc2/$ds/"{nnUNetPlans.json,dataset.json,dataset_fingerprint.json} "$OUT/tesela/$ds/"
    cp -r "$OUT/blosc2/$ds/gt_segmentations" "$OUT/tesela/$ds/"
    export nnUNet_preprocessed="$OUT/tesela"
    tesela-nnunet nnUNetv2_preprocess -d "$id" -c 2d 3d_fullres -np "$NP" "$NP" > "$OUT/tesela_$id.log" 2>&1
    echo "== $ds (2d, 3d_fullres)"
    python -I "$HERE/../bench/compare_preprocessed.py" "$OUT/blosc2/$ds" "$OUT/tesela/$ds" || status=1
done
exit "$status"
