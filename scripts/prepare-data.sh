#!/usr/bin/env bash
# Downloads four Medical Segmentation Decathlon tasks and preprocesses them with nnU-Net v2 (2d and 3d_fullres),
# as used by the benchmarks in bench/ and docs/evaluation.md. About 2.3 GB of downloads and 6 GB of disk.
#
# Usage: scripts/prepare-data.sh [DATA_DIR]      (default: ./data; needs nnunetv2 installed)
#
# The MSD data is licensed CC BY-SA 4.0 (http://medicaldecathlon.com); it is not part of this repository.
set -euo pipefail

DATA=$(realpath -m "${1:-data}")
MIRROR=https://msd-for-monai.s3-us-west-2.amazonaws.com
mkdir -p "$DATA/msd" "$DATA/nnunet/raw" "$DATA/nnunet/preprocessed" "$DATA/nnunet/results"
export nnUNet_raw="$DATA/nnunet/raw" nnUNet_preprocessed="$DATA/nnunet/preprocessed" \
       nnUNet_results="$DATA/nnunet/results"

for task in Task02_Heart Task04_Hippocampus Task05_Prostate Task09_Spleen; do
    id=$((10#${task:4:2}))
    if [ ! -d "$DATA/msd/$task" ]; then
        curl -fL --retry 3 -o "$DATA/msd/$task.tar" "$MIRROR/$task.tar"
        tar -xf "$DATA/msd/$task.tar" -C "$DATA/msd"
        rm "$DATA/msd/$task.tar"
    fi
    if [ ! -d "$nnUNet_raw/$(printf 'Dataset%03d' "$id")_${task:7}" ]; then
        nnUNetv2_convert_MSD_dataset -i "$DATA/msd/$task"
    fi
    # Preprocessed with nnU-Net's own (python-blosc2) writer: these are the reference files.
    nnUNetv2_plan_and_preprocess -d "$id" -c 2d 3d_fullres --verify_dataset_integrity \
        2>&1 | tee "$DATA/nnunet/preprocess_$id.log"
done
echo "nnU-Net preprocessed data in $nnUNet_preprocessed"
