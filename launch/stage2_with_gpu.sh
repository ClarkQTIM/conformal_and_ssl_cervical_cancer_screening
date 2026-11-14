#!/bin/bash
# Run one fine-tuning command on one GPU, with the environment variables it needs.
#
# Usage:
#   launch/stage2_with_gpu.sh <GPU index> <command ...>
# Example:
#   launch/stage2_with_gpu.sh 1 python stage2/finetune.py --config configs/stage2_densenet121_dino.json \
#       --seed 0 --input-list-sha256 <hash> --num-workers 10 --device cuda:0
#
# The GPU index is the number that nvidia-smi shows. On a shared server, check
# with nvidia-smi which cards are yours before you choose.
#
# Why each variable is set (stage2/finetune.py checks all of them and stops if one is missing):
#   CUDA_DEVICE_ORDER=PCI_BUS_ID      makes torch number the GPUs as nvidia-smi does. Without it,
#                                     "GPU 1" for torch can be another card than "GPU 1" in nvidia-smi.
#   CUDA_VISIBLE_DEVICES              the run sees this one card only, and calls it cuda:0.
#   PYTHONUNBUFFERED=1                log lines reach the log file when they are printed, not in blocks.
#   NUMPY_MADVISE_HUGEPAGE=0          without it, NumPy asks the kernel for "huge pages" for every large
#                                     array. On a busy server the kernel then spent its time rearranging
#                                     memory, and image loading crawled (pretraining launch of 2026-11-13).
#                                     The pixels are the same with and without it.
#   CUBLAS_WORKSPACE_CONFIG=:4096:8   torch needs it to give the same result every time on a GPU.
#   TMPDIR=/tmp                       a local disk for the loading workers' temporary files; on a
#                                     network disk they left ".nfs" files and error messages.
set -euo pipefail

if [ "$#" -lt 2 ]; then
    echo "usage: launch/stage2_with_gpu.sh <GPU index> <command ...>" >&2
    exit 1
fi

GPU_INDEX="$1"
shift 1

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$GPU_INDEX"
export PYTHONUNBUFFERED=1
export NUMPY_MADVISE_HUGEPAGE=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TMPDIR=/tmp

exec "$@"
