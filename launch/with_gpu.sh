#!/bin/bash
# Run one command on one GPU, with the environment variables the DINO code needs.
#
# Usage:
#   launch/with_gpu.sh <GPU index> <port> <command ...>
# Example:
#   launch/with_gpu.sh 0 29501 python stage1/pretrain_dino.py --config configs/stage1_resnet50.json
#
# Why this exists: the fork's DINO code runs as a "distributed" job even on a
# single GPU, and finds its (one-member) group through these variables. Each run
# on the same machine needs its own port, or two runs collide. The GPU is chosen
# with CUDA_VISIBLE_DEVICES, so inside the run it is always "GPU 0".
set -euo pipefail

if [ "$#" -lt 3 ]; then
    echo "usage: launch/with_gpu.sh <GPU index> <port> <command ...>" >&2
    exit 1
fi

GPU_INDEX="$1"
PORT="$2"
shift 2

export CUDA_VISIBLE_DEVICES="$GPU_INDEX"
export RANK=0
export WORLD_SIZE=1
export LOCAL_RANK=0
export MASTER_ADDR=127.0.0.1
export MASTER_PORT="$PORT"

exec "$@"
