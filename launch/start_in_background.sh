#!/bin/bash
# Start one command on one GPU so that it keeps running after you log out.
#
# Usage:
#   launch/start_in_background.sh <GPU index> <port> <log file> <command ...>
# Example:
#   launch/start_in_background.sh 0 29501 /scratch90/chris_/ssl_conformal_minimal_reproduction_outputs/stage1/logs/dino_resnet50.log \
#       python stage1/pretrain_dino.py --config configs/stage1_resnet50.json
#
# The log file receives everything the command prints (losses and timings, no
# image names). Keep it OUTSIDE this repo, or the repo would no longer be clean,
# and outside the run's own output folder, which must be empty at a fresh start.
set -euo pipefail

if [ "$#" -lt 4 ]; then
    echo "usage: launch/start_in_background.sh <GPU index> <port> <log file> <command ...>" >&2
    exit 1
fi

GPU_INDEX="$1"
PORT="$2"
LOG_FILE="$3"
shift 3

HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$(dirname "$LOG_FILE")"

nohup "$HERE/with_gpu.sh" "$GPU_INDEX" "$PORT" "$@" >> "$LOG_FILE" 2>&1 &
echo "started in the background, process id $!"
echo "follow it with: tail -f $LOG_FILE"
