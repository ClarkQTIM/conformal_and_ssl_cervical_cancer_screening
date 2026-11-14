#!/bin/bash
# Start one fine-tuning command on one GPU so that it keeps running after you log out.
#
# Usage:
#   launch/stage2_start_in_background.sh <GPU index> <log file> <command ...>
# Example:
#   launch/stage2_start_in_background.sh 1 /scratch90/chris_/ssl_conformal_minimal_reproduction_outputs/stage2/logs/densenet121_dino_seed0.log \
#       python stage2/finetune.py --config configs/stage2_densenet121_dino.json --seed 0 \
#       --input-list-sha256 <hash> --num-workers 10 --device cuda:0
#
# The log file receives everything the command prints (counts, losses and
# timings; no image names). Keep it OUTSIDE this repo, or the repo would no
# longer be clean, and outside the run's own folder, which must be empty at the start.
set -euo pipefail

if [ "$#" -lt 3 ]; then
    echo "usage: launch/stage2_start_in_background.sh <GPU index> <log file> <command ...>" >&2
    exit 1
fi

GPU_INDEX="$1"
LOG_FILE="$2"
shift 2

HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$(dirname "$LOG_FILE")"

nohup "$HERE/stage2_with_gpu.sh" "$GPU_INDEX" "$@" >> "$LOG_FILE" 2>&1 &
echo "started in the background, process id $!"
echo "follow it with: tail -f $LOG_FILE"
