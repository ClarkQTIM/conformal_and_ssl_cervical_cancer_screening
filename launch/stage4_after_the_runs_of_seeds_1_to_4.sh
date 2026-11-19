#!/bin/bash
# After the fine-tuning runs of seeds 1 to 4: their test2 predictions, the analysis of each seed,
# and the table over the five seeds (analysis plan, section 9.8).
#
# Usage, on ophlslcec08, from a clean clone, with the dr_ssl_sl environment active:
#   nohup launch/stage4_after_the_runs_of_seeds_1_to_4.sh > <a log file outside the repo> 2>&1 &
#
# Why this script exists: the last runs of seeds 1 to 4 end in the middle of the night. What follows them
# needs no decision by anyone: one prediction for each run, one analysis for each seed, one table. Without
# this script each of those steps would wait for a person to paste the next command.
#
# What it does, in this order:
#   1. It starts the seed 0 analysis without the images whose box was cut (plan 9.8); that needs no new run.
#   2. Until all 24 runs of seeds 1 to 4 have a test2 prediction: every few minutes it looks which runs are
#      finished and starts their predictions, a few at a time, on one card of this server. The runs
#      themselves may be training on other servers; this script only reads their folders.
#   3. Then the analysis of the six experiments for each of the seeds 1 to 4, side by side, on the CPU.
#   4. Then the table over the five seeds.
#
# What it never does: start, stop or change a training run; remove, rename or overwrite anything; start a
# prediction on a card that holds someone else's job; carry on after something went wrong. If a prediction
# or an analysis fails, it stops and says why in its log.
#
# How it knows where a prediction or an analysis stands, from two files next to each other in the log folder:
#   <name>.log            what the step printed; a finished step ends with "Prediction finished" or "Analysis finished"
#   <name>.exit_status    written when the step's process has ended, whatever the outcome; holds its exit status
# No log: not started. A log with the last line: finished. A log without it and no exit status: still
# running. An exit status and no last line: failed, and the script stops. Because this is read from files,
# the script can be started again after a stop: what is finished is not repeated, what is running is waited for.
# Do not start a prediction or analysis of seeds 1 to 4 by hand while it runs: one started by hand writes no
# exit status, so if it failed the script would wait for it until it gives up.
#
# Everything it prints is counts, names of runs and times. No image and no woman is named.
set -euo pipefail
cd "$(dirname "$0")/.."

SERVER=ophlslcec08          # the test2 predictions of all models are made on one kind of GPU (plan, amendment 1)
GPU=1
OUT2=/scratch90/chris_/ssl_conformal_minimal_reproduction_outputs/stage2
S3=/scratch90/chris_/ssl_conformal_minimal_reproduction_outputs/stage3
S4=/scratch90/chris_/ssl_conformal_minimal_reproduction_outputs/stage4
INPUT_LIST_SHA256=294587a829a9dbde5bc0b8b8fa8dadc4389bfe7a636c511a41436365b7816af3
PREDICTIONS_AT_ONCE=4
WORKERS_OF_A_PREDICTION=8
MIB_THE_CARD_MUST_HAVE_FREE=12000
SECONDS_BETWEEN_LOOKS=300
GIVE_UP_AFTER_HOURS=36

ALL_RUNS=""
for seed in 1 2 3 4; do
  for architecture in resnet50 densenet121 efficientnet_v2_s; do
    for arm in supervised dino; do
      ALL_RUNS="$ALL_RUNS ${architecture}_${arm}_seed${seed}"
    done
  done
done
NUMBER_OF_RUNS=$(echo $ALL_RUNS | wc -w)
ANALYSES="seed0_without_cut_boxes seed1 seed2 seed3 seed4"

say() { echo "$(date '+%F %T')  $*"; }
stop() { say "STOPPED: $*"; exit 1; }

run_is_finished() {
  # the four files stage3/predict.py asks of a finished run
  local folder=$OUT2/runs/$1
  [ -f $folder/run_finished.json ] && [ -f $folder/best_metric_model.pth ] && [ -f $folder/effective_config.json ] && [ -f $folder/input_list_used.json ]
}

# where a step stands: not_started, running, finished or failed.  $1: its log file.  $2: the last line of a finished step.
state_of_a_step() {
  if [ ! -e $1 ]; then
    echo not_started
  elif grep -q "$2" $1; then
    echo finished
  elif [ -e ${1%.log}.exit_status ]; then
    echo failed
  else
    echo running
  fi
}
state_of_the_prediction() { state_of_a_step $S3/logs/predict_test2_$1.log "Prediction finished"; }
state_of_the_analysis() { state_of_a_step $S4/logs/six_experiments_$1.log "Analysis finished"; }

card_can_take_a_prediction() {
  local not_yours free
  not_yours=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i $GPU | while read pid; do [ -n "$pid" ] || continue; ps -o uid= -p $pid 2>/dev/null || echo unknown; done | grep -c -v "^ *$(id -u)$" || true)
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $GPU | tr -d ' ')
  [ "$not_yours" = "0" ] && [ "$free" -gt $MIB_THE_CARD_MUST_HAVE_FREE ]
}

start_prediction() {
  local log=$S3/logs/predict_test2_$1.log
  [ ! -e $S3/predictions_test2/$1 ] || stop "$S3/predictions_test2/$1 exists, and there is no log of a prediction that made it"
  (
    status=0
    launch/stage2_with_gpu.sh $GPU python stage3/predict.py --config configs/stage3_test2.json \
        --run-folder $OUT2/runs/$1 --input-list-sha256 $INPUT_LIST_SHA256 \
        --num-workers $WORKERS_OF_A_PREDICTION --device cuda:0 > $log 2>&1 || status=$?
    echo $status > ${log%.log}.exit_status
  ) &
  say "prediction started: $1"
}

start_analysis() {
  local log=$S4/logs/six_experiments_$1.log
  [ ! -e $S4/six_experiments_$1 ] || stop "$S4/six_experiments_$1 exists, and there is no log of an analysis that made it"
  (
    status=0
    python stage4/six_experiments.py --config configs/stage4_six_experiments_$1.json > $log 2>&1 || status=$?
    echo $status > ${log%.log}.exit_status
  ) &
  say "analysis started: $1"
}

stop_if_gone_on_too_long() {
  if [ $(( ($(date +%s) - STARTED_AT) / 3600 )) -ge $GIVE_UP_AFTER_HOURS ]; then
    stop "gave up after $GIVE_UP_AFTER_HOURS hours. $1"
  fi
}

# ---------------------------------------------------------------------------- before anything is started
[ "$(hostname)" = "$SERVER" ] || stop "this is $(hostname), not $SERVER"
[ "$(python -c 'import torch; print(torch.__version__)')" = "2.2.2+cu121" ] || stop "the dr_ssl_sl environment is not active"
[ "$(git status --porcelain | wc -l)" = "0" ] || stop "the repo has changed or untracked files"
[ "$(sha256sum $OUT2/input_list/input_list.csv | cut -c1-64)" = "$INPUT_LIST_SHA256" ] || stop "the input list is not the one the runs used"
[ "$(state_of_the_analysis seed0)" = "finished" ] || stop "the seed 0 analysis is not finished ($S4/logs/six_experiments_seed0.log); the table needs it"
[ ! -e $S4/table_over_seeds ] || stop "$S4/table_over_seeds exists already"
mkdir -p $S3/logs $S4/logs
STARTED_AT=$(date +%s)
say "Started on $(hostname), commit $(git rev-parse --short HEAD). $NUMBER_OF_RUNS runs of seeds 1 to 4; predictions on card $GPU, at most $PREDICTIONS_AT_ONCE at once."

# ---------------------------------------------------------------------------- 1. seed 0 without the cut boxes
case "$(state_of_the_analysis seed0_without_cut_boxes)" in
  not_started) start_analysis seed0_without_cut_boxes ;;
  failed) stop "the analysis seed0_without_cut_boxes failed earlier; see $S4/logs/six_experiments_seed0_without_cut_boxes.log. Rename its log, its exit status and its folder before starting this script again." ;;
  *) say "analysis seed0_without_cut_boxes: $(state_of_the_analysis seed0_without_cut_boxes) already" ;;
esac

# ---------------------------------------------------------------------------- 2. the predictions, as the runs finish
while true; do
  runs_finished=0
  predictions_finished=0
  predictions_running=0
  for run in $ALL_RUNS; do
    if run_is_finished $run; then runs_finished=$((runs_finished + 1)); fi
    case "$(state_of_the_prediction $run)" in
      finished) predictions_finished=$((predictions_finished + 1)) ;;
      running) predictions_running=$((predictions_running + 1)) ;;
      failed) stop "the test2 prediction of $run failed (exit status $(cat $S3/logs/predict_test2_$run.exit_status)); see $S3/logs/predict_test2_$run.log. Predictions still running are left to finish. Rename its log, its exit status and its folder before starting this script again." ;;
    esac
  done

  card_was_refused=no
  for run in $ALL_RUNS; do
    if [ $predictions_running -ge $PREDICTIONS_AT_ONCE ] || [ $card_was_refused = yes ]; then break; fi
    if [ "$(state_of_the_prediction $run)" = "not_started" ] && run_is_finished $run; then
      if card_can_take_a_prediction; then
        start_prediction $run
        predictions_running=$((predictions_running + 1))
        sleep 2
      else
        card_was_refused=yes
        say "no prediction started in this round: card $GPU holds a job that is not yours, or has less than $MIB_THE_CARD_MUST_HAVE_FREE MiB free"
      fi
    fi
  done

  if [ $predictions_finished -eq $NUMBER_OF_RUNS ]; then
    say "all $NUMBER_OF_RUNS predictions are finished"
    break
  fi
  say "runs finished: $runs_finished of $NUMBER_OF_RUNS. Predictions finished: $predictions_finished, running: $predictions_running."
  stop_if_gone_on_too_long "$predictions_finished of $NUMBER_OF_RUNS predictions are finished."
  sleep $SECONDS_BETWEEN_LOOKS
done

# ---------------------------------------------------------------------------- 3. the analysis of each seed
for name in seed1 seed2 seed3 seed4; do
  case "$(state_of_the_analysis $name)" in
    not_started) start_analysis $name ;;
    *) say "analysis $name: $(state_of_the_analysis $name) already" ;;
  esac
done
while true; do
  analyses_finished=0
  for name in $ANALYSES; do
    case "$(state_of_the_analysis $name)" in
      finished) analyses_finished=$((analyses_finished + 1)) ;;
      failed) stop "the analysis $name failed (exit status $(cat $S4/logs/six_experiments_$name.exit_status)); see $S4/logs/six_experiments_$name.log. Analyses still running are left to finish. Rename its log, its exit status and its folder before starting this script again." ;;
    esac
  done
  if [ $analyses_finished -eq $(echo $ANALYSES | wc -w) ]; then
    say "all $analyses_finished analyses are finished"
    break
  fi
  stop_if_gone_on_too_long "$analyses_finished of $(echo $ANALYSES | wc -w) analyses are finished."
  sleep 60
done

# ---------------------------------------------------------------------------- 4. the table over the seeds
python stage4/table_over_seeds.py --config configs/stage4_table_over_seeds.json > $S4/logs/table_over_seeds.log 2>&1 \
    || stop "the table over the seeds was not made; see $S4/logs/table_over_seeds.log"
say "ALL DONE. The table: $S4/table_over_seeds/table_over_seeds.txt. The report of each seed: $S4/six_experiments_seed<1 to 4>/report.txt and $S4/six_experiments_seed0_without_cut_boxes/report.txt."
