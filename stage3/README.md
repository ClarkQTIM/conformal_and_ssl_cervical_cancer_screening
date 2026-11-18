# Stage 3: predictions

One script, `stage3/predict.py`, runs one finished fine-tuning run over one partition and writes one
prediction file. `stage3/prediction_file.py` defines that file and checks it when it is read.

## The gate

**`test2` is predicted only after Chris has approved the analysis plan** (`claude/ANALYSIS_PLAN_DRAFT.md`,
"Approval"). The script cannot know whether he has; whoever runs it must. The smoke config predicts
part of `val`, which every run has already used to choose its kept epoch, so it may be run at any time.

The script computes no accuracy and no AUC and prints none. It prints counts.

## What a prediction is

For every image of the partition, in the order of the input list, 8 at a time:

1. one pass with dropout off (the "plain pass");
2. 50 passes with every dropout layer on (Monte Carlo dropout), by the 2024 function `monte_carlo_it`
   (`finetune_core/loop.py`, copied from `gray_zone/evaluate.py` lines 108 to 130). Before the 50 passes
   of each batch, torch's random numbers are set from the run's seed and the batch's number.

Batch normalisation uses its stored statistics in both. The images are prepared exactly as in
fine-tuning, without the random rotation and flip (`stage2/image_steps.py`).

## The prediction file, and which column is the Monte Carlo one

`predictions.csv`, one row per image. It is patient-level and stays on the server.

| Columns | What they hold |
|---|---|
| `image_name`, `partition`, `label`, `woman`, `box_was_cut` | copied from the input list; the partition is the true one |
| `plain_p0`, `plain_p1`, `plain_p2` | the plain pass: the probability of label 0, 1 and 2 |
| **`mc_mean_p0`, `mc_mean_p1`, `mc_mean_p2`** | **the mean of the 50 Monte Carlo passes: what every experiment uses** (Chris, 2026-11-18) |
| `mc00_p0` ... `mc49_p2` | each of the 50 passes, three columns per pass |

In 2024 the file held `pred` and `mc_epistemic_0` to `mc_epistemic_49`, each a list in one cell, and the
mean was computed later by the analysis code.

## What is checked before anything is written

- The run finished: its folder holds `run_finished.json`, `effective_config.json`, `input_list_used.json`
  and `best_metric_model.pth`.
- The kept file is the one the run recorded: the SHA-256 of the file and the SHA-256 of the tensors in
  it both equal the values in `run_finished.json`. Every tensor must then fit the network.
- The input list is the expected file (its SHA-256 is given on the command line) and is the one the
  run was trained from.
- The folder the prediction writes into is new or empty.

## Records next to the file

`prediction_record.json` (the run and its hashes, the input list and the counts of what was predicted,
the Monte Carlo settings, the SHA-256 of `predictions.csv`, the time taken, and that no image was
skipped), `effective_config.json`, `effective_transforms.json`, `environment.json`, `pip_freeze.txt`,
`run_start.json`.

## How to run it

Use a clone of the repo at this commit that no training run was started from. `$OUT2` is the Stage 2
output folder and `$H2` the input list's SHA-256, as in `stage2/README.md`.

### 1. Smoke prediction on `val`, twice (any time)

16 images of each class from `val`, 50 passes. Predicting twice must give the same file.

```bash
launch/stage2_with_gpu.sh <GPU index> python stage3/predict.py --config configs/stage3_smoke_test_val.json \
    --run-folder $OUT2/runs/resnet50_supervised_seed0 --input-list-sha256 $H2 --num-workers 4 --device cuda:0
```

It writes into `<stage3 outputs>/smoke_tests_val/resnet50_supervised_seed0` and prints the SHA-256 of
the file. Rename that folder (add `_first_time`), run the same line again, and compare the two
SHA-256 values: they must be equal.

### 2. `test2`, for each finished run (after the plan is approved)

```bash
launch/stage2_with_gpu.sh <GPU index> python stage3/predict.py --config configs/stage3_test2.json \
    --run-folder $OUT2/runs/<architecture>_<arm>_seed<seed> --input-list-sha256 $H2 --num-workers 8 --device cuda:0
```

It writes into `<stage3 outputs>/predictions_test2/<architecture>_<arm>_seed<seed>`.

## Tests

`tests/test_stage3_prediction_file.py` (10 tests) and `tests/test_stage3_predict.py` (12 tests, on the
CPU with a made-up run). Among them: the plain pass in the file is what the kept network gives for an
image run through it alone; the Monte Carlo passes of a batch can be redone by hand from the seed and
the batch's number; predicting again gives the same file whatever the number of workers; a kept model
file with one bit changed is refused and nothing is written.
