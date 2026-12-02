# Checks of this code against what is saved

Each row is a run on the server whose record lies in the folder named. A check is listed here only once its result has been read.

| Date | Commit | Check | Result | Folder on the server |
|---|---|---|---|---|
| 2026-12-02 | `bf88206` | `end_to_end/smoke_test.py`: every stage once on tiny inputs, each reading what the one before it wrote (pretraining, fine-tuning of both arms, predictions of the validation set, analysis, figures) | all 7 steps finished, in about three and a half minutes | `/scratch90/chris_/end_to_end_smoke_test_2026-12-02/` |
| 2026-12-02 | `069bc67` | `end_to_end/rerun_analyses.py --seed 0`: the six experiments, the reviewers' additions, the analysis by study and the prediction sets by study run again from the saved predictions of Test Set 2; every CSV file compared with the saved one | all 11 CSV files identical, byte for byte; every package at the version of the saved run | `/scratch90/chris_/rerun_seed0_analyses_2026-12-02/` (`comparison.txt`, `rerun_record.json`) |

## What the rerun of seed 0 establishes

The code at `069bc67`, which is the code of the results commits plus the tidying of 2026-12-02, gives the saved seed 0 files exactly: `numbers.csv`, `comparisons.csv`, `thresholds.csv` and `splits.csv` of the six experiments, `additions.csv`, `by_study.csv`, `sets_by_study.csv` and the count and split files beside them. The intervals and p-values in those files rest on all 10,000 resamplings, so identical files mean the whole computation was repeated, not a part of it.

It does not cover: the analyses of seeds 1 to 4; the steps before the analyses (pretraining, fine-tuning, prediction), which the smoke test runs but does not compare with saved outputs; and the step after them, from the CSV files to the tables of the paper.

## A note on durations

The rerun took 1 hour 23 minutes: six experiments 34 minutes, additions 33, by study 1, sets by study 15. The saved record of the six experiments gives 175 minutes for the same work. The machine was shared on both days; the difference is speed, not the amount computed.
