# Checks of this code against what is saved

Each row is a run on the server whose record lies in the folder named. A check is listed here only once its result has been read.

| Date | Commit | Check | Result | Folder on the server |
|---|---|---|---|---|
| 2026-12-02 | `bf88206` | `end_to_end/smoke_test.py`: every stage once on tiny inputs, each reading what the one before it wrote (pretraining, fine-tuning of both arms, predictions of the validation set, analysis, figures) | all 7 steps finished, in about three and a half minutes | `/scratch90/chris_/end_to_end_smoke_test_2026-12-02/` |
| 2026-12-02 | `069bc67` | `end_to_end/rerun_analyses.py --seed 0`: the six experiments, the reviewers' additions, the analysis by study and the prediction sets by study run again from the saved predictions of Test Set 2; every CSV file compared with the saved one | all 11 CSV files identical, byte for byte; every package at the version of the saved run | `/scratch90/chris_/rerun_seed0_analyses_2026-12-02/` (`comparison.txt`, `rerun_record.json`) |
| 2026-12-02 | `069bc67` | `end_to_end/rerun_analyses.py` for seeds 1, 2, 3 and 4, four runs at the same time: the same four analyses run again from the saved predictions of each seed; every CSV file compared with the saved one | for each of the four seeds all 11 CSV files identical, byte for byte; every package at the version of the saved run | `/scratch90/chris_/rerun_seed1_analyses_2026-12-02/` to `rerun_seed4_analyses_2026-12-02/` (`comparison.txt`, `rerun_record.json`) |
| 2026-12-02 | `d59acaf` | `stage5/make_tables.py`: the 28 tables of the manuscript and of its supplement written from the saved outputs of the five seeds and the report of the input list | 56 files written (28 `.tex`, 28 `.csv`); the SHA-256 of all of them together, `20aae2bed865…35570171`, is the one obtained beforehand in the sandbox from copies of the same aggregate files | `/scratch90/chris_/ssl_conformal_minimal_reproduction_outputs/stage5/tables_v1/` (`tables_record.json`) |
| 2026-12-03 | `27feb0b` | `stage5/make_tables.py`: the 39 tables and, new, the 131 numbers quoted in the running text (`numbers.tex`, `numbers.csv`) | the 78 table files are the same, byte for byte, as those of `tables_v2`; the SHA-256 of `numbers.tex` (`6cd7860aa782…d2c2997b`) and of `numbers.csv` (`f2762571a64a…dc35be34`) are the ones obtained beforehand in the sandbox | `/scratch90/chris_/ssl_conformal_minimal_reproduction_outputs/stage5/tables_v3/` (`tables_record.json`) |
| 2026-12-03 | `b2ade52` | `stage5/make_tables.py`: the 39 tables, that is the 28 of the day before and eleven new supplementary tables (three of the primary seed, eight with every model of every seed) | 78 files written; the SHA-256 of all of them together, `1a63f8a9cf1f…85546320`, is the one obtained beforehand in the sandbox; the 28 `.tex` files of `tables_v1` are the same, byte for byte, in `tables_v2` | `/scratch90/chris_/ssl_conformal_minimal_reproduction_outputs/stage5/tables_v2/` (`tables_record.json`) |

## What the reruns of the five seeds establish

The code at `069bc67`, which is the code of the results commits plus the tidying of 2026-12-02, gives the saved files of all five seeds exactly: `numbers.csv`, `comparisons.csv`, `thresholds.csv` and `splits.csv` of the six experiments, `additions.csv`, `by_study.csv`, `sets_by_study.csv` and the count and split files beside them. The intervals and p-values in those files rest on all 10,000 resamplings, so identical files mean the whole computation was repeated, not a part of it.

It does not cover: the steps before the analyses (pretraining, fine-tuning, prediction), which the smoke test runs but does not compare with saved outputs; and the step after them, from the CSV files to the tables of the paper (for that step see the next section).

## A note on durations

The rerun of seed 0 took 1 hour 23 minutes: six experiments 34 minutes, additions 33, by study 1, sets by study 15. The saved record of the six experiments gives 175 minutes for the same work. The machine was shared on both days; the difference is speed, not the amount computed.

## What the run of the tables establishes

The saved outputs on the server give the same 28 tables as the copies of those outputs held in the sandbox, file for file. The table of the partitions could not be made in the sandbox from the real report of the input list, which is only on the server; there it was made from a stand-in holding the counts typed in the manuscript. That the server's files have the same hash therefore also shows that the report gives the manuscript's counts of the four partitions.

What these tables were compared with, and where they differ from the tables typed in the manuscript of 2026-12-02, is in the project document `claude/PART_B_TABLES.md`, not here: it concerns the manuscript, not this code.

At `d59acaf` the test suite did not run on the server: pytest could not load three test files of stage 5 (`test_stage5_make_tables.py`, `test_stage5_saved_outputs.py`, `test_stage5_tables.py`) and stopped before running anything. The three files imported their helper as `tests.made_up_saved_outputs`. In the sandbox the same three errors, and no others, appear as soon as another package named `tests` is on Python's search path, and the server's Python environment has such a package in its `site-packages` (seen on 2026-12-02). The next commit, `47bf8af`, imports the helper by its bare name, as the older test files do. `stage5/` and `configs/` are the same at both commits, so the tables of `d59acaf` stand.

At `47bf8af` the test suite ran on the server on 2026-12-02: 723 tests passed, and the 7 tests that download pretrained weights passed. At `b2ade52` it ran there on 2026-12-03: 736 passed, and the same 7 passed. At `27feb0b` it ran there on 2026-12-03: 748 passed, and the same 7 passed.
