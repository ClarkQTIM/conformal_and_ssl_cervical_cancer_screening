# The output folders, and which of them the paper uses

Written on 2026-12-02 from a read-only inventory of the server made on 2026-12-01 (folder names and counts of files by type; no contents). Everything is under `/scratch90/chris_/ssl_conformal_minimal_reproduction_outputs/`, which is outside this repo.

Nothing here was moved or renamed during the tidying: the run records hold these paths and the SHA-256 of files in them.

**What never leaves the server.** Files with one row per image or per woman: the manifest, the input list, the split files (`splits.csv`), everything in `stage3/predictions_test2/`. Model weights (`.pth`) stay there too. The repo identifies such files by SHA-256.

## Used by the paper

| Folder | What it holds | In the paper |
|---|---|---|
| `stage1/manifest/` | the list of the pretraining pool and its report | 4.1 |
| `stage1/runs/` | the three DINOv1 pretraining runs: checkpoints, logs, records | 4.4 |
| `stage1/run_checks/` | the check of the pretraining runs before their checkpoints were used | supports 4.4 |
| `stage2/input_list/` | the labeled images with their partition, class and box | 4.1 |
| `stage2/runs/` | the 30 fine-tuning runs (three architectures, two arms, seeds 0 to 4) | 4.3 |
| `stage3/predictions_test2/` | the predictions of Test Set 2, one file per model | 4.3 |
| `stage4/six_experiments_seed0/` | the primary analysis | 5.1, 5.3.1, 5.3.2, 5.4 |
| `stage4/reviewer_additions_seed0/` | the reviewers' additions | 5.1, 5.2, 5.3.3 |
| `stage4/by_study_seed0/` | classification within each study | 5.1 |
| `stage4/sets_by_study_seed0/` | coverage and set length within each study | 5.2.1 |
| `stage4/six_experiments_seed1/` to `_seed4/`, and the three kinds of folder above for seeds 1 to 4 | the same analyses for the four other training runs | 5.5 |
| `stage4/paper_figures_seed0_v2/` | Figures 1 and 2 for all six models | 5.3.2 |
| `stage5/tables_v3/` | every table of the main text and the supplement, as `.tex` and `.csv` (39 tables); `numbers.tex` and `numbers.csv`, the numbers quoted in the running text; the record of what they were made from | all tables and the numbers in the text |
| `stage5/tables_v2/` | the run before the numbers of the text were added; its 78 table files are the same as those of `tables_v3/`; kept | none |
| `stage5/tables_v1/` | the first run of the same code, with the 28 tables the manuscript had on 2026-12-02; kept, superseded by `tables_v2/` | none |

## Checks and measurements, kept as records

| Folder | What it is |
|---|---|
| `stage1/speed/` | the speed measurement that set the number of workers |
| `stage2/split_table_comparison/` | the comparison of the two tables of partitions that decided which one is used |
| `stage1/inputs/` | one CSV file; what it is could not be told from the inventory |
| `stage2/smoke_tests/`, `stage3/smoke_tests_val/`, `stage4/smoke_test_val/` | short runs on the validation set that test the code path end to end; never on a test set |
| `stage4/six_experiments_seed0_without_cut_boxes/` | the primary analysis without the images whose bounding box passed the image's edge; a sensitivity check, not reported as a result |
| `stage4/table_over_seeds/` | the comparisons between the arms side by side for the five seeds; descriptive |
| `stage1/logs/`, `stage2/logs/`, `stage3/logs/`, `stage4/logs/` | what each run printed |

## Superseded, kept so that the history stays whole

| Folder | Superseded by | Why |
|---|---|---|
| `stage1/manifest_2026-11-12_superseded/` | `stage1/manifest/` | built before one source folder of unknown origin was dropped |
| `stage2/input_list_2026-11-16_first_run/`, `stage2/input_list_2026-11-17_stop_report/` | `stage2/input_list/` | earlier builds of the input list, of 2026-11-16 and 2026-11-17 |
| `stage4/six_experiments_supervised_seed0/` | `stage4/six_experiments_seed0/` | the three supervised models alone, analysed before the SSL models existed |
| `stage4/smoke_test_val_first_time/` | `stage4/smoke_test_val/` | the first smoke test |
| `stage4/paper_figures_seed0/` | `stage4/paper_figures_seed0_v2/` | Figure 1 only, twelve minutes before the version with Figure 2 |

What the folders of the last two tables are is the assistant's reading of their names, of the commit messages and of the stage READMEs; Chris to correct any that is wrong.
