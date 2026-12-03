# SSL + conformal prediction: minimal reproduction

A redo of the study behind *Lessons Learned Applying Self-Supervision and Conformal Prediction to Cervical Cancer Screening*, with the problems the audit found fixed in the design. The plan is `docs/HANDOFF_REDO.md` (2026-11-12). The running record of methods, paths and decisions is `docs/paper_walkthrough.md`.

**Status (2026-12-02).** All four stages have run and their results are in the revised manuscript. The code that writes the paper's tables from the saved outputs (stage 5) is not here yet. Which commit produced which outputs is in `docs/COMMITS.md`; which output folders the paper uses is in `docs/OUTPUTS.md`.

## From the paper to the code

Section numbers are those of the revised manuscript. Output folders are under `ssl_conformal_minimal_reproduction_outputs/` on the server, which is outside this repo. `<arch>` is `densenet121`, `resnet50` or `efficientnet_v2_s`; `<arm>` is `supervised` or `dino`; `<k>` is a seed, 0 to 4.

| In the paper | Script | Config | Output folder | How to run |
|---|---|---|---|---|
| 4.1, the pool of unlabeled images | `stage1/build_manifest.py`, `stage1/check_for_copies_of_split_images.py` | `configs/manifest.json` | `stage1/manifest/` | `stage1/README.md` |
| 4.4, DINOv1 pretraining (three runs) | `stage1/pretrain_dino.py` | `configs/stage1_<arch>.json` | `stage1/runs/` | `stage1/README.md` |
| 4.1, partitions and cropping | `stage2/build_input_list.py` | `configs/stage2_input_list.json` | `stage2/input_list/` | `stage2/README.md` |
| 4.3, fine-tuning (30 models) | `stage2/finetune.py --seed <k>` | `configs/stage2_<arch>_<arm>.json` | `stage2/runs/` | `stage2/README.md` |
| 4.3, inference with Monte Carlo dropout | `stage3/predict.py` | `configs/stage3_test2.json` | `stage3/predictions_test2/` | `stage3/README.md` |
| 4.5 and 5.1 (AUC), 5.3.1, 5.3.2, 5.4; Figures 1 and 2 are drawn from its `numbers.csv` | `stage4/six_experiments.py` | `configs/stage4_six_experiments_seed0.json` | `stage4/six_experiments_seed0/` | `stage4/README.md`, step 2 |
| 5.1 (class-wise performance), 5.2.1 (coverage), 5.2.2, 5.2.3, 5.3.3 | `stage4/reviewer_additions.py` | `configs/stage4_reviewer_additions_seed0.json` | `stage4/reviewer_additions_seed0/` | `stage4/README.md`, step 4 |
| 5.1, performance within each study | `stage4/by_study.py` | `configs/stage4_by_study_seed0.json` | `stage4/by_study_seed0/` | `stage4/README.md`, step 5 |
| 5.2.1, coverage and set length within each study | `stage4/sets_by_study.py` | `configs/stage4_sets_by_study_seed0.json` | `stage4/sets_by_study_seed0/` | `stage4/README.md`, step 6 |
| 5.5, the five training runs | the four scripts above with `seed<k>` configs; `stage4/table_over_seeds.py` | `configs/stage4_*_seed<k>.json`, `configs/stage4_table_over_seeds.json` | `stage4/*_seed<k>/`, `stage4/table_over_seeds/` | `stage4/README.md`, step 3 |
| Figures 1 and 2 | `stage4/paper_figures.py` | none: `--analysis-folder`, `--output-folder` | `stage4/paper_figures_seed0_v2/` | the script's first lines |
| Every table of the main text and of the supplement | `stage5/make_tables.py` | `configs/stage5_tables.json` | `stage5/tables_v3/` | `stage5/README.md` |
| The numbers in the running text | `stage5/numbers_in_the_text.py`, run by `stage5/make_tables.py` | `configs/stage5_tables.json` | `stage5/tables_v3/numbers.tex` | `stage5/README.md` |

Each stage reads only the saved outputs of the stage before it, checks them against the SHA-256 that stage recorded, and writes the git commit next to its own outputs.

## Rules this repo follows

1. **Readable code.** Plain functions, descriptive names, each with a note on why it exists.
2. **No hidden behaviour.** Every setting is a named field. No fallbacks, no bare `except:`, no joining by row order, no behaviour chosen from part of a name.
3. **Record what happened.** Scripts write the git commit, input hashes and effective settings next to their outputs, and refuse to run if the repo has uncommitted changes.
4. **Patient data stays on the server.** Scripts print counts and summaries only. Image files, CSVs and manifests are never committed; they are identified by SHA-256.
5. **Numbers come from saved outputs.** Every text report has a JSON or CSV twin.
6. **Review gates.** Nothing runs on data before gate G2 (code review), and no training starts before gate G4.

## Layout

| Folder or file | Contents |
|---|---|
| `dino_core/` | The DINO algorithm, copied from the 2024 fork. See `DIFF_VS_FORK.md` for every change. |
| `common/` | Code shared by all stages: the intensity step, the backbones, record keeping. |
| `stage1/` | Pretraining: image-to-woman rule, manifest builder and checker, image opening, dataset, config reader, checkpoints, the training script, the speed measurement. See `stage1/README.md`. |
| `finetune_core/` | The pieces of the 2024 fine-tuning code that are reused, copied with listed changes. See `DIFF_VS_GRAY_ZONE.md`. |
| `stage2/` | Fine-tuning: input list, image steps, networks and starting weights, seeding, the run script, and the checks of runs. See `stage2/README.md`. |
| `stage3/` | Predictions: one plain pass and 50 seeded Monte Carlo passes per image, and the prediction file. See `stage3/README.md`. |
| `stage4/` | The analysis: the paper's six experiments redone from the prediction files, with splits by woman, the conformal procedure, intervals and tests from resampling women. See `stage4/README.md`. |
| `stage5/` | The tables: every table of the manuscript and its supplement written from the saved outputs of stage 4, and a check of the manuscript's typed tables against them. See `stage5/README.md`. |
| `launch/` | Small shell scripts that start a command on one GPU. |
| `end_to_end/` | One script that runs every stage once on tiny inputs, each stage reading what the one before it wrote. See step 4 below. |
| `configs/` | Settings, as JSON files with fixed sets of keys. |
| `tests/` | Small tests with expected values that can be checked by hand. A file is named after the folder whose code it checks: `test_stage1_...`, `test_common_...`, and so on. |
| `docs/` | The plan of the redo (`HANDOFF_REDO.md`), the running record of its first days (`paper_walkthrough.md`), which commit produced which outputs (`COMMITS.md`), and which output folders the paper uses (`OUTPUTS.md`). |
| `provenance/fork_1f9fca4/` | The fork's three DINO files, byte for byte, for reference and for the tests. |
| `provenance/dino_runs_2024/` | The 2024 DINO runs' saved arguments, transform text, first-kernel row, losses and elapsed time. No patient data. |
| `DIFF_VS_FORK.md` | The review document: every difference from the fork, with its reason. |

## On the server

Do not edit files in the server's copy. If something has to change, it changes in a commit that is pulled, so that the commit recorded by each run is the same commit everywhere. A script refuses to start when the clone holds a changed or untracked file.

### 1. Get the code

```bash
git clone https://github.com/ClarkQTIM/conformal_and_ssl_cervical_cancer_screening.git
cd conformal_and_ssl_cervical_cancer_screening
git log --oneline | head -3
```

Until 2026-12-02 the code travelled as git bundle files and was cloned into several folders, one per stage, so that a clone a run had started from stayed untouched. `docs/COMMITS.md` names the commit of each of those runs; every one of them is in this history and carries a tag.

### 2. Run the tests

Uses the `dr_ssl_sl` environment. The tests use invented images and names only. Those marked `needs_internet` download ImageNet weights.

```bash
python -m pytest -v
```

Without the download tests: `python -m pytest -v -m "not needs_internet"`.

### 3. Run a stage

Each stage has its own instructions: `stage1/README.md`, `stage2/README.md`, `stage3/README.md`, `stage4/README.md`.

### 4. Run every stage once on tiny inputs

```bash
python end_to_end/smoke_test.py --gpu-index <the number nvidia-smi shows> --output-folder <an absolute path that does not exist yet>
```

Pretraining (ResNet50, 200 images, 2 epochs), fine-tuning of both arms (16 images per class, 2 epochs), predictions of 16 validation images per class, the analysis and the two figures, in that order, each step reading what the step before it wrote. It uses the smoke-test configs of the stages with other output folders, reads the existing manifest and input list without changing them, and writes only into the folder given. `--gpu-index` has no default; on a shared server, check which cards are yours first.

It shows that this clone runs from start to finish. It does not show that the paper's numbers are reproduced: the networks are barely trained and no image of a test set is read. The script's first lines say what each step does and which fields of the configs change.
