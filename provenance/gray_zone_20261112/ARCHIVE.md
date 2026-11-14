# Where these files come from

These are unchanged copies of files from the archive `gray_zone_provenance_20261112.tar.gz`, which Chris made on the server (it is dated 2026-11-12 by its name) and handed over on 2026-11-13.

- SHA-256 of the archive: `5190429aefbba532ab2821c260fc42ca2e43cf016c4233b607cd7261c223421e`
- The archive is a snapshot of the 2024 fine-tuning code tree, `/scratch90/chris_/pave_consortium_projects/cervical_cancer_diagnosis` (git commit `9fa282c`, with uncommitted changes to `gray_zone/loader.py`, `gray_zone/models/model.py` and `gray_zone/run_model.py`), and of the 2024 run records under `experiments/SSL/M36_Pipeline/`.
- `SHA256SUMS` lists the SHA-256 of every file copied from the archive. Check it with `sha256sum -c SHA256SUMS` from inside this folder.

| Here | In the archive |
|---|---|
| `loss.py`, `utils.py`, `train.py`, `evaluate.py`, `run_model.py`, `loader.py` | `gray_zone/` |
| `models/dropout_resnet.py`, `models/model.py` | `gray_zone/models/` |
| `runs_2024/<run>/params.json`, `runs_2024/<run>/best_metric_epoch.json` | `experiments/SSL/M36_Pipeline/M36_Norms/<run>/training/` |

The five runs under `runs_2024` are the 2024 fine-tuning runs that have records: `RN50`, `EffNetV2S`, `DINO_DN121`, `DINO_RN50` and `DINO_EffNetV2S`. The supervised DenseNet121 of the paper was PAVE's Model 36, which has no run records in the code tree (handoff, finding T9).

## What they are for

- `finetune_core/` holds the pieces of this code that the redo reuses. `tests/test_finetune_core_matches_gray_zone.py` compares each piece with the lines here, and `DIFF_VS_GRAY_ZONE.md` lists every difference.
- `tests/test_stage2_config.py` compares the redo's settings with the five `params.json` files.

Nothing in this folder is imported or run by the redo, except by the test that runs one 2024 function to show what it returns.

## A caution about dates

The copies here are the code as it stood on the server on 2026-11-12. That is not provably the code that ran in June and July 2024. By the file dates in the archive, every code file here except `models/dropout_resnet.py` was modified after those runs, and three of them (`loader.py`, `models/model.py`, `run_model.py`) have changes that were never committed. `claude/FINETUNING_CODE_REVIEW.md` lists the dates. The diff of the three files against commit `9fa282c` is still to be read.

These files hold no patient-level data: no image names, labels or IDs.
