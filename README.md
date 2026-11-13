# SSL + conformal prediction: minimal reproduction

A redo of the study behind *Lessons Learned Applying Self-Supervision and Conformal Prediction to Cervical Cancer Screening*, with the problems the audit found fixed in the design. The plan is `HANDOFF_REDO.md` (2026-11-12). The running record of methods, paths and decisions is `paper_walkthrough.md`.

**Status: Stage 1 (DINOv1 pretraining), part 1.** This part holds the copied DINO code, the manifest builder, the dataset, the backbones and their tests. The training script, its records, the speed measurement and the launch scripts come in part 2.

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
| `stage1/` | Pretraining: image-to-woman rule, manifest builder and checker, image opening, dataset. |
| `configs/` | Settings, as JSON files with fixed sets of keys. |
| `tests/` | Small tests with expected values that can be checked by hand. |
| `provenance/fork_1f9fca4/` | The fork's three DINO files, byte for byte, for reference and for the tests. |
| `provenance/dino_runs_2024/` | The 2024 DINO runs' saved arguments, transform text, first-kernel row, losses and elapsed time. No patient data. |
| `DIFF_VS_FORK.md` | The review document: every difference from the fork, with its reason. |

## On the server

Do not edit files in the server's copy. If something has to change, it changes in a new bundle, so that the commit recorded by each run is the same commit on both sides.

### 1. Get the code

```bash
git clone <path to the bundle file> /scratch90/chris_/ssl_conformal_minimal_reproduction
cd /scratch90/chris_/ssl_conformal_minimal_reproduction
git log --oneline | head -3
```

A later bundle is added with `git pull <path to the new bundle file> main`.

### 2. Run the tests (gate G3, first half)

Uses the `dr_ssl_sl` environment. The tests use invented images and names only. Three of them download ImageNet weights.

```bash
python -m pytest -v
```

Without the three download tests: `python -m pytest -v -m "not needs_internet"`.

### 3. Build the manifest (gate G3, second half)

```bash
python stage1/build_manifest.py \
    --config configs/manifest.json \
    --pool-list-csv <path to 100_cervix_ssl_frac.csv>
```

- The pool list is `csvs/datasets/cervix_up_to_03262024/100_cervix_ssl_frac.csv` of github.com/ClarkQTIM/SSL at commit 1f9fca4. The script checks its SHA-256 against `configs/manifest.json` and stops if it is another file.
- Outputs go to the `output_folder` named in the config, which is outside this repo. The folder must be empty.
- The script prints aggregate counts only. The same report is saved as `manifest_report.txt` and `manifest_report.json`.
- It opens every image once, using the number of processes set in the config.

What the report should reproduce from the audit's `phase8_pretrain_overlap.py` (finding T3), in the table "Images of the 2024 list linked to SEED women":

| Partition | By exact file name | By prefix |
|---|---|---|
| `train` | 5,669 images | 64 images of 44 women |
| `val` | 924 images | 10 images of 6 women |
| `test` | 0 | 30 images of 26 women |
| `test2` | 0 | 25 images of 11 women |
