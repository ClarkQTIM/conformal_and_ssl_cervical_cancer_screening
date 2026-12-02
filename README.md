# SSL + conformal prediction: minimal reproduction

A redo of the study behind *Lessons Learned Applying Self-Supervision and Conformal Prediction to Cervical Cancer Screening*, with the problems the audit found fixed in the design. The plan is `docs/HANDOFF_REDO.md` (2026-11-12). The running record of methods, paths and decisions is `docs/paper_walkthrough.md`.

**Status: Stage 1 (DINOv1 pretraining), parts 1 and 2.** Part 1: the copied DINO code, the manifest builder, the dataset, the backbones. Part 2: the training script, its records and checkpoints, the speed measurement and the launch scripts. The manifest's SHA-256 and the number of data-loading workers are given on the command line when a run starts.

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
| `stage1/` | Pretraining: image-to-woman rule, manifest builder and checker, image opening, dataset, config reader, checkpoints, the training script, the speed measurement. |
| `finetune_core/` | The pieces of the 2024 fine-tuning code that are reused, copied with listed changes. See `DIFF_VS_GRAY_ZONE.md`. |
| `stage2/` | Fine-tuning: input list, image steps, networks and starting weights, seeding, the run script, and the checks of runs. See `stage2/README.md`. |
| `stage3/` | Predictions: one plain pass and 50 seeded Monte Carlo passes per image, and the prediction file. See `stage3/README.md`. |
| `stage4/` | The analysis: the paper's six experiments redone from the prediction files, with splits by woman, the conformal procedure, intervals and tests from resampling women. See `stage4/README.md`. |
| `launch/` | Small shell scripts that start a command on one GPU. |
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

### 3b. Check for copies of test images

The name rule cannot see a test image stored under another name. This check compares file contents: it reads every SEED split image it finds on disk and every manifest image, and counts manifest images that are exact copies of a split image at another path. For `test` and `test2` the count must be zero.

```bash
python stage1/check_for_copies_of_split_images.py --config configs/manifest.json
```

It prints counts only and writes `copies_check_report.txt` and `.json` next to the manifest. It finds exact copies of a file; it cannot find a re-saved version of an image or another image of the same woman.

`configs/manifest.json` also names source folders that are left out of the pool entirely (`source_folders_excluded_entirely`), for folders whose origin nobody can vouch for.

### 4. Smoke run (gate G4)

One architecture, 200 images, 2 epochs. The first command stops after one epoch on purpose and the second resumes, so that resuming is tested. `H` is the manifest's SHA-256, as printed at the end of the manifest report.

```bash
OUT=/scratch90/chris_/ssl_conformal_minimal_reproduction_outputs/stage1
H=<SHA-256 from the manifest report>

launch/with_gpu.sh 0 29501 python stage1/pretrain_dino.py --config configs/stage1_smoke_test_resnet50.json --manifest-sha256 $H --num-workers 16 --stop-after-epoch 1
launch/with_gpu.sh 0 29501 python stage1/pretrain_dino.py --config configs/stage1_smoke_test_resnet50.json --manifest-sha256 $H --num-workers 16 --resume

ls $OUT/runs/smoke_test_resnet50
cat $OUT/runs/smoke_test_resnet50/log.txt
cat $OUT/runs/smoke_test_resnet50/starting_weights.json $OUT/runs/smoke_test_resnet50/manifest_used.json
cat $OUT/runs/smoke_test_resnet50/checkpoint_hashes.json $OUT/runs/smoke_test_resnet50/effective_transforms.json
```

None of the printed files holds patient-level information. `launch/with_gpu.sh <GPU index> <port> <command>` picks the GPU and gives the run its own port; two runs on one machine need two ports.

The manifest's SHA-256 and the number of data-loading workers are given on the command line, not in the config files: the first is known only once the manifest exists, and the second is a speed setting for the machine at hand. Both are written into each run's `run_starts.jsonl`.

### 5. Speed measurement

```bash
SPEED=$OUT/speed
mkdir -p $SPEED

# the GPU part, one architecture at a time (random numbers instead of images; needs no manifest)
for A in densenet121 resnet50 efficientnet_v2_s; do
  launch/with_gpu.sh 0 29511 python stage1/measure_speed.py --mode gpu --config configs/stage1_$A.json \
      --steps 60 --images-per-epoch 71976 --output $SPEED/gpu_$A.json
done

# the data part: images per second for several numbers of workers (reads manifest images, no GPU)
python stage1/measure_speed.py --mode data --config configs/stage1_resnet50.json --manifest-sha256 $H \
    --workers 16 32 48 --rounds 2 --output $SPEED/data.json

# the two combined, for each architecture
for A in densenet121 resnet50 efficientnet_v2_s; do
  python stage1/measure_speed.py --mode project --gpu-result $SPEED/gpu_$A.json --data-result $SPEED/data.json \
      --planned-epochs 100 --output $SPEED/projection_$A.json
done
```

To see what sharing a GPU costs, start `--mode gpu` for two architectures at the same moment on the same GPU index, with different ports, and compare with each alone.

### 6. The three runs (after gate G4)

`W` is the number of workers per run, chosen from the speed measurement.

```bash
W=<number of workers per run>
launch/start_in_background.sh 0 29501 $OUT/logs/dino_efficientnet_v2_s.log python stage1/pretrain_dino.py --config configs/stage1_efficientnet_v2_s.json --manifest-sha256 $H --num-workers $W
launch/start_in_background.sh 1 29502 $OUT/logs/dino_resnet50.log          python stage1/pretrain_dino.py --config configs/stage1_resnet50.json          --manifest-sha256 $H --num-workers $W
launch/start_in_background.sh 1 29503 $OUT/logs/dino_densenet121.log       python stage1/pretrain_dino.py --config configs/stage1_densenet121.json       --manifest-sha256 $H --num-workers $W
```

Which GPU each run uses is decided from the speed measurement. To continue a run that stopped, repeat its command with `--resume` at the end. Progress: `$OUT/runs/<run name>/log.txt` gains one line per finished epoch, and the log file named in the command shows the current epoch's progress and expected time left.
