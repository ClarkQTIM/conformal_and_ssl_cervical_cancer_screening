# Stage 1: DINOv1 pretraining

How the pretraining pool is listed and checked, and how the three pretraining runs are started. The text below stood in the top-level `README.md` until 2026-12-02 and was moved here unchanged; its step numbers continue from the two steps that stay there (get the code, run the tests). Every difference from the 2024 DINO code is listed in `DIFF_VS_FORK.md`.

## On the server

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
