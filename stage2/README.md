# Stage 2: fine-tuning

**Status: part 5, written 2026-11-13 while the three pretraining runs were in progress.** This part holds everything needed to fine-tune one network: the input list, the networks, the starting weights, the run and its records. Prediction (one plain pass and 50 Monte Carlo passes) comes in a later part.

**Part 6, written 2026-11-16,** adds one script, `stage2/check_pretraining_runs.py`, with its tests: the check of the pretraining runs before any of their checkpoints is used (step 2 below). Part 6b, the same day, corrects one comparison in it after its first use on the real run folders (it had counted the memory addresses in a record as a difference between runs) and prints the loss after every epoch. Part 7 (2026-11-16, after the first run of the input list builder on the real table) adds the setting for boxes that pass their image's edge, described in step 4. Part 6c adds, with `--read-checkpoint-files`, a table of how far the weights moved between numbered checkpoints and of the mixed-precision scale, because a run whose weights have stopped moving still logs a steady loss.

Nothing in parts 5 and 6 changes a file of Stage 1. Every file of part 5 is new, and part 6 adds two test files and one script and edits only this page, so the code the pretraining runs use is the same before and after. The top-level `README.md` will be brought up to date once those runs have finished.

Read first: `DIFF_VS_GRAY_ZONE.md` (every difference from the 2024 fine-tuning code, with its reason).

## What is where

| File | What it does |
|---|---|
| `finetune_core/` | The pieces copied from the 2024 code: loss, selection metric, one training pass, one validation pass, the Monte Carlo passes, and the two dropout constructions. |
| `stage2/check_pretraining_runs.py` | Checks each pretraining run against its own records, compares the runs with each other, and shows the loss. Reads records only. |
| `stage2/compare_split_tables.py` | Compares two candidate tables, in counts. Decides nothing. |
| `stage2/input_table.py` | Reads the table: image, partition, label, box, woman. Stops on anything unexpected. |
| `stage2/build_input_list.py` | Finds and opens every image once and checks its box. Writes the input list, or no list if a single row has a problem. |
| `stage2/input_list.py` | Writes the input list and reads it back, checking its SHA-256. |
| `stage2/image_steps.py` | What happens to one image: crop to the box, resize to 256, rescale to 0–1; for training, rotation and flip. |
| `stage2/finetune_dataset.py` | Serves images to the loop, with seeded rotation and flip. |
| `stage2/seeding.py` | How everything random is derived from the run's seed. |
| `stage2/models.py` | Builds the three networks; loads supervised ImageNet weights or the DINO teacher of Stage 1, all or nothing. |
| `stage2/config.py` | Reads a run's settings; no defaults. |
| `stage2/finetune.py` | The run: one architecture, one arm, one seed. |
| `stage2/compare_two_runs.py` | Says whether two runs with the same seed are identical. |
| `launch/stage2_with_gpu.sh`, `launch/stage2_start_in_background.sh` | Start a run on one GPU with the environment variables it needs. |
| `configs/stage2_<architecture>_<arm>.json` | The six arms. The seed is given on the command line. |
| `configs/stage2_smoke_test_*.json` | Four smoke tests: 16 images per class, 2 epochs, a folder of their own. |
| `configs/stage2_input_list.json` | Where the images are and where the input list goes. |

## Gates

| Gate | What Chris reviews | Before |
|---|---|---|
| S2-G1 | the design (signed off 2026-11-13) | writing code |
| S2-G2 | the code, file by file | running anything on data |
| S2-G3 | unit-test results, the comparison of the tables, the input list's report | the smoke runs |
| S2-G4 | the smoke runs' records, and that one seed run twice gives the same weights on the GPU | any real run |

Real runs also wait for three things outside this part: the approved analysis plan, the finished Stage 1 code review, and the finished pretraining runs, checked as in step 2 below.

## On the server

The pretraining runs record the git commit of the repo they were started from, so that repo stays as it is until they have finished. Stage 2 is looked at in a second copy:

```bash
git clone <path to the latest bundle file> /scratch90/chris_/ssl_conformal_minimal_reproduction_stage2
cd /scratch90/chris_/ssl_conformal_minimal_reproduction_stage2
git log --oneline | head -2
git diff --stat ef134e7 HEAD -- stage1 common dino_core launch/with_gpu.sh launch/start_in_background.sh configs/manifest.json configs/stage1_densenet121.json configs/stage1_resnet50.json configs/stage1_efficientnet_v2_s.json
```

The last command must print nothing: no file that pretraining uses differs from the commit the runs were started from.

If the folder already holds an earlier part, bring it up to date instead of cloning: `git pull <path to the latest bundle file> main`.

### 1. Run the tests

They use made-up images and names only, and touch no file of the study. Seven of the 482 download ImageNet weights (23 of the 482 belong to Stage 3 and 132 to Stage 4).

```bash
python -c "import sklearn, matplotlib, pandas; print(sklearn.__version__, matplotlib.__version__, pandas.__version__)"
python -m pytest -q
```

Expected: `482 passed`. The whole-run tests train three small networks for a few steps on the CPU and take about a minute together. If the first line fails for `matplotlib`, two tests are reported as skipped (they compare the image reader with the 2024 reader, which was matplotlib's); say so, and they can be run once it is installed.

### 2. Check the pretraining runs (before any of their checkpoints is used)

```bash
OUT=/scratch90/chris_/ssl_conformal_minimal_reproduction_outputs/stage1
python stage2/check_pretraining_runs.py \
    $OUT/runs/dino_densenet121 $OUT/runs/dino_resnet50 $OUT/runs/dino_efficientnet_v2_s \
    --read-checkpoint-files --report-folder $OUT/run_checks/<a new folder name>
```

It reads the records each run wrote and nothing else: no image, no manifest, no table. It changes nothing in a run folder, and nothing it prints is patient-level.

What it prints: one line per run; then for each run, twelve checks of its records against its config (A to L), two checks of its checkpoint files (M and N, only with `--read-checkpoint-files`), every start and resume, and the loss, learning rate, weight decay and minutes of selected epochs next to the 2024 log of the same architecture; the loss after every epoch; last, five checks that the runs agree with each other on commit, manifest, library versions, DINO settings and augmentation. With `--report-folder` the same report is saved, and its `.json` holds every epoch with all digits.

- The checks say whether a run did what its config says, in every epoch and across every restart. They do not say whether the network is good. The loss has no pass mark: it is shown next to its two reference values and a person judges (the top of the script explains them).
- `--read-checkpoint-files` hashes every numbered checkpoint again, opens the last one for check N, and opens each in turn for the table of how far the weights moved (shown, not checked; the top of the script explains how to read it). Without it the script takes seconds; with it, as long as reading every checkpoint file takes.
- It ends with status 0 only if every run is finished and every check passed. A run that is still training shows `finished NO` without a `PROBLEM`.
- To try it on a small real case first, give it the folder of the Stage 1 smoke run alone.

### 3. Compare the two tables (decides which table is used)

```bash
OUT2=/scratch90/chris_/ssl_conformal_minimal_reproduction_outputs/stage2
python stage2/compare_split_tables.py \
    --first-csv /scratch90/chris_/ssl_conformal_pave/csvs/SEED_three_class_ground_truths.csv \
    --second-csv /scratch90/chris_/pave_consortium_projects/cervical_cancer_diagnosis/csvs/SEED/SEED_w_model_36_splits.csv \
    --output-folder $OUT2/split_table_comparison/audit_vs_2024
```

It prints counts only, and saves the same report in the output folder. What to look for: whether both tables have the nine columns fine-tuning needs; whether the images, partitions, labels, women and boxes agree; which values the label column takes; and whether any box value has a fraction or is missing.

### 4. Build the input list

```bash
NUMPY_MADVISE_HUGEPAGE=0 python stage2/build_input_list.py --config configs/stage2_input_list.json \
    --table-csv <the chosen table> --processes 8 --boxes-past-the-edge stop
```

- It opens every image of the table once, in full, and checks each box against its image.
- If every row passes, it writes `input_list.csv` and prints its SHA-256. That hash is given to every run.
- If a single row has a problem, it writes **no** list, prints how many rows of which kind, and ends with an error. The rows are listed in `rows_with_problems.csv`, which stays on the server. What to do with them is then a decision, not something the script does on its own.
- `--boxes-past-the-edge` has no default. With `stop`, a box that reaches past its image's edge is a problem like any other, and the report says how much of each such box lies inside its image, which edge it passes and in which studies. With `cut-to-the-edge`, such a box is cut to the edge, which is what the 2024 loader's slice did without saying so; the row goes into the list with the cut box and `box_was_cut` set to 1, and the report counts these rows. A box of which nothing lies inside its image stays a problem under either setting. The first run on the real table (2026-11-16) found 179 such boxes among 17,013; which setting the list is built with is Chris's decision.
- The output folder must be empty. A folder left by an earlier attempt is moved aside, not deleted.
- `NUMPY_MADVISE_HUGEPAGE=0` changes speed only: it avoids the slow loading seen at the first pretraining launch. The fine-tuning launch script sets it by itself.

### 5. Smoke runs, and the repeatability check (gate S2-G4)

Each smoke run trains for 2 epochs on 16 images per class. The GPU index is the number `nvidia-smi` shows; on a shared server, check which cards are yours first.

```bash
H2=<SHA-256 of the input list>
launch/stage2_with_gpu.sh <GPU index> python stage2/finetune.py \
    --config configs/stage2_smoke_test_resnet50_supervised.json \
    --seed 0 --input-list-sha256 $H2 --num-workers 4 --device cuda:0

mv $OUT2/smoke_tests/resnet50_supervised_seed0 $OUT2/smoke_tests/resnet50_supervised_seed0_first_time

# the same command once more, then:
python stage2/compare_two_runs.py \
    $OUT2/smoke_tests/resnet50_supervised_seed0_first_time $OUT2/smoke_tests/resnet50_supervised_seed0
```

Expected last line: `RESULT: the two runs are identical, epoch by epoch.` The same is done for `densenet121_supervised` and `efficientnet_v2_s_supervised`, so that each architecture is checked on the GPU. `stage2_smoke_test_resnet50_dino.json` starts from the checkpoint of the Stage 1 smoke run and checks the path from a real Stage 1 checkpoint into a network.

If torch reports an operation that has no repeatable version, the run stops and names it. That is the intended behaviour: it is then a finding to deal with, not something to switch off.

### 6. Real runs

Not before gate S2-G4 and the three conditions above. One run:

```bash
launch/stage2_start_in_background.sh <GPU index> $OUT2/logs/densenet121_dino_seed0.log \
    python stage2/finetune.py --config configs/stage2_densenet121_dino.json \
    --seed 0 --input-list-sha256 $H2 --num-workers <number> --device cuda:0
```

- Six configs times seeds 0 to 4 make the 30 runs of the analysis plan. A run writes to `$OUT2/runs/<architecture>_<arm>_seed<seed>`.
- A run is never resumed. If one stops for a technical reason, rename its folder (keep it as the record) and start the same command again: with the same seed it retraces the same steps. That holds on the same kind of GPU with the same software; on another model of GPU the arithmetic can differ in the last digits. The GPU of every run is in its `environment.json`.
- The same run cannot be started twice by mistake: the second start finds the folder taken and stops.
- How many runs fit on a card at once, and with how many workers each, is to be read off the smoke runs' timings, not guessed.

## What a run prints and writes

It prints counts, losses and timings; never an image name. Its folder holds the files listed at the top of `stage2/finetune.py`. The ones to look at first:

- `log.txt`: one line per epoch (learning rate, training loss, validation loss, selection metric, best epoch so far, a hash of the weights, seconds).
- `run_finished.json`: the best epoch, why and when training stopped, every learning-rate cut, the hash of the kept weights.
- `starting_weights.json`: where the backbone's weights came from, with hashes; for a supervised arm, `sha256_of_backbone_tensors` equals `sha256_of_student_backbone` in the `starting_weights.json` of the Stage 1 run of that architecture.
