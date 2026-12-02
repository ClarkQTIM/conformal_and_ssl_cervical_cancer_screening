# Paper walkthrough: redo of the SSL + conformal prediction study

**Note of 2026-12-02.** This file and `HANDOFF_REDO.md` now live in `docs/`. On that day the test files that had no stage in their name (for example `test_intensity.py`, `test_woman_id.py`, `test_config.py`) were renamed to `test_stage1_...`, `test_stage2_...` or `test_common_...`. The text below keeps the names that were in use when it was written.

**What this is.** The running record of the redo: what was done, with which settings, where everything is, and who decided what. The paper's Methods and the response letter are written from this document. It is updated at each gate and whenever a result arrives.

**Rules for this document.**

1. Every number names its source: a file, or the script that printed it.
2. A number that will appear in the paper or the response letter is produced by code from saved outputs. Until that code has run, the entry says *pending*.
3. No patient-level information: counts and summaries only.
4. Every decision carries a date and the person who made it.

**Status (2026-11-13, morning).** Stage 1 (DINOv1 pretraining). Gate G1 passed. The server's copy of the repo is at commit `7c96cca` (parts 1 to 3) and all 82 tests pass there. The manifest is built (71,892 images). Not yet done: the smoke run, the speed measurement and the launch. The file-by-file review (gate G2) is paused part-way at Chris's request and resumes once the runs are training. Nothing has run on a GPU yet.

---

## 1. Where things are

| Item | Location | Notes |
|---|---|---|
| New repo | `/scratch90/chris_/ssl_conformal_minimal_reproduction` | Built by the assistant, delivered to Chris as a git bundle, cloned on the server. Chris runs everything; the assistant has no server access. |
| Run outputs (manifest, checkpoints, records) | *proposed:* `/scratch90/chris_/ssl_conformal_minimal_reproduction_outputs/` | Outside the repo, so patient-level files cannot be committed. A named config field; Chris to confirm. |
| Server | host `ophlslcec08` | Two NVIDIA H100 NVL; 251 GB of memory (`free -g`); 128 CPU cores, all usable by the shell (`nproc --all`, `os.sched_getaffinity`). `nproc` alone printed 1 because `OMP_NUM_THREADS=1` is set in the shell. Source: Chris's terminal output, 2026-11-12. |
| Python environment | pyenv `dr_ssl_sl`, at `/persist/python_virtual_environments/clachris/.pyenv/versions/dr_ssl_sl` | Python 3.12.0; torch 2.2.2+cu121; torchvision 0.17.2+cu121; monai 1.4.0; PIL 11.1.0; numpy 1.26.4; pandas 2.2.3; pytest 9.1.1; CUDA build 12.1; git 2.43.0. Source: Chris's terminal output, 2026-11-12. The server can download pretrained weights. Two warnings appear on import (a `TRANSFORMERS_CACHE` deprecation; `CUDA_PATH` and `CUDA_HOME` pointing at different CUDA versions). Neither is expected to affect torch; the smoke run will show. |
| Images | `/scratch90/chris_/pave_consortium_projects/data/master_images` | |
| SEED split CSV | `/scratch90/chris_/ssl_conformal_pave/csvs/SEED_three_class_ground_truths.csv` | Header (Chris's `head -1`, 2026-11-12): an unnamed index column, `Unnamed: 0`, `MASKED_IMG_ID`, `STUDY`, `ID`, `CC_ST`, `MATCH_SET`, `x1`, `x2`, `y1`, `y2`, `dataset`. `dataset` takes the values `train`, `val`, `test`, `test2`. A woman is `STUDY` together with `ID` (the audit's `phase8_pretrain_overlap.py`). The redo reads only `MASKED_IMG_ID`, `STUDY`, `ID` and `dataset`; the label column `CC_ST` is never loaded in Stage 1. |
| 2024 pool list | fork, `csvs/datasets/cervix_up_to_03262024/100_cervix_ssl_frac.csv` | Image paths point to the old machine (`/sddata/...`). |
| Fork (2024 pretraining code) | github.com/ClarkQTIM/SSL at `1f9fca47a8724c30922c70b4cfd597fd0c3fe8fb`, `custom_dino/` | |
| 2024 DINO run records | fork, `custom_dino/finetuning/PAVE/full_data_up_to_03262024/DenseNet121`, `.../EffNetv2`, and `custom_dino/finetuning/SSL_Three_Disease_Comparison/newest_runs_04062024/Cervix/frac100/ResNet50` | `training_args`, `training_records`, `training_transform`, `log.txt`, `elapsed_time.txt` |
| 2024 DINO checkpoints | `/scratch90/chris_/pave_consortium_projects/models/Newest_Models_06132024/` | |
| 2024 fine-tuning code (`gray_zone`) | `/scratch90/chris_/pave_consortium_projects/cervical_cancer_diagnosis/gray_zone` | Version of 2026-04-23; read, not reused. |
| 2024 fine-tuning runs | `.../cervical_cancer_diagnosis/experiments/SSL/M36_Pipeline/M36_Norms/<RUN>/` | |
| Audit repo | `/scratch90/chris_/ssl_conformal_pave_audit` | `AUDIT.md` (F-), `RUNLOG.md` (R-), `PLAN.md`, `REVIEWER_MATRIX.md`, `experiments/`, `verification/`. Not readable by the assistant; Chris pastes files and outputs. |
| Handoff | `HANDOFF_REDO.md`, 2026-11-12 | Defines stages 0–6 and gates G1–G4. |
| Gate G1 design | Project doc `claude/G1_DESIGN.md` | |

## 2. Decision log

| Date | Decision | By | Recorded in |
|---|---|---|---|
| 2026-11-12 | Redo the study with the problems fixed in the design, keep the paper's structure, and report the history in the response letter. | Chris | handoff §1 |
| 2026-11-12 | One input definition for every stage, taken from Model 36: per-image min–max to [0, 1], no mean/sd normalization. | Chris | handoff §4 |
| 2026-11-12 | Pretraining uses the full image, with no bounding-box crop. | Chris | handoff §4 |
| 2026-11-12 | All three architectures start from supervised ImageNet weights in both arms. | Chris | handoff T5, §6.2 |
| 2026-11-12 | Pretraining runs a fixed 100 epochs with no loss-based stopping; student and teacher are saved every 10 epochs. | Chris | handoff T4, §6.3 |
| 2026-11-12 | Every image of every woman in `test` or `test2` is excluded from the pretraining pool. Unreadable images are excluded and listed, never replaced. | Chris | handoff T3, T6, §6.1 |
| 2026-11-12 | DINO's augmentations stay exactly as the fork has them. Removing colour jitter, grayscale and solarization in 2024 was deliberate. | Chris | chat |
| 2026-11-12 | Intensity step in pretraining: stretch each whole image to the full 8-bit range (darkest value to 0, brightest to 255, rounded), then run the fork's augmentations unchanged apart from the removed `Normalize`. | Chris | chat; `G1_DESIGN.md` §4, option A |
| 2026-11-12 | Use the available compute to finish quickly, and measure speed before launch. | Chris | chat |
| 2026-11-12 | DINO crop sizes stay at 224 and 96; all six fine-tuning arms use 256. | Chris, on the assistant's recommendation | chat; `G1_DESIGN.md` §7 |
| 2026-11-12 | Official DINO's line is restored in `MultiCropWrapper.forward` in place of the fork's bare `except:`. | Chris, on the assistant's recommendation | chat; `DIFF_VS_FORK.md` C1 |
| 2026-11-12 | Gate G1 passed. | Chris | chat |
| 2026-11-12 | Chris asked to launch the runs before the file-by-file review (G2) is finished, because of the time the runs take, and to finish the review while they train. Conditions proposed by the assistant: the server tests, the manifest check and the smoke run come first; no pretraining output is used downstream until the review is complete; a review finding that affects training restarts the affected runs. | Chris (request); conditions awaiting his confirmation | chat |
| 2026-11-13 | The source folder `remaining_84_images_without_information` is dropped from the pool: nobody can say whose images it holds. | Chris | chat; `configs/manifest.json`, part 4 |
| 2026-11-13 | The 95 constant (blank) images stay in the pool. The Methods are to note that the pool holds some poor images. | Chris | chat |
| 2026-11-13 | A content check is added: no manifest image may be an exact copy of a `test` or `test2` image at another path (`stage1/check_for_copies_of_split_images.py`). | assistant | repo, part 4 |
| 2026-11-12 | The manifest's SHA-256 and the number of data-loading workers are given on the command line at launch and recorded in each run's `run_starts.jsonl`, so that no new commit is needed between building the manifest and launching. | assistant | repo, part 3 |

## 3. Stage 1 methods, as planned

This section describes the plan. Once the runs exist it is rewritten from their saved records.

### 3.1 Pretraining pool

1. Start from the 2024 pool list and find each image by file name under the image folder. Report found, missing and matched more than once.
2. Map each image to a woman, with the audit's rule (`experiments/phase8_pretrain_overlap.py`), now in `stage1/woman_id.py`: a woman is `STUDY` with `ID`; the prefix of a file name is the text before its last underscore; a pool image is linked to a SEED woman if its file name is in the split table or its prefix is the prefix of a split image. The split table is checked on every read: prefix and woman must match one to one, and each woman must be in one partition.
3. Exclude every image of every woman who has any image in `test` or `test2`. SEED `train` and `val` images stay; their labels are never read.
4. Open every image once, with a full decode. Exclude the unreadable ones and record the count and the list on the server.
5. Write the manifest on the server and record its SHA-256.

Counts: *pending* (`build_manifest.py`). Provisional, from the fork's file only: the 2024 list has 71,976 rows with distinct file names in 12 source folders (ad hoc count, 2026-11-12; equals `Num_Images` in the three 2024 `training_records`).

### 3.2 Input

- The full image as stored, converted to RGB.
- Intensity: `(x − min) / (max − min)` over the whole image, all channels together, by the one function that fine-tuning will also use. The result is multiplied by 255 and rounded, and the 8-bit image goes to the DINO augmentations. `ToTensor` then divides by 255. No mean/sd normalization.
- For an image that already spans 0–255 this step changes nothing. A constant image becomes all zeros, as in MONAI (both tested in `tests/test_intensity.py`). How many images the step changes, and how many are constant: *pending* (manifest step).
- Measured cost of doing this in 8 bits, on a synthetic image: see `G1_DESIGN.md` §4.

### 3.3 Augmentations

As in the fork (`main_dino.py` lines 789–834; `utils.GaussianBlur` lines 36–54), minus `Normalize`:

| View | Steps |
|---|---|
| Global view 1 | `RandomResizedCrop(224, scale=(0.14, 1.0))`, bicubic → horizontal flip, p 0.5 → Gaussian blur, p 1.0 → `ToTensor` |
| Global view 2 | same crop and flip → Gaussian blur, p 0.1 → `ToTensor` |
| 8 local views | `RandomResizedCrop(96, scale=(0.05, 0.14))`, bicubic → horizontal flip, p 0.5 → Gaussian blur, p 0.5 → `ToTensor` |

The crop's aspect ratio range is torchvision's default, 3/4 to 4/3. The blur radius is uniform between 0.1 and 2.0. There is no colour jitter, random grayscale or solarization.

### 3.4 Models and starting weights

| Architecture | Implementation | Starting weights | Feature size |
|---|---|---|---|
| DenseNet121 | MONAI `densenet121(spatial_dims=2, in_channels=3, out_channels=1000, dropout_prob=0.0, pretrained=True)`, final layer replaced by identity | supervised ImageNet (torchvision's, loaded by MONAI) | 1024 |
| ResNet50 | torchvision `resnet50`, `fc` replaced by identity | supervised ImageNet, file `resnet50-19c8e357.pth` | 2048 |
| EfficientNetV2-S | torchvision `efficientnet_v2_s`, classifier replaced by identity | supervised ImageNet, `IMAGENET1K_V1` | 1280 |

Projection head: the fork's `DINOHead` (`vision_transformer.py` lines 257–292): three linear layers with GELU (hidden size 2048, bottleneck 256), L2 normalization, then a weight-normalized linear layer to 65,536 outputs. Batch-norm layers in the backbone are converted to `SyncBatchNorm`, as in the fork (lines 457–467).

Weight hashes and first-kernel rows: *pending* (run records).

### 3.5 Settings

Source of every value: the three 2024 `training_args` files, which are identical apart from `arch` and `output_dir`.

| Setting | Value |
|---|---|
| Optimizer | SGD, momentum 0.9 (fork line 501) |
| Learning rate | `lr` 0.03 for a reference batch of 256; applied peak = `lr` × batch / 256 (fork line 511); linear warm-up over 10 epochs, then cosine decay to 1e-6 |
| Batch size | 64, one GPU, last incomplete batch dropped |
| Weight decay | 1e-4, constant; not applied to biases or normalization parameters (`utils.get_params_groups`) |
| Teacher momentum | 0.996, cosine schedule to 1 |
| Temperatures | teacher 0.04 with no warm-up; student 0.1 |
| Centre momentum | 0.9 |
| Output dimension | 65,536 |
| Last layer | weight-normalized (`norm_last_layer` true); frozen during the first epoch (`freeze_last_layer` 1) |
| Gradient clipping | 3.0 |
| Mixed precision | on |
| Seed | 0 |
| Epochs | 100, fixed |
| Checkpoints | student and teacher after epochs 10, 20, …, 100; resumable |
| Data-loading workers | *pending* the speed measurement (10 in 2024) |

### 3.6 What differs from 2024

| Change | Reason |
|---|---|
| Fixed 100 epochs; the loss-based stopping rule is removed | T4 |
| Per-image min–max replaces `Normalize` with SEED-train mean/sd | T1, T2; handoff §4 |
| Pool excludes every woman in `test` or `test2` | T3 |
| ResNet50 starts from supervised ImageNet weights instead of DINO-ImageNet weights | T5 |
| Unreadable images are excluded before training; no black-image substitute; truncated files are not loaded | T6 |
| Student and teacher saved every 10 epochs, strict resume, config stored as a plain dictionary | T7; handoff §2.2, §6.3 |
| Run records (effective config and transforms, manifest hash, weight hashes, environment, git commit, timings) | handoff §2.3 |
| View-saving lines removed from `train_one_epoch` | handoff §2.4; they write grids of training images into the output folder |

The full list, line by line, will be `DIFF_VS_FORK.md` in the repo.

### 3.7 Compute

The server Chris expects to use has two NVIDIA H100 NVL GPUs with about 94 GB each (his `nvtop` output, 2026-11-12). Each run uses one GPU and batch 64, as in 2024. Speed per architecture, and whether the third run waits or shares a GPU: *pending* (`stage1/measure_speed.py`).

### 3.8 Records each run saves

Effective config; `repr` of the effective transforms; manifest and its SHA-256; hash of the starting weights and the first row of the first conv kernel; `pip freeze`, torch and CUDA versions, GPU model; git commit (clean tree required); checkpoint hashes; wall-clock time; count and list of skipped images; loss per epoch.

## 4. The 2024 pretraining runs: facts for the response letter

Everything here is read from the fork at `1f9fca4`. Server-side confirmation is marked where needed.

| Fact | Evidence |
|---|---|
| The three runs used identical settings apart from the architecture and output folder. | the three `training_args` |
| Each run recorded 71,976 images. | `training_records`, `Num_Images` |
| Normalization was mean (0.411, 0.276, 0.217), sd (0.235, 0.195, 0.185). | `training_transform` |
| Augmentations had no colour jitter, grayscale or solarization. The paper did not say so (T13). | `training_transform`; fork lines 791–817 |
| Starting weights: DenseNet121 from MONAI `pretrained=True`; EfficientNetV2-S from torchvision `IMAGENET1K_V1`; ResNet50 from `torch.hub.load('facebookresearch/dino:main', 'dino_resnet50')`. | fork lines 361–371, 399–402, 347–349 |
| Stopping rule: patience 5 on the epoch's mean training loss. The loop exits before that epoch's checkpoint and log line are written. | fork lines 266–269, 555–566, 569–586 |
| Log lines: 10, 15 and 16 for DenseNet121, ResNet50 and EfficientNetV2S. Lowest logged loss at epochs 5, 10 and 11 (counted from 0). After the last logged epoch, each run had gone 4 epochs without a new lowest loss. | `fork_log_replay.py`, run 2026-11-12 on the three `log.txt` files |
| If the rule ran as coded, the runs trained 11, 16 and 17 epochs (as the handoff reports) and the saved checkpoints hold 10, 15 and 16. | inference from the two rows above; **to confirm** by reading the `epoch` field of the 2024 checkpoints |
| The learning rate applied was `lr` × 64 / 256 at its peak, not 0.03. The mean logged rate in epoch 10, the first after warm-up, is 0.0074992396201328275. | fork line 511; `log.txt` of ResNet50 and EfficientNetV2S |
| Unreadable images became black 224×224 images, and truncated files were loaded. | fork lines 100–104 and 87 |
| The 2024 pool had 71,976 images in 12 folders: PAVE 21,973; NEVADA 15,396; Itoju_Nigeria 14,571; SEED 6,593; CVT_Low_Qual 4,420; Itoju_Nigeria_No_DC_Labels 3,609; mobileODT_harvard_masked_images 2,184; ALTS_NHS_Low_Qual 926; Itoju_Nigeria_No_Qual_Labels 880; IRIS_DR 835; IRIS_cambodia 505; remaining_84_images_without_information 84. | output of the audit's `phase8_pretrain_overlap.py`, pasted by Chris 2026-11-12; the assistant's own count of the fork's CSV gives the same figures |
| Pool images that are SEED images by exact file name: 5,669 in `train`, 924 in `val`, 0 in `test`, 0 in `test2`. | same output |
| The audit's file-name prefix identified one woman for all 8,505 prefixes; 15,841 of the 17,013 split images carry a prefix. | same output |
| Non-SEED pool images sharing a woman with the split, all in `CVT_Low_Qual`: with `train`, 64 images of 44 women; with `val`, 10 images of 6 women; with `test`, 30 images of 26 women; with `test2`, 25 images of 11 women. | same output; this is T3 |
| Of test2's 938 women and 1,686 images, the 11 affected women have 17 images: 12 of the 1,348 in the 2024 evaluation subset and 5 of the 338 in calibration. All 11 are in study `Biop`. | same output |
| Elapsed time: 36,104 s, 50,051 s and 63,113 s for DenseNet121, ResNet50 and EfficientNetV2S. | `elapsed_time.txt`, as quoted in handoff §6.4 |
| The fork at `1f9fca4` ("Norms added", 2024-07-11) is slightly newer than the code that ran: the 2024 `training_args` have no `norm_mean` or `norm_std` fields. The recorded transforms match. | `training_args`; `git log` |
| Against official DINO (`facebookresearch/dino` at 7c446df): `DINOLoss` identical; `train_one_epoch` differs only by view saving; `DataAugmentationDINO` differs only by the removed augmentations and the parameterised `Normalize`; `utils.py` differs by one `try`/bare `except:` in `MultiCropWrapper.forward` and the order of two branches in `init_distributed_mode`. | direct diff, 2026-11-12 |

### File-name formats in the 2024 pool list

From the fork's public pool list only, by two scratch scripts that print counts and name formats but no names (`pool_name_patterns.py`, `pool_name_tags.py`, 2026-11-12):

- Three folders have names with an underscore, so the prefix rule can link them to women: SEED (5,849 of its 6,593 names), CVT_Low_Qual (all 4,420) and ALTS_NHS_Low_Qual (all 926).
- The other nine folders have no name with an underscore. Their names are a short tag followed by a number, with 1 to 9 distinct tags per folder, so a name there says nothing about the woman.
- The 744 SEED-folder names without an underscore use one tag, and no other folder uses that tag.
- CVT_Low_Qual shares 50 prefixes with the SEED folder (its `train` and `val` images). ALTS_NHS_Low_Qual shares none.

What follows: for the nine folders without prefixes, independence from the SEED women cannot be checked from file names. It rests on those collections being other cohorts, which Chris is to confirm at G3 from the manifest report's per-folder table.

## 5. Open items

- Chris: review the code (gate G2), then run the tests and the manifest builder on the server (gate G3).
- Open with Chris: for the folders whose names carry no prefix (PAVE, NEVADA, the three Itoju_Nigeria folders, mobileODT, IRIS_DR, IRIS_cambodia), either a table giving study and woman per image, or his confirmation that these collections come from studies other than the five SEED studies. His answer so far (2026-11-13): the folders are old and no longer used, and the aim is to make sure no women are mixed up.
- The manifest of 2026-11-12 (71,892 images) is superseded by the folder drop. Rebuild at the part 4 commit, then run the copies check.
- The first 40 lines of `manifest_report.txt`.
- Smoke run with a resume, then the speed measurement: choose `--num-workers` and decide which GPU each run uses.
- Finish the file-by-file review (G2). Reviewed so far with Chris, with each file's tests passing on the server: `DIFF_VS_FORK.md` and `dino_core/`, `common/intensity.py`, `stage1/woman_id.py`, `stage1/image_files.py`, `stage1/check_manifest.py`. Still to review: `stage1/build_manifest.py` (section 1 of 3 shown), `stage1/pretrain_dataset.py`, `common/backbones.py`, `common/run_records.py`, and all of parts 2 and 3.
- How pool images without a prefix are handled. 1,172 of the split images carry no prefix (17,013 − 15,841, computed here by hand, to be replaced by the manifest step's count). For a pool image whose woman cannot be established, "zero overlap by woman" cannot be checked, so the manifest report must count such images by folder and Chris must say whether each folder can contain SEED women.
- Confirm the output folder.
- Compare weight decay and crop scales in §3.5 and §3.3 with the paper's Section 4.4.
- Read the `epoch` field of the 2024 checkpoints (§4).

## 6. Results

| Item | Status |
|---|---|
| Manifest, built on the server 2026-11-12 at commit `7c96cca` | 71,892 images. SHA-256 `1bb4e61f3af0422e80b62fd6688148e5547aa3920d47e3d9f7ff23a2a7b47864`. Check after writing: 0 images of `test` or `test2` women by exact file name, 0 by prefix. Counts add up to the 2024 list: True. Source for this row and the five below: `manifest_report.txt` as pasted by Chris, 2026-11-12. The first 40 lines of the report (outcomes by folder, found-on-disk, links by partition, split table) have not been seen by the assistant yet. |
| Manifest images by source folder | PAVE 21,970; NEVADA 15,396; Itoju_Nigeria 14,567; SEED 6,593; CVT_Low_Qual 4,365; Itoju_Nigeria_No_DC_Labels 3,603; mobileODT_harvard_masked_images 2,184; ALTS_NHS_Low_Qual 926; Itoju_Nigeria_No_Qual_Labels 877; IRIS_DR 835; IRIS_cambodia 505; remaining_84_images_without_information 71. |
| Links to SEED women in the 2024 list | CVT_Low_Qual: 129 images linked by prefix to 87 women. SEED folder: 6,593 images linked by exact file name to 3,834 women. No other folder has a linked image. |
| Links to SEED women in the manifest | SEED folder: 6,593 images of 3,834 women. CVT_Low_Qual: 74 images linked by prefix to 50 women. Not linked: 65,225 images, of which 5,217 have a prefix (4,257 distinct prefixes; CVT_Low_Qual 4,291 and ALTS_NHS_Low_Qual 926) and 60,008 have no prefix (the other nine folders). |
| Unreadable images, excluded | 27: 13 `UnidentifiedImageError`, 14 `OSError`. |
| Properties of the manifest images | All RGB. Width 480 to 6,016 pixels (median 2,736); height 480 to 5,120 (median 2,880). Megapixels: median 5.80608, 90th percentile 15.925248, largest 24.160256. Intensity step: 61,676 already span 0 to 255 (unchanged), 10,121 stretched, 95 constant (become black). |
| Unit-test results, assistant's workspace (the server's library versions; no GPU, no downloads) | 79 passed; 3 not run because they download ImageNet weights. Source: `pytest -m "not needs_internet"`, parts 1 to 3 of the code, 2026-11-12. |
| Learning-rate schedule against the 2024 logs | With the redo's settings, the fork's scheduler reproduces the mean learning rate and weight decay logged for every logged epoch of the three 2024 runs (relative tolerance 1e-9). Source: `tests/test_schedules_match_2024_logs.py`. |
| Dry run of the training script on a CPU, assistant's workspace | With GPU-only calls replaced by stand-ins and 24 made-up images: a first start stopped after one epoch, a resume, all records written, and the checkpoint read back with `weights_only=True`. It found one defect, since fixed: the fork's loop leaves numpy numbers in the optimizer's settings, which safe loading refuses. This run proves nothing about speed or results. |
| Unit-test results, server, part 1, run file by file during the review | `test_dino_core_matches_fork.py` 8 passed; `test_intensity.py` 9 passed; `test_woman_id.py` 10 passed; two opener tests of `test_pretrain_dataset.py` passed; the no-test-woman test of `test_build_manifest.py` passed. Source: pytest output pasted by Chris, 2026-11-12. |
| Unit-test results, server, whole suite | *pending* |
| Smoke-run records | *pending* (G4) |
| Speed measurements and projected run times | *pending* (G4) |
| Run records of the three 100-epoch runs | *pending* |
