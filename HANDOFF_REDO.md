# Handoff: redoing the SSL + conformal prediction study

**For:** the model that will rebuild and rerun the pipeline.
**From:** Chris Clark (owner, reviews every piece) and the audit of the original work (this repo).
**Written:** 2026-11-12.
**Tonight's scope:** Stage 1 only, DINOv1 pretraining (Section 6). Do not start any later stage.

---

## 1. What this project is

The paper is *Lessons Learned Applying Self-Supervision and Conformal Prediction to Cervical Cancer Screening*. IBMED accepted it pending revisions, with resubmission due 2026-11-18. Chris will ask the editor for more time, because we are redoing the study rather than patching it.

The study asks two questions:

1. **SSL vs SL.** Does self-supervised pretraining (DINOv1 on unlabeled cervical images) change a classifier compared with supervised training alone? There are three architectures: DenseNet121, ResNet50 and EfficientNetV2S. Each is trained twice, once supervised only (SL) and once with SSL pretraining first.
2. **Conformal prediction.** Applied to these classifiers, what do conformal prediction sets (LAC, α = 0.10) contain, and why? Do they work as a referral signal?

**The task.** Three classes from the PAVE endpoint: "Normal", "Indeterminate" (the PAVE gray zone) and "Severe" (precancer+).

**The data.** SEED, 17,013 labeled images of 9,462 women from five studies, partitioned by woman into four sets:

| Partition | Use |
|---|---|
| `train` | fine-tuning |
| `val` | checkpoint selection |
| `test` (PAVE Test Set 1) | never used in the paper |
| `test2` | calibration and evaluation |

The split CSV is `/scratch90/chris_/ssl_conformal_pave/csvs/SEED_three_class_ground_truths.csv`. The unlabeled pretraining pool is SEED train + val plus other cervical image collections (Section 6.1).

**Why redo instead of patch.** An audit of the original code and outputs (this repo, Section 3) found one real training defect and several design weaknesses. Each was patched in the revision with a sensitivity analysis or a caveat. The paper grew from about 5 result sections to 11, and it now reads as "we did X, but actually…". The decision (Chris, 2026-11-12) is to rerun the study with the problems fixed in the design, keep the original paper's structure and figures, add only the analyses the reviewers asked for, and report the history of the changes in the response letter, not in the paper.

---

## 2. How to work

These are requirements, not suggestions. Chris will read every file.

1. **Human-readable code over compact code.** Use plain functions with descriptive names. Each function does one job and has a docstring saying *why* it exists, not just what it does. Avoid clever one-liners, deep inheritance and metaprogramming. Longer and obvious is better than short and subtle.
2. **No hidden behaviour.** Most problems the audit found were code that ran without error and did something other than what its configuration said. So:
   - **No behaviour switched by substrings of a model name.** The original loader changed preprocessing whenever the architecture name contained `dino_`. Every setting is an explicit, named config field.
   - **No silent fallbacks.** No bare `except:`, no replacing unreadable images with black images, no `load_state_dict(strict=False)` without an assertion on what was and was not loaded.
   - **No joins by row order.** Join on IDs, and assert the join is one-to-one.
3. **Record what actually happened, not what was asked for.** Every run saves:
   - its *effective* config and the `repr` of the *effective* transforms;
   - the manifest of images used, with its SHA-256;
   - the hash of the starting weights and the first row of the first conv kernel;
   - the environment (`pip freeze`, torch/CUDA versions, GPU model);
   - the git commit of the new repo (the working tree must be clean: no dirty runs);
   - checkpoint hashes, wall-clock time, and the count and list of any skipped images.
4. **Reuse the code that produced the results, and change only what is listed.**
   - **Pretraining starts from Chris's fork, not the official DINO repo.** The fork is github.com/ClarkQTIM/SSL @ 1f9fca4, `custom_dino/`. That is the code behind the 2024 checkpoints, so starting from it means the only differences from 2024 are the ones this handoff lists. The fork's algorithmic core is identical to official DINOv1 (R-047), and is copied **verbatim**: `DINOLoss`, `train_one_epoch` (minus the view-saving lines), `DataAugmentationDINO`, `utils.py`, the schedules and the optimizer set-up. The glue around it is replaced with short, readable code: datasets, backbone construction, early stopping, records.
   - **The review artifact is a diff against the fork,** with every change listed and justified.
   - **Fine-tuning:** the old `gray_zone` glue code (loader, model factory) is the main source of problems. Read it to understand it, but do not carry it over. Use torchvision models and plain PyTorch, and cite any piece you do reuse by file and line.
5. **Tests that a person can check.** Each component gets a small test with a hand-checkable expected value, for example "these 3 image IDs belong to these 2 women", "these weights equal torchvision's to 4 decimals", or "the transform maps a white pixel to (1 − mean)/sd". The tests run before anything is launched.
6. **Patient data stays on the server, and outputs are aggregate only.** Never print, log to chat or commit patient-level rows (image IDs together with labels, women IDs, CSV contents). Scripts that touch patient-level data print counts and summary statistics only. Image files and CSVs are never committed to git; their hashes are recorded instead.
7. **Stop at the review gates (Section 7).** Do not launch training until Chris has passed gate G4.
8. **Numbers.** Every number that ends up in the paper or response letter must be produced by code from saved outputs, never typed by hand or computed in chat. Write outputs that make that possible: CSV or JSON next to every human-readable report.

---

## 3. What the audit found, and how the redo handles it

The IDs refer to this repo: `AUDIT.md` (F-) and `RUNLOG.md` (R-). Read those entries for evidence. Below, "Stage" is where the fix lives (Section 5).

### 3.1 Training and pretraining

| # | What happened in 2024 | Evidence | Fix in the redo | Stage |
|---|---|---|---|---|
| T1 | **SSL arms fine-tuned with different preprocessing from SL arms (and from Model 36).** Because the architecture name contained `dino_`, the loader replaced Resize 256 and ScaleIntensity with the `facebook/vit-mae-base` processor's size (224) and ImageNet mean/sd, applied to **0–255** pixels (no ÷255). The SL arms got Resize 256 and per-image min–max to [0, 1]. `params.json` records the requested transforms, not these. | F-050; R-042, R-044 (re-prediction reproduces the saved outputs only with this path) | Model 36's input definition in every fine-tuning arm, and the same intensity step in pretraining (Section 4). | 1, 2 |
| T2 | **Three different input pipelines.** Pretraining: full image, ÷255, SEED-train mean/sd. SL fine-tuning: box crop, 256, min–max. SSL fine-tuning: box crop, 224, ImageNet mean/sd on 0–255. Even the SL arms' ImageNet weights never saw ImageNet-normalized input. | R-023, R-044 | Same as T1. | 1, 2 |
| T3 | **The pretraining pool overlapped the test sets at the woman level.** No test image was in the pool, but a low-quality collection (`CVT_Low_Qual`) held 25 images of 11 test2 women and 30 images of 26 Test Set 1 women. Woman identity came from the filename prefix, validated one-to-one. | F-047; R-023; `experiments/phase8_pretrain_overlap.py` | Exclude *every* image of *every* woman in `test` or `test2` from the pool, matched by woman. Assert zero overlap in a test. | 1 |
| T4 | **DINOv1 pretraining was stopped by a loss-based rule** (patience 5) after 11 / 16 / 17 of 100 planned epochs. The last epoch was kept, not the best. DenseNet121 stopped inside its 10-epoch warm-up. The learning-rate and teacher-momentum schedules were set for 100 epochs. | F-048; R-023, R-037 | Fixed 100-epoch schedule, no loss-based stopping. Checkpoints saved along the way. | 1 |
| T5 | **Starting weights differed between arms.** SSL ResNet50's pretraining started from Facebook's DINO-ImageNet ResNet-50 (self-supervised), while SL ResNet50 started from supervised ImageNet. SSL DenseNet121 (MONAI) and EfficientNetV2S started from supervised ImageNet. | F-049; R-023, R-044, R-046 | All three architectures start from **supervised ImageNet** weights in both arms, so the only difference between SL and SSL is the cervical DINO pretraining. | 1, 2 |
| T6 | **Unreadable images during pretraining were silently replaced by a black 224×224 image** (`main_dino.py`, CSV dataset class, lines 100–104). The count is unknown. | read 2026-11-12 | Check that every image opens *before* training. Exclude the unreadable ones and record the count and list. Never substitute. | 1 |
| T7 | **Fine-tuning used the DINO student, not the teacher.** It loaded correctly: every backbone tensor, verified against the weights. DINO's own evaluations use the teacher. | F-052; R-045 | Save both. Which one is used is decided in the analysis plan (Stage 0). | 0, 2 |
| T8 | **Checkpoint loading used `strict=False`.** It happened to load everything (R-045), but it would not have reported a failure. | R-045 | Explicit key mapping and an assertion that every backbone key loaded. | 2 |
| T9 | **The SL DenseNet121 was PAVE's Model 36,** selected on Test Set 1 from many candidate models. It has no run records in the code tree; its predictions are traced (R-041), but not its training. The other arms were not selected that way. | F-038; R-041 | Retrain SL DenseNet121 in the same pipeline as every other arm. | 2 |
| T10 | **Fine-tuning ran all 75 epochs and kept the best-validation checkpoint.** It had no early stopping, although the Methods said it did. Settings: Adam lr 1e-5, ReduceLROnPlateau, batch 8, QWK loss, dropout 0.1, validation metric = mean of "Normal"-vs-rest and "Severe"-vs-rest AUC. | F-051; R-042, R-043 | Keep or revise in the analysis plan, then describe exactly. | 0, 2 |
| T11 | **One training seed per arm,** so there is no estimate of training variability in the SL-vs-SSL comparison. | design | Several seeds per arm; the number is set in the analysis plan. | 0, 2 |
| T12 | **The pretraining image count in the paper's breakdown was wrong.** | F-003, F-024, F-046 | The manifest is the source of every count. | 1 |
| T13 | **The fork changed DINOv1's augmentations, and the paper did not say so.** Compared with official DINOv1, the fork **removed colour jitter, random grayscale and solarization** (`DataAugmentationDINO`, fork lines 787–813), and made the normalization a parameter (the runs used SEED-train mean/sd). The 2024 `training_transform` records confirm this is what ran. The paper said "the official DINOv1 pipeline with one modification (early stopping)". | F-053; R-047 | **Keep the 2024 augmentations** (no colour jitter, grayscale or solarization), unless Chris decides otherwise at G1. The new Methods must state them. | 1 |

### 3.2 Conformal prediction and analysis

| # | What happened | Evidence | Fix in the redo | Stage |
|---|---|---|---|---|
| A1 | **Calibration and evaluation were split by image inside test2,** so 237 of 309 calibration women also had evaluation images. Significance depended on the particular split. | F-002, F-021; R-029 | Calibration/evaluation split by woman. The calibration source and size are set in the analysis plan. | 0, 4 |
| A2 | **Tests treated images as independent** (about 1.8 images per woman). Under a woman-level bootstrap, the Table 1 claim did not survive. | F-005, F-034 | Woman-level cluster bootstrap and Holm-corrected families throughout, pre-declared. The verified code exists in `experiments/` and `verification/`. | 4 |
| A3 | **The central claim had no test** ("SSL makes uncertainty more useful"). The pre-declared test added later (F-025, R-034) was not significant. | F-025; R-034 | Decide in the analysis plan whether the claim is tested (and how) or dropped. | 0, 4 |
| A4 | **Bugs in the old analysis code:** columns attached in file order to shuffled rows (`soft_prediction`, `soft_mc_prediction`), bare `except:`, an undefined name, and −1 labels silently indexing the last class. They were not on the paper's path, but they are traps. | F-009, F-035, F-011, F-012, F-013 | Port the audit's verified analysis code, not the old analysis code. | 4 |
| A5 | **The inference CSVs label test2 rows as `test`.** | F-030 | Outputs carry the true partition name. | 3 |

**What was verified as correct and can be relied on:**
- The woman-level independence of train / val / test / test2 (R-011).
- That fine-tuning used exactly the paper's train and val (R-043).
- That inference used each run's own checkpoint (R-042).
- That the SSL arms loaded the cervical DINO weights (R-045, R-046).
- The paper's numbers recomputed from the saved predictions (Phase 4 of `PLAN.md`).

---

## 4. One input definition for every stage: Model 36 is the template

Decided by Chris on 2026-11-12. This is the fix for T1 and T2.

**The template is PAVE's Model 36,** the model every arm is meant to be a variation of. Its recipe is documented in two places that agree:

- **The config file:** `cervical_cancer_diagnosis/json_files/sample_config_file_model_36.json` (2023-08-01). A copy is in `provenance/model36/`.
  - Training settings: `densenet121`, `qwk` loss, batch 8, lr 1e-5, 75 epochs, `val_metric custom_cervix`, `dropout_rate 0.1`, seed 0.
  - Training transforms: Transpose → CenterSpatialCrop 1024 (replaced by the cervix bounding-box crop when boxes exist) → Resize 256×256 → **ScaleIntensity** → RandRotate (range 0.26 rad, p 0.5) → RandFlip (spatial axis 0, p 0.5) → ToTensor.
  - Validation transforms: the same without the random steps.
- **The published Methods,** Ahmed et al. 2023 (*Sci Rep* 13:21772): YOLOv5 cervix bounding-box crop, resize to 256×256, "scaled to intensity values from 0 to 1", affine augmentation, ImageNet-pretrained initialization, 75 epochs, batch 8, LR 1e-5 with ReduceLROnPlateau, and the summed Normal and precancer+ validation AUC as the selection criterion.

The five 2024 SL/SSL runs used exactly this config, apart from architecture, checkpoint path and device (R-048). The SSL arms then lost it at run time through the loader swap (T1).

**ScaleIntensity** here is MONAI's default: a per-image min–max rescale to [0, 1], computed over the whole image across all channels (`channel_wise=False`). There is **no mean/sd normalization** anywhere in Model 36.

| Step | Pretraining (DINOv1) | Fine-tuning and inference (all six arms) |
|---|---|---|
| Image | **full image as-is** (no bounding-box crop, even though boxes now exist for the pool) | cervix bounding-box crop (Model 36) |
| Intensity | **per-image min–max to [0, 1] on the whole image, before the DINO crops**, with the same arithmetic as MONAI `ScaleIntensity()` | per-image min–max to [0, 1] after the resize (Model 36's `ScaleIntensity`) |
| Mean/sd normalization | **none** | **none** |
| Size | DINO standard multi-crop as in 2024: 2 global 224×224 crops and 8 local 96×96 crops (confirm at G1) | Resize 256×256 (Model 36) |
| Augmentation | the 2024 fork's DINO augmentations (T13) | RandRotate 0.26 rad p 0.5, RandFlip axis 0 p 0.5 (Model 36) |

**Why the pretraining intensity step is applied to the whole image before cropping.** In fine-tuning, the min–max scale is set by the whole cervix image. Applying it to each small DINO crop separately would stretch the contrast of uniform crops, and pretraining would then see a different intensity scale from fine-tuning. Scaling the whole image once, then cropping, keeps every crop on the image's own scale.

**Implement the intensity step once,** as a small, readable function used by both stages. Test it against MONAI `ScaleIntensity()` on example arrays: equal to 1e-6, including a constant image, which must not divide by zero; document what it returns. No other code path may build or change transforms. Every run saves the effective transforms.

## 5. Stages of the whole redo (only Stage 1 runs tonight)

| Stage | What | Status |
|---|---|---|
| 0 | **Analysis plan, written and timestamped before any fine-tuning result exists.** Primary comparisons, families, calibration source and woman-level split, seeds, teacher vs student, fine-tuning size and recipe, and which reviewer items map to which tables. | after Stage 1 is launched |
| 1 | **DINOv1 pretraining**, three architectures | **tonight** |
| 2 | Fine-tuning, six arms × seeds, one pipeline | after Stage 0 is approved |
| 3 | Inference on test2 (and whatever else the plan says) | after 2 |
| 4 | Conformal prediction and statistics, ported from this repo's verified code | after 3 |
| 5 | **Legacy-mode reproduction gate.** With switches that reproduce the 2024 behaviours (T1/T2 preprocessing, A1 image-level split, and so on), the new inference and analysis code must reproduce the 2024 outputs from the 2024 checkpoints. That proves the new code understands the old. It applies where reproduction is cheap (inference and analysis), not to retraining. | alongside 3–4 |
| 6 | Paper and response letter | last |

---

## 6. Stage 1 specification: DINOv1 pretraining (tonight)

### 6.1 The image pool (manifest)

1. **Start from the 2024 pool list**, which every 2024 run used: `100_cervix_ssl_frac.csv`. In the SSL repo it is `csvs/datasets/cervix_up_to_03262024/100_cervix_ssl_frac.csv` (github.com/ClarkQTIM/SSL @ 1f9fca4). The image paths inside it point to the old machine (`/sddata/...`). The images now live in `/scratch90/chris_/pave_consortium_projects/data/master_images`. Find each by file name, and report how many were found, how many were missing, and how many matched more than once.
2. **Map each image to a woman.** The audit used the filename prefix, validated as one-to-one against the split CSV (`experiments/phase8_pretrain_overlap.py`). Reuse that logic, explain it, and test it.
3. **Exclude every image of every woman who has any image in `test` or `test2`.** Keep SEED `train` and `val` images; their labels are never used.
4. **Open every image once before training.** Exclude the unreadable ones, and record the count and the list (on the server only).
5. **Write the manifest** as a CSV of image paths, on the server and not in git, and record its SHA-256. Print aggregate counts only: images and women, by source collection, before and after each exclusion.
6. **Test:** zero women in common between the manifest and `test` ∪ `test2`. Also check that the counts add up.

### 6.2 Models and starting weights

- **All three start from supervised ImageNet weights** (T5), using the implementations of the Model 36 pipeline, and the *same* class later in fine-tuning:
  - **DenseNet121:** MONAI `densenet121(spatial_dims=2, in_channels=3, pretrained=True)`. That is Model 36's, and the 2024 DINO DenseNet121's.
  - **ResNet50:** torchvision ResNet-50 with the supervised ImageNet weights the 2024 SL ResNet50 used (`resnet50-19c8e357.pth`, verified R-044).
  - **EfficientNetV2-S:** torchvision `IMAGENET1K_V1` (verified R-044).
  - If you propose otherwise, say why at gate G1.
- Record the weights' hash and the first row of the first conv kernel. Test that they equal the library's weights.

### 6.3 DINOv1 settings

- **Keep the 2024 settings** apart from the changes below. Read them from the three runs' `training_args` in the SSL repo:
  - `custom_dino/finetuning/PAVE/full_data_up_to_03262024/DenseNet121`
  - `custom_dino/finetuning/PAVE/full_data_up_to_03262024/EffNetv2`
  - `custom_dino/finetuning/SSL_Three_Disease_Comparison/newest_runs_04062024/Cervix/frac100/ResNet50`

  List the settings in a table at gate G1, and flag any that differ between the three runs. Cross-check against the paper's Section 4.4 and R-023: SGD, base lr 0.03, batch 64, 10 warm-up epochs, weight decay, teacher momentum 0.996, teacher temperature 0.04, a 65,536-dimensional output, mixed precision, and the crop scales.
- **Changes from 2024:**
  - a fixed **100 epochs**, with **no loss-based early stopping**;
  - the intensity step from Section 4 (per-image min–max on the whole image, no mean/sd), replacing the fork's `Normalize(norm_mean, norm_std)`;
  - the pool from 6.1;
  - starting weights from 6.2;
  - no black-image fallback;
  - the records in Section 2.3.
- **Checkpoints:** save both student and teacher every 10 epochs and at the end, with resume support (these are multi-day runs). Log the loss per epoch.
- **Augmentations:** as in the 2024 runs (T13): random resized crops, horizontal flip, Gaussian blur, no colour jitter, no grayscale, no solarization. Confirm at G1.
- **Code:** start from the fork (Section 2.4). Copy the DINO core verbatim, and rewrite only the glue. Deliver `DIFF_VS_FORK.md` listing every change from `custom_dino/main_dino.py` @ 1f9fca4, each with its reason (one of T1–T13 or a records requirement).

### 6.4 Compute

The 2024 runs record (`elapsed_time.txt`): DenseNet121 36,104 s for 11 epochs, ResNet50 50,051 s for 16, EfficientNetV2S 63,113 s for 17. That's about 1 GPU-hour per epoch, so 100 epochs is about 4 days per architecture. Ask Chris how many GPUs he has. Write the launch so each architecture can run on its own GPU in parallel, or one after another.

### 6.5 Before launch: tests and a smoke run

1. Unit tests: manifest exclusion, image→woman mapping, the intensity step equal to MONAI `ScaleIntensity()` (including a constant image), transforms (shape, value range in [0, 1]), and starting weights equal to the library's.
2. A smoke run: one architecture, about 200 images, 2 epochs. It checks that a checkpoint is written, resume works, and every record in Section 2.3 is produced.
3. Print a short aggregate summary for Chris: manifest counts, test results, the effective config and transforms, and the smoke-run records.

---

## 7. Review gates (Chris)

| Gate | What Chris reviews | Before |
|---|---|---|
| G1 | A one-page design: the files to be written, what is reused from where (file and lines), the DINO settings and augmentations table, the model implementations, and the intensity step | writing code |
| G2 | The code, file by file | running anything on data |
| G3 | Manifest counts and unit-test results (aggregate) | the smoke run |
| G4 | Smoke-run records | launching the three 100-epoch runs |

---

## 8. Where things are

- **This audit repo:** `AUDIT.md` (findings), `RUNLOG.md` (every run and check), `PLAN.md`, `REVIEWER_MATRIX.md` (the reviewers' 10 items). Verified analysis code is in `experiments/` and `verification/`. Run records of the 2024 fine-tuning (no patient data) are in `provenance/phase8_finetune_runs/`.
- **The SSL repo** (DINO pretraining): github.com/ClarkQTIM/SSL @ 1f9fca4, `custom_dino/main_dino.py`, and the three run folders above.
- **gray_zone** (2024 fine-tuning and inference): `/scratch90/chris_/pave_consortium_projects/cervical_cancer_diagnosis/gray_zone`. This is the version of 2026-04-23, modified after the runs; git has no 2024 history. 2024 runs: `.../cervical_cancer_diagnosis/experiments/SSL/M36_Pipeline/M36_Norms/<RUN>/`.
- **Images:** `/scratch90/chris_/pave_consortium_projects/data/master_images`
- **2024 DINO checkpoints:** `/scratch90/chris_/pave_consortium_projects/models/Newest_Models_06132024/`
- **SEED split CSV:** `/scratch90/chris_/ssl_conformal_pave/csvs/SEED_three_class_ground_truths.csv`

---

## 9. Open questions for Chris

1. How many GPUs, and which?
2. Is the default of torchvision ImageNet-1k weights for all three architectures acceptable?
3. Is the template confirmed: Model 36's input definition, with the same per-image min–max and no mean/sd in pretraining (Section 4)? Keep DINO's 224/96 crops, or match fine-tuning's 256?
4. Was removing colour jitter, grayscale and solarization deliberate (T13)? Keep it?

## 10. Done for tonight means

Gates G1–G4 are passed and the three 100-epoch runs are launched with resume support. Then a short note for Chris covering where the runs write, how to check progress, the expected finish, and the manifest hash.
