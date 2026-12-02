# Differences from the 2024 fork

**Reference.** github.com/ClarkQTIM/SSL at commit `1f9fca47a8724c30922c70b4cfd597fd0c3fe8fb`, folder `custom_dino/`. Byte-for-byte copies of its `main_dino.py`, `utils.py` and `vision_transformer.py` are in `provenance/fork_1f9fca4/custom_dino/`.

**Status: parts 1 and 2.** Part 1 covers the copied DINO code (`dino_core/`) and the data side (manifest, dataset, backbones). Part 2 adds the training script, its records, checkpoints, the speed measurement and the launch scripts.

**How this document is checked.** `tests/test_dino_core_matches_fork.py` takes the fork's files, applies the changes listed in section 2 line by line, and requires the result to equal `dino_core/`. Any other edit to the DINO code makes a test fail. The same file checks that the training script contains the fork's lines listed in section 3 word for word.

---

## 1. What is copied

| File in this repo | Taken from the fork | Changes |
|---|---|---|
| `dino_core/vision_transformer.py` | `vision_transformer.py`, whole file | none |
| `dino_core/utils.py` | `utils.py`, whole file | C1 |
| `dino_core/dino.py`, `DINOLoss` | `main_dino.py` lines 733–786 | none |
| `dino_core/dino.py`, `train_one_epoch` | `main_dino.py` lines 664–730 | C2 |
| `dino_core/dino.py`, `DataAugmentationDINO` | `main_dino.py` lines 789–834 | C3 |

`dino_core/dino.py` also has the fork's licence header, an explanatory text at the top, and the import lines these three blocks need. It holds nothing else (checked by a test).

## 2. Every change to copied code

### C1. `utils.py`: one line of official DINO restored

```diff
--- fork: custom_dino/utils.py
+++ redo: dino_core/utils.py
@@ -623,10 +623,7 @@
             if isinstance(_out, tuple):
                 _out = _out[0]
             # accumulate outputs
-            try:
-                output = torch.cat((output, _out))
-            except:
-                output = torch.cat((output, _out['logits']))
+            output = torch.cat((output, _out))
             start_idx = end_idx
         # Run the head forward on the concatenated features.
         return self.head(output)
```

- **Why.** The handoff forbids bare `except:` (section 2, rule 2). The fork had added this one for a HuggingFace model that the 2024 cervical runs did not use. The restored line is official DINO's.
- **Decided by** Chris, 2026-11-12.
- **Effect on the three backbones.** None. They return plain tensors, so the first line always succeeded and the fallback never ran.
- **One bare `except:` remains** in `utils.py`, inside `compute_map`. It is official DINO's own, in a helper for image-retrieval benchmarks that this repo never calls. It is left so that the file differs from the fork by this one change only.

### C2. `train_one_epoch`: the view-saving lines removed

```diff
--- fork: main_dino.py, train_one_epoch (starts at line 664)
+++ redo: dino_core/dino.py, train_one_epoch
@@ -2,3 +2,3 @@
                     optimizer, lr_schedule, wd_schedule, momentum_schedule, epoch,
-                    fp16_scaler, args, save_dir):
+                    fp16_scaler, args):
     metric_logger = utils.MetricLogger(delimiter="  ")
@@ -6,9 +6,2 @@
     for it, (images, _) in enumerate(metric_logger.log_every(data_loader, 10, header)):
-
-        # Views in the images
-        if epoch == 0 and it == 0:
-            print('We are saving some examples of the views.')
-            save_views(images, save_dir)
-            save_single_image_views(images, save_dir, target_size=(224, 224))
-
         # update weight decay and learning rate according to their schedule
```

- **Why.** Handoff section 2.4 ("minus the view-saving lines"). These lines write picture grids of training images into the output folder. The `save_dir` argument existed only for them.
- **Effect on training.** None. After this change the function equals official DINO's `train_one_epoch` (`facebookresearch/dino` at 7c446df) apart from one space in the argument list. `DINOLoss` equals official DINO's exactly.

### C3. `DataAugmentationDINO`: no mean/sd normalization

```diff
--- fork: main_dino.py, DataAugmentationDINO (starts at line 789)
+++ redo: dino_core/dino.py, DataAugmentationDINO
@@ -1,3 +1,3 @@
 class DataAugmentationDINO(object):
-    def __init__(self, global_crops_scale, local_crops_scale, local_crops_number, norm_mean, norm_std):
+    def __init__(self, global_crops_scale, local_crops_scale, local_crops_number):
         flip_and_color_jitter = transforms.Compose([
@@ -12,3 +12,3 @@
             transforms.ToTensor(),
-            transforms.Normalize(norm_mean, norm_std),
+            # no Normalize here: the redo applies no mean/sd normalization (handoff section 4)
         ])
```

- **Why.** Audit findings T1 and T2; handoff section 4. The redo has one input definition for every stage: per-image min–max, no mean/sd. The min–max step itself is not in this class. It runs on the whole image before the crops, in `stage1/pretrain_dataset.py`, using `common/intensity.py` ("option A", Chris, 2026-11-12).
- **Everything else in the class is the fork's:** random-resized crops (bicubic), horizontal flip, Gaussian blur, and the colour jitter, grayscale and solarization lines commented out as the fork has them (T13; Chris, 2026-11-12: "leave DINO as the repo has it").
- **Checked against the 2024 records.** `tests/test_stage1_pretrain_dataset.py` compares the printed form of the redo's transforms with each 2024 run's saved `training_transform`. They are equal apart from the `Normalize` line and one wording difference described in section 4.

## 3. Fork code that is not carried over

| Fork lines (`main_dino.py`) | What it was | Replaced by | Reason |
|---|---|---|---|
| 47–156 | three dataset classes | `stage1/pretrain_dataset.py`, `stage1/image_files.py` | T6: black-image fallback (100–104) and truncated-file loading (87) removed; path rewriting (90–92), `.npy` branch (94–98) and a hard-coded exclusion file (117) dropped |
| 295–304 | choice between an image folder and a CSV | the manifest (`stage1/build_manifest.py`) | T3, T12: one checked list of images |
| 317–433 | backbone construction, eight branches chosen by name | `common/backbones.py`, three explicit functions | T5: ResNet50 now starts from supervised ImageNet weights; ViT, XCiT and HuggingFace branches are not used by this study |
| 591–661 | `save_views`, `save_single_image_views` | nothing | see C2 |
| 158–256 | argument parser with default values | `stage1/config.py`, `configs/stage1_*.json` | every setting is a named field with no default; `tests/test_stage1_config.py` compares the values with the 2024 `training_args`. Two things are required on the command line and recorded in `run_starts.jsonl`: the manifest's SHA-256, and `num_workers` (10 in 2024), which is a speed setting |
| 259–264 | start of `train_dino` | `main` in `stage1/pretrain_dino.py` | `init_distributed_mode`, `fix_random_seeds` and `cudnn.benchmark = True` are kept; the print of the git state is replaced by the clean-repo check and `run_starts.jsonl` |
| 266–269, 555–566 | loss-based stopping rule | nothing | T4: a fixed number of epochs |
| 272–293 | building the transform and saving its text | `build_dino_augmentation`, `describe_dino_augmentation`, `effective_transforms.json` | the record now also holds the blur settings, which the printed text hides |
| 435–439, 475–484, 837–861 | saving the model text, `training_records`, `training_args`, elapsed time | `write_records_of_a_fresh_start`, `log.txt`, `run_starts.jsonl` | handoff section 2.3 |
| 498–503 | `adamw` and `lars` optimizer branches | nothing | the 2024 runs used `sgd`; the config reader refuses anything else |
| 526–543 | resume through `utils.restart_from_checkpoint`, which loads with `strict=False` | `stage1/checkpoints.py`, `--resume` | strict loading; resume is asked for explicitly; settings must match the run that wrote the checkpoint |
| 569–586 | checkpoint and log writing | the loop in `main`; `stage1/checkpoints.py` | see below |

**Checkpoints, compared with the fork's.** The names inside are the fork's (`student`, `teacher`, `optimizer`, `epoch`, `dino_loss`, `fp16_scaler`), and the tensor names are the same (`module.backbone...`, `module.head...`), so 2024 and new checkpoints can be read by the same code. Differences:

- A checkpoint is written after every epoch, with no stopping rule before it. In the fork the stopping rule left the loop before the last trained epoch was saved.
- Numbered copies are kept after epochs 10, 20, …, 100 (the fork: every 20, counted from 0). Their SHA-256 hashes go to `checkpoint_hashes.json`.
- `args` (a Python object) is replaced by `config` (plain data), and the optimizer's settings are stored as plain numbers. The fork's loop puts numpy numbers there, which torch's safe loading refuses. With both changes a checkpoint loads with `weights_only=True`.
- Files are written under a temporary name and then renamed, so a crash cannot leave half a checkpoint.

**Fork lines that the training script contains word for word** (checked by a test): 306–315 (sampler and data loader), 443–472 (wrapping student and teacher), 487–494 (the loss), 497 and 501 (parameter groups and SGD), 504–507 (mixed-precision scaler), 510–524 (the three schedules), 548 (epoch for the sampler). The call of `train_one_epoch` (551–553) is the fork's without its last argument, `args.output_dir`, which only served the view saving.

**Open-file limit.** A run raises its own limit on open files to the system's maximum and records it. Data-loading workers pass finished batches through open file handles; the 10 workers of 2024 stayed under the usual limit of 1024, and several dozen workers would not.

**Resuming, compared with an uninterrupted run.** The order of images in each epoch is the same, because the sampler is seeded by the epoch number. The random crops are not the ones an uninterrupted run would have drawn, because random-number states are not saved. That is also how the fork behaves.

## 4. Differences that come from library versions, not from code

- **`antialias=True` in the printed transform.** torchvision 0.17.2 prints this for `RandomResizedCrop`; the 2024 version did not print it. The fork's crops work on PIL images, and for PIL images torchvision always antialiases, so the behaviour is the same.
- **A deprecation notice from torch** about `torch.nn.utils.weight_norm`, used in the fork's `DINOHead`. The function works as before, and the checkpoint keeps the same tensor names (`last_layer.weight_g`, `last_layer.weight_v`).

## 5. Which parts of `utils.py` the redo calls

`init_distributed_mode`, `fix_random_seeds`, `MultiCropWrapper`, `has_batchnorms`, `get_params_groups`, `cosine_scheduler` and `get_world_size` are called by the training script. `MetricLogger`, `clip_gradients` and `cancel_gradients_last_layer` are called inside `train_one_epoch`, `GaussianBlur` inside `DataAugmentationDINO`, and `trunc_normal_` inside `DINOHead`. The rest of the file is unused and kept so that the file stays whole.
