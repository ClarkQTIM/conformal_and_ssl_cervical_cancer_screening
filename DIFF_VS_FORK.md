# Differences from the 2024 fork

**Reference.** github.com/ClarkQTIM/SSL at commit `1f9fca47a8724c30922c70b4cfd597fd0c3fe8fb`, folder `custom_dino/`. Byte-for-byte copies of its `main_dino.py`, `utils.py` and `vision_transformer.py` are in `provenance/fork_1f9fca4/custom_dino/`.

**Status: part 1.** This part covers the copied DINO code (`dino_core/`) and the data side (manifest, dataset, backbones). The training script arrives in part 2, and its entries will be added to sections 3 and 5 then.

**How this document is checked.** `tests/test_dino_core_matches_fork.py` takes the fork's files, applies the changes listed in section 2 line by line, and requires the result to equal `dino_core/`. Any other edit to the DINO code makes a test fail.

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
- **Checked against the 2024 records.** `tests/test_pretrain_dataset.py` compares the printed form of the redo's transforms with each 2024 run's saved `training_transform`. They are equal apart from the `Normalize` line and one wording difference described in section 4.

## 3. Fork code that is not carried over

| Fork lines (`main_dino.py`) | What it was | Replaced by | Reason |
|---|---|---|---|
| 47–156 | three dataset classes | `stage1/pretrain_dataset.py`, `stage1/image_files.py` | T6: black-image fallback (100–104) and truncated-file loading (87) removed; path rewriting (90–92), `.npy` branch (94–98) and a hard-coded exclusion file (117) dropped |
| 295–304 | choice between an image folder and a CSV | the manifest (`stage1/build_manifest.py`) | T3, T12: one checked list of images |
| 317–433 | backbone construction, eight branches chosen by name | `common/backbones.py`, three explicit functions | T5: ResNet50 now starts from supervised ImageNet weights; ViT, XCiT and HuggingFace branches are not used by this study |
| 591–661 | `save_views`, `save_single_image_views` | nothing | see C2 |
| 158–256, 266–293, 435–439, 475–484, 526–543, 555–586, 837–861 | argument parser, early stopping, saving of arguments and records, resume, checkpoint and log writing | part 2 | T4 and the records in handoff section 2.3; listed in detail with part 2 |

Carried over word for word in part 2: lines 444–473 (student and teacher wrapping), 487–494 (loss construction), 497–507 (optimizer, the `sgd` line), 510–523 (schedules) and 547–553 (the epoch loop's call).

## 4. Differences that come from library versions, not from code

- **`antialias=True` in the printed transform.** torchvision 0.17.2 prints this for `RandomResizedCrop`; the 2024 version did not print it. The fork's crops work on PIL images, and for PIL images torchvision always antialiases, so the behaviour is the same.
- **A deprecation notice from torch** about `torch.nn.utils.weight_norm`, used in the fork's `DINOHead`. The function works as before, and the checkpoint keeps the same tensor names (`last_layer.weight_g`, `last_layer.weight_v`).

## 5. Which parts of `utils.py` the redo calls

Part 1 calls only `GaussianBlur` (through `DataAugmentationDINO`). The full list comes with part 2. The rest of the file is unused and kept so that the file stays whole.
