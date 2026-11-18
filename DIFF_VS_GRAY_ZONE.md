# Differences from the 2024 fine-tuning code

**Reference.** The package `gray_zone` as it stood on the server on 2026-11-12, from the archive `gray_zone_provenance_20261112.tar.gz` (SHA-256 `5190429a…421e`). Unchanged copies of the eight files this document refers to are in `provenance/gray_zone_20261112/`, with the `params.json` files of the five 2024 runs that have records. Line numbers below are those of the copies.

**A caution.** By their file dates, all of these files except `models/dropout_resnet.py` were modified after the runs of June and July 2024, and three have changes that were never committed. So "the 2024 code" here means the code of the archive. Where a 2024 run record confirms a setting, a test compares against the record (`tests/test_stage2_config.py`, `tests/test_stage2_image_steps.py`).

**Status: part 5.** Fine-tuning one network: inputs, networks, starting weights, the run and its records. Prediction (one plain pass and 50 Monte Carlo passes) comes in the next part; its 2024 function is already copied here.

**How this document is checked.** `tests/test_finetune_core_matches_gray_zone.py` takes lines from the archived files, applies the changes of section 2 line by line, and requires the result to equal the code in `finetune_core/`. Any other edit to a copied piece makes a test fail. The same file checks that the two lines of section 3 are in the run script word for word.

The handoff's rule for this stage is different from Stage 1's: reuse what computes the result, but do not carry over the glue (loader, model factory), which is where the problems were. So section 1 is short, and section 4 lists what was rewritten.

---

## 1. What is copied

| File in this repo | Taken from the 2024 code | Changes |
|---|---|---|
| `finetune_core/kappa_loss.py`, `KappaLoss` | `loss.py` lines 199–221 | none |
| `finetune_core/selection_metric.py`, the expression | `utils.py` lines 145–149 | none (but see C4) |
| `finetune_core/dropout_resnet.py` | `models/dropout_resnet.py`, whole file | none; byte for byte |
| `finetune_core/efficientnet_dropout.py`, `add_dropout2d_to_efficientnet_second_attempt` | `models/model.py` lines 127–155 | C1 |
| `finetune_core/efficientnet_dropout.py`, `set_dropout_rate` | `models/model.py` lines 157–164 | none |
| `finetune_core/loop.py`, `train_one_epoch` | `train.py` lines 52–73 | C2, C5, C6 |
| `finetune_core/loop.py`, `validate` | `train.py` lines 78–103 | C2, C5, C6 |
| `finetune_core/loop.py`, `monte_carlo_it` | `evaluate.py` lines 108–130 | C2 |

Each file also has an explanatory text at the top and the import lines its code needs.

## 2. Every change to copied code

### C1. EfficientNetV2-S: the kind of dropout layer, and an explicit skip instead of a bare `except`

```diff
--- 2024: gray_zone/models/model.py, lines 127-155
+++ redo: finetune_core/efficientnet_dropout.py
@@ -5,16 +5,16 @@
             for sub_name, sub_module in module.named_children():
                 if isinstance(sub_module, FusedMBConv):
-                    try:
-                        # Create a new Sequential with Dropout2d added
-                        new_block = nn.Sequential(
-                            sub_module.block[1][0],  # Conv2d
-                            sub_module.block[1][1],  # BatchNorm2d
-                            nn.Dropout(p=dropout))   # Dropout
+                    # Change C1 (see the top of this file): 2024 wrapped the next lines in a bare `try`/`except`,
+                    # which silently skipped the blocks that have a single convolution. They are skipped openly here.
+                    if len(sub_module.block) < 2:
+                        continue
+                    # Create a new Sequential with Dropout2d added
+                    new_block = nn.Sequential(
+                        sub_module.block[1][0],  # Conv2d
+                        sub_module.block[1][1],  # BatchNorm2d
+                        nn.Dropout2d(p=dropout))   # Dropout
 
-                        # Set the new block back to the original module
-                        sub_module.block[1] = new_block
-
-                    except:
-                        continue
+                    # Set the new block back to the original module
+                    sub_module.block[1] = new_block
 
                 elif isinstance(sub_module, MBConv):
@@ -22,5 +22,5 @@
                             sub_module.block[3][0],  # Conv2d
                             sub_module.block[3][1],  # BatchNorm2d
-                            nn.Dropout(p=dropout))   # Dropout
+                            nn.Dropout2d(p=dropout))   # Dropout
```

- **Why the kind changed.** `nn.Dropout` zeroes single values; `nn.Dropout2d` zeroes whole feature maps, which is what DenseNet121 and ResNet50 have. Chris decided on 2026-11-13 that all three architectures get the same kind. **This changes the network compared with 2024**, in both arms alike.
- **Why the `try` went.** The handoff forbids bare `except:`. The 2024 code used an error to skip the two blocks that have one convolution only, and would have hidden any other error too.
- **Effect on where the layers sit.** None. A test runs the 2024 function and the redo's function and finds the same 38 places; the two blocks without a layer are the first two of the network (`features.1.0`, `features.1.1`). The classifier keeps its own ordinary dropout layer, set to 0.1 by `set_dropout_rate`, as in 2024: 39 layers in all.

### C2. The `try`/`except` around the model's output removed (three places)

```diff
--- 2024: gray_zone/train.py, lines 52-73, moved one level to the left
+++ redo: finetune_core/loop.py, train_one_epoch
@@ -11,6 +13,2 @@
         outputs = model(inputs)
-        try:
-            outputs, labels = modify_label_outputs_for_model_type(model_type, outputs['logits'], labels, act, n_class)
-        except:
-            outputs, labels = modify_label_outputs_for_model_type(model_type, outputs, labels, act, n_class)
         loss = loss_function(outputs, labels)
```

The same four lines are removed from the validation loop (`train.py` 94–97). In the Monte Carlo function the four lines 124–127 of `evaluate.py` become the one plain call that was already their first branch:

```diff
--- 2024: gray_zone/evaluate.py, lines 108-130
+++ redo: finetune_core/loop.py, monte_carlo_it
@@ -16,6 +16,3 @@
         for mc_it in range(n_it):
-            try:
-                pred = act(model(input_data))
-            except:
-                pred = act(model(input_data)['logits'])
+            pred = act(model(input_data))
             pred_lst.append(pred.detach().cpu().numpy().tolist())
```

- **Why.** Bare `except:` again. It guessed whether a model returns a tensor or a dictionary with `'logits'`. The three networks of this study return a plain tensor (tested).
- **Effect.** None. For a plain tensor, 2024 always ended in the second branch. And the function called there, `modify_label_outputs_for_model_type`, returns outputs and labels untouched for a classification model with three outputs: a test runs the archived function and checks that it hands back the very objects it was given.

### C5. Progress bars removed

`for batch_data in tqdm(train_loader):` became `for batch_data in train_loader:`, and likewise for the validation loop. A progress bar redraws itself many times per epoch and would fill the log files. No effect on any number.

### C6. Each part is a function of its own

In 2024 the training lines and the validation lines sat inside one long function, one level deeper. Here each is a function with a `return` line, and that is the whole change:

```diff
+def train_one_epoch(model, train_loader, loss_function, optimizer, device):
     model.train()
     ...
     epoch_loss /= step
+    return epoch_loss
```

```diff
+def validate(model, val_loader, loss_function, device):
     model.eval()
     ...
         avg_val_loss = val_loss / step
-        scheduler.step(val_loss / step)
+    return avg_val_loss, y_pred, y
```

The scheduler step (`train.py` line 104) is made by the caller, `stage2/finetune.py`, right after `validate` returns, with the same value.

### C4. The selection metric is given probabilities (a change in the caller, not in the copied lines)

In 2024 the validation loop handed the network's raw outputs to the metric (`train.py` lines 97, 109 and 121: the softmax was only applied when `val=True`, which was never passed). The redo applies the softmax first:

```python
y_pred = act(y_pred).detach().cpu().numpy()        # stage2/finetune.py; `act` is torch.nn.Softmax(dim=1), as in model.py line 777
metric_value = custom_cervix_metric(y_pred, y, param_dict["n_class"])
```

- **Decided by** Chris, 2026-11-13 ("on probabilities").
- **Effect.** The metric can differ, so another epoch can be the best one. `tests/test_finetune_core_values.py` has a three-case example where the 2024 way gives 1.0 and the redo gives 0.75. The loss is not affected: it applies its own softmax, then as now.

(There is no C3. A change with that number was planned for the Monte Carlo function and turned out not to be needed.)

## 3. Lines of the 2024 run script kept word for word in `stage2/finetune.py`

| 2024 | Line |
|---|---|
| `run_model.py` 169 | `optimizer = torch.optim.Adam(model.parameters(), param_dict['lr'])` |
| `run_model.py` 170 | `scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=10, verbose=True)` |

The recipe part of the config is called `param_dict` in the run script so that these lines can stay as they were. Also taken over, with their source noted in the code: the loss construction (`loss.py` line 262), the activation (`model.py` line 777), the starting values `best_metric = -np.inf` and `best_metric_epoch = -1` (`train.py` 36–37), the rule `metric_value > best_metric` (`train.py` 126), the accuracy (`train.py` 117–119), the file name `best_metric_model.pth`, and the three network constructors (`model.py` 572–576, 583–589, 690–698).

## 4. What is rewritten, and what it does differently

| 2024 | Redo | Why it was not copied |
|---|---|---|
| `run_model.py`, `_run_model` (43–189) | `stage2/finetune.py`, `stage2/config.py` | Read the table and printed its first rows; seeded NumPy only; kept no record of what was built. |
| `loader.py`, `Dataset`, `loader`, `split_dataset` | `stage2/input_table.py`, `stage2/build_input_list.py`, `stage2/input_list.py`, `stage2/finetune_dataset.py`, `stage2/image_steps.py` | Chose the input pipeline from pieces of the architecture name (T1); fell back to loading cut-short images; cut boxes to the image edge without a word; wrote a copy of the table into every run folder and read that copy instead of the table whenever it found one. |
| `models/model.py`, `get_model` (531–762) | `stage2/models.py` | Chose what to build from pieces of the architecture name; built the two arms of an architecture differently; loaded checkpoints with `strict=False` (T8). |
| `utils.py`, `load_transforms` (44–51) | constants in `stage2/image_steps.py` | Built the transforms from the config by name. The names and numbers are now written out, and tested against the 2024 `params.json` files. |
| `records.py` | `common/run_records.py`, `common/environment_record.py`, `stage2/seeding.py` | Its "seed" set NumPy only (code review, F3). |
| `evaluate.py`, `evaluate_model` (27–101) | next part | Joined predictions to rows after the fact. |

### 4.1 What a run does differently from a 2024 run

| | 2024 | Redo | Source of the decision |
|---|---|---|---|
| D1 | Input depended on the name: an architecture with `dino_` in its name got resize 224 and ImageNet mean/sd; the others got resize 256 and min–max | One definition for every arm: box crop, resize 256, per-image min–max, then rotation and flip for training | handoff T1, T2, section 4 |
| D2 | ResNet50: the supervised arm had 16 dropout layers that ran; the DINO arm had 16 registered and 4 that ran | One network per architecture for both arms; the arm is not an argument of the building function. ResNet50 has 16 in both | code review F2; Chris, 2026-11-13 |
| D3 | EfficientNetV2-S: 38 `Dropout` layers | 38 `Dropout2d` layers, in the same places (C1) | Chris, 2026-11-13 |
| D4 | DINO arms started from the student backbone of pretraining runs that had stopped after 11, 16 or 17 epochs; the DINO ResNet50's pretraining had itself started from self-supervised weights | DINO arms start from the teacher backbone after epoch 100 of the Stage 1 run of the same architecture. Supervised arms start from the very weights Stage 1 started from | handoff T4, T5, T7; Chris, 2026-11-13 |
| D5 | `load_state_dict(strict=False)` | Every backbone tensor must be supplied, with the right name and shape, and nothing else; otherwise the run stops. The checkpoint's SHA-256, epoch and architecture are checked first | handoff T8 |
| D6 | "Seed" set NumPy only; head, image order and dropout masks differed from run to run | Everything random comes from the seed, each purpose from a stream of its own (`stage2/seeding.py`); torch is restricted to repeatable operations | code review F3; Chris, 2026-11-13 ("seed everything") |
| D7 | Rotation and flip: every worker drew the same sequence, and every epoch repeated it | Each image in each epoch gets draws of its own, independent of the number of workers | code review F4; Chris, 2026-11-13 |
| D8 | Selection metric on raw outputs | On probabilities (C4) | code review F5; Chris, 2026-11-13 |
| D9 | Always 75 epochs | At most 75; stops once the selection metric has not improved for 20 epochs. The learning-rate rule is unchanged | handoff T10; Chris, 2026-11-13 |
| D10 | An image that failed to load was loaded again with cut-short files allowed; a box past the edge was cut to the edge | Every image and box is checked once, before any run (`stage2/build_input_list.py`); one problem row and no list is written. A box past the edge is cut only if the list is built with `--boxes-past-the-edge cut-to-the-edge`, and is then counted and marked in the list (part 7). A run stops on an unreadable image or a box outside its image, and never cuts a box | handoff T6, rule 2 |
| D11 | The table was read as it came; a later addition dropped rows labelled -1 | A label outside the classes, a malformed box, a repeated image, an unknown partition or a woman in two partitions stops the program, with counts | handoff rule 2, A4 |
| D12 | 10 loading workers, fixed | Number of workers on the command line; it changes speed only (tested) | — |
| D13 | Best weights saved straight to the final file, as GPU tensors | Saved as CPU tensors through a temporary file; read back at the end and compared with the hash logged for the best epoch | — |
| D14 | Printed the first rows of the table and, on a read error, the image path | Prints counts, losses and timings only | handoff rule 6 |
| D15 | Options for transfer learning (`-tf`), test mode, subsetting by study, weighted sampling, other losses and model types | Not carried over. The config must say `classification`, `qwk`, `custom_cervix`, no weighting, and is refused otherwise | handoff: change only what is listed, carry no unused paths |

A consequence of D2, D4 and D6 together: for a given seed, the two arms of an architecture get the same head, the same order of images, the same rotations and flips and the same dropout masks. They differ in the backbone's starting weights and in nothing else.

### 4.2 What is the same as in 2024

Loss (quadratic weighted kappa); Adam with learning rate 1e-5 and default settings; `ReduceLROnPlateau` on the mean validation loss per batch (factor 0.1, patience 10); batch size 8; at most 75 epochs; shuffled training order; no class weights and no weighted sampling; dropout rate 0.1; the image steps and their numbers; the rule that keeps the epoch whose selection metric is strictly higher than every earlier one. The config test compares these settings with the five 2024 `params.json` files, key by key.

A validation image comes out of the redo's steps exactly as out of the steps named in the 2024 `params.json` files, which is what the supervised arms got in 2024 (the DINO arms did not: D1). `tests/test_stage2_image_steps.py` reads, crops and transforms one image both ways and requires the two results to be equal number for number.

## 5. Not settled by this part

- **Which table.** `stage2/compare_split_tables.py` compares the audit's table with the 2024 table, in counts. The table is chosen after that and pinned by hash in the input list's report.
- **Problem rows.** If the input list builder finds any, it writes no list. The first run on the real table (2026-11-16) found one kind only: 179 of 17,013 boxes pass their image's edge. Part 7 adds a required setting for these, `--boxes-past-the-edge`: `stop`, or `cut-to-the-edge`, which does what the 2024 slice did, counts it, and marks the rows in the list (`box_was_cut`). Which setting the list is built with is Chris's decision and is recorded in the list's report. **Decided by Chris on 2026-11-17: `cut-to-the-edge`, for all 179, as in 2024.** Reasons: it reproduces 2024 for these rows; both arms of an architecture see the same images, so it cannot favour one; and the rows are marked, so the analysis can be repeated without them (86 in `train`, 22 in `val`, 50 in `test`, 21 in `test2`). The list every run is given was built that day with this setting; its SHA-256 begins `294587a8`.
- **Repeatability on the GPU.** Tested on the CPU here (same seed twice gives the same weights, with 0 and with 2 workers). On the server it is tested with `stage2/compare_two_runs.py` before any real run.
- **The diff of the three uncommitted 2024 files** against commit `9fa282c` has not been read.
