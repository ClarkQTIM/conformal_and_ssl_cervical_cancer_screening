"""
Fine-tune one network: one architecture, one arm, one seed.

Why this file exists
--------------------
This is the redo of the 2024 run script and training function
(`gray_zone/run_model.py` lines 43-189 and `gray_zone/train.py`). The loss, the
selection metric, the training pass, the validation pass and the dropout
constructions are the 2024 code, kept in `finetune_core/`. This file is the
glue around them, rewritten so that every step is visible, seeded and recorded.

Lines copied word for word from the 2024 code are marked with their file and
line numbers. To keep them word for word, the recipe part of the config is
called `param_dict` here, as it was in 2024.

What differs from 2024 (DIFF_VS_GRAY_ZONE.md lists everything)
--------------------------------------------------------------
  * One input definition for every arm; nothing depends on a model's name.
  * The two arms of an architecture are the same network. They differ in the
    starting weights of the backbone and in nothing else.
  * Starting weights are loaded strictly: every backbone tensor, or the run stops.
  * Everything random comes from the seed (`stage2/seeding.py`), and torch is
    told to use repeatable operations only.
  * The selection metric is computed on probabilities, not on raw outputs.
  * Training stops when the selection metric has not improved for
    `early_stopping_patience` epochs. 2024 always trained all 75 epochs. The
    learning-rate rule is unchanged and separate: the rate is cut tenfold
    when the validation LOSS has not improved for more than 10 epochs.
  * The run writes down what it actually used and did.

What a run writes into its folder, <runs_folder>/<architecture>_<arm>_seed<seed>
---------------------------------------------------------------------------------
  effective_config.json      the config as read, and what was given on the command line
  effective_transforms.json  the image steps, as built
  effective_recipe.json      optimizer, scheduler, loss and dropout layers, as built
  input_list_used.json       the input list's SHA-256 and the counts of what this run uses
  starting_weights.json      where the backbone's weights came from, with hashes
  seeds.json                 the seed and the numbers derived from it
  environment.json           library versions, GPU, host, launch variables
  pip_freeze.txt             every installed package
  model_architecture.txt     the network, printed
  skipped_images.json        always zero: a run cannot skip an image
  run_start.json             when the run started and the git commit
  log.txt                    one line per epoch: losses, metric, learning rate, seconds, weights hash
  best_metric_model.pth      the weights of the epoch with the best selection metric
  run_finished.json          best epoch, why and when training stopped, learning-rate cuts, hashes

A run is never resumed. A run that stops for a technical reason is started
again with the same seed in an empty folder, and it will retrace the same steps.

How to run it (on the server; see launch/)
------------------------------------------
    launch/stage2_with_gpu.sh <GPU index> python stage2/finetune.py \\
        --config configs/stage2_densenet121_dino.json --seed 0 \\
        --input-list-sha256 <hash from the input list report> --num-workers <number> --device cuda:0

It prints counts, losses and timings only. It never prints an image name.
"""

import argparse
import datetime
import json
import math
import os
import sys
import time
from pathlib import Path

# Lets this script import the repo's own folders from any working directory.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import sklearn
import torch

from common.backbones import first_row_of_first_convolution_kernel
from common.environment_record import collect_environment, pip_freeze_text
from common.run_records import current_git_commit_of_clean_repo, sha256_of_file, sha256_of_model_weights, write_json_file
from finetune_core.kappa_loss import KappaLoss
from finetune_core.loop import train_one_epoch, validate
from finetune_core.selection_metric import custom_cervix_metric
from stage1.checkpoints import save_checkpoint_atomically
from stage2.config import ARM_DINO, ARM_SUPERVISED, load_finetuning_config, run_folder_of
from stage2.finetune_dataset import FineTuningDataset
from stage2.image_steps import describe_image_steps
from stage2.input_list import first_rows_of_each_class, read_input_list, rows_of_partition
from stage2.models import (
    FIRST_CONVOLUTION_NAME,
    build_finetuning_model,
    count_dropout_layers_by_kind,
    dino_teacher_backbone_tensors,
    load_backbone_tensors,
    sha256_of_tensors,
    supervised_imagenet_backbone_tensors,
)
from stage2.seeding import (
    PURPOSE_DROPOUT_DURING_TRAINING,
    PURPOSE_HEAD_STARTING_VALUES,
    PURPOSE_ORDER_OF_TRAINING_IMAGES,
    describe_repeatability_switches,
    generator_for_the_order_of_training_images,
    seed_torch_python_and_numpy,
    switch_on_repeatable_computation,
    whole_number_for,
)

BEST_MODEL_NAME = "best_metric_model.pth"   # the 2024 file name (gray_zone/train.py line 130)

# What `launch/stage2_with_gpu.sh` sets, and why. A run started without them stops at once.
LAUNCH_VARIABLES = {
    "CUDA_DEVICE_ORDER": "PCI_BUS_ID",      # GPU numbers then mean what they mean in nvidia-smi
    "PYTHONUNBUFFERED": "1",                # log lines appear when they are printed, not in blocks
    "NUMPY_MADVISE_HUGEPAGE": "0",          # without it, image loading crawled on a busy server (see the launch script)
    "CUBLAS_WORKSPACE_CONFIG": ":4096:8",   # torch needs it to give repeatable results on a GPU
    "TMPDIR": "/tmp",                       # a local disk for the loading workers' temporary files
}


# --------------------------------------------------------------------------- before training

def check_launch_environment():
    """Stop unless the environment variables of the launch script are set as the script sets them."""
    wrong = [name for name, value in LAUNCH_VARIABLES.items() if os.environ.get(name) != value]
    if len(wrong) > 0:
        raise RuntimeError(f"these environment variables are not set as needed: {wrong}; start the run with launch/stage2_with_gpu.sh")
    visible_gpus = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible_gpus.isdigit():
        raise RuntimeError("CUDA_VISIBLE_DEVICES must name exactly one GPU by its number; start the run with launch/stage2_with_gpu.sh")


def claim_empty_run_folder(output_folder, git_commit):
    """Create the run's folder, stop if it already holds files, and put the run's first record into it at once.

    Why at once: the other records are written half a minute later, after the network is ready. If
    the same run were started twice by mistake, both starts could find the folder empty and then
    write into it together. The first record is therefore created in a way that fails if the file is
    already there, so that only one of the two starts can go on.

    A run that stops after this point (a missing checkpoint, for example) leaves the folder with
    this one record in it. It is then renamed or removed by hand before the run is started again.
    """
    os.makedirs(output_folder, exist_ok=True)
    existing_entries = os.listdir(output_folder)
    if len(existing_entries) > 0:
        raise RuntimeError(
            f"the run folder {output_folder} already holds {len(existing_entries)} entries. A run is never resumed: "
            "rename the folder (keep it, as the record of what happened) and start the run again."
        )
    with open(os.path.join(output_folder, "run_start.json"), "x") as record_file:      # "x": fail if the file exists
        json.dump({"started_at_utc": utc_now_text(), "git_commit": git_commit}, record_file, indent=2, sort_keys=True)
        record_file.write("\n")


def count_images_women_and_classes(rows, number_of_classes):
    return {
        "images": len(rows),
        "women": len({row["woman"] for row in rows}),
        "images by class": {str(label): sum(1 for row in rows if row["label"] == label) for label in range(number_of_classes)},
    }


def load_rows_for_training(run_settings, number_of_classes, expected_input_list_sha256):
    """Read the input list (checking its SHA-256) and return the training rows, the validation rows and a record.

    Only the partitions `train` and `val` are taken. The test partitions are not touched by this script.
    """
    all_rows, input_list_sha256 = read_input_list(run_settings["input_list_csv"], expected_input_list_sha256)
    train_rows = rows_of_partition(all_rows, "train")
    val_rows = rows_of_partition(all_rows, "val")

    maximum_per_class = run_settings["maximum_number_of_images_per_class"]
    if maximum_per_class is not None:
        # Smoke tests only. Every real config has null here.
        train_rows = first_rows_of_each_class(train_rows, maximum_per_class, number_of_classes)
        val_rows = first_rows_of_each_class(val_rows, maximum_per_class, number_of_classes)

    if len(train_rows) == 0 or len(val_rows) == 0:
        raise ValueError("the input list has no training rows or no validation rows")
    labels_outside_the_classes = sum(1 for row in train_rows + val_rows if not (0 <= row["label"] < number_of_classes))
    if labels_outside_the_classes > 0:
        raise ValueError(f"{labels_outside_the_classes} rows have a label outside 0 to {number_of_classes - 1}")
    files_not_on_disk = sum(1 for row in train_rows + val_rows if not os.path.isfile(row["image_path"]))
    if files_not_on_disk > 0:
        raise FileNotFoundError(f"{files_not_on_disk} image files of the input list are not on disk")
    women_in_both = len({row["woman"] for row in train_rows} & {row["woman"] for row in val_rows})
    if women_in_both > 0:
        raise ValueError(f"{women_in_both} women have images in both the training and the validation rows")

    record = {
        "input_list_csv": run_settings["input_list_csv"],
        "input_list_sha256": input_list_sha256,
        "rows_in_the_input_list": len(all_rows),
        "maximum_number_of_images_per_class": maximum_per_class,
        "used_for_training": count_images_women_and_classes(train_rows, number_of_classes),
        "used_for_validation": count_images_women_and_classes(val_rows, number_of_classes),
        "women_in_both_training_and_validation": women_in_both,
    }
    return train_rows, val_rows, record


def build_data_loaders(train_rows, val_rows, batch_size, num_workers, seed):
    """Build the training and validation loaders. Returns (train_ds, train_loader, val_loader)."""
    train_ds = FineTuningDataset(train_rows, with_random_steps=True, run_seed=seed)
    val_ds = FineTuningDataset(val_rows, with_random_steps=False, run_seed=seed)

    # As gray_zone/loader.py lines 181-182 and 192-193, with three differences:
    #   * shuffle=True is written out. 2024 had `shuffle = not balanced`, and nothing was balanced.
    #   * The number of workers comes from the command line (2024: always 10). It changes speed only.
    #   * The order of the training images comes from a seeded generator. 2024 left it to chance.
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers,
        generator=generator_for_the_order_of_training_images(seed))
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=batch_size, num_workers=num_workers)
    return train_ds, train_loader, val_loader


def build_model_with_starting_weights(run_settings, param_dict):
    """Build the network and give its backbone the starting weights of the arm. Returns (model, record)."""
    architecture = run_settings["architecture"]
    model = build_finetuning_model(architecture, param_dict["dropout_rate"], param_dict["n_class"])

    if run_settings["arm"] == ARM_SUPERVISED:
        backbone_tensors, record = supervised_imagenet_backbone_tensors(architecture)
    elif run_settings["arm"] == ARM_DINO:
        backbone_tensors, record = dino_teacher_backbone_tensors(
            run_settings["dino_checkpoint"], run_settings["dino_checkpoint_completed_epochs"], architecture)
    else:
        raise ValueError(f"unknown arm {run_settings['arm']!r}")

    record["arm"] = run_settings["arm"]
    record["architecture"] = architecture
    record["loading"] = load_backbone_tensors(model, backbone_tensors, architecture)

    # Read the weights back out of the network, to record what it really holds now.
    head_names = record["loading"]["head_tensors_left_at_their_seeded_starting_values"]
    tensors_of_the_network = model.state_dict()
    backbone_now = {name: tensor for name, tensor in tensors_of_the_network.items() if name not in head_names}
    if sha256_of_tensors(backbone_now) != record["sha256_of_backbone_tensors"]:
        raise RuntimeError("the backbone of the network does not hold the starting weights that were supplied")
    record["sha256_of_head_tensors"] = sha256_of_tensors({name: tensors_of_the_network[name] for name in head_names})
    record["sha256_of_all_tensors"] = sha256_of_model_weights(model)
    record["first_convolution_name"] = FIRST_CONVOLUTION_NAME[architecture]
    record["first_row_of_first_convolution_kernel"] = first_row_of_first_convolution_kernel(
        model, FIRST_CONVOLUTION_NAME[architecture])
    return model, record


def describe_recipe_as_built(model, optimizer, scheduler, loss_function, act, param_dict):
    """Read the settings back from the objects that will be used, for the run records."""
    return {
        "optimizer": {"class": type(optimizer).__name__, "settings": dict(optimizer.defaults)},
        "scheduler": {
            "class": type(scheduler).__name__,
            "watches": "the mean validation loss per batch",
            "mode": scheduler.mode,
            "factor": scheduler.factor,
            "patience": scheduler.patience,
            "threshold": scheduler.threshold,
            "threshold_mode": scheduler.threshold_mode,
            "cooldown": scheduler.cooldown,
            "min_lrs": scheduler.min_lrs,
            "eps": scheduler.eps,
        },
        "loss": {"class": type(loss_function).__name__, "n_classes": loss_function.n_classes},
        "activation_before_the_selection_metric": repr(act),
        "selection_metric": "mean of two AUCs on probabilities: first class against the rest, last class against the rest",
        "checkpoint_rule": "keep the weights of the epoch whose selection metric is strictly higher than every earlier one",
        "early_stopping_patience": param_dict["early_stopping_patience"],
        "maximum_epochs": param_dict["n_epochs"],
        "batch_size": param_dict["batch_size"],
        "dropout_layers_by_kind": count_dropout_layers_by_kind(model),
        "number_of_parameters": sum(parameter.numel() for parameter in model.parameters()),
    }


# --------------------------------------------------------------------------- the two rules of the loop

def is_new_best(metric_value, best_metric):
    """The 2024 rule (gray_zone/train.py line 126): strictly higher. A tie keeps the earlier epoch."""
    return metric_value > best_metric


def should_stop_early(epoch, best_metric_epoch, early_stopping_patience):
    """True once `early_stopping_patience` epochs in a row have passed without a new best selection metric.

    With patience 20 and the best metric at epoch 12, epochs 13 to 32 bring no new best,
    and training stops after epoch 32.
    """
    return epoch - best_metric_epoch >= early_stopping_patience


def stop_unless_finite(name, value, epoch):
    """A loss or metric that is not a number would otherwise be compared and carried along without a word."""
    if not math.isfinite(value):
        raise FloatingPointError(f"the {name} of epoch {epoch} is not a finite number: {value}")


# --------------------------------------------------------------------------- records

def utc_now_text():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def append_json_line(file_path, record):
    """Add one record as one line of JSON to a file (the epoch log)."""
    with open(file_path, "a") as file:
        file.write(json.dumps(record, sort_keys=True) + "\n")


def collect_stage2_environment():
    """What Stage 1 records about the environment, plus what only matters here."""
    environment = collect_environment()
    environment["scikit_learn"] = sklearn.__version__
    environment["launch_variables"] = {name: os.environ.get(name) for name in LAUNCH_VARIABLES}
    environment["repeatability_switches"] = describe_repeatability_switches()
    return environment


def write_records_before_training(output_folder, config, command_line_record, input_list_record, starting_weights_record,
                                  seeds_record, recipe_record, model):
    """Write everything that describes the run before its first step (run_start.json is already there)."""
    write_json_file(os.path.join(output_folder, "effective_config.json"), {"config": config, "command_line": command_line_record})
    write_json_file(os.path.join(output_folder, "effective_transforms.json"), describe_image_steps())
    write_json_file(os.path.join(output_folder, "effective_recipe.json"), recipe_record)
    write_json_file(os.path.join(output_folder, "input_list_used.json"), input_list_record)
    write_json_file(os.path.join(output_folder, "starting_weights.json"), starting_weights_record)
    write_json_file(os.path.join(output_folder, "seeds.json"), seeds_record)
    write_json_file(os.path.join(output_folder, "environment.json"), collect_stage2_environment())
    with open(os.path.join(output_folder, "pip_freeze.txt"), "w") as freeze_file:
        freeze_file.write(pip_freeze_text())
    with open(os.path.join(output_folder, "model_architecture.txt"), "w") as architecture_file:
        architecture_file.write(str(model) + "\n")
    write_json_file(os.path.join(output_folder, "skipped_images.json"), {
        "images_skipped_during_training": 0,
        "explanation": "A run cannot skip an image: an image that cannot be read, or a box outside its image, "
                       "raises an error and stops the run. Every image was checked when the input list was built.",
    })


# --------------------------------------------------------------------------- the run

def run_fine_tuning(config, seed, expected_input_list_sha256, num_workers, device, git_commit, output_folder):
    """Fine-tune one network and write its records into `output_folder`, which must be new or empty."""
    run_started_at = time.time()
    run_settings = config["run"]
    param_dict = config["recipe"]

    switch_on_repeatable_computation()

    # The input list is checked first, so that a mistyped hash stops the run before it has written anything.
    train_rows, val_rows, input_list_record = load_rows_for_training(
        run_settings, param_dict["n_class"], expected_input_list_sha256)
    claim_empty_run_folder(output_folder, git_commit)
    train_ds, train_loader, val_loader = build_data_loaders(
        train_rows, val_rows, param_dict["batch_size"], num_workers, seed)
    print(f"Training rows: {input_list_record['used_for_training']}")
    print(f"Validation rows: {input_list_record['used_for_validation']}")

    # The head's starting values are random. They come from the seed, because torch is seeded just before
    # the network is built. Both arms build the network in the same way, so they get the same head.
    seed_for_the_head = seed_torch_python_and_numpy(seed, PURPOSE_HEAD_STARTING_VALUES)
    model, starting_weights_record = build_model_with_starting_weights(run_settings, param_dict)
    model = model.to(device)
    # gray_zone/models/model.py line 777: the activation of a classification model with more than two classes
    act = torch.nn.Softmax(dim=1)

    # gray_zone/run_model.py lines 169-170, word for word
    optimizer = torch.optim.Adam(model.parameters(), param_dict['lr'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=10, verbose=True)
    # gray_zone/loss.py line 262, which is what `get_loss` returned for the loss 'qwk'
    loss_function = KappaLoss(n_classes=param_dict['n_class'])

    seeds_record = {
        "seed": seed,
        "numbers_derived_from_the_seed": {
            "for the head's starting values": seed_for_the_head,
            "for the order of the training images": whole_number_for(seed, PURPOSE_ORDER_OF_TRAINING_IMAGES),
            "for dropout during training": whole_number_for(seed, PURPOSE_DROPOUT_DURING_TRAINING),
        },
        "rotation_and_flip": "one generator per image and epoch, from (seed, purpose, epoch, position); see stage2/seeding.py",
    }
    command_line_record = {
        "seed": seed, "input_list_sha256": expected_input_list_sha256, "num_workers": num_workers, "device": device,
    }
    write_records_before_training(
        output_folder, config, command_line_record, input_list_record, starting_weights_record, seeds_record,
        describe_recipe_as_built(model, optimizer, scheduler, loss_function, act, param_dict), model)

    # From here on, torch's random numbers are the dropout masks. Seeding again at this point makes them
    # the same for both arms of an architecture, whatever was drawn while the networks were being built.
    seed_torch_python_and_numpy(seed, PURPOSE_DROPOUT_DURING_TRAINING)

    best_model_path = os.path.join(output_folder, BEST_MODEL_NAME)
    log_path = os.path.join(output_folder, "log.txt")
    # gray_zone/train.py lines 36-37
    best_metric = -np.inf
    best_metric_epoch = -1
    weights_sha256_of_best_epoch = None
    learning_rate_cuts = []
    why_training_stopped = None

    print(f"Starting fine-tuning: at most {param_dict['n_epochs']} epochs, "
          f"{len(train_loader)} training batches and {len(val_loader)} validation batches per epoch.")
    for epoch in range(1, param_dict["n_epochs"] + 1):
        learning_rate_of_this_epoch = optimizer.param_groups[0]["lr"]
        train_ds.set_epoch(epoch)

        epoch_started_at = time.time()
        epoch_loss = train_one_epoch(model, train_loader, loss_function, optimizer, device)
        train_seconds = time.time() - epoch_started_at

        validation_started_at = time.time()
        avg_val_loss, y_pred, y = validate(model, val_loader, loss_function, device)
        validation_seconds = time.time() - validation_started_at

        val_loss_value = float(avg_val_loss)
        stop_unless_finite("training loss", epoch_loss, epoch)
        stop_unless_finite("validation loss", val_loss_value, epoch)

        # gray_zone/train.py line 104 (`scheduler.step(val_loss / step)`): the same value, under its name
        scheduler.step(avg_val_loss)
        learning_rate_after_this_epoch = optimizer.param_groups[0]["lr"]
        if learning_rate_after_this_epoch != learning_rate_of_this_epoch:
            learning_rate_cuts.append({
                "after_epoch": epoch, "from": learning_rate_of_this_epoch, "to": learning_rate_after_this_epoch,
            })

        # Change C4: the selection metric gets probabilities. 2024 gave it the raw outputs (train.py 109 and 121).
        y_pred = act(y_pred).detach().cpu().numpy()
        y = y.detach().cpu().numpy()
        metric_value = custom_cervix_metric(y_pred, y, param_dict["n_class"])
        # gray_zone/train.py lines 117-119, for a classification model
        acc_value = y_pred.argmax(axis=1).flatten() == y.flatten()
        acc_metric = acc_value.sum() / len(acc_value)
        stop_unless_finite("selection metric", metric_value, epoch)

        # If validation metric improves, save model      (gray_zone/train.py lines 125-130)
        weights_sha256 = sha256_of_model_weights(model)
        new_best = is_new_best(metric_value, best_metric)
        if new_best:
            best_metric = metric_value
            best_metric_epoch = epoch
            weights_sha256_of_best_epoch = weights_sha256
            # Saved as CPU tensors, through a temporary file, so the file on disk is always a complete one.
            save_checkpoint_atomically(
                best_model_path, {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()})

        append_json_line(log_path, {
            "epoch": epoch,
            "lr": learning_rate_of_this_epoch,
            "lr_after_this_epoch": learning_rate_after_this_epoch,
            "train_loss": epoch_loss,
            "val_loss": val_loss_value,
            "val_metric": float(metric_value),
            "val_accuracy": float(acc_metric),
            "is_best_so_far": bool(new_best),
            "best_metric": float(best_metric),
            "best_metric_epoch": best_metric_epoch,
            "epochs_without_improvement": epoch - best_metric_epoch,
            "weights_sha256": weights_sha256,
            "train_seconds": train_seconds,
            "validation_seconds": validation_seconds,
        })
        print(
            f"epoch {epoch}/{param_dict['n_epochs']}: train loss {epoch_loss:.4f}, val loss {val_loss_value:.4f}, "
            f"val metric {metric_value:.4f}, accuracy {acc_metric:.4f}, best {best_metric:.4f} at epoch {best_metric_epoch}, "
            f"lr {learning_rate_of_this_epoch:g}, {train_seconds + validation_seconds:.0f} s"
        )

        # Two reasons to stop. If both hold after the same epoch, the run was not cut short, and the first is given.
        if epoch == param_dict["n_epochs"]:
            why_training_stopped = "the maximum number of epochs was reached"
        elif should_stop_early(epoch, best_metric_epoch, param_dict["early_stopping_patience"]):
            why_training_stopped = (
                f"the selection metric had not improved for {param_dict['early_stopping_patience']} epochs"
            )
        if why_training_stopped is not None:
            break

    epochs_completed = epoch

    # Read the kept file back: it must hold exactly the weights the network had after the best epoch.
    kept_weights = torch.load(best_model_path, map_location="cpu", weights_only=True)
    if sha256_of_tensors(kept_weights) != weights_sha256_of_best_epoch:
        raise RuntimeError(f"{BEST_MODEL_NAME} does not hold the weights of the best epoch")

    write_json_file(os.path.join(output_folder, "run_finished.json"), {
        "finished_at_utc": utc_now_text(),
        "git_commit": git_commit,
        "seed": seed,
        "epochs_completed": epochs_completed,
        "maximum_epochs": param_dict["n_epochs"],
        "stopped_early": epochs_completed < param_dict["n_epochs"],
        "why_training_stopped": why_training_stopped,
        "best_metric": float(best_metric),
        "best_metric_epoch": best_metric_epoch,
        "learning_rate_cuts": learning_rate_cuts,
        "best_metric_model_weights_sha256": weights_sha256_of_best_epoch,
        "best_metric_model_file_sha256": sha256_of_file(best_model_path),
        "total_seconds": time.time() - run_started_at,
    })
    print(f"Fine-tuning finished after {epochs_completed} epochs: {why_training_stopped}. "
          f"Best selection metric {best_metric:.4f} at epoch {best_metric_epoch}.")


def main():
    parser = argparse.ArgumentParser(description="Fine-tune one network: one architecture, one arm, one seed.")
    parser.add_argument("--config", required=True, help="path to a config file, for example configs/stage2_densenet121_dino.json")
    parser.add_argument("--seed", required=True, type=int, help="the run's seed (0 to 4 in the analysis plan)")
    parser.add_argument("--input-list-sha256", required=True, help="the input list's SHA-256, as printed in its report")
    parser.add_argument("--num-workers", required=True, type=int, help="number of data-loading processes (2024 used 10)")
    parser.add_argument("--device", required=True, choices=["cuda:0", "cpu"],
                        help="cuda:0 for every real run (the launch script picks the GPU); cpu exists for tests")
    command_line = parser.parse_args()

    if command_line.seed < 0:
        raise ValueError("the seed must be 0 or a positive whole number")
    if command_line.num_workers < 0:
        raise ValueError("the number of workers cannot be negative")

    config = load_finetuning_config(command_line.config)
    check_launch_environment()
    if command_line.device == "cuda:0" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda:0 was asked for, but torch cannot see a GPU")

    git_commit = current_git_commit_of_clean_repo(REPO_ROOT)
    output_folder = run_folder_of(config, command_line.seed)

    run_fine_tuning(config, command_line.seed, command_line.input_list_sha256, command_line.num_workers,
                    command_line.device, git_commit, output_folder)


if __name__ == "__main__":
    main()
