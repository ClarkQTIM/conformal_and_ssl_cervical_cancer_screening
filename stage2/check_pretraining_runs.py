"""
Check DINO pretraining runs against their own records, and show how the loss went.

Why this file exists
--------------------
In 2024 the pretraining runs ended after 11 to 17 of 100 planned epochs, and the
networks went on to fine-tuning without anyone noticing (audit finding T4).
This script is the look that was missing. For each run folder it answers two
questions from the files the run itself wrote:

  1. Did the run do what its config says, in every epoch and across every
     restart? These are checks, each answered "ok" or "PROBLEM".
  2. How did the loss go? There is no pass mark for that. The numbers are shown
     next to two reference values, and a person judges.

It reads records only: never an image, a manifest or a table. It changes
nothing in a run folder. Nothing it prints is patient-level.

It sits in stage2/ because it is the first step of Stage 2, the look at the
pretrained networks before any of them is used, and because no file under
stage1/ may change while a pretraining run can still be resumed.

What is read from a run folder (all written by stage1/pretrain_dino.py)
-----------------------------------------------------------------------
  effective_config.json    the settings the run used
  manifest_used.json       the manifest's SHA-256 and the number of images used
  effective_transforms.json   the augmentation as it was built
  starting_weights.json    where the network's starting weights came from
  log.txt                  one line per finished epoch: mean loss, mean learning
                           rate, mean weight decay, seconds, steps
  run_starts.jsonl         one line per start or resume: time, commit, manifest,
                           workers, host, GPU, library versions
  checkpoint_hashes.json   the SHA-256 of every numbered checkpoint
  run_finished.json        present only once the last epoch has been reached

The checks, for each run
------------------------
  A. The epoch log has one line for each epoch, in order. A resume that picked
     up at the wrong epoch would leave a gap or a repeated line here.
  B. Every epoch ran the number of steps the config implies: images // batch size.
  C. Every logged loss, learning rate, weight decay and epoch time is a finite number.
  D. The logged learning rate of every epoch is the schedule's. The schedule is
     built again here, from the run's own config, by the same function the run
     used. The run logs the mean of the values it set at each step, so a wrong
     setting, or a resume that started the schedule from the beginning again,
     shows as a difference.
  E. The same for the weight decay.
  F. The first start is a fresh start at epoch 0 and every later start is a resume.
  G. No resume went back to an earlier epoch than the resume before it, or past
     the end of the log.
  H. Every start ran at the same git commit.
  I. Every start used the manifest the run began with.
  J. Every start ran with the same library versions.
  K. Every numbered checkpoint that should exist does, with its hash on record,
     and there is none that should not exist.
  L. run_finished.json and the epoch log agree about whether the run is finished.

With --read-checkpoint-files (slow: it reads every checkpoint file):
  M. Every numbered checkpoint file still has the SHA-256 recorded when it was written.
  N. The last numbered checkpoint holds the epoch number in its name and the
     run's config, and every number in its student and teacher is finite.

Also with --read-checkpoint-files: how far the weights moved (shown, not checked)
---------------------------------------------------------------------------------
A run whose weights have stopped moving goes on logging a finite, steady loss,
so the epoch log cannot show it. The numbered checkpoints can. For each one the
script prints:

  * how far the student's weights moved since the numbered checkpoint before,
    as a fraction of their size: the length of the difference divided by the
    length of the earlier weights, for the backbone and for the head. Batch-norm
    running statistics are left out, because they change with the images even
    when no weight is updated.
  * how far the teacher is from the student, measured the same way. The teacher
    is a running average of the student, so the two meet when the student
    stands still.
  * the scale of the mixed-precision arithmetic (the run's `fp16_scaler`).
    Every time a step's gradients hold a value that is not finite, that step is
    skipped and the scale is halved; it is doubled again only after 2000 steps
    in a row without a skip. If skips keep coming, the scale shrinks until the
    scaled gradients are too small for half precision to hold, and the weights
    stop moving although the loss stays finite. The count next to the scale is
    the number of steps since it last changed.

These numbers were added on 2026-11-16, after the first report on the real runs
showed one loss curve that fell quickly and then stayed almost level for fifty
epochs. They have no pass mark.

When several run folders are given, the runs are also compared with each other:
the same commit, the same manifest, the same library versions, the same DINO
settings, the same augmentation (effective_transforms.json, leaving out the
memory addresses that the printed form of two transform steps contains). These
are the runs the paper sets side by side.

The loss: shown, not checked
----------------------------
The DINO loss compares the teacher's output for one view of an image with the
student's output for another view of it. The method has two known ways to fail
(Caron et al. 2021, "Avoiding collapse"):

  * Every image gets the same output. The teacher's output, once its running
    mean is subtracted, is then flat, and the loss sits at ln(out_dim), which
    is ln(65536) = 11.09 here. A run also starts there.
  * One output unit takes all the weight for every image. The loss then goes to 0.

A run that trained lies between the two. Where it lies is not a quality score:
a low loss says the student agrees with the teacher, not that the network is
useful for the task. Whether it is useful is what fine-tuning measures.

Next to each epoch's loss stands the loss the 2024 run of the same
architecture logged after the same epoch, for as many epochs as its log has
(provenance/dino_runs_2024/; those runs were stopped during the epoch after
their last logged one, finding T4). The settings are the same and the list of
images is nearly the same, so for DenseNet121 and EfficientNetV2-S the numbers
are expected to be close, not equal. For ResNet50 they are not expected to be
close: the 2024 run started from DINO-ImageNet weights, and the redo starts
every architecture from supervised ImageNet weights (finding T5).

Epochs are counted from 1 in everything this script prints ("after epoch 100"),
as in the checkpoint names. In log.txt they are counted from 0.

Run it (on the server, from a clean copy of the repo):
    python stage2/check_pretraining_runs.py <run folder> [<run folder> ...] \
        [--read-checkpoint-files] [--report-folder <a new folder outside the repo>]

The report is printed. With --report-folder it is also saved there, as
pretraining_runs_check.txt and pretraining_runs_check.json. The .json holds
every epoch of every run, with all digits.

The script ends with status 0 only if every run is finished and every check passed.
"""

import argparse
import datetime
import json
import math
import os
import re
import sys
from pathlib import Path

# Lets this script import the repo's own folders, and the fork's files in
# dino_core, from any working directory (as stage1/pretrain_dino.py does).
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "dino_core"))

import torch

import utils  # dino_core/utils.py, from the fork

from common.run_records import current_git_commit_of_clean_repo, sha256_of_file, write_json_file
from stage1.checkpoints import is_numbered_checkpoint_due, numbered_checkpoint_name
from stage1.config import list_config_differences

# How closely a logged learning rate or weight decay must agree with the
# schedule, as a fraction of the value. The logged number is a running mean of
# the schedule's own numbers, so only the rounding of the last digits can
# differ. tests/test_stage1_schedules_match_2024_logs.py uses the same allowance for
# the 2024 logs.
ALLOWED_RELATIVE_DIFFERENCE = 1e-9

# The epochs shown on screen (counted from 1). The last logged epoch, and the
# last epoch in the 2024 log of the architecture, are always added.
# Every epoch goes into the saved .json.
EPOCHS_SHOWN_ON_SCREEN = [1, 2, 3, 5, 10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 100]

# The parts of a start's environment record that say which software ran.
LIBRARY_VERSION_KEYS = [
    "python", "torch", "torchvision", "monai", "PIL", "numpy",
    "cuda_version_torch_was_built_with", "cudnn_version",
]

FOLDER_OF_2024_RUN_RECORDS = REPO_ROOT / "provenance" / "dino_runs_2024"


# --------------------------------------------------------------------------- reading records

def read_json_file(file_path):
    with open(file_path) as json_file:
        return json.load(json_file)


def read_json_lines(file_path):
    """Read a file that holds one JSON record per line (log.txt, run_starts.jsonl)."""
    records = []
    with open(file_path) as lines_file:
        for line in lines_file:
            if line.strip() != "":
                records.append(json.loads(line))
    return records


def read_run_records(run_folder):
    """Read every record of one run folder. Stops if a record that every run has is missing.

    Two records may be absent, and each absence has one meaning:
      log.txt            is first written when the first epoch ends; without it
                         the run has finished no epoch.
      run_finished.json  is written after the last epoch; without it the run is
                         not finished.
    """
    epoch_log_path = os.path.join(run_folder, "log.txt")
    if os.path.isfile(epoch_log_path):
        epochs = read_json_lines(epoch_log_path)
    else:
        epochs = []

    finished_path = os.path.join(run_folder, "run_finished.json")
    if os.path.isfile(finished_path):
        finished = read_json_file(finished_path)
    else:
        finished = None

    numbered_checkpoint_files = []
    for file_name in sorted(os.listdir(run_folder)):
        if file_name.startswith("checkpoint_epoch_") and file_name.endswith(".pth"):
            numbered_checkpoint_files.append(file_name)

    return {
        "config": read_json_file(os.path.join(run_folder, "effective_config.json")),
        "manifest": read_json_file(os.path.join(run_folder, "manifest_used.json")),
        "transforms": read_json_file(os.path.join(run_folder, "effective_transforms.json")),
        "starting_weights": read_json_file(os.path.join(run_folder, "starting_weights.json")),
        "epochs": epochs,
        "starts": read_json_lines(os.path.join(run_folder, "run_starts.jsonl")),
        "checkpoint_hashes": read_json_file(os.path.join(run_folder, "checkpoint_hashes.json")),
        "finished": finished,
        "numbered_checkpoint_files": numbered_checkpoint_files,
    }


def read_losses_of_2024_run(architecture):
    """Return the losses the 2024 run of this architecture logged, one per epoch, in order.

    The 2024 logs are kept unchanged in provenance/dino_runs_2024/<architecture>/log.txt.
    An architecture without such a folder is an error: there is no stand-in.
    """
    lines = read_json_lines(FOLDER_OF_2024_RUN_RECORDS / architecture / "log.txt")
    epoch_numbers = [line["epoch"] for line in lines]
    if epoch_numbers != list(range(len(lines))):
        raise ValueError(f"the 2024 log of {architecture} does not number its epochs 0, 1, 2, ...: {epoch_numbers}")
    return [line["train_loss"] for line in lines]


# --------------------------------------------------------------------------- the schedule

def schedule_means_of_each_epoch(dino_settings, steps_per_epoch):
    """Return what the schedules give for each epoch: mean learning rate, mean weight decay; and the peak learning rate.

    The two schedules are built by the same calls as in stage1/pretrain_dino.py
    (`build_loss_optimizer_and_schedules`; fork lines 509-520), for one GPU,
    which is what every run uses (`check_launch_environment` there).
    """
    number_of_gpus = 1
    lr_schedule = utils.cosine_scheduler(
        dino_settings["lr"] * (dino_settings["batch_size_per_gpu"] * number_of_gpus) / 256.,  # linear scaling rule
        dino_settings["min_lr"],
        dino_settings["epochs"], steps_per_epoch,
        warmup_epochs=dino_settings["warmup_epochs"],
    )
    wd_schedule = utils.cosine_scheduler(
        dino_settings["weight_decay"],
        dino_settings["weight_decay_end"],
        dino_settings["epochs"], steps_per_epoch,
    )

    lr_means = []
    wd_means = []
    for epoch in range(dino_settings["epochs"]):
        steps_of_this_epoch = slice(epoch * steps_per_epoch, (epoch + 1) * steps_per_epoch)
        lr_means.append(float(lr_schedule[steps_of_this_epoch].mean()))
        wd_means.append(float(wd_schedule[steps_of_this_epoch].mean()))
    return lr_means, wd_means, float(lr_schedule.max())


# --------------------------------------------------------------------------- the checks

def make_check(what_is_checked, passed, what_was_found):
    return {"check": what_is_checked, "passed": bool(passed), "found": what_was_found}


def is_finite_number(value):
    # `True` and `False` count as whole numbers in Python; they are not measurements.
    if isinstance(value, bool):
        return False
    return isinstance(value, (int, float)) and math.isfinite(value)


def every_line_has_usable_values(epochs, planned_epochs):
    """True if every line has an epoch number inside the plan and finite values (check C).

    Checks D and E, the table of epochs and the summaries all need this.
    """
    for line in epochs:
        epoch_number = line.get("epoch")
        if isinstance(epoch_number, bool) or not isinstance(epoch_number, int):
            return False
        if epoch_number < 0 or epoch_number >= planned_epochs:
            return False
        for key in ["train_loss", "train_lr", "train_wd", "epoch_seconds"]:
            if not is_finite_number(line.get(key)):
                return False
    return True


def compare_logged_values_with_schedule(epochs, logged_key, schedule_means):
    """Count the epochs whose logged value agrees with the schedule. Returns (number agreeing, text about the first that does not)."""
    number_agreeing = 0
    first_disagreement = None
    for line in epochs:
        logged = line[logged_key]
        expected = schedule_means[line["epoch"]]
        if math.isclose(logged, expected, rel_tol=ALLOWED_RELATIVE_DIFFERENCE, abs_tol=0.0):
            number_agreeing += 1
        elif first_disagreement is None:
            first_disagreement = f"epoch {line['epoch'] + 1}: logged {logged!r}, schedule {expected!r}"
    return number_agreeing, first_disagreement


def check_epoch_log(records):
    """Checks A to E: the epoch log against the config."""
    epochs = records["epochs"]
    dino_settings = records["config"]["dino"]
    images_used = records["manifest"]["images_used_by_this_run"]
    batch_size = dino_settings["batch_size_per_gpu"]
    steps_per_epoch = images_used // batch_size
    checks = []

    # A
    logged_epoch_numbers = [line.get("epoch") for line in epochs]
    in_order = logged_epoch_numbers == list(range(len(epochs)))
    if in_order:
        found = f"{len(epochs)} lines, for epochs 1 to {len(epochs)}"
    else:
        first_wrong_position = 0
        while logged_epoch_numbers[first_wrong_position] == first_wrong_position:
            first_wrong_position += 1
        found = (f"{len(epochs)} lines; line {first_wrong_position + 1} should be for epoch {first_wrong_position + 1} "
                 f"but its epoch field (counted from 0) is {logged_epoch_numbers[first_wrong_position]!r}")
    checks.append(make_check("A. the epoch log has one line for each epoch, in order", in_order, found))

    # B
    lines_with_other_step_counts = [line for line in epochs if line.get("iterations") != steps_per_epoch]
    checks.append(make_check(
        "B. every epoch ran the number of steps the config implies",
        len(lines_with_other_step_counts) == 0,
        f"{steps_per_epoch} steps = {images_used} images // {batch_size} per batch (an incomplete last batch is dropped); "
        f"{len(lines_with_other_step_counts)} lines say otherwise",
    ))

    # C
    usable = every_line_has_usable_values(epochs, dino_settings["epochs"])
    checks.append(make_check(
        "C. every logged loss, learning rate, weight decay and epoch time is a finite number",
        usable,
        "all are" if usable else "at least one line holds a value that is missing, not a number, or not finite, or an epoch number outside the plan",
    ))

    # D and E
    if usable:
        lr_means, wd_means, peak_learning_rate = schedule_means_of_each_epoch(dino_settings, steps_per_epoch)
        number_agreeing, first_disagreement = compare_logged_values_with_schedule(epochs, "train_lr", lr_means)
        found = (f"{number_agreeing} of {len(epochs)} epochs agree; the schedule peaks at {peak_learning_rate:g} "
                 f"(= {dino_settings['lr']:g} x {batch_size} / 256) when the {dino_settings['warmup_epochs']} warm-up epochs end, "
                 f"and ends at {dino_settings['min_lr']:g}")
        if first_disagreement is not None:
            found += f"; first that does not: {first_disagreement}"
        checks.append(make_check("D. the logged learning rate of every epoch is the schedule's", number_agreeing == len(epochs), found))

        number_agreeing, first_disagreement = compare_logged_values_with_schedule(epochs, "train_wd", wd_means)
        found = (f"{number_agreeing} of {len(epochs)} epochs agree; the schedule goes from {dino_settings['weight_decay']:g} "
                 f"to {dino_settings['weight_decay_end']:g}")
        if first_disagreement is not None:
            found += f"; first that does not: {first_disagreement}"
        checks.append(make_check("E. the logged weight decay of every epoch is the schedule's", number_agreeing == len(epochs), found))
    else:
        not_done = "not compared, because check C found a value that cannot be compared"
        checks.append(make_check("D. the logged learning rate of every epoch is the schedule's", False, not_done))
        checks.append(make_check("E. the logged weight decay of every epoch is the schedule's", False, not_done))

    return checks


def library_versions_of(start):
    return {key: start["environment"][key] for key in LIBRARY_VERSION_KEYS}


def short_text_of_library_versions(versions):
    """One line naming the versions, with only the number of the Python version (its full text is long)."""
    return (f"python {versions['python'].split()[0]}, torch {versions['torch']}, torchvision {versions['torchvision']}, "
            f"monai {versions['monai']}, PIL {versions['PIL']}, numpy {versions['numpy']}, "
            f"CUDA {versions['cuda_version_torch_was_built_with']}, cuDNN {versions['cudnn_version']}")


def different_values(values):
    """Return the different values of a list, each once, in order of first appearance."""
    seen = []
    for value in values:
        if value not in seen:
            seen.append(value)
    return seen


def check_starts(records):
    """Checks F to J: the starts and resumes."""
    starts = records["starts"]
    number_of_logged_epochs = len(records["epochs"])
    checks = []

    # F
    first_is_fresh = len(starts) > 0 and starts[0]["resumed"] is False and starts[0]["epochs_already_completed"] == 0
    later_are_resumes = all(start["resumed"] is True for start in starts[1:])
    if first_is_fresh and later_are_resumes:
        found = f"{len(starts)} start(s): 1 fresh, {len(starts) - 1} resume(s)"
    else:
        found = f"{len(starts)} start(s), which do not have that pattern"
    checks.append(make_check("F. the first start is a fresh start at epoch 0, and every later start is a resume",
                             first_is_fresh and later_are_resumes, found))

    # G
    resume_points = [start["epochs_already_completed"] for start in starts]
    never_backwards = all(earlier <= later for earlier, later in zip(resume_points, resume_points[1:]))
    within_the_log = all(0 <= point <= number_of_logged_epochs for point in resume_points)
    checks.append(make_check(
        "G. no resume went back to an earlier epoch than the one before it, or past the end of the log",
        never_backwards and within_the_log,
        f"epochs already completed at each start: {resume_points}; epochs in the log: {number_of_logged_epochs}",
    ))

    # H
    commits = different_values([start["git_commit"] for start in starts])
    checks.append(make_check("H. every start ran at the same git commit", len(commits) == 1, ", ".join(commit[:7] for commit in commits)))

    # I
    manifest_of_first_start = records["manifest"]["manifest_sha256"]
    manifests = different_values([start["manifest_sha256"] for start in starts])
    if manifests == [manifest_of_first_start]:
        found = f"SHA-256 beginning {manifest_of_first_start[:12]}, {records['manifest']['images_in_manifest']} images"
    else:
        found = f"{len(manifests)} different manifest hashes among the starts, or not the one in manifest_used.json"
    checks.append(make_check("I. every start used the manifest the run began with", manifests == [manifest_of_first_start], found))

    # J
    versions = different_values([library_versions_of(start) for start in starts])
    checks.append(make_check(
        "J. every start ran with the same library versions",
        len(versions) == 1,
        " | ".join(short_text_of_library_versions(one) for one in versions),
    ))

    return checks


def numbered_checkpoints_that_should_exist(records):
    """Return the names of the numbered checkpoints a run with this many logged epochs has written.

    Uses the very rule the run uses to decide when to write one
    (`is_numbered_checkpoint_due` in stage1/checkpoints.py).
    """
    run_settings = records["config"]["run"]
    total_epochs = records["config"]["dino"]["epochs"]
    names = []
    for completed_epochs in range(1, len(records["epochs"]) + 1):
        if is_numbered_checkpoint_due(completed_epochs, run_settings["checkpoint_every_epochs"], total_epochs):
            names.append(numbered_checkpoint_name(completed_epochs))
    return names


def check_checkpoint_records(records):
    """Check K: the numbered checkpoints on disk and in checkpoint_hashes.json are the ones that should exist."""
    expected_names = numbered_checkpoints_that_should_exist(records)
    names_on_disk = records["numbered_checkpoint_files"]
    names_with_hash = sorted(records["checkpoint_hashes"].keys())

    epochs_recorded_correctly = True
    for name in names_with_hash:
        if name in expected_names:
            expected_completed_epochs = int(name[len("checkpoint_epoch_"):-len(".pth")])
            if records["checkpoint_hashes"][name]["completed_epochs"] != expected_completed_epochs:
                epochs_recorded_correctly = False

    passed = names_on_disk == expected_names and names_with_hash == expected_names and epochs_recorded_correctly
    if passed and len(expected_names) > 0:
        found = f"{len(expected_names)} checkpoints, from {expected_names[0]} to {expected_names[-1]}"
    elif passed:
        found = "none is due yet"
    else:
        found = (f"should exist: {len(expected_names)}; on disk: {len(names_on_disk)}; with a hash on record: {len(names_with_hash)}; "
                 f"missing on disk: {sorted(set(expected_names) - set(names_on_disk))}; "
                 f"missing from the record: {sorted(set(expected_names) - set(names_with_hash))}; "
                 f"not expected: {sorted((set(names_on_disk) | set(names_with_hash)) - set(expected_names))}")
    return make_check("K. every numbered checkpoint that should exist does, with its hash on record, and no other", passed, found)


def check_finished_record(records):
    """Check L. Returns (the check, whether the run is finished)."""
    planned_epochs = records["config"]["dino"]["epochs"]
    logged_epochs = len(records["epochs"])
    finished_record = records["finished"]

    if finished_record is None and logged_epochs < planned_epochs:
        return make_check("L. run_finished.json and the epoch log agree", True,
                          f"not finished: {logged_epochs} of {planned_epochs} epochs, and no run_finished.json"), False
    if finished_record is None:
        return make_check("L. run_finished.json and the epoch log agree", False,
                          f"all {planned_epochs} epochs are in the log but run_finished.json is missing; "
                          "a resume would train no further epoch and write it"), False
    agree = finished_record["epochs_completed"] == planned_epochs and logged_epochs == planned_epochs
    return make_check("L. run_finished.json and the epoch log agree", agree,
                      f"run_finished.json says {finished_record['epochs_completed']} epochs, written {finished_record['finished_at_utc']}; "
                      f"the log has {logged_epochs}; the plan was {planned_epochs}"), agree


def check_checkpoint_files(run_folder, records):
    """Checks M and N: read the checkpoint files themselves. Slow."""
    checks = []

    # M
    names_with_hash = sorted(records["checkpoint_hashes"].keys())
    names_that_changed = []
    names_that_are_missing = []
    for name in names_with_hash:
        checkpoint_path = os.path.join(run_folder, name)
        if not os.path.isfile(checkpoint_path):
            names_that_are_missing.append(name)
        elif sha256_of_file(checkpoint_path) != records["checkpoint_hashes"][name]["sha256"]:
            names_that_changed.append(name)
    checks.append(make_check(
        "M. every numbered checkpoint file has the SHA-256 recorded when it was written",
        len(names_that_changed) == 0 and len(names_that_are_missing) == 0,
        f"{len(names_with_hash)} files hashed again; changed: {names_that_changed}; missing: {names_that_are_missing}",
    ))

    # N
    expected_names = numbered_checkpoints_that_should_exist(records)
    what = "N. the last numbered checkpoint holds its epoch number, the run's config, and only finite numbers"
    if len(expected_names) == 0:
        checks.append(make_check(what, True, "no numbered checkpoint is due yet"))
        return checks
    last_name = expected_names[-1]
    last_path = os.path.join(run_folder, last_name)
    if not os.path.isfile(last_path):
        checks.append(make_check(what, False, f"{last_name} is not there"))
        return checks

    completed_epochs_in_name = int(last_name[len("checkpoint_epoch_"):-len(".pth")])
    # `weights_only=True`: a checkpoint holds only tensors, numbers and text (stage1/checkpoints.py).
    checkpoint = torch.load(last_path, map_location="cpu", weights_only=True)
    epoch_is_right = checkpoint["epoch"] == completed_epochs_in_name
    settings_that_differ = list_config_differences(checkpoint["config"], records["config"], keys_allowed_to_differ=[])

    found_parts = [f"{last_name}: epoch field {checkpoint['epoch']}", f"settings that differ from effective_config.json: {settings_that_differ}"]
    every_number_is_finite = True
    for network_name in ["student", "teacher"]:
        number_of_tensors = 0
        number_of_values = 0
        tensors_with_a_bad_value = 0
        for tensor in checkpoint[network_name].values():
            number_of_tensors += 1
            number_of_values += tensor.numel()
            if not bool(torch.isfinite(tensor).all()):
                tensors_with_a_bad_value += 1
        if tensors_with_a_bad_value > 0:
            every_number_is_finite = False
        found_parts.append(f"{network_name}: {number_of_tensors} tensors, {number_of_values} numbers, "
                           f"{tensors_with_a_bad_value} tensors with a number that is not finite")
    checks.append(make_check(what, epoch_is_right and len(settings_that_differ) == 0 and every_number_is_finite, "; ".join(found_parts)))
    return checks


# The names PyTorch gives to the running statistics of a batch-norm layer. They
# are updated by every forward pass in training mode, not by the optimizer.
BATCH_NORM_STATISTIC_ENDINGS = (".running_mean", ".running_var", ".num_batches_tracked")


def is_weight_the_optimizer_moves(tensor_name, tensor):
    """True for a floating-point tensor that is not a batch-norm running statistic."""
    return tensor.is_floating_point() and not tensor_name.endswith(BATCH_NORM_STATISTIC_ENDINGS)


def relative_distance(tensors, earlier_tensors, beginning_of_names):
    """Return (length of the difference) / (length of the earlier tensors), over the weights whose names begin as given.

    Both arguments map tensor names to tensors, as a network's state does.
    Example: every weight was 1.0 and is now 1.1  ->  0.1.
    """
    squared_difference = 0.0
    squared_size = 0.0
    for tensor_name, earlier_tensor in earlier_tensors.items():
        if tensor_name.startswith(beginning_of_names) and is_weight_the_optimizer_moves(tensor_name, earlier_tensor):
            earlier = earlier_tensor.double()
            now = tensors[tensor_name].double()
            squared_difference += float(((now - earlier) ** 2).sum())
            squared_size += float((earlier ** 2).sum())
    return math.sqrt(squared_difference / squared_size)


def describe_numbered_checkpoints(run_folder, records):
    """Open every numbered checkpoint in turn and describe how far the weights moved. Slow. Returns one row per checkpoint.

    Shown, not checked: see "how far the weights moved" at the top of this file.
    """
    rows = []
    earlier_student = None
    for checkpoint_name in numbered_checkpoints_that_should_exist(records):
        checkpoint_path = os.path.join(run_folder, checkpoint_name)
        if not os.path.isfile(checkpoint_path):
            continue  # check K has already reported the missing file
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        student = checkpoint["student"]
        teacher = checkpoint["teacher"]

        if earlier_student is None:
            backbone_moved = None
            head_moved = None
        else:
            backbone_moved = relative_distance(student, earlier_student, "module.backbone.")
            head_moved = relative_distance(student, earlier_student, "module.head.")

        if "fp16_scaler" in checkpoint:
            mixed_precision_scale = checkpoint["fp16_scaler"]["scale"]
            steps_since_scale_changed = checkpoint["fp16_scaler"]["_growth_tracker"]
        else:
            # A run with `use_fp16` false keeps no scaler (stage1/pretrain_dino.py, where the checkpoint is put together).
            mixed_precision_scale = None
            steps_since_scale_changed = None

        rows.append({
            "after_epoch": checkpoint["epoch"],
            "student_backbone_moved_since_checkpoint_before": backbone_moved,
            "student_head_moved_since_checkpoint_before": head_moved,
            "teacher_backbone_differs_from_student": relative_distance(teacher, student, "module.backbone."),
            "teacher_head_differs_from_student": relative_distance(teacher, student, "module.head."),
            "mixed_precision_scale": mixed_precision_scale,
            "steps_since_mixed_precision_scale_changed": steps_since_scale_changed,
        })
        earlier_student = student
    return rows


def without_memory_addresses(record):
    """Return a copy of a record in which every memory address inside a text is replaced by the word ADDRESS.

    Why: effective_transforms.json holds the printed form of each chain of
    transforms, and two of the fork's steps print as, for example,
    '<utils.GaussianBlur object at 0x7f3a5c1d2b50>'. That number is where the
    object happened to sit in the memory of one process. It differs between any
    two processes and says nothing about the augmentation. (The first run of
    this script on real run folders, on 2026-11-16, reported three identical
    augmentations as different for this reason.)
    """
    if isinstance(record, dict):
        return {key: without_memory_addresses(value) for key, value in record.items()}
    if isinstance(record, list):
        return [without_memory_addresses(value) for value in record]
    if isinstance(record, str):
        return re.sub(r"0x[0-9a-fA-F]+", "ADDRESS", record)
    return record


def compare_runs_with_each_other(all_records):
    """Check what must be the same for runs that the paper sets side by side.

    `all_records` is a list of (run name, records). Returns a list of checks.
    """
    checks = []

    commits = different_values([start["git_commit"] for _, records in all_records for start in records["starts"]])
    checks.append(make_check("every run ran at the same git commit", len(commits) == 1, ", ".join(commit[:7] for commit in commits)))

    manifests = different_values([records["manifest"]["manifest_sha256"] for _, records in all_records])
    checks.append(make_check("every run used the same manifest", len(manifests) == 1,
                             ", ".join(f"SHA-256 beginning {manifest[:12]}" for manifest in manifests)))

    versions = different_values([library_versions_of(start) for _, records in all_records for start in records["starts"]])
    checks.append(make_check("every run ran with the same library versions", len(versions) == 1,
                             " | ".join(short_text_of_library_versions(one) for one in versions)))

    settings_of_first_run = all_records[0][1]["config"]["dino"]
    runs_with_other_settings = [name for name, records in all_records if records["config"]["dino"] != settings_of_first_run]
    checks.append(make_check(
        "every run used the same DINO settings", len(runs_with_other_settings) == 0,
        f"{len(settings_of_first_run)} settings compared; runs that differ from {all_records[0][0]}: {runs_with_other_settings}",
    ))

    transforms_of_first_run = without_memory_addresses(all_records[0][1]["transforms"])
    runs_with_other_transforms = [name for name, records in all_records
                                  if without_memory_addresses(records["transforms"]) != transforms_of_first_run]
    checks.append(make_check(
        "every run used the same augmentation", len(runs_with_other_transforms) == 0,
        f"effective_transforms.json compared, memory addresses left out; "
        f"runs that differ from {all_records[0][0]}: {runs_with_other_transforms}",
    ))
    return checks


# --------------------------------------------------------------------------- describing a run

def describe_starts(records):
    """One entry per start: when, where, and from which epoch."""
    descriptions = []
    for start in records["starts"]:
        descriptions.append({
            "started_at_utc": start["started_at_utc"],
            "resumed": start["resumed"],
            "epochs_already_completed": start["epochs_already_completed"],
            "host": start["environment"]["host"],
            "gpus": start["environment"]["gpus_visible_to_this_run"],
            "num_workers": start["num_workers"],
            "git_commit": start["git_commit"],
            "stop_after_epoch": start["stop_after_epoch"],
        })
    return descriptions


def table_of_epochs(epochs, losses_of_2024_run):
    """One row per logged epoch, with the 2024 run's loss after the same epoch where that run got so far."""
    rows = []
    for line in epochs:
        epoch_counted_from_0 = line["epoch"]
        if epoch_counted_from_0 < len(losses_of_2024_run):
            loss_of_2024_run = losses_of_2024_run[epoch_counted_from_0]
        else:
            loss_of_2024_run = None
        rows.append({
            "after_epoch": epoch_counted_from_0 + 1,
            "loss": line["train_loss"],
            "learning_rate": line["train_lr"],
            "weight_decay": line["train_wd"],
            "minutes": line["epoch_seconds"] / 60,
            "loss_of_2024_run_after_same_epoch": loss_of_2024_run,
        })
    return rows


def describe_loss(rows):
    """Summarise the losses of the logged epochs. `rows` comes from `table_of_epochs` and is not empty."""
    losses = [row["loss"] for row in rows]
    position_of_lowest = losses.index(min(losses))

    number_of_rises = 0
    largest_rise = 0.0
    largest_rise_after_epoch = None
    for position in range(1, len(losses)):
        rise = losses[position] - losses[position - 1]
        if rise > 0:
            number_of_rises += 1
            if rise > largest_rise:
                largest_rise = rise
                largest_rise_after_epoch = rows[position]["after_epoch"]

    return {
        "after_first_logged_epoch": losses[0],
        "lowest": losses[position_of_lowest],
        "lowest_was_after_epoch": rows[position_of_lowest]["after_epoch"],
        "after_last_logged_epoch": losses[-1],
        "epochs_whose_loss_was_above_the_epoch_before": number_of_rises,
        "largest_rise_from_one_epoch_to_the_next": largest_rise,
        "largest_rise_was_after_epoch": largest_rise_after_epoch,
    }


def hours_between(earlier_utc_text, later_utc_text):
    """Hours between two times written as text by `utc_now_text` in stage1/pretrain_dino.py."""
    earlier = datetime.datetime.fromisoformat(earlier_utc_text)
    later = datetime.datetime.fromisoformat(later_utc_text)
    return (later - earlier).total_seconds() / 3600


def describe_time(rows, records):
    """Summarise the time a run took.

    `hours_in_logged_epochs` adds up the epochs in the log: computing time that
    led to a saved epoch. `hours_from_first_start_to_the_end` is the time on the
    clock, which also holds the start-up of each start, the part of an epoch
    lost to each stop, and the time the run sat stopped. It is None while the
    run is not finished.
    """
    minutes = [row["minutes"] for row in rows]
    position_of_longest = minutes.index(max(minutes))
    if records["finished"] is None:
        hours_from_first_start_to_the_end = None
    else:
        hours_from_first_start_to_the_end = hours_between(records["starts"][0]["started_at_utc"], records["finished"]["finished_at_utc"])
    return {
        "hours_from_first_start_to_the_end": hours_from_first_start_to_the_end,
        "hours_in_logged_epochs": sum(minutes) / 60,
        "mean_minutes_per_epoch": sum(minutes) / len(minutes),
        "shortest_epoch_minutes": min(minutes),
        "longest_epoch_minutes": minutes[position_of_longest],
        "longest_epoch_was_epoch": rows[position_of_longest]["after_epoch"],
    }


def check_one_run(run_folder, read_checkpoint_files):
    """Read one run folder, run every check on it, and describe its starts, its loss and its time.

    Returns (the report of this run, its records). The records are needed again
    for comparing the runs with each other.
    """
    records = read_run_records(run_folder)
    run_settings = records["config"]["run"]
    dino_settings = records["config"]["dino"]

    checks = check_epoch_log(records)
    checks.extend(check_starts(records))
    checks.append(check_checkpoint_records(records))
    finished_check, finished = check_finished_record(records)
    checks.append(finished_check)
    if read_checkpoint_files:
        checks.extend(check_checkpoint_files(run_folder, records))
        numbered_checkpoints = describe_numbered_checkpoints(run_folder, records)
    else:
        numbered_checkpoints = None

    losses_of_2024_run = read_losses_of_2024_run(run_settings["architecture"])
    # The table and the summaries need an epoch number and finite values in every line (check C).
    if len(records["epochs"]) > 0 and every_line_has_usable_values(records["epochs"], dino_settings["epochs"]):
        rows = table_of_epochs(records["epochs"], losses_of_2024_run)
        loss_summary = describe_loss(rows)
        time_summary = describe_time(rows, records)
    else:
        rows = []
        loss_summary = None
        time_summary = None

    run_report = {
        "run_folder": str(run_folder),
        "run_name": run_settings["run_name"],
        "architecture": run_settings["architecture"],
        "starting_weights": records["starting_weights"]["source"],
        "epochs_planned": dino_settings["epochs"],
        "epochs_logged": len(records["epochs"]),
        "finished": finished,
        "images_used": records["manifest"]["images_used_by_this_run"],
        "steps_per_epoch_by_config": records["manifest"]["images_used_by_this_run"] // dino_settings["batch_size_per_gpu"],
        "loss_if_every_image_got_the_same_output": math.log(dino_settings["out_dim"]),
        "checks": checks,
        "starts": describe_starts(records),
        "epochs": rows,
        "numbered_checkpoints": numbered_checkpoints,
        "loss": loss_summary,
        "time": time_summary,
        "epochs_in_2024_log": len(losses_of_2024_run),
        "last_loss_in_2024_log": losses_of_2024_run[-1],
    }
    return run_report, records


# --------------------------------------------------------------------------- the report as text

def count_passed(checks):
    return sum(1 for check in checks if check["passed"])


def split_long_text(text, longest_line=110):
    """Return a finding as one line, or, if it is long, as one line per part (the parts are joined by '; ' or ' | ')."""
    if len(text) <= longest_line:
        return [text]
    parts = []
    for part_between_bars in text.split(" | "):
        parts.extend(part_between_bars.split("; "))
    return parts


def format_checks(checks):
    lines = []
    for check in checks:
        mark = "ok     " if check["passed"] else "PROBLEM"
        lines.append(f"  {mark}  {check['check']}")
        for line_of_finding in split_long_text(check["found"]):
            lines.append(f"             {line_of_finding}")
    return lines


def format_overview(run_reports):
    """One line per run: the progress at a glance."""
    lines = [f"{'run':<26}{'epochs':<13}{'finished':<10}{'starts':<8}{'hours':<8}{'loss: first, lowest, last':<28}checks"]
    for run_report in run_reports:
        epochs_text = f"{run_report['epochs_logged']} of {run_report['epochs_planned']}"
        finished_text = "yes" if run_report["finished"] else "NO"
        if run_report["loss"] is not None:
            hours_text = f"{run_report['time']['hours_in_logged_epochs']:.1f}"
            loss_text = (f"{run_report['loss']['after_first_logged_epoch']:.3f}, {run_report['loss']['lowest']:.3f}, "
                         f"{run_report['loss']['after_last_logged_epoch']:.3f}")
        else:
            hours_text = "-"
            loss_text = "-"
        number_of_checks = len(run_report["checks"])
        number_passed = count_passed(run_report["checks"])
        checks_text = f"all {number_of_checks} ok" if number_passed == number_of_checks else f"{number_of_checks - number_passed} PROBLEM(S)"
        lines.append(f"{run_report['run_name']:<26}{epochs_text:<13}{finished_text:<10}{len(run_report['starts']):<8}"
                     f"{hours_text:<8}{loss_text:<28}{checks_text}")
    return lines


def format_loss_after_every_epoch(rows):
    """The loss after every logged epoch, ten epochs to a line, so that the whole curve can be read off."""
    lines = ["  the loss after every epoch, ten epochs to a line:"]
    for first_position in range(0, len(rows), 10):
        rows_of_this_line = rows[first_position:first_position + 10]
        epochs_of_this_line = f"{rows_of_this_line[0]['after_epoch']:>3} to {rows_of_this_line[-1]['after_epoch']:<3}"
        lines.append(f"    {epochs_of_this_line}  " + " ".join(f"{row['loss']:6.3f}" for row in rows_of_this_line))
    return lines


def text_of_number(value):
    """A number with four significant digits, or a dash where there is none."""
    if value is None:
        return "-"
    return f"{value:.4g}"


def format_numbered_checkpoints(rows):
    """The table of how far the weights moved between numbered checkpoints."""
    lines = [
        "WEIGHTS AT THE NUMBERED CHECKPOINTS (shown, not checked)",
        "  moved: length of (student now - student at the checkpoint before) / length of the earlier one; 0 means it stood still",
        "  teacher - student: the same measure between the two networks of one checkpoint",
        "  scale: of the mixed-precision arithmetic; it is halved at every skipped step and doubled after 2000 steps without one",
        f"  {'after epoch':>11}  {'backbone moved':>14}  {'head moved':>10}  {'teacher - student, backbone':>27}  {'head':>10}  "
        f"{'scale':>10}  {'steps since it changed':>22}",
    ]
    for row in rows:
        lines.append(
            f"  {row['after_epoch']:>11}  {text_of_number(row['student_backbone_moved_since_checkpoint_before']):>14}  "
            f"{text_of_number(row['student_head_moved_since_checkpoint_before']):>10}  "
            f"{text_of_number(row['teacher_backbone_differs_from_student']):>27}  "
            f"{text_of_number(row['teacher_head_differs_from_student']):>10}  "
            f"{text_of_number(row['mixed_precision_scale']):>10}  {text_of_number(row['steps_since_mixed_precision_scale_changed']):>22}"
        )
    return lines


def format_one_run(run_report):
    lines = [
        "=" * 100,
        f"{run_report['run_name']}    ({run_report['run_folder']})",
        f"architecture {run_report['architecture']}, starting weights {run_report['starting_weights']}; "
        f"{run_report['epochs_logged']} of {run_report['epochs_planned']} epochs logged; "
        f"{run_report['steps_per_epoch_by_config']} steps per epoch ({run_report['images_used']} images)",
        "",
        "CHECKS",
    ]
    lines.extend(format_checks(run_report["checks"]))

    lines.append("")
    lines.append("STARTS")
    for position, start in enumerate(run_report["starts"]):
        kind = f"resumed after epoch {start['epochs_already_completed']}" if start["resumed"] else "fresh start"
        lines.append(f"  {position + 1}. {start['started_at_utc']}  {kind}, on {start['host']}, {', '.join(start['gpus'])}, "
                     f"{start['num_workers']} workers, commit {start['git_commit'][:7]}")

    if run_report["numbered_checkpoints"] is not None:
        lines.append("")
        lines.extend(format_numbered_checkpoints(run_report["numbered_checkpoints"]))

    lines.append("")
    if run_report["loss"] is None:
        lines.append("LOSS and TIME: not shown, because no epoch is logged yet or check C found a value that cannot be used.")
        return lines

    lines.append(f"LOSS (shown, not checked). If every image got the same output it would be "
                 f"{run_report['loss_if_every_image_got_the_same_output']:.3f}; if one output unit took everything, 0.")
    lines.append(f"  {'after epoch':>11}  {'loss':>8}  {'learning rate':>13}  {'weight decay':>12}  {'minutes':>8}  {'2024 log, same epoch':>21}")
    last_epoch = run_report["epochs"][-1]["after_epoch"]
    for row in run_report["epochs"]:
        is_shown = (row["after_epoch"] in EPOCHS_SHOWN_ON_SCREEN
                    or row["after_epoch"] == last_epoch
                    or row["after_epoch"] == run_report["epochs_in_2024_log"])
        if is_shown:
            if row["loss_of_2024_run_after_same_epoch"] is None:
                text_of_2024 = ""
            else:
                text_of_2024 = f"{row['loss_of_2024_run_after_same_epoch']:.3f}"
            lines.append(f"  {row['after_epoch']:>11}  {row['loss']:>8.3f}  {row['learning_rate']:>13.6f}  {row['weight_decay']:>12.6f}  "
                         f"{row['minutes']:>8.1f}  {text_of_2024:>21}")

    lines.extend(format_loss_after_every_epoch(run_report["epochs"]))
    loss_summary = run_report["loss"]
    lines.append(f"  lowest: {loss_summary['lowest']:.3f}, after epoch {loss_summary['lowest_was_after_epoch']}; "
                 f"after the last logged epoch: {loss_summary['after_last_logged_epoch']:.3f}")
    if loss_summary["largest_rise_was_after_epoch"] is None:
        lines.append("  the loss never rose from one epoch to the next")
    else:
        lines.append(f"  the loss rose from one epoch to the next {loss_summary['epochs_whose_loss_was_above_the_epoch_before']} times in "
                     f"{len(run_report['epochs']) - 1}; the largest rise was {loss_summary['largest_rise_from_one_epoch_to_the_next']:.3f}, "
                     f"into epoch {loss_summary['largest_rise_was_after_epoch']}")
    lines.append(f"  the 2024 log of this architecture has {run_report['epochs_in_2024_log']} epochs, "
                 f"the last at {run_report['last_loss_in_2024_log']:.3f}")

    time_summary = run_report["time"]
    lines.append("")
    lines.append("TIME")
    lines.append(f"  {time_summary['hours_in_logged_epochs']:.1f} hours in the logged epochs; "
                 f"per epoch: mean {time_summary['mean_minutes_per_epoch']:.1f} minutes, "
                 f"shortest {time_summary['shortest_epoch_minutes']:.1f}, longest {time_summary['longest_epoch_minutes']:.1f} "
                 f"(epoch {time_summary['longest_epoch_was_epoch']})")
    if time_summary["hours_from_first_start_to_the_end"] is not None:
        lines.append(f"  {time_summary['hours_from_first_start_to_the_end']:.1f} hours on the clock from the first start to the end")
    return lines


def format_report(report):
    lines = [
        "CHECK OF PRETRAINING RUNS, from the records each run wrote",
        f"written at (UTC): {report['written_at_utc']}   git commit of this script: {report['git_commit']}",
        f"checkpoint files were read: {'yes' if report['checkpoint_files_were_read'] else 'no (records only)'}",
        "The '2024 log' columns: same settings, nearly the same images. The 2024 ResNet50 run started from other weights",
        "(DINO-ImageNet, finding T5), so only the DenseNet121 and EfficientNetV2-S columns are expected to be close.",
        "",
    ]
    lines.extend(format_overview(report["runs"]))
    lines.append("")
    for run_report in report["runs"]:
        lines.extend(format_one_run(run_report))
        lines.append("")

    lines.append("=" * 100)
    if report["runs_compared_with_each_other"] is None:
        lines.append("THE RUNS COMPARED WITH EACH OTHER: one run was given, so there is nothing to compare.")
    else:
        lines.append("THE RUNS COMPARED WITH EACH OTHER")
        lines.extend(format_checks(report["runs_compared_with_each_other"]))

    lines.append("")
    lines.append(f"RESULT: {report['number_of_runs_finished']} of {len(report['runs'])} runs finished; "
                 f"{report['number_of_checks_passed']} of {report['number_of_checks']} checks ok.")
    if report["every_run_is_finished_and_every_check_passed"]:
        lines.append("Every run is finished and every check passed.")
    else:
        lines.append("NOT every run is finished with every check passed.")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- the script

def build_report(run_folders, read_checkpoint_files, git_commit):
    """Check every run folder and put the results into one report."""
    run_reports = []
    all_records = []
    for run_folder in run_folders:
        run_report, records = check_one_run(run_folder, read_checkpoint_files)
        run_reports.append(run_report)
        all_records.append((run_report["run_name"], records))

    if len(run_folders) > 1:
        comparison = compare_runs_with_each_other(all_records)
    else:
        comparison = None

    all_checks = [check for run_report in run_reports for check in run_report["checks"]]
    if comparison is not None:
        all_checks.extend(comparison)
    number_of_runs_finished = sum(1 for run_report in run_reports if run_report["finished"])

    return {
        "written_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit,
        "checkpoint_files_were_read": read_checkpoint_files,
        "runs": run_reports,
        "runs_compared_with_each_other": comparison,
        "number_of_runs_finished": number_of_runs_finished,
        "number_of_checks": len(all_checks),
        "number_of_checks_passed": count_passed(all_checks),
        "every_run_is_finished_and_every_check_passed":
            number_of_runs_finished == len(run_reports) and count_passed(all_checks) == len(all_checks),
    }


def main():
    parser = argparse.ArgumentParser(description="Check DINO pretraining runs against their own records. Reads records only.")
    parser.add_argument("run_folders", nargs="+", help="one or more run folders written by stage1/pretrain_dino.py")
    parser.add_argument("--read-checkpoint-files", action="store_true",
                        help="also hash every numbered checkpoint again and open the last one (checks M and N; reads every checkpoint file)")
    parser.add_argument("--report-folder", default=None,
                        help="a new or empty folder outside the repo; the report is saved there as pretraining_runs_check.txt and .json")
    command_line = parser.parse_args()

    git_commit = current_git_commit_of_clean_repo(REPO_ROOT)
    if command_line.report_folder is not None:
        # One check per folder: an earlier report is never overwritten.
        os.makedirs(command_line.report_folder, exist_ok=True)
        if len(os.listdir(command_line.report_folder)) > 0:
            raise RuntimeError(f"the report folder {command_line.report_folder} is not empty; give each check a folder of its own")

    report = build_report(command_line.run_folders, command_line.read_checkpoint_files, git_commit)
    report_text = format_report(report)
    print(report_text)

    if command_line.report_folder is not None:
        write_json_file(os.path.join(command_line.report_folder, "pretraining_runs_check.json"), report)
        with open(os.path.join(command_line.report_folder, "pretraining_runs_check.txt"), "w") as report_file:
            report_file.write(report_text)
        print(f"Saved in {command_line.report_folder}")
    else:
        print("Not saved: --report-folder was not given.")

    if not report["every_run_is_finished_and_every_check_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
