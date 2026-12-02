"""
Made-up records of a pretraining run, for the tests of stage2/check_pretraining_runs.py.

Why: the checker reads the files a real run writes. A real run needs a GPU and
patient images, so the tests write the same files with invented values. The
field names are the ones stage1/pretrain_dino.py writes; a test in
test_stage2_check_pretraining_runs.py fails if that script stops writing one of them.

The made-up run is small enough to check by hand:

  10 images in batches of 4   ->  2 steps per epoch (the last 2 images are dropped)
  6 epochs, the first 2 warm-up
  learning rate 0.03          ->  peak 0.03 x 4 / 256 = 0.00046875
  weight decay 0.0001 throughout
  a numbered checkpoint every 2 epochs  ->  after epochs 2, 4 and 6
  losses   11.0, 8.0, 5.0, 4.0, 4.5, 3.0     (one rise, of 0.5, into epoch 5)
  seconds  60, 120, 60, 60, 60, 240          (600 seconds = 10 minutes in all)
"""

import copy
import json
import os

import torch

import utils  # dino_core/utils.py, from the fork

from common.run_records import sha256_of_file

MADE_UP_COMMIT = "1111111111111111111111111111111111111111"
MADE_UP_MANIFEST_SHA256 = "a" * 64
MADE_UP_LOSSES = [11.0, 8.0, 5.0, 4.0, 4.5, 3.0]
MADE_UP_SECONDS = [60.0, 120.0, 60.0, 60.0, 60.0, 240.0]
MADE_UP_IMAGES = 10


def made_up_config(architecture="resnet50", run_name="made_up_run"):
    """A config with the keys of configs/stage1_*.json and small numbers."""
    return {
        "run": {
            "run_name": run_name,
            "architecture": architecture,
            "starting_weights": "supervised_imagenet",
            "manifest_csv": "/made/up/manifest.csv",
            "split_csv": "/made/up/split.csv",
            "partitions_whose_women_are_excluded": ["test", "test2"],
            "output_folder": "/made/up/runs/" + run_name,
            "maximum_number_of_images": None,
            "checkpoint_every_epochs": 2,
        },
        "dino": {
            "out_dim": 65536,
            "norm_last_layer": True,
            "momentum_teacher": 0.996,
            "use_bn_in_head": False,
            "warmup_teacher_temp": 0.04,
            "teacher_temp": 0.04,
            "warmup_teacher_temp_epochs": 0,
            "use_fp16": True,
            "weight_decay": 0.0001,
            "weight_decay_end": 0.0001,
            "clip_grad": 3.0,
            "batch_size_per_gpu": 4,
            "epochs": 6,
            "freeze_last_layer": 1,
            "lr": 0.03,
            "warmup_epochs": 2,
            "min_lr": 1e-06,
            "optimizer": "sgd",
            "global_crops_scale": [0.14, 1.0],
            "local_crops_number": 8,
            "local_crops_scale": [0.05, 0.14],
            "seed": 0,
        },
    }


def made_up_environment(host="server_a", gpu_name="Made-up GPU 80GB", torch_version="2.2.2+cu121"):
    """An environment record with the keys of common/environment_record.py:collect_environment."""
    return {
        "host": host,
        "python": "3.12.0 (main, made up) [GCC 11]",
        "torch": torch_version,
        "torchvision": "0.17.2+cu121",
        "monai": "1.4.0",
        "PIL": "11.1.0",
        "numpy": "1.26.4",
        "cuda_version_torch_was_built_with": "12.1",
        "cudnn_version": 8902,
        "gpus_visible_to_this_run": [gpu_name],
        "cpu_cores_usable_by_this_run": 8,
        "environment_variables": {"CUDA_VISIBLE_DEVICES": "0"},
    }


def made_up_transforms(run_name):
    """An augmentation record shaped like a real effective_transforms.json.

    A real one holds the printed form of each chain of transforms, and the
    fork's blur and solarization steps print with the memory address of the
    object. Two processes never share those addresses, so here they are made
    to depend on the run's name: two made-up runs differ in them, as real runs do.
    """
    first_address = 0x7F0000000000 + 16 * sum(run_name.encode("utf-8"))

    def printed_chain(crop_size, addresses, names):
        steps = "".join(f"    <utils.{name} object at {hex(address)}>\n" for name, address in zip(names, addresses))
        return f"Compose(\n    RandomResizedCrop(size=({crop_size}, {crop_size}))\n{steps})"

    return {
        "global_transfo1": {
            "text": printed_chain(224, [first_address], ["GaussianBlur"]),
            "gaussian_blur_settings": [{"probability": 1.0, "radius_min": 0.1, "radius_max": 2.0}],
        },
        "global_transfo2": {
            "text": printed_chain(224, [first_address + 16, first_address + 32], ["GaussianBlur", "Solarization"]),
            "gaussian_blur_settings": [{"probability": 0.1, "radius_min": 0.1, "radius_max": 2.0}],
        },
        "local_transfo": {
            "text": printed_chain(96, [first_address + 48], ["GaussianBlur"]),
            "gaussian_blur_settings": [{"probability": 0.5, "radius_min": 0.1, "radius_max": 2.0}],
        },
        "local_crops_number": 8,
        "intensity_step_before_the_crops": "stretch_image_to_full_8bit_range (common/intensity.py)",
    }


def made_up_start(resumed, epochs_already_completed, started_at_utc, environment=None):
    """One line of run_starts.jsonl."""
    if environment is None:
        environment = made_up_environment()
    return {
        "started_at_utc": started_at_utc,
        "git_commit": MADE_UP_COMMIT,
        "resumed": resumed,
        "epochs_already_completed": epochs_already_completed,
        "stop_after_epoch": None,
        "num_workers": 4,
        "open_file_limit": 1048576,
        "manifest_sha256": MADE_UP_MANIFEST_SHA256,
        "environment": environment,
    }


def mean_as_the_run_logs_it(values):
    """The mean as the fork's logger computes it: a running total divided by the count."""
    total = 0.0
    for value in values:
        total += float(value)
    return total / len(values)


def made_up_epoch_lines(config, images_used, number_of_epochs):
    """The lines of log.txt for the first `number_of_epochs` epochs.

    The learning rate and weight decay of each line are the means of what the
    fork's schedule gives for the steps of that epoch, which is what a run logs.
    """
    dino_settings = config["dino"]
    steps_per_epoch = images_used // dino_settings["batch_size_per_gpu"]
    lr_schedule = utils.cosine_scheduler(
        dino_settings["lr"] * dino_settings["batch_size_per_gpu"] / 256.,
        dino_settings["min_lr"],
        dino_settings["epochs"], steps_per_epoch,
        warmup_epochs=dino_settings["warmup_epochs"],
    )
    wd_schedule = utils.cosine_scheduler(
        dino_settings["weight_decay"], dino_settings["weight_decay_end"], dino_settings["epochs"], steps_per_epoch,
    )
    lines = []
    for epoch in range(number_of_epochs):
        steps_of_this_epoch = slice(epoch * steps_per_epoch, (epoch + 1) * steps_per_epoch)
        lines.append({
            "train_loss": MADE_UP_LOSSES[epoch],
            "train_lr": mean_as_the_run_logs_it(lr_schedule[steps_of_this_epoch]),
            "train_wd": mean_as_the_run_logs_it(wd_schedule[steps_of_this_epoch]),
            "epoch": epoch,
            "epoch_seconds": MADE_UP_SECONDS[epoch],
            "iterations": steps_per_epoch,
        })
    return lines


def made_up_records(number_of_logged_epochs=6, architecture="resnet50", run_name="made_up_run"):
    """Everything a run folder records, as a dictionary a test can change before it is written.

    With all 6 epochs logged the run is finished; with fewer it is not.
    """
    config = made_up_config(architecture, run_name)
    if number_of_logged_epochs == config["dino"]["epochs"]:
        finished = {
            "finished_at_utc": "2026-01-02T00:10:00+00:00",
            "epochs_completed": config["dino"]["epochs"],
            "git_commit_of_the_last_start": MADE_UP_COMMIT,
        }
    else:
        finished = None
    return {
        "config": config,
        "manifest": {
            "manifest_csv": "/made/up/manifest.csv",
            "manifest_sha256": MADE_UP_MANIFEST_SHA256,
            "images_in_manifest": MADE_UP_IMAGES,
            "images_used_by_this_run": MADE_UP_IMAGES,
            "check_for_women_of_excluded_partitions": {"women_of_excluded_partitions_found": 0},
        },
        "transforms": made_up_transforms(run_name),
        "starting_weights": {"architecture": architecture, "source": "supervised_imagenet"},
        "epochs": made_up_epoch_lines(config, MADE_UP_IMAGES, number_of_logged_epochs),
        "starts": [made_up_start(resumed=False, epochs_already_completed=0, started_at_utc="2026-01-02T00:00:00+00:00")],
        "finished": finished,
        # The epochs after which a numbered checkpoint file is written into the folder.
        "numbered_checkpoints_after_epochs": [epoch for epoch in [2, 4, 6] if epoch <= number_of_logged_epochs],
    }


def made_up_checkpoint_contents(config, completed_epochs):
    """A checkpoint with the entries of a real one (stage1/pretrain_dino.py) and tiny tensors.

    The values can be worked out by hand. After e completed epochs:
      student backbone weight   every number is 1 + e / 20      (1.1, 1.2, 1.3 after epochs 2, 4, 6)
      student head weight       every number is 2               (the head stands still)
      teacher backbone weight   the student's minus 0.05
      teacher head weight       the student's
    """
    backbone_value = 1.0 + completed_epochs / 20
    return {
        "student": {"module.backbone.weight": torch.full((3, 2), backbone_value), "module.head.weight": torch.full((2, 2), 2.0)},
        "teacher": {"module.backbone.weight": torch.full((3, 2), backbone_value - 0.05), "module.head.weight": torch.full((2, 2), 2.0),
                    "module.backbone.num_batches_tracked": torch.tensor(100 * completed_epochs)},
        "optimizer": {},
        "epoch": completed_epochs,
        "config": copy.deepcopy(config),
        "dino_loss": {"center": torch.zeros(1, 4)},
        # the entries of torch.cuda.amp.GradScaler().state_dict()
        "fp16_scaler": {"scale": 32768.0, "growth_factor": 2.0, "backoff_factor": 0.5, "growth_interval": 2000,
                        "_growth_tracker": 10 * completed_epochs},
    }


def write_json(file_path, content):
    with open(file_path, "w") as json_file:
        json.dump(content, json_file, indent=2, sort_keys=True)
        json_file.write("\n")


def write_json_lines(file_path, records):
    with open(file_path, "w") as lines_file:
        for record in records:
            lines_file.write(json.dumps(record, sort_keys=True) + "\n")


def write_run_folder(run_folder, records):
    """Write the records into a folder under the file names a real run uses. Returns the folder as text."""
    run_folder = str(run_folder)
    os.makedirs(run_folder)
    write_json(os.path.join(run_folder, "effective_config.json"), records["config"])
    write_json(os.path.join(run_folder, "manifest_used.json"), records["manifest"])
    write_json(os.path.join(run_folder, "effective_transforms.json"), records["transforms"])
    write_json(os.path.join(run_folder, "starting_weights.json"), records["starting_weights"])
    write_json_lines(os.path.join(run_folder, "run_starts.jsonl"), records["starts"])
    if len(records["epochs"]) > 0:
        write_json_lines(os.path.join(run_folder, "log.txt"), records["epochs"])
    if records["finished"] is not None:
        write_json(os.path.join(run_folder, "run_finished.json"), records["finished"])

    hashes = {}
    for completed_epochs in records["numbered_checkpoints_after_epochs"]:
        checkpoint_name = f"checkpoint_epoch_{completed_epochs:04d}.pth"
        checkpoint_path = os.path.join(run_folder, checkpoint_name)
        torch.save(made_up_checkpoint_contents(records["config"], completed_epochs), checkpoint_path)
        hashes[checkpoint_name] = {"completed_epochs": completed_epochs, "sha256": sha256_of_file(checkpoint_path)}
    write_json(os.path.join(run_folder, "checkpoint_hashes.json"), hashes)
    return run_folder
