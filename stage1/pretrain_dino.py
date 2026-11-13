"""
DINOv1 pretraining on the manifest images (handoff section 6.3).

Why this file exists
--------------------
This is the redo of the fork's `train_dino` function (main_dino.py lines 259-589).
The DINO algorithm itself is not rewritten: the loss, the training loop over one
epoch, the augmentation, the projection head and the helpers are the fork's own
code in `dino_core/`. This file is the glue around them, rewritten so that every
step is visible and recorded.

Lines copied word for word from the fork are marked "fork lines N-M" below.

What differs from 2024 (each with its audit finding)
----------------------------------------------------
  * A fixed number of epochs. The loss-based stopping rule is gone (T4).
  * Images come from the manifest, which holds no test or test2 woman (T3); this
    script checks that again before training, and checks the manifest's SHA-256.
  * An unreadable image stops the run; nothing is substituted (T6).
  * All three architectures start from supervised ImageNet weights (T5).
  * No mean/sd normalization; per-image min-max instead (T1, T2).
  * A checkpoint with student and teacher is written after every epoch, numbered
    copies are kept every N epochs and at the end, and resuming is strict (T7).
  * The run writes down what it actually used (handoff section 2.3).

What a run writes into its output folder
----------------------------------------
  effective_config.json        the settings, as read
  effective_transforms.json    the transforms, as built (text and blur settings)
  manifest_used.json           manifest path, SHA-256, image count, overlap check
  manifest_copy.csv            a copy of the manifest (patient-level, server only)
  starting_weights.json        hash and first kernel row of the starting backbone
  environment.json             library versions, GPU, host
  pip_freeze.txt               every installed package
  model_architecture.txt       the student network, printed
  skipped_images.json          always zero: a run cannot skip an image
  run_starts.jsonl             one line per start or resume, with the git commit
  log.txt                      one line per epoch: loss, learning rate, seconds
  checkpoint.pth               the latest checkpoint (for resuming)
  checkpoint_epoch_NNNN.pth    numbered checkpoints
  checkpoint_hashes.json       SHA-256 of every numbered checkpoint
  run_finished.json            written when the last epoch is done

How to run it (on the server; see launch/)
------------------------------------------
    launch/with_gpu.sh <GPU index> <port> python stage1/pretrain_dino.py --config configs/stage1_resnet50.json \\
        --manifest-sha256 <hash from the manifest report> --num-workers <number>
    ... the same command with --resume at the end continues a run that stopped.

The manifest's SHA-256 and the number of data-loading workers are given on the
command line: the first is known only once the manifest exists, the second is a
speed setting for the machine at hand. Both are written into run_starts.jsonl.

It prints losses and timings only. It never prints an image path.
"""

import argparse
import datetime
import json
import os
import shutil
import sys
import time
from pathlib import Path

# Lets this script import the repo's own folders from any working directory. The
# second line is needed because the fork's files import each other by bare name
# (`import utils`), as they did when they sat side by side in the fork.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "dino_core"))

import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn

import utils  # dino_core/utils.py, from the fork
from dino import DINOLoss, train_one_epoch  # dino_core/dino.py, from the fork
from vision_transformer import DINOHead  # dino_core/vision_transformer.py, from the fork

from common.backbones import build_backbone, first_row_of_first_convolution_kernel
from common.environment_record import (
    collect_environment,
    pip_freeze_text,
    raise_open_file_limit_to_maximum,
)
from common.run_records import (
    current_git_commit_of_clean_repo,
    sha256_of_file,
    sha256_of_model_weights,
    write_json_file,
)
from stage1.check_manifest import check_manifest_file, read_manifest_image_paths
from stage1.checkpoints import (
    LATEST_CHECKPOINT_NAME,
    copy_checkpoint_atomically,
    is_numbered_checkpoint_due,
    load_checkpoint_for_resume,
    numbered_checkpoint_name,
    optimizer_state_with_plain_numbers,
    save_checkpoint_atomically,
)
from stage1.config import load_training_config, make_fork_style_arguments
from stage1.pretrain_dataset import (
    PretrainingImageDataset,
    build_dino_augmentation,
    describe_dino_augmentation,
)

LAUNCH_VARIABLES = ["RANK", "WORLD_SIZE", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT"]


# --------------------------------------------------------------------------- before training

def check_launch_environment():
    """Stop unless the environment variables that the launch script sets are present.

    Why: the fork's code runs as a "distributed" job even on one GPU (its loss and
    its batch-norm layers call torch's distributed functions). If these variables
    are missing, the fork's set-up quietly falls back to a fixed port, 29500, and
    two runs on one machine would then collide. `launch/with_gpu.sh` sets all of
    them, with a port of the user's choice.
    """
    missing_variables = [name for name in LAUNCH_VARIABLES if name not in os.environ]
    if len(missing_variables) > 0:
        raise RuntimeError(f"these environment variables are not set: {missing_variables}; start the run with launch/with_gpu.sh")
    if os.environ["WORLD_SIZE"] != "1" or os.environ["RANK"] != "0":
        raise RuntimeError("each run uses exactly one GPU: WORLD_SIZE must be 1 and RANK must be 0")


def prepare_run_folder(output_folder, resume):
    """Create the run's output folder for a fresh start, or check it for a resume.

    A fresh start needs an empty (or new) folder, so two runs can never mix their
    files. A resume needs the latest checkpoint to be there.
    """
    latest_checkpoint_path = os.path.join(output_folder, LATEST_CHECKPOINT_NAME)
    if resume:
        if not os.path.isfile(latest_checkpoint_path):
            raise RuntimeError(f"--resume was given, but there is no {LATEST_CHECKPOINT_NAME} in {output_folder}")
        return

    os.makedirs(output_folder, exist_ok=True)
    existing_entries = os.listdir(output_folder)
    if len(existing_entries) > 0:
        raise RuntimeError(
            f"the output folder {output_folder} already holds {len(existing_entries)} entries. "
            "To continue that run, add --resume. To start again, use an empty folder."
        )


def load_and_check_manifest(run_settings, expected_manifest_sha256):
    """Read the manifest, and stop unless it is the expected file and holds no excluded woman.

    `expected_manifest_sha256` is the hash printed in the manifest report. It is
    given on the command line, so the person starting the run states which
    manifest they mean, and the file on disk has to be that one.

    Returns the list of image paths to train on and a record for the run folder.
    If `maximum_number_of_images` is set (smoke and speed tests only), the first
    that many images of the manifest are used.
    """
    manifest_csv = run_settings["manifest_csv"]
    actual_sha256 = sha256_of_file(manifest_csv)
    if actual_sha256 != expected_manifest_sha256:
        raise ValueError(
            f"the manifest's SHA-256 is {actual_sha256}, but --manifest-sha256 says {expected_manifest_sha256}"
        )

    overlap_check = check_manifest_file(
        manifest_csv,
        run_settings["split_csv"],
        run_settings["partitions_whose_women_are_excluded"],
    )

    image_paths = read_manifest_image_paths(manifest_csv)
    images_in_manifest = len(image_paths)
    if run_settings["maximum_number_of_images"] is not None:
        image_paths = image_paths[: run_settings["maximum_number_of_images"]]

    manifest_record = {
        "manifest_csv": manifest_csv,
        "manifest_sha256": actual_sha256,
        "images_in_manifest": images_in_manifest,
        "images_used_by_this_run": len(image_paths),
        "check_for_women_of_excluded_partitions": overlap_check,
    }
    return image_paths, manifest_record


def build_data_loader(args, image_paths):
    """Build the augmentation, the dataset and the data loader. Returns (data_loader, augmentation)."""
    augmentation = build_dino_augmentation(
        args.global_crops_scale,
        args.local_crops_scale,
        args.local_crops_number,
    )
    dataset = PretrainingImageDataset(image_paths, augmentation)

    # fork lines 306-314
    sampler = torch.utils.data.DistributedSampler(dataset, shuffle=True)
    data_loader = torch.utils.data.DataLoader(
        dataset,
        sampler=sampler,
        batch_size=args.batch_size_per_gpu,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    print(f"Data loaded: there are {len(dataset)} images.")
    return data_loader, augmentation


def build_student_and_teacher(args, architecture):
    """Build the student and teacher networks, as the fork does, from the same starting weights.

    Returns (student, teacher, teacher_without_ddp, starting_weights_record).
    The record describes the backbone before any training: where its weights came
    from, their hash, and the first row of the first convolution kernel.
    """
    student_parts = build_backbone(architecture, load_imagenet_weights=True)
    teacher_parts = build_backbone(architecture, load_imagenet_weights=True)
    student = student_parts["backbone"]
    teacher = teacher_parts["backbone"]
    embed_dim = student_parts["feature_size"]

    starting_weights_record = {
        "architecture": architecture,
        "source": student_parts["starting_weights"],
        "sha256_of_student_backbone": sha256_of_model_weights(student),
        "sha256_of_teacher_backbone": sha256_of_model_weights(teacher),
        "first_convolution_name": student_parts["first_convolution_name"],
        "first_row_of_first_convolution_kernel": first_row_of_first_convolution_kernel(
            student, student_parts["first_convolution_name"]
        ),
    }
    if starting_weights_record["sha256_of_student_backbone"] != starting_weights_record["sha256_of_teacher_backbone"]:
        raise RuntimeError("student and teacher backbones did not start from the same weights")

    # fork lines 443-473
    # multi-crop wrapper handles forward with inputs of different resolutions
    student = utils.MultiCropWrapper(student, DINOHead(
        embed_dim,
        args.out_dim,
        use_bn=args.use_bn_in_head,
        norm_last_layer=args.norm_last_layer,
    ))
    teacher = utils.MultiCropWrapper(
        teacher,
        DINOHead(embed_dim, args.out_dim, args.use_bn_in_head),
    )
    # move networks to gpu
    student, teacher = student.cuda(), teacher.cuda()
    # synchronize batch norms (if any)
    if utils.has_batchnorms(student):
        student = nn.SyncBatchNorm.convert_sync_batchnorm(student)
        teacher = nn.SyncBatchNorm.convert_sync_batchnorm(teacher)

        # we need DDP wrapper to have synchro batch norms working...
        teacher = nn.parallel.DistributedDataParallel(teacher, device_ids=[args.gpu])
        teacher_without_ddp = teacher.module
    else:
        # teacher_without_ddp and teacher are the same thing
        teacher_without_ddp = teacher
    student = nn.parallel.DistributedDataParallel(student, device_ids=[args.gpu])
    # teacher and student start with the same weights
    teacher_without_ddp.load_state_dict(student.module.state_dict())
    # there is no backpropagation through the teacher, so no need for gradients
    for p in teacher.parameters():
        p.requires_grad = False
    print(f"Student and Teacher are built: they are both {architecture} network.")

    return student, teacher, teacher_without_ddp, starting_weights_record


def build_loss_optimizer_and_schedules(args, student, data_loader):
    """Build the DINO loss, the optimizer and the three schedules, with the fork's own lines.

    Returns (dino_loss, optimizer, fp16_scaler, lr_schedule, wd_schedule, momentum_schedule).
    Of the fork's three optimizer choices only SGD is kept: it is what the 2024
    runs used, and the config reader refuses anything else.
    """
    # fork lines 486-494
    dino_loss = DINOLoss(
        args.out_dim,
        args.local_crops_number + 2,  # total number of crops = 2 global crops + local_crops_number
        args.warmup_teacher_temp,
        args.teacher_temp,
        args.warmup_teacher_temp_epochs,
        args.epochs,
    ).cuda()

    # fork lines 497 and 501
    params_groups = utils.get_params_groups(student)
    optimizer = torch.optim.SGD(params_groups, lr=0, momentum=0.9)  # lr is set by scheduler

    # fork lines 504-507
    # for mixed precision training
    fp16_scaler = None
    if args.use_fp16:
        fp16_scaler = torch.cuda.amp.GradScaler()

    # fork lines 509-523
    lr_schedule = utils.cosine_scheduler(
        args.lr * (args.batch_size_per_gpu * utils.get_world_size()) / 256.,  # linear scaling rule
        args.min_lr,
        args.epochs, len(data_loader),
        warmup_epochs=args.warmup_epochs,
    )
    wd_schedule = utils.cosine_scheduler(
        args.weight_decay,
        args.weight_decay_end,
        args.epochs, len(data_loader),
    )
    # momentum parameter is increased to 1. during training with a cosine schedule
    momentum_schedule = utils.cosine_scheduler(args.momentum_teacher, 1,
                                               args.epochs, len(data_loader))
    print(f"Loss, optimizer and schedulers ready.")

    return dino_loss, optimizer, fp16_scaler, lr_schedule, wd_schedule, momentum_schedule


# --------------------------------------------------------------------------- records

def utc_now_text():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def append_json_line(file_path, record):
    """Add one record as one line of JSON to a file (used for the epoch log and the list of starts)."""
    with open(file_path, "a") as file:
        file.write(json.dumps(record, sort_keys=True) + "\n")


def write_records_of_a_fresh_start(output_folder, config, augmentation, manifest_record, starting_weights_record, student):
    """Write everything that describes the run before its first step (handoff section 2.3)."""
    write_json_file(os.path.join(output_folder, "effective_config.json"), config)
    write_json_file(os.path.join(output_folder, "effective_transforms.json"), describe_dino_augmentation(augmentation))
    write_json_file(os.path.join(output_folder, "manifest_used.json"), manifest_record)
    shutil.copyfile(manifest_record["manifest_csv"], os.path.join(output_folder, "manifest_copy.csv"))
    write_json_file(os.path.join(output_folder, "starting_weights.json"), starting_weights_record)
    write_json_file(os.path.join(output_folder, "environment.json"), collect_environment())
    with open(os.path.join(output_folder, "pip_freeze.txt"), "w") as freeze_file:
        freeze_file.write(pip_freeze_text())
    with open(os.path.join(output_folder, "model_architecture.txt"), "w") as architecture_file:
        architecture_file.write(str(student) + "\n")
    write_json_file(os.path.join(output_folder, "skipped_images.json"), {
        "images_skipped_during_training": 0,
        "list_of_skipped_images": [],
        "explanation": "A run cannot skip an image: an unreadable image raises an error and stops the run. "
                       "Images excluded before training are listed next to the manifest, in images_not_in_manifest.csv.",
    })
    write_json_file(os.path.join(output_folder, "checkpoint_hashes.json"), {})


def record_numbered_checkpoint(output_folder, completed_epochs):
    """Keep a numbered copy of the latest checkpoint and add its SHA-256 to checkpoint_hashes.json."""
    latest_path = os.path.join(output_folder, LATEST_CHECKPOINT_NAME)
    numbered_name = numbered_checkpoint_name(completed_epochs)
    numbered_path = os.path.join(output_folder, numbered_name)
    copy_checkpoint_atomically(latest_path, numbered_path)

    hashes_path = os.path.join(output_folder, "checkpoint_hashes.json")
    with open(hashes_path) as hashes_file:
        hashes = json.load(hashes_file)
    hashes[numbered_name] = {"completed_epochs": completed_epochs, "sha256": sha256_of_file(numbered_path)}
    write_json_file(hashes_path, hashes)


# --------------------------------------------------------------------------- the run

def main():
    parser = argparse.ArgumentParser(description="DINOv1 pretraining on the manifest images.")
    parser.add_argument("--config", required=True, help="path to a config file, for example configs/stage1_resnet50.json")
    parser.add_argument("--manifest-sha256", required=True, help="the manifest's SHA-256, as printed in the manifest report")
    parser.add_argument("--num-workers", required=True, type=int, help="number of data-loading processes (2024 used 10)")
    parser.add_argument("--resume", action="store_true", help="continue from checkpoint.pth in the run's output folder")
    parser.add_argument("--stop-after-epoch", type=int, default=None,
                        help="for testing resume only: stop cleanly once this many epochs are completed")
    command_line = parser.parse_args()

    config = load_training_config(command_line.config)
    run_settings = config["run"]
    output_folder = run_settings["output_folder"]

    check_launch_environment()
    git_commit = current_git_commit_of_clean_repo(REPO_ROOT)
    prepare_run_folder(output_folder, command_line.resume)
    open_file_limit = raise_open_file_limit_to_maximum()

    # The fork's code reads its settings as `args.<name>`.
    args = make_fork_style_arguments(config, command_line.num_workers)

    # fork lines 260-264 (without the git print, which run_starts.jsonl replaces)
    utils.init_distributed_mode(args)
    utils.fix_random_seeds(args.seed)
    cudnn.benchmark = True

    image_paths, manifest_record = load_and_check_manifest(run_settings, command_line.manifest_sha256)
    data_loader, augmentation = build_data_loader(args, image_paths)
    student, teacher, teacher_without_ddp, starting_weights_record = build_student_and_teacher(args, run_settings["architecture"])
    dino_loss, optimizer, fp16_scaler, lr_schedule, wd_schedule, momentum_schedule = build_loss_optimizer_and_schedules(
        args, student, data_loader
    )

    latest_checkpoint_path = os.path.join(output_folder, LATEST_CHECKPOINT_NAME)
    if command_line.resume:
        # A resumed run must use the very manifest it started with.
        with open(os.path.join(output_folder, "manifest_used.json")) as record_file:
            manifest_record_of_the_first_start = json.load(record_file)
        if manifest_record_of_the_first_start["manifest_sha256"] != manifest_record["manifest_sha256"]:
            raise ValueError("cannot resume: the manifest is not the one this run started with")
        start_epoch = load_checkpoint_for_resume(
            latest_checkpoint_path, config, student, teacher, optimizer, fp16_scaler, dino_loss
        )
        print(f"Resumed from {LATEST_CHECKPOINT_NAME}: {start_epoch} epochs were already completed.")
    else:
        start_epoch = 0
        write_records_of_a_fresh_start(output_folder, config, augmentation, manifest_record, starting_weights_record, student)

    append_json_line(os.path.join(output_folder, "run_starts.jsonl"), {
        "started_at_utc": utc_now_text(),
        "git_commit": git_commit,
        "resumed": command_line.resume,
        "epochs_already_completed": start_epoch,
        "stop_after_epoch": command_line.stop_after_epoch,
        "num_workers": args.num_workers,
        "open_file_limit": open_file_limit,
        "manifest_sha256": manifest_record["manifest_sha256"],
        "environment": collect_environment(),
    })

    print("Starting DINO training !")
    for epoch in range(start_epoch, args.epochs):
        # fork line 548
        data_loader.sampler.set_epoch(epoch)

        # fork lines 550-553 (without the `save_dir` argument, which only served the view saving)
        # ============ training one epoch of DINO ... ============
        epoch_started_at = time.time()
        train_stats = train_one_epoch(student, teacher, teacher_without_ddp, dino_loss,
            data_loader, optimizer, lr_schedule, wd_schedule, momentum_schedule,
            epoch, fp16_scaler, args)
        epoch_seconds = time.time() - epoch_started_at

        # There is no stopping rule here. In 2024 a loss-based rule ended the runs
        # after 11 to 17 of 100 epochs, before this point was reached (finding T4).

        completed_epochs = epoch + 1
        checkpoint_contents = {
            "student": student.state_dict(),
            "teacher": teacher.state_dict(),
            "optimizer": optimizer_state_with_plain_numbers(optimizer),
            "epoch": completed_epochs,
            "config": config,
            "dino_loss": dino_loss.state_dict(),
        }
        if fp16_scaler is not None:
            checkpoint_contents["fp16_scaler"] = fp16_scaler.state_dict()
        save_checkpoint_atomically(latest_checkpoint_path, checkpoint_contents)
        if is_numbered_checkpoint_due(completed_epochs, run_settings["checkpoint_every_epochs"], args.epochs):
            record_numbered_checkpoint(output_folder, completed_epochs)

        # The fork's log line (train_loss, train_lr, train_wd, epoch), plus timing.
        log_stats = {f"train_{name}": value for name, value in train_stats.items()}
        log_stats["epoch"] = epoch
        log_stats["epoch_seconds"] = epoch_seconds
        log_stats["iterations"] = len(data_loader)
        append_json_line(os.path.join(output_folder, "log.txt"), log_stats)

        if command_line.stop_after_epoch is not None and completed_epochs == command_line.stop_after_epoch:
            print(f"Stopping after {completed_epochs} completed epochs, as asked with --stop-after-epoch.")
            return

    write_json_file(os.path.join(output_folder, "run_finished.json"), {
        "finished_at_utc": utc_now_text(),
        "epochs_completed": args.epochs,
        "git_commit_of_the_last_start": git_commit,
    })
    print("Training finished.")


if __name__ == "__main__":
    main()
