"""
Measure how fast pretraining can go on this machine, before the long runs start.

Why this file exists
--------------------
Chris asked (2026-11-12) to use the available machine fully and to know what to
expect. A pretraining step has two parts that can each be the slow one:

  * the DATA part: worker processes on the CPU open each image, stretch it, and
    make its 10 crops;
  * the GPU part: the networks process a batch of crops.

The 2024 runs took about an hour per epoch. Which part caused that is not known.
This script measures the two parts separately and then combines them:

  --mode gpu      One training step on the GPU, with random numbers in place of
                  images. Needs no patient data. Uses the same network-building
                  and training code as a real run.
  --mode data     Images per second from the data loader, for several numbers of
                  workers. Reads manifest images; uses no GPU. Prints timings only.
  --mode project  Combines one result of each kind into hours per epoch and days
                  per 100 epochs. A step cannot be faster than its slower part.

Every mode prints its numbers and writes them to a JSON file, so that nothing has
to be worked out by hand.

Examples (on the server):
    launch/with_gpu.sh 0 29511 python stage1/measure_speed.py --mode gpu \\
        --config configs/stage1_resnet50.json --steps 60 --images-per-epoch 71976 --output <folder>/gpu_resnet50.json
    python stage1/measure_speed.py --mode data --manifest-sha256 <hash> \\
        --config configs/stage1_resnet50.json --workers 16 32 64 --rounds 3 --output <folder>/data.json
    python stage1/measure_speed.py --mode project \\
        --gpu-result <folder>/gpu_resnet50.json --data-result <folder>/data.json --output <folder>/projection_resnet50.json

To see what sharing a GPU costs, start `--mode gpu` for two architectures at the
same moment on the same GPU index (with different ports) and compare with each alone.
"""

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "dino_core"))

import torch
import torch.backends.cudnn as cudnn

import utils  # dino_core/utils.py, from the fork
from dino import train_one_epoch  # dino_core/dino.py, from the fork

from common.environment_record import collect_environment, raise_open_file_limit_to_maximum
from common.intensity import stretch_image_to_full_8bit_range
from common.run_records import write_json_file
from stage1.config import load_training_config, make_fork_style_arguments
from stage1.image_files import open_image_as_rgb
from stage1.pretrain_dataset import PretrainingImageDataset, build_dino_augmentation
from stage1.pretrain_dino import (
    build_loss_optimizer_and_schedules,
    build_student_and_teacher,
    check_launch_environment,
    load_and_check_manifest,
)

WARM_UP_STEPS = 10
IMAGES_FOR_THE_STEP_BREAKDOWN = 20


# --------------------------------------------------------------------------- mode: gpu

def make_random_batch(args):
    """Return one batch shaped like a real one: 2 global views and the local views, filled with random numbers."""
    batch = []
    for _ in range(2):
        batch.append(torch.rand(args.batch_size_per_gpu, 3, 224, 224))
    for _ in range(args.local_crops_number):
        batch.append(torch.rand(args.batch_size_per_gpu, 3, 96, 96))
    return batch


def measure_gpu_step(config, number_of_steps, images_per_epoch):
    """Time the GPU part of a training step, using the real networks and the fork's training loop.

    The same random batch is fed again and again, so no time is spent on images.
    The learning rate is set to zero for this measurement: the arithmetic of a
    step is the same, and random inputs cannot push the weights anywhere.
    """
    if number_of_steps < WARM_UP_STEPS:
        raise ValueError(f"--steps must be at least {WARM_UP_STEPS}")
    check_launch_environment()

    args = make_fork_style_arguments(config, num_workers=0)  # no data loader is used in this mode
    planned_epochs = args.epochs
    args.epochs = 1  # the schedules only need to cover the measured steps
    args.warmup_epochs = 0
    args.warmup_teacher_temp_epochs = 0
    args.lr = 0.0
    args.min_lr = 0.0

    utils.init_distributed_mode(args)
    utils.fix_random_seeds(args.seed)
    cudnn.benchmark = True

    student, teacher, teacher_without_ddp, _ = build_student_and_teacher(args, config["run"]["architecture"])
    one_batch = make_random_batch(args)
    warm_up_batches = [(one_batch, 0)] * WARM_UP_STEPS
    timed_batches = [(one_batch, 0)] * number_of_steps
    dino_loss, optimizer, fp16_scaler, lr_schedule, wd_schedule, momentum_schedule = build_loss_optimizer_and_schedules(
        args, student, timed_batches
    )

    # A few untimed steps first: the GPU libraries choose their fastest routines on first use.
    train_one_epoch(student, teacher, teacher_without_ddp, dino_loss, warm_up_batches,
                    optimizer, lr_schedule, wd_schedule, momentum_schedule, 0, fp16_scaler, args)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    started_at = time.time()
    train_one_epoch(student, teacher, teacher_without_ddp, dino_loss, timed_batches,
                    optimizer, lr_schedule, wd_schedule, momentum_schedule, 0, fp16_scaler, args)
    torch.cuda.synchronize()
    elapsed_seconds = time.time() - started_at

    seconds_per_step = elapsed_seconds / number_of_steps
    steps_per_epoch = images_per_epoch // args.batch_size_per_gpu  # the last incomplete batch is dropped
    seconds_per_epoch = steps_per_epoch * seconds_per_step
    return {
        "mode": "gpu",
        "architecture": config["run"]["architecture"],
        "batch_size": args.batch_size_per_gpu,
        "steps_timed": number_of_steps,
        "seconds_per_step": seconds_per_step,
        "images_per_second_the_gpu_can_take": args.batch_size_per_gpu / seconds_per_step,
        "peak_gpu_memory_gigabytes": torch.cuda.max_memory_allocated() / (1024 ** 3),
        "images_per_epoch_assumed": images_per_epoch,
        "steps_per_epoch": steps_per_epoch,
        "if_images_arrived_instantly": {
            "hours_per_epoch": seconds_per_epoch / 3600,
            f"days_for_{planned_epochs}_epochs": seconds_per_epoch * planned_epochs / 86400,
        },
        "environment": collect_environment(),
    }


# --------------------------------------------------------------------------- mode: data

def time_the_parts_of_loading_one_image(image_paths, augmentation):
    """Time, in one process, the three things done to each image: open, stretch, make the crops.

    Why: if loading turns out to be the slow part, this shows which of its three
    steps takes the time. Returns mean milliseconds per image for each step.
    """
    seconds_open = 0.0
    seconds_stretch = 0.0
    seconds_crops = 0.0
    paths_to_time = image_paths[:IMAGES_FOR_THE_STEP_BREAKDOWN]
    for image_path in paths_to_time:
        started_at = time.perf_counter()
        image = open_image_as_rgb(image_path)
        after_open = time.perf_counter()
        stretched_image = stretch_image_to_full_8bit_range(image)
        after_stretch = time.perf_counter()
        augmentation(stretched_image)
        after_crops = time.perf_counter()

        seconds_open += after_open - started_at
        seconds_stretch += after_stretch - after_open
        seconds_crops += after_crops - after_stretch

    number_of_images = len(paths_to_time)
    return {
        "images_timed": number_of_images,
        "milliseconds_to_open": 1000 * seconds_open / number_of_images,
        "milliseconds_to_stretch": 1000 * seconds_stretch / number_of_images,
        "milliseconds_to_make_the_crops": 1000 * seconds_crops / number_of_images,
    }


def measure_data_loading(config, expected_manifest_sha256, list_of_worker_counts, rounds):
    """Measure images per second from the data loader for each number of workers.

    Each worker builds whole batches by itself, so batches arrive in bursts of one
    per worker. To average over whole bursts, each measurement runs from the
    creation of the loader until `rounds` batches per worker have arrived.
    """
    open_file_limit = raise_open_file_limit_to_maximum()
    image_paths, manifest_record = load_and_check_manifest(config["run"], expected_manifest_sha256)
    args = make_fork_style_arguments(config, num_workers=0)  # each measurement below sets its own number
    augmentation = build_dino_augmentation(args.global_crops_scale, args.local_crops_scale, args.local_crops_number)
    dataset = PretrainingImageDataset(image_paths, augmentation)

    results = []
    for number_of_workers in list_of_worker_counts:
        batches_to_time = rounds * number_of_workers
        images_needed = batches_to_time * args.batch_size_per_gpu
        if images_needed > len(dataset):
            raise ValueError(f"{number_of_workers} workers x {rounds} rounds needs {images_needed} images; the run has {len(dataset)}")

        generator = torch.Generator()
        generator.manual_seed(0)
        data_loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=args.batch_size_per_gpu,
            shuffle=True,
            generator=generator,
            num_workers=number_of_workers,
            drop_last=True,
        )
        started_at = time.time()
        batches_received = 0
        for _batch in data_loader:
            batches_received += 1
            if batches_received == batches_to_time:
                break
        elapsed_seconds = time.time() - started_at
        del data_loader

        images_per_second = batches_received * args.batch_size_per_gpu / elapsed_seconds
        result = {
            "workers": number_of_workers,
            "batches_timed": batches_received,
            "seconds": elapsed_seconds,
            "images_per_second": images_per_second,
            "images_per_second_per_worker": images_per_second / number_of_workers,
            "hours_per_epoch_if_the_gpu_were_instant": manifest_record["images_used_by_this_run"] / images_per_second / 3600,
        }
        results.append(result)
        print(f"  workers {number_of_workers}: {images_per_second:.1f} images per second "
              f"({result['images_per_second_per_worker']:.2f} per worker)", flush=True)

    return {
        "mode": "data",
        "batch_size": args.batch_size_per_gpu,
        "images_in_this_run": manifest_record["images_used_by_this_run"],
        "manifest_sha256": manifest_record["manifest_sha256"],
        "one_image_in_one_process": time_the_parts_of_loading_one_image(image_paths, augmentation),
        "by_number_of_workers": results,
        "open_file_limit": open_file_limit,
        "environment": collect_environment(),
    }


# --------------------------------------------------------------------------- mode: project

def project_run_time(gpu_result, data_result, planned_epochs):
    """Combine a GPU measurement and a data measurement into expected run times.

    For each number of workers, a step takes as long as the slower of the two
    parts: the GPU's time for a batch, or the time the workers need to deliver a batch.
    """
    batch_size = gpu_result["batch_size"]
    if data_result["batch_size"] != batch_size:
        raise ValueError("the two measurements used different batch sizes")

    steps_per_epoch = data_result["images_in_this_run"] // batch_size
    projections = []
    for data_row in data_result["by_number_of_workers"]:
        seconds_to_deliver_a_batch = batch_size / data_row["images_per_second"]
        seconds_per_step = max(gpu_result["seconds_per_step"], seconds_to_deliver_a_batch)
        if seconds_to_deliver_a_batch > gpu_result["seconds_per_step"]:
            slower_part = "data loading"
        else:
            slower_part = "GPU"
        seconds_per_epoch = steps_per_epoch * seconds_per_step
        projections.append({
            "workers": data_row["workers"],
            "slower_part": slower_part,
            "seconds_per_step": seconds_per_step,
            "hours_per_epoch": seconds_per_epoch / 3600,
            "days_for_all_epochs": seconds_per_epoch * planned_epochs / 86400,
        })

    return {
        "mode": "project",
        "architecture": gpu_result["architecture"],
        "planned_epochs": planned_epochs,
        "steps_per_epoch": steps_per_epoch,
        "gpu_seconds_per_step": gpu_result["seconds_per_step"],
        "by_number_of_workers": projections,
        "note": "Measured one run at a time. Runs that share a GPU or CPU cores at the same moment will each be slower.",
    }


# --------------------------------------------------------------------------- command line

def main():
    parser = argparse.ArgumentParser(description="Measure pretraining speed. Prints timings only.")
    parser.add_argument("--mode", required=True, choices=["gpu", "data", "project"])
    parser.add_argument("--output", required=True, help="where to write the result as JSON (outside the repo)")
    parser.add_argument("--config", help="a pretraining config (modes gpu and data)")
    parser.add_argument("--manifest-sha256", help="mode data: the manifest's SHA-256, as printed in the manifest report")
    parser.add_argument("--steps", type=int, help="mode gpu: number of training steps to time")
    parser.add_argument("--images-per-epoch", type=int, help="mode gpu: number of images to assume for the projection")
    parser.add_argument("--workers", type=int, nargs="+", help="mode data: the numbers of workers to try")
    parser.add_argument("--rounds", type=int, help="mode data: batches per worker to time")
    parser.add_argument("--gpu-result", help="mode project: JSON written by mode gpu")
    parser.add_argument("--data-result", help="mode project: JSON written by mode data")
    parser.add_argument("--planned-epochs", type=int, help="mode project: number of epochs of the real run")
    command_line = parser.parse_args()

    if command_line.mode == "gpu":
        if command_line.config is None or command_line.steps is None or command_line.images_per_epoch is None:
            parser.error("mode gpu needs --config, --steps and --images-per-epoch")
        result = measure_gpu_step(load_training_config(command_line.config), command_line.steps, command_line.images_per_epoch)
    elif command_line.mode == "data":
        if command_line.config is None or command_line.manifest_sha256 is None or command_line.workers is None or command_line.rounds is None:
            parser.error("mode data needs --config, --manifest-sha256, --workers and --rounds")
        result = measure_data_loading(
            load_training_config(command_line.config), command_line.manifest_sha256, command_line.workers, command_line.rounds
        )
    else:
        if command_line.gpu_result is None or command_line.data_result is None or command_line.planned_epochs is None:
            parser.error("mode project needs --gpu-result, --data-result and --planned-epochs")
        with open(command_line.gpu_result) as gpu_file:
            gpu_result = json.load(gpu_file)
        with open(command_line.data_result) as data_file:
            data_result = json.load(data_file)
        result = project_run_time(gpu_result, data_result, command_line.planned_epochs)

    write_json_file(command_line.output, result)
    printable_result = {name: value for name, value in result.items() if name != "environment"}
    print(json.dumps(printable_result, indent=2))


if __name__ == "__main__":
    main()
