"""
Made-up inputs for the Stage 2 tests: small images, an input list, and a checkpoint in Stage 1's format.

Nothing here is real data. The images are noise, the "women" are invented names, and
the checkpoint holds a network with random weights. The tests use them to run the real
code from end to end on a machine without a GPU and without the server's files.
"""

import json
import os

import numpy as np
import torch
from PIL import Image

import utils as dino_utils                      # dino_core/utils.py, from the fork
from vision_transformer import DINOHead         # dino_core/vision_transformer.py, from the fork

from common.backbones import build_backbone
from common.run_records import sha256_of_file
from stage2.input_list import write_input_list


def save_made_up_jpeg(path, width, height, seed):
    """Write an RGB JPEG with smooth made-up content, and return its path as text."""
    random_state = np.random.RandomState(seed)
    small = random_state.randint(0, 255, size=(height // 16, width // 16, 3)).astype("uint8")
    Image.fromarray(small).resize((width, height), Image.BICUBIC).save(path, quality=90)
    return str(path)


def write_made_up_images_and_input_list(folder, images_per_partition):
    """Write made-up images and an input list for them. Returns (path of the list, its SHA-256, its rows).

    `images_per_partition` is, for example, {"train": 12, "val": 9}. The labels go 0, 1, 2, 0, 1, 2, ...
    Every image belongs to a woman of its own, and every box lies well inside its image.
    """
    image_folder = os.path.join(folder, "images")
    os.makedirs(image_folder, exist_ok=True)
    rows = []
    seed = 0
    for partition, number_of_images in images_per_partition.items():
        for image_number in range(number_of_images):
            seed += 1
            image_name = f"{partition}_{image_number}.jpg"
            image_path = save_made_up_jpeg(
                os.path.join(image_folder, image_name), width=640 + 8 * image_number, height=480 + 8 * image_number, seed=seed)
            rows.append({
                "image_name": image_name,
                "image_path": image_path,
                "partition": partition,
                "label": image_number % 3,
                "x1": 40, "x2": 440, "y1": 30, "y2": 410,
                "woman": f"MADE_UP|{partition}_{image_number}",
                "box_was_cut": 0,
            })
    input_list_csv = os.path.join(folder, "input_list.csv")
    write_input_list(input_list_csv, rows)
    return input_list_csv, sha256_of_file(input_list_csv), rows


def write_made_up_stage1_checkpoint(folder, architecture, completed_epochs):
    """Write a numbered checkpoint as Stage 1 writes it, with random weights. Returns its path.

    The teacher is built the way `stage1/pretrain_dino.py` builds it: the backbone and a
    DINO head inside the fork's wrapper, and "module." in front of every name, which is
    what torch's DistributedDataParallel adds. `checkpoint_hashes.json` is written next
    to it, as Stage 1 does for every numbered checkpoint.
    """
    os.makedirs(folder, exist_ok=True)
    torch.manual_seed(1000 + completed_epochs)
    built = build_backbone(architecture, load_imagenet_weights=False)
    teacher = dino_utils.MultiCropWrapper(built["backbone"], DINOHead(built["feature_size"], 16))
    teacher_tensors = {"module." + name: tensor for name, tensor in teacher.state_dict().items()}

    checkpoint_name = f"checkpoint_epoch_{completed_epochs:04d}.pth"
    checkpoint_path = os.path.join(folder, checkpoint_name)
    torch.save({
        "teacher": teacher_tensors,
        "epoch": completed_epochs,
        "config": {"run": {"architecture": architecture, "run_name": f"made_up_dino_{architecture}"}, "dino": {}},
    }, checkpoint_path)
    with open(os.path.join(folder, "checkpoint_hashes.json"), "w") as hashes_file:
        json.dump({checkpoint_name: {"completed_epochs": completed_epochs, "sha256": sha256_of_file(checkpoint_path)}}, hashes_file)
    return checkpoint_path


def made_up_finetuning_config(architecture, arm, input_list_csv, dino_checkpoint, dino_checkpoint_completed_epochs,
                              runs_folder, n_epochs, early_stopping_patience):
    """A config with the real recipe, apart from a smaller batch and fewer epochs.

    For the supervised arm, pass None for the checkpoint and its number of epochs.
    """
    return {
        "run": {
            "architecture": architecture,
            "arm": arm,
            "input_list_csv": input_list_csv,
            "dino_checkpoint": dino_checkpoint,
            "dino_checkpoint_completed_epochs": dino_checkpoint_completed_epochs,
            "runs_folder": runs_folder,
            "maximum_number_of_images_per_class": None,
        },
        "recipe": {
            "model_type": "classification",
            "loss": "qwk",
            "batch_size": 4,
            "lr": 1e-05,
            "n_epochs": n_epochs,
            "val_metric": "custom_cervix",
            "dropout_rate": 0.1,
            "is_weighted_loss": False,
            "is_weighted_sampling": False,
            "n_class": 3,
            "early_stopping_patience": early_stopping_patience,
        },
    }
