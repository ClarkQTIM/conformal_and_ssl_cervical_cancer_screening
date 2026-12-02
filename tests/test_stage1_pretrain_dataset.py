"""
Tests of the pretraining dataset and the DINO augmentation (stage1/pretrain_dataset.py).

All images are made up in the test. Expected values are worked out in the comments.
"""

import io
import json
import re

import numpy as np
import pytest
import torch
from PIL import Image, ImageFile
from torchvision import transforms

from stage1.image_files import open_image_as_rgb
from stage1.pretrain_dataset import (
    PretrainingImageDataset,
    build_dino_augmentation,
    describe_dino_augmentation,
)

# The 2024 settings (the three `training_args` files agree on them).
GLOBAL_CROPS_SCALE = [0.14, 1.0]
LOCAL_CROPS_SCALE = [0.05, 0.14]
LOCAL_CROPS_NUMBER = 8


def save_as_png(path, pixel_values):
    Image.fromarray(pixel_values).save(path, format="PNG")


def test_intensity_step_is_applied_to_the_whole_image_before_the_augmentation(tmp_path):
    # A 4 x 4 image of value 10, with one pixel of 240 and one pixel of 100.
    # Darkest 10, brightest 240, range 230. After the 8-bit stretch:
    #    10 -> 0,   240 -> 255,   100 -> round(90 / 230 * 255) = round(99.78) = 100
    # ToTensor divides by 255, so the tensor must hold 0.0, 1.0 and 100/255.
    pixel_values = np.full((4, 4, 3), 10, dtype=np.uint8)
    pixel_values[0, 0, :] = 240
    pixel_values[1, 1, :] = 100
    image_path = tmp_path / "image.png"
    save_as_png(image_path, pixel_values)

    # ToTensor stands in for the augmentation, so that nothing random is involved.
    dataset = PretrainingImageDataset([str(image_path)], augmentation=transforms.ToTensor())
    tensor, placeholder_target = dataset[0]

    assert len(dataset) == 1
    assert placeholder_target == 0
    assert tuple(tensor.shape) == (3, 4, 4)
    assert tensor[0, 0, 0].item() == 1.0
    assert tensor[0, 2, 2].item() == 0.0
    assert tensor[0, 1, 1].item() == pytest.approx(100 / 255)


def test_ten_crops_with_the_right_shapes_and_values_between_0_and_1(tmp_path):
    random_generator = np.random.default_rng(0)
    pixel_values = random_generator.integers(10, 241, size=(300, 400, 3)).astype(np.uint8)
    image_path = tmp_path / "image.png"
    save_as_png(image_path, pixel_values)

    augmentation = build_dino_augmentation(GLOBAL_CROPS_SCALE, LOCAL_CROPS_SCALE, LOCAL_CROPS_NUMBER)
    dataset = PretrainingImageDataset([str(image_path)], augmentation=augmentation)
    crops, placeholder_target = dataset[0]

    assert placeholder_target == 0
    assert len(crops) == 10
    assert [tuple(crop.shape) for crop in crops[:2]] == [(3, 224, 224), (3, 224, 224)]
    assert [tuple(crop.shape) for crop in crops[2:]] == [(3, 96, 96)] * 8
    for crop in crops:
        assert crop.dtype == torch.float32
        assert crop.min().item() >= 0.0
        assert crop.max().item() <= 1.0


def test_constant_image_gives_all_zero_crops(tmp_path):
    # A constant image has no range; the intensity step turns it black (as MONAI does).
    image_path = tmp_path / "constant.png"
    save_as_png(image_path, np.full((64, 64, 3), 200, dtype=np.uint8))

    augmentation = build_dino_augmentation(GLOBAL_CROPS_SCALE, LOCAL_CROPS_SCALE, LOCAL_CROPS_NUMBER)
    crops, _ = PretrainingImageDataset([str(image_path)], augmentation=augmentation)[0]
    for crop in crops:
        assert crop.min().item() == 0.0
        assert crop.max().item() == 0.0


def test_augmentation_is_the_2024_one_without_normalize():
    augmentation = build_dino_augmentation(GLOBAL_CROPS_SCALE, LOCAL_CROPS_SCALE, LOCAL_CROPS_NUMBER)
    description = describe_dino_augmentation(augmentation)

    assert description["local_crops_number"] == 8

    # blur: always on the first global view, 10% on the second, 50% on local views
    assert description["global_transfo1"]["gaussian_blur_settings"] == [{"probability": 1.0, "radius_min": 0.1, "radius_max": 2.0}]
    assert description["global_transfo2"]["gaussian_blur_settings"] == [{"probability": 0.1, "radius_min": 0.1, "radius_max": 2.0}]
    assert description["local_transfo"]["gaussian_blur_settings"] == [{"probability": 0.5, "radius_min": 0.1, "radius_max": 2.0}]

    for view in ["global_transfo1", "global_transfo2", "local_transfo"]:
        text = description[view]["text"]
        assert "RandomHorizontalFlip(p=0.5)" in text
        assert "ToTensor()" in text
        assert "Normalize" not in text
        assert "ColorJitter" not in text
        assert "RandomGrayscale" not in text
        assert "Solarization" not in text

    assert "RandomResizedCrop(size=(224, 224), scale=(0.14, 1.0), ratio=(0.75, 1.3333), interpolation=bicubic" in description["global_transfo1"]["text"]
    assert "RandomResizedCrop(size=(224, 224), scale=(0.14, 1.0), ratio=(0.75, 1.3333), interpolation=bicubic" in description["global_transfo2"]["text"]
    assert "RandomResizedCrop(size=(96, 96), scale=(0.05, 0.14), ratio=(0.75, 1.3333), interpolation=bicubic" in description["local_transfo"]["text"]


def without_memory_addresses(text):
    """Replace 'object at 0x7f...' by 'object at X', because addresses differ from run to run."""
    return re.sub(r"object at 0x[0-9a-f]+", "object at X", text)


@pytest.mark.parametrize("architecture_folder", ["densenet121", "resnet50", "efficientnet_v2_s"])
def test_transform_text_equals_the_2024_record_except_for_normalize(repo_root, architecture_folder):
    # Each 2024 run saved the printed form of its transforms (`training_transform`).
    # The redo's transforms must print the same, with two known differences:
    #   1. the Normalize line is gone (the redo has no mean/sd normalization);
    #   2. today's torchvision prints ', antialias=True' for RandomResizedCrop. The
    #      2024 version did not print it. For PIL images, which is what the fork's
    #      crops work on, torchvision always antialiases, so the behaviour is the same.
    record_path = repo_root / "provenance" / "dino_runs_2024" / architecture_folder / "training_transform"
    with open(record_path) as record_file:
        record_2024 = json.load(record_file)

    augmentation = build_dino_augmentation(GLOBAL_CROPS_SCALE, LOCAL_CROPS_SCALE, LOCAL_CROPS_NUMBER)
    description = describe_dino_augmentation(augmentation)

    assert record_2024["local_crops_number"] == str(description["local_crops_number"])
    for view in ["global_transfo1", "global_transfo2", "local_transfo"]:
        text_2024 = without_memory_addresses(record_2024[view])
        text_2024_lines = [line for line in text_2024.split("\n") if "Normalize(" not in line]
        text_2024_without_normalize = "\n".join(text_2024_lines)

        text_now = without_memory_addresses(description[view]["text"])
        text_now = text_now.replace(", antialias=True", "")

        assert text_now == text_2024_without_normalize


def test_unreadable_image_raises_and_is_never_replaced(tmp_path):
    not_an_image = tmp_path / "not_an_image.jpg"
    not_an_image.write_bytes(b"this is not an image")

    random_generator = np.random.default_rng(0)
    jpeg_buffer = io.BytesIO()
    Image.fromarray(random_generator.integers(0, 256, size=(64, 64, 3)).astype(np.uint8)).save(jpeg_buffer, format="JPEG")
    cut_short = tmp_path / "cut_short.jpg"
    cut_short.write_bytes(jpeg_buffer.getvalue()[: len(jpeg_buffer.getvalue()) * 6 // 10])

    dataset = PretrainingImageDataset([str(not_an_image), str(cut_short), str(tmp_path / "missing.jpg")], augmentation=transforms.ToTensor())
    for index in range(3):
        with pytest.raises(OSError):
            dataset[index]


def test_refuses_to_open_images_when_truncated_loading_is_switched_on(tmp_path):
    image_path = tmp_path / "image.png"
    save_as_png(image_path, np.zeros((4, 4, 3), dtype=np.uint8))

    ImageFile.LOAD_TRUNCATED_IMAGES = True
    try:
        with pytest.raises(RuntimeError):
            open_image_as_rgb(str(image_path))
    finally:
        ImageFile.LOAD_TRUNCATED_IMAGES = False
