"""
The images DINO pretraining sees.

Why this file exists
--------------------
The fork read images inside `main_dino.py` with three dataset classes, a path
rewrite and a black-image fallback (fork lines 47-156). The redo replaces all of
that with one short dataset that does three things for each image, in this order:

  1. open the file, fully, or raise an error         (stage1/image_files.py)
  2. stretch the whole image to the full 8-bit range  (common/intensity.py)
  3. make the DINO crops with the fork's augmentation (dino_core/dino.py)

Step 3 is the fork's `DataAugmentationDINO`, used as it is.

This file needs the `dino_core` folder on Python's search path, because the
fork's files import each other by bare name. The scripts that use this file
add that folder before importing it.
"""

import torch

from dino import DataAugmentationDINO  # dino_core/dino.py, copied from the fork

from common.intensity import stretch_image_to_full_8bit_range
from stage1.image_files import open_image_as_rgb


def build_dino_augmentation(global_crops_scale, local_crops_scale, local_crops_number):
    """Build the fork's multi-crop augmentation from three named settings.

    Why a function: the settings come from the config as plain lists, and the
    fork's class takes them as given. Nothing else may build or change the
    pretraining transforms.

    The result makes 2 global crops (224 x 224) and `local_crops_number` local
    crops (96 x 96) of one image, each with a random flip and a random blur,
    and no mean/sd normalization.
    """
    return DataAugmentationDINO(
        global_crops_scale=tuple(global_crops_scale),
        local_crops_scale=tuple(local_crops_scale),
        local_crops_number=local_crops_number,
    )


def describe_one_view(composed_transform):
    """Describe one of the augmentation's transform chains for the run records.

    Why: the printed form of the fork's blur step is only a memory address, which
    hides its probability and radius. This adds those values in plain view.
    """
    blur_settings = []
    for step in composed_transform.transforms:
        if type(step).__name__ == "GaussianBlur":
            blur_settings.append({
                "probability": step.prob,
                "radius_min": step.radius_min,
                "radius_max": step.radius_max,
            })
    return {
        "text": repr(composed_transform),
        "gaussian_blur_settings": blur_settings,
    }


def describe_dino_augmentation(augmentation):
    """Return what the augmentation really is, as text and numbers, for the run records."""
    return {
        "global_transfo1": describe_one_view(augmentation.global_transfo1),
        "global_transfo2": describe_one_view(augmentation.global_transfo2),
        "local_transfo": describe_one_view(augmentation.local_transfo),
        "local_crops_number": augmentation.local_crops_number,
        "intensity_step_before_the_crops": "stretch_image_to_full_8bit_range (common/intensity.py)",
    }


class PretrainingImageDataset(torch.utils.data.Dataset):
    """One item per manifest image: its DINO crops.

    An image that cannot be opened raises an error and stops the run. That should
    never happen, because the manifest builder has already opened every image.
    """

    def __init__(self, image_paths, augmentation):
        self.image_paths = list(image_paths)
        self.augmentation = augmentation

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        image = open_image_as_rgb(self.image_paths[index])
        stretched_image = stretch_image_to_full_8bit_range(image)
        crops = self.augmentation(stretched_image)
        # The second value is a placeholder: the fork's training loop expects
        # (images, target) pairs and ignores the target. There are no labels here.
        return crops, 0
