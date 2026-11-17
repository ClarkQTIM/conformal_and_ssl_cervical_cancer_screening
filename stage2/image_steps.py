"""
What happens to one image before it reaches the network. The same in all six arms.

Why this file exists
--------------------
In 2024 the supervised and the DINO arms were fed differently: the loader looked
for "dino_" in the architecture name and, if it found it, swapped the resize
and the intensity step (handoff T1; `gray_zone/loader.py` lines 151-153, 94-95
and 19-52). Here there is one definition, with no name to look at.

The definition is Model 36's (handoff section 4), in this order:

    read the image -> crop to the cervix bounding box -> channels first
    -> resize to 256 x 256 -> rescale to the range 0 to 1 (per image)
    -> training only: random rotation, then random up-down flip

The steps after the crop are the MONAI classes that Model 36's config names,
with Model 36's arguments, written out below as constants. In 2024 they were
built from the config by name (`gray_zone/utils.py` lines 44-51). The numbers
are the ones in every 2024 `params.json`.

Two differences from 2024 in how the image is read, neither of which changes a
pixel for an RGB image (both are tested):
  * 2024 read with `matplotlib.image.imread`, and on any error fell back to PIL
    with truncated files allowed (`gray_zone/loader.py` lines 80-86). The redo
    reads with the same one function as Stage 1, which has no fallback.
  * 2024 turned the whole image into 32-bit numbers and then cropped. The redo
    crops and then converts. The result is the same; the large image is never
    copied as 32-bit numbers.

A bounding box that does not lie inside its image stops the program. In 2024
such a box would have been cut to the image's edge without a word.
"""

import monai
import numpy as np
from monai.transforms import RandFlip, RandRotate, Resize, ScaleIntensity, Transpose

from stage1.image_files import open_image_as_rgb

# Model 36's values (every 2024 `params.json`; `sample_config_file_model_36.json`).
CHANNELS_FIRST_ORDER = [2, 0, 1]
RESIZE_TO = [256, 256]
ROTATION_RANGE_IN_RADIANS = 0.26
ROTATION_PROBABILITY = 0.5
FLIP_SPATIAL_AXIS = 0          # the first image axis is the height, so this is an up-down flip
FLIP_PROBABILITY = 0.5


class BoxOutsideImage(ValueError):
    """A bounding box does not lie inside its image."""


def box_lies_inside_image(width, height, x1, x2, y1, y2):
    """True if the box is not empty and no part of it is outside an image of this width and height."""
    return 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height


def cut_box_to_image(width, height, x1, x2, y1, y2):
    """Return the box cut to the image's right and bottom edge: (x1, x2 or the width, y1, y2 or the height).

    This is what the 2024 loader did without saying so. It cropped with
    `img[y1:y2, x1:x2]` (`gray_zone/loader.py` line 92), and such a slice stops
    at the edge of the array. The redo does it in one place only, when the
    input list is built (`stage2/build_input_list.py`), and only if told to:
    there it is counted and the row is marked. A run never cuts a box.

    Example: an image 640 wide and 480 high, box x 40 to 643, y 30 to 410  ->  x 40 to 640, y 30 to 410.
    """
    return x1, min(x2, width), y1, min(y2, height)


def crop_to_box(image, x1, x2, y1, y2):
    """Return the part of an RGB image inside its bounding box: height x width x 3, 32-bit numbers from 0 to 255.

    Stops if the box does not lie inside the image. `stage2/build_input_list.py` checks
    every box with the same test before any run, so a run should never get here with a bad box.
    """
    width, height = image.size
    if not box_lies_inside_image(width, height, x1, x2, y1, y2):
        raise BoxOutsideImage(
            f"a bounding box (x {x1} to {x2}, y {y1} to {y2}) does not lie inside its image ({width} wide, {height} high)"
        )
    pixels = np.asarray(image)
    # gray_zone/loader.py line 92: img[int(idx_data['y1']): int(idx_data['y2']), int(idx_data['x1']): int(idx_data['x2']), :]
    cropped = pixels[y1:y2, x1:x2, :]
    return cropped.astype("float32")


def read_image_and_crop_to_box(image_path, x1, x2, y1, y2):
    """Read an image and return the part inside its bounding box."""
    return crop_to_box(open_image_as_rgb(image_path), x1, x2, y1, y2)


def build_fixed_steps():
    """The three steps every image goes through, for training, validation and prediction alike."""
    return [
        Transpose(indices=CHANNELS_FIRST_ORDER),
        Resize(spatial_size=RESIZE_TO),
        ScaleIntensity(),
    ]


def build_random_rotation():
    return RandRotate(range_x=ROTATION_RANGE_IN_RADIANS, prob=ROTATION_PROBABILITY, keep_size=True)


def build_random_flip():
    return RandFlip(spatial_axis=FLIP_SPATIAL_AXIS, prob=FLIP_PROBABILITY)


def apply_steps(image, steps):
    """Apply a list of steps to an image, one after the other."""
    for step in steps:
        image = step(image)
    return image


def describe_image_steps():
    """Describe the steps as they were actually built, for the run records.

    The values are read back from the built objects, so that the record shows what the
    library uses for the settings Model 36's config leaves at their defaults.
    """
    transpose, resize, scale = build_fixed_steps()
    rotation = build_random_rotation()
    flip = build_random_flip()
    return {
        "monai_version": monai.__version__,
        "reader": "PIL, converted to RGB, no fallback (stage1/image_files.py open_image_as_rgb)",
        "crop": "to the bounding box columns x1, x2, y1, y2, before anything else",
        "fixed_steps": [
            {"class": "Transpose", "indices": list(transpose.indices)},
            {"class": "Resize", "spatial_size": list(resize.spatial_size), "mode": str(resize.mode),
             "align_corners": resize.align_corners, "anti_aliasing": resize.anti_aliasing},
            {"class": "ScaleIntensity", "minv": scale.minv, "maxv": scale.maxv, "factor": scale.factor,
             "channel_wise": scale.channel_wise},
        ],
        "random_steps_for_training_only": [
            {"class": "RandRotate", "range_x": [float(value) for value in rotation.range_x], "prob": rotation.prob,
             "keep_size": rotation.keep_size, "mode": str(rotation.mode), "padding_mode": str(rotation.padding_mode),
             "align_corners": rotation.align_corners},
            {"class": "RandFlip", "spatial_axis": flip.flipper.spatial_axis, "prob": flip.prob},
        ],
    }
