"""
The one intensity step of the whole study.

Why this file exists
--------------------
In 2024 the pretraining, the supervised fine-tuning and the SSL fine-tuning each
prepared pixel values in a different way (audit findings T1 and T2). The redo uses
a single definition everywhere, taken from Model 36: rescale each image so that
its darkest value becomes 0 and its brightest value becomes 1. No mean and no
standard deviation are used anywhere.

The arithmetic is written once, in `scale_intensity_min_max`.

  Stage 1 (DINO pretraining) calls `stretch_image_to_full_8bit_range`,
  which uses `scale_intensity_min_max` and writes the result back to 8 bits.

  Stage 2 (fine-tuning) will call `scale_intensity_min_max` directly.
"""

import numpy as np
from PIL import Image


def scale_intensity_min_max(array):
    """Rescale an array so that its smallest value becomes 0 and its largest becomes 1.

    Why: this is Model 36's `ScaleIntensity` step with MONAI's default settings.
    The minimum and the maximum are taken over the whole array, all colour
    channels together, so the channels keep their relation to each other.

    A constant array (every value the same) has no range to stretch. MONAI returns
    all zeros for it, and so does this function. It never divides by zero.

    Returns a new float32 array with the same shape as the input.
    """
    array_as_float = np.asarray(array).astype(np.float32)
    smallest_value = array_as_float.min()
    largest_value = array_as_float.max()

    if smallest_value == largest_value:
        return np.zeros_like(array_as_float)

    return (array_as_float - smallest_value) / (largest_value - smallest_value)


def stretch_image_to_full_8bit_range(image):
    """Apply the min-max step to a whole RGB image and return an 8-bit RGB image.

    Why 8 bits: the DINO augmentations copied from the 2024 fork (crop, resize,
    flip, blur) work on ordinary 8-bit images. To leave that code unchanged, the
    whole image is rescaled first and written back as whole numbers from 0 to 255:
    the darkest value becomes 0 and the brightest becomes 255. The fork's
    `ToTensor` then divides by 255, so the network receives the min-max scaled
    image, with values in [0, 1]. Chris chose this ("option A") on 2026-11-12.

    Why the whole image, before any crop: the scale is then set once per image,
    and every crop of that image shares it. That is how fine-tuning sees an image.

    Three cases:
      * The image already contains a 0 and a 255. The arithmetic would return
        every pixel unchanged, so the image is returned as it is. The tests check
        that this shortcut and the full arithmetic give the same pixels.
      * The image is constant. It becomes all zeros (black), as in MONAI.
      * Otherwise each value v becomes round((v - darkest) / (brightest - darkest) * 255).
    """
    if image.mode != "RGB":
        raise ValueError(f"expected an RGB image, but the image mode is {image.mode!r}")

    pixel_values = np.asarray(image)
    darkest_value = int(pixel_values.min())
    brightest_value = int(pixel_values.max())

    if darkest_value == 0 and brightest_value == 255:
        return image

    scaled_between_0_and_1 = scale_intensity_min_max(pixel_values)
    stretched_pixel_values = np.round(scaled_between_0_and_1 * 255.0).astype(np.uint8)
    return Image.fromarray(stretched_pixel_values)
