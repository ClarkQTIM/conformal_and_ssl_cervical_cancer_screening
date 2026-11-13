"""
Tests of the intensity step (common/intensity.py).

Every expected value below can be checked by hand or against MONAI.
"""

import numpy as np
from monai.transforms import ScaleIntensity
from PIL import Image

from common.intensity import scale_intensity_min_max, stretch_image_to_full_8bit_range


def test_small_array_by_hand():
    # smallest 0, largest 20, so each value is divided by 20
    array = np.array([[0, 5], [10, 20]])
    expected = np.array([[0.0, 0.25], [0.5, 1.0]], dtype=np.float32)
    np.testing.assert_allclose(scale_intensity_min_max(array), expected, atol=1e-7)


def test_minimum_is_shared_by_all_channels():
    # One pixel, three channels: 10, 60, 110. Smallest 10, largest 110, range 100.
    # If each channel were scaled on its own the answer would be different.
    array = np.array([[[10, 60, 110]]])
    expected = np.array([[[0.0, 0.5, 1.0]]], dtype=np.float32)
    np.testing.assert_allclose(scale_intensity_min_max(array), expected, atol=1e-7)


def test_equal_to_monai_scale_intensity():
    random_generator = np.random.default_rng(0)
    example_arrays = [
        np.array([[0, 5], [10, 20]]),
        random_generator.integers(0, 256, size=(3, 32, 32)).astype(np.uint8),
        random_generator.integers(10, 241, size=(3, 64, 48)).astype(np.uint8),
        random_generator.normal(100.0, 30.0, size=(3, 16, 16)),
        np.full((3, 8, 8), 37),  # a constant image
        np.zeros((3, 8, 8)),  # a constant image of zeros
    ]
    monai_scale_intensity = ScaleIntensity()
    for array in example_arrays:
        ours = scale_intensity_min_max(array)
        monai_result = np.asarray(monai_scale_intensity(array))
        np.testing.assert_allclose(ours, monai_result, atol=1e-6)


def test_constant_image_gives_zeros_and_does_not_divide_by_zero():
    constant_array = np.full((3, 4, 4), 200, dtype=np.uint8)
    with np.errstate(all="raise"):  # any division by zero would raise here
        result = scale_intensity_min_max(constant_array)
    assert result.dtype == np.float32
    assert np.array_equal(result, np.zeros((3, 4, 4), dtype=np.float32))


def test_stretch_maps_darkest_to_0_and_brightest_to_255():
    # Values 10, 100 and 240. Range 230.
    #   10  -> 0
    #   100 -> (100 - 10) / 230 * 255 = 99.78..., which rounds to 100
    #   240 -> 255
    pixel_values = np.array([[[10, 100, 240], [240, 240, 10]]], dtype=np.uint8)
    stretched = np.asarray(stretch_image_to_full_8bit_range(Image.fromarray(pixel_values)))
    expected = np.array([[[0, 100, 255], [255, 255, 0]]], dtype=np.uint8)
    assert np.array_equal(stretched, expected)


def test_stretch_leaves_a_full_range_image_unchanged():
    random_generator = np.random.default_rng(1)
    pixel_values = random_generator.integers(0, 256, size=(20, 30, 3)).astype(np.uint8)
    pixel_values[0, 0, 0] = 0
    pixel_values[0, 0, 1] = 255

    # the shortcut inside the function
    stretched = np.asarray(stretch_image_to_full_8bit_range(Image.fromarray(pixel_values)))
    assert np.array_equal(stretched, pixel_values)

    # the full arithmetic, written out here, gives the same pixels
    full_arithmetic = np.round(scale_intensity_min_max(pixel_values) * 255.0).astype(np.uint8)
    assert np.array_equal(full_arithmetic, pixel_values)


def test_stretch_of_constant_image_is_black():
    pixel_values = np.full((5, 5, 3), 128, dtype=np.uint8)
    stretched = np.asarray(stretch_image_to_full_8bit_range(Image.fromarray(pixel_values)))
    assert np.array_equal(stretched, np.zeros((5, 5, 3), dtype=np.uint8))


def test_stretch_never_merges_two_grey_levels():
    # For every possible darkest and brightest value of an 8-bit image, and every
    # grey level in between: the stretched levels stay distinct, the ends land on
    # 0 and 255, and rounding moves a value by at most half a grey level.
    for darkest in range(0, 255):
        for brightest in range(darkest + 1, 256):
            grey_levels = np.arange(darkest, brightest + 1, dtype=np.uint8)
            one_row_image = np.stack([grey_levels, grey_levels, grey_levels], axis=1)[np.newaxis, :, :]
            stretched = np.asarray(stretch_image_to_full_8bit_range(Image.fromarray(one_row_image)))[0, :, 0]

            assert stretched[0] == 0
            assert stretched[-1] == 255
            assert len(np.unique(stretched)) == len(grey_levels)

            exact = (grey_levels.astype(np.float64) - darkest) * 255.0 / (brightest - darkest)
            assert np.abs(stretched - exact).max() <= 0.5 + 1e-4


def test_stretch_refuses_images_that_are_not_rgb():
    grey_image = Image.fromarray(np.zeros((4, 4), dtype=np.uint8))
    try:
        stretch_image_to_full_8bit_range(grey_image)
    except ValueError:
        return
    raise AssertionError("a non-RGB image should have been refused")
