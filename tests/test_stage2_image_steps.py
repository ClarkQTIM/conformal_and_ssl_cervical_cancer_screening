"""
Tests of what happens to one image before it reaches the network (stage2/image_steps.py).

The main points: the steps and their numbers are those of the 2024 `params.json` files;
a validation image comes out exactly as the 2024 code made it for its supervised arms; and each
step does what its name says, shown on made-up images whose results can be worked out by hand.
"""

import json

import monai.transforms
import numpy as np
import pytest
import torch
from PIL import Image

from made_up_stage2_inputs import save_made_up_jpeg
from stage2 import image_steps
from stage2.finetune_dataset import FineTuningDataset
from stage2.image_steps import (
    BoxOutsideImage,
    apply_steps,
    box_lies_inside_image,
    build_fixed_steps,
    build_random_flip,
    build_random_rotation,
    crop_to_box,
    describe_image_steps,
    read_image_and_crop_to_box,
)

RUNS_OF_2024 = ["RN50", "EffNetV2S", "DINO_DN121", "DINO_RN50", "DINO_EffNetV2S"]


def params_of_2024(repo_root, run_name):
    path = repo_root / "provenance" / "gray_zone_20261112" / "runs_2024" / run_name / "params.json"
    with open(path) as params_file:
        return json.load(params_file)


# --------------------------------------------------------------------------- the settings are those of 2024

@pytest.mark.parametrize("run_name", RUNS_OF_2024)
def test_steps_and_their_numbers_are_those_of_the_2024_runs(repo_root, run_name):
    params = params_of_2024(repo_root, run_name)

    # The 2024 order. CenterSpatialCrop was removed by the 2024 loader whenever the table had bounding
    # boxes (gray_zone/loader.py lines 96-102), and ToTensor only changes the container, not the numbers.
    assert list(params["train_transforms"].keys()) == [
        "Transpose", "CenterSpatialCrop", "Resize", "ScaleIntensity", "RandRotate", "RandFlip", "ToTensor"]
    assert list(params["val_transforms"].keys()) == [
        "Transpose", "CenterSpatialCrop", "Resize", "ScaleIntensity", "ToTensor"]

    assert params["train_transforms"]["Transpose"] == {"indices": image_steps.CHANNELS_FIRST_ORDER}
    assert params["train_transforms"]["Resize"] == {"spatial_size": image_steps.RESIZE_TO}
    assert params["train_transforms"]["ScaleIntensity"] == {}
    assert params["train_transforms"]["RandRotate"] == {
        "range_x": image_steps.ROTATION_RANGE_IN_RADIANS, "prob": image_steps.ROTATION_PROBABILITY, "keep_size": True}
    assert params["train_transforms"]["RandFlip"] == {
        "spatial_axis": image_steps.FLIP_SPATIAL_AXIS, "prob": image_steps.FLIP_PROBABILITY}
    for name in ["Transpose", "Resize", "ScaleIntensity"]:
        assert params["val_transforms"][name] == params["train_transforms"][name]


def test_steps_as_built_are_described_in_the_2024_order():
    description = describe_image_steps()
    assert [step["class"] for step in description["fixed_steps"]] == ["Transpose", "Resize", "ScaleIntensity"]
    assert [step["class"] for step in description["random_steps_for_training_only"]] == ["RandRotate", "RandFlip"]
    # What the library fills in for the settings the 2024 config left open:
    assert description["fixed_steps"][1]["mode"] == "area"
    assert description["fixed_steps"][2]["channel_wise"] is False
    assert description["fixed_steps"][2]["minv"] == 0.0 and description["fixed_steps"][2]["maxv"] == 1.0


def test_a_validation_image_is_exactly_what_the_2024_code_made(repo_root, tmp_path):
    """Read, crop and transform one image the 2024 way, and compare with the redo, number for number.

    The 2024 way (gray_zone/loader.py lines 81 and 92, gray_zone/utils.py lines 44-51):
    matplotlib reads the file, the array is sliced to the box, and the transforms named in
    `params.json` are built by name and applied, without CenterSpatialCrop.

    This is what an architecture without "dino_" in its name got in 2024, that is, the supervised
    arms. For the DINO arms the 2024 loader then swapped two of the steps (handoff T1); the redo
    gives every arm the steps tested here.
    """
    mpimg = pytest.importorskip("matplotlib.image")
    image_path = save_made_up_jpeg(tmp_path / "made_up.jpg", width=900, height=700, seed=1)
    x1, x2, y1, y2 = 120, 760, 60, 610

    img = mpimg.imread(image_path).astype('float32')
    img = img[int(y1): int(y2), int(x1): int(x2), :]
    transforms_of_2024 = monai.transforms.Compose([
        getattr(monai.transforms, name)(**arguments)
        for name, arguments in params_of_2024(repo_root, "DINO_DN121")["val_transforms"].items()
        if name != "CenterSpatialCrop"
    ])
    image_of_2024 = torch.as_tensor(transforms_of_2024(img))

    row = {"image_path": image_path, "label": 1, "x1": x1, "x2": x2, "y1": y1, "y2": y2}
    image_of_the_redo, label, position = FineTuningDataset([row], with_random_steps=False, run_seed=0)[0]

    assert image_of_the_redo.shape == (3, 256, 256)
    assert torch.equal(image_of_the_redo, image_of_2024)
    assert (label, position) == (1, 0)


def test_the_reader_gives_the_pixels_of_the_2024_reader(tmp_path):
    mpimg = pytest.importorskip("matplotlib.image")
    image_path = save_made_up_jpeg(tmp_path / "made_up.jpg", width=640, height=480, seed=2)
    pixels_of_2024 = mpimg.imread(image_path).astype('float32')
    cropped_by_the_redo = read_image_and_crop_to_box(image_path, 0, 640, 0, 480)
    assert cropped_by_the_redo.dtype == np.float32
    assert np.array_equal(cropped_by_the_redo, pixels_of_2024)


# --------------------------------------------------------------------------- the crop

def test_box_lies_inside_image():
    # an image 100 wide and 80 high
    assert box_lies_inside_image(100, 80, 0, 100, 0, 80)            # the whole image
    assert box_lies_inside_image(100, 80, 10, 20, 30, 40)
    assert not box_lies_inside_image(100, 80, 10, 101, 30, 40)      # one pixel past the right edge
    assert not box_lies_inside_image(100, 80, 10, 20, 30, 81)       # one pixel past the bottom edge
    assert not box_lies_inside_image(100, 80, -1, 20, 30, 40)       # starts left of the image
    assert not box_lies_inside_image(100, 80, 20, 20, 30, 40)       # empty: x1 equals x2
    assert not box_lies_inside_image(100, 80, 30, 20, 30, 40)       # x1 after x2


def test_crop_takes_rows_y1_to_y2_and_columns_x1_to_x2():
    """An image 8 wide and 6 high whose red value says where a pixel is: 10 * row + column."""
    pixels = np.zeros((6, 8, 3), dtype="uint8")
    for row in range(6):
        for column in range(8):
            pixels[row, column, 0] = 10 * row + column
    cropped = crop_to_box(Image.fromarray(pixels), x1=2, x2=5, y1=1, y2=4)

    assert cropped.shape == (3, 3, 3)          # rows 1-3, columns 2-4, three colours
    assert cropped.dtype == np.float32
    assert cropped[:, :, 0].tolist() == [[12, 13, 14], [22, 23, 24], [32, 33, 34]]


def test_a_box_outside_its_image_stops_the_program():
    image = Image.fromarray(np.zeros((6, 8, 3), dtype="uint8"))
    with pytest.raises(BoxOutsideImage):
        crop_to_box(image, x1=2, x2=9, y1=1, y2=4)     # the image is only 8 wide
    with pytest.raises(BoxOutsideImage):
        crop_to_box(image, x1=2, x2=5, y1=1, y2=7)     # the image is only 6 high


# --------------------------------------------------------------------------- resize and rescale, by hand

def test_resize_averages_and_rescale_stretches_to_0_and_1():
    """A 512 x 512 crop, so the resize to 256 x 256 is the mean of each 2 x 2 block.

    Top half 50, bottom half 250, and the block in the top left corner is [[10, 30], [50, 70]], mean 40.
    After the resize: 40 in the corner, 50 in the rest of the top half, 250 below.
    After the rescale (darkest 40 becomes 0, brightest 250 becomes 1): 0, then 10/210, then 1.
    """
    crop = np.full((512, 512, 3), 50, dtype="float32")
    crop[256:, :, :] = 250
    crop[0, 0, :], crop[0, 1, :], crop[1, 0, :], crop[1, 1, :] = 10, 30, 50, 70

    image = torch.as_tensor(apply_steps(crop, build_fixed_steps()))

    assert image.shape == (3, 256, 256)                       # colours first
    assert image[:, 0, 0].tolist() == pytest.approx([0.0, 0.0, 0.0])
    assert image[:, 0, 1].tolist() == pytest.approx([10 / 210] * 3)
    assert image[:, 127, 255].tolist() == pytest.approx([10 / 210] * 3)
    assert image[:, 128, 0].tolist() == pytest.approx([1.0, 1.0, 1.0])
    assert float(image.min()) == 0.0 and float(image.max()) == 1.0


def test_rescale_uses_one_range_for_the_whole_image_not_one_per_colour():
    """Red 100 everywhere, green 200, blue 0. One range for the whole image gives 0.5, 1 and 0.
    A range per colour would turn each constant colour into 0."""
    crop = np.zeros((256, 256, 3), dtype="float32")
    crop[:, :, 0], crop[:, :, 1], crop[:, :, 2] = 100, 200, 0

    image = torch.as_tensor(apply_steps(crop, build_fixed_steps()))

    assert float(image[0].min()) == pytest.approx(0.5) and float(image[0].max()) == pytest.approx(0.5)
    assert float(image[1].min()) == pytest.approx(1.0)
    assert float(image[2].max()) == pytest.approx(0.0)


def test_resize_does_not_keep_the_shape_of_the_box():
    """A crop twice as wide as high (512 high, 1024 wide) is squeezed to 256 x 256: left half 0, right half 1."""
    crop = np.zeros((512, 1024, 3), dtype="float32")
    crop[:, 512:, :] = 255

    image = torch.as_tensor(apply_steps(crop, build_fixed_steps()))

    assert image.shape == (3, 256, 256)
    assert float(image[:, :, :128].max()) == 0.0
    assert float(image[:, :, 128:].min()) == 1.0


# --------------------------------------------------------------------------- the two random steps

def image_with_a_bright_top_row():
    image = torch.zeros(3, 256, 256)
    image[:, 0, :] = 1.0
    image[:, :, 0] = 0.5        # and a grey left column, to tell an up-down flip from a left-right one
    return image


def test_the_random_flip_is_either_nothing_or_an_up_down_flip():
    image = image_with_a_bright_top_row()
    flipped_up_down = torch.flip(image, dims=[1])
    outcomes = []
    for seed in range(40):
        flip = build_random_flip()
        flip.set_random_state(state=np.random.RandomState(seed))
        result = torch.as_tensor(flip(image))
        if torch.equal(result, image):
            outcomes.append("unchanged")
        elif torch.equal(result, flipped_up_down):
            outcomes.append("flipped up-down")
        else:
            outcomes.append("something else")
    assert "something else" not in outcomes
    # probability 0.5: with 40 draws, far from all or none
    assert 10 <= outcomes.count("flipped up-down") <= 30


def test_the_random_rotation_keeps_the_size_and_stays_within_its_range():
    image = image_with_a_bright_top_row()
    rotated = 0
    for seed in range(40):
        rotation = build_random_rotation()
        rotation.set_random_state(state=np.random.RandomState(seed))
        result = torch.as_tensor(rotation(image))
        assert result.shape == (3, 256, 256)
        assert float(result.min()) >= 0.0 and float(result.max()) <= 1.0
        if not torch.equal(result, image):
            rotated += 1
            assert abs(rotation.x) <= image_steps.ROTATION_RANGE_IN_RADIANS    # the angle that was drawn, in radians
    assert 10 <= rotated <= 30      # probability 0.5
