"""
Tests that everything random in a fine-tuning run comes from the run's seed (stage2/seeding.py,
stage2/finetune_dataset.py).

The main points: the same seed gives the same numbers; every purpose, every epoch and every image
gets numbers of its own; and nothing depends on how many workers load the data. The last tests are
about the dataset itself: an image that cannot be used stops the run, and validation images have
no random step.
"""

import random

import numpy as np
import pytest
import torch

from made_up_stage2_inputs import write_made_up_images_and_input_list
from stage2.finetune_dataset import FineTuningDataset, ImageCouldNotBeUsed
from stage2.seeding import (
    PURPOSE_DROPOUT_DURING_TRAINING,
    PURPOSE_FLIP_OF_ONE_IMAGE,
    PURPOSE_HEAD_STARTING_VALUES,
    PURPOSE_ORDER_OF_TRAINING_IMAGES,
    PURPOSE_ROTATION_OF_ONE_IMAGE,
    describe_repeatability_switches,
    generator_for_the_order_of_training_images,
    random_state_for_one_image,
    seed_sequence_for,
    seed_torch_python_and_numpy,
    switch_on_repeatable_computation,
    whole_number_for,
)

ALL_PURPOSES = [
    PURPOSE_HEAD_STARTING_VALUES,
    PURPOSE_ORDER_OF_TRAINING_IMAGES,
    PURPOSE_DROPOUT_DURING_TRAINING,
    PURPOSE_ROTATION_OF_ONE_IMAGE,
    PURPOSE_FLIP_OF_ONE_IMAGE,
]


@pytest.fixture
def torch_switches_restored_afterwards():
    """A test that flips torch's global switches puts them back, so that later tests are not affected."""
    before = (torch.are_deterministic_algorithms_enabled(), torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
    yield
    torch.use_deterministic_algorithms(before[0])
    torch.backends.cudnn.deterministic = before[1]
    torch.backends.cudnn.benchmark = before[2]


# --------------------------------------------------------------------------- the numbers derived from a seed

def test_purposes_are_different_numbers_and_none_is_zero():
    assert len(set(ALL_PURPOSES)) == len(ALL_PURPOSES)
    assert 0 not in ALL_PURPOSES


def test_the_same_seed_and_purpose_always_give_the_same_number():
    assert whole_number_for(3, PURPOSE_HEAD_STARTING_VALUES) == whole_number_for(3, PURPOSE_HEAD_STARTING_VALUES)
    assert 0 <= whole_number_for(3, PURPOSE_HEAD_STARTING_VALUES) < 2 ** 32


def test_every_seed_and_purpose_of_the_plan_gets_a_number_of_its_own():
    """Seeds 0 to 4, and the three purposes that seed a whole generator: 15 different numbers."""
    numbers = [
        whole_number_for(seed, purpose)
        for seed in range(5)
        for purpose in [PURPOSE_HEAD_STARTING_VALUES, PURPOSE_ORDER_OF_TRAINING_IMAGES, PURPOSE_DROPOUT_DURING_TRAINING]
    ]
    assert len(set(numbers)) == 15
    assert 0 not in numbers and not set(numbers) & set(range(5))     # and none of them is a plain seed


def test_why_a_stream_is_always_described_by_four_numbers():
    """NumPy pads a short list with zeros, so [3, 4] and [3, 4, 0, 0] are one and the same stream.
    The code therefore always passes four numbers, and no purpose is zero."""
    assert np.random.SeedSequence([3, 4]).generate_state(4).tolist() == np.random.SeedSequence([3, 4, 0, 0]).generate_state(4).tolist()
    assert len(seed_sequence_for(3, PURPOSE_ROTATION_OF_ONE_IMAGE, 0, 0).entropy) == 4


def test_each_image_epoch_step_and_seed_gets_draws_of_its_own():
    def draws(run_seed, purpose, epoch, image_position):
        return random_state_for_one_image(run_seed, purpose, epoch, image_position).rand(4).tolist()

    reference = draws(0, PURPOSE_ROTATION_OF_ONE_IMAGE, 1, 7)
    assert draws(0, PURPOSE_ROTATION_OF_ONE_IMAGE, 1, 7) == reference          # the same again
    assert draws(1, PURPOSE_ROTATION_OF_ONE_IMAGE, 1, 7) != reference          # another seed
    assert draws(0, PURPOSE_FLIP_OF_ONE_IMAGE, 1, 7) != reference              # the other step
    assert draws(0, PURPOSE_ROTATION_OF_ONE_IMAGE, 2, 7) != reference          # another epoch
    assert draws(0, PURPOSE_ROTATION_OF_ONE_IMAGE, 1, 8) != reference          # another image
    assert draws(0, PURPOSE_ROTATION_OF_ONE_IMAGE, 7, 1) != reference          # epoch and image swapped


def test_seeding_fixes_torch_python_and_numpy():
    number = seed_torch_python_and_numpy(2, PURPOSE_DROPOUT_DURING_TRAINING)
    first = (torch.rand(3).tolist(), random.random(), np.random.rand(3).tolist())
    assert seed_torch_python_and_numpy(2, PURPOSE_DROPOUT_DURING_TRAINING) == number
    second = (torch.rand(3).tolist(), random.random(), np.random.rand(3).tolist())
    seed_torch_python_and_numpy(2, PURPOSE_HEAD_STARTING_VALUES)
    third = (torch.rand(3).tolist(), random.random(), np.random.rand(3).tolist())

    assert first == second
    assert first[0] != third[0] and first[1] != third[1] and first[2] != third[2]


def test_repeatable_computation_is_switched_on_and_read_back(torch_switches_restored_afterwards):
    switch_on_repeatable_computation()
    assert describe_repeatability_switches() == {
        "torch_deterministic_algorithms": True,
        "cudnn_deterministic": True,
        "cudnn_benchmark": False,
    }


# --------------------------------------------------------------------------- the order of the training images

def order_of_images_in_two_epochs(dataset, run_seed, num_workers):
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=4, shuffle=True, num_workers=num_workers,
        generator=generator_for_the_order_of_training_images(run_seed))
    orders = []
    for epoch in [1, 2]:
        dataset.set_epoch(epoch)
        orders.append([int(position) for batch in loader for position in batch[2]])
    return orders


def images_of_two_epochs(dataset, run_seed, num_workers):
    """Every training image of two epochs, keyed by (epoch, position), as the loader delivers them."""
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=4, shuffle=True, num_workers=num_workers,
        generator=generator_for_the_order_of_training_images(run_seed))
    images = {}
    for epoch in [1, 2]:
        dataset.set_epoch(epoch)
        for batch in loader:
            for image, position in zip(batch[0], batch[2]):
                images[(epoch, int(position))] = image.clone()
    return images


@pytest.fixture
def ten_training_rows(tmp_path):
    _input_list_csv, _sha256, rows = write_made_up_images_and_input_list(str(tmp_path), {"train": 10})
    return rows


def test_order_of_training_images_comes_from_the_seed(ten_training_rows):
    dataset = FineTuningDataset(ten_training_rows, with_random_steps=True, run_seed=0)
    first_epoch, second_epoch = order_of_images_in_two_epochs(dataset, run_seed=0, num_workers=0)

    assert sorted(first_epoch) == list(range(10))                 # every image once per epoch
    assert sorted(second_epoch) == list(range(10))
    assert first_epoch != list(range(10))                         # shuffled
    assert first_epoch != second_epoch                            # and shuffled anew in the next epoch
    assert order_of_images_in_two_epochs(dataset, run_seed=0, num_workers=0) == [first_epoch, second_epoch]
    assert order_of_images_in_two_epochs(dataset, run_seed=0, num_workers=2) == [first_epoch, second_epoch]
    assert order_of_images_in_two_epochs(dataset, run_seed=1, num_workers=0) != [first_epoch, second_epoch]


def test_training_images_do_not_depend_on_the_number_of_workers(ten_training_rows):
    """The same seed gives the same rotated and flipped images, whether the main process or two workers load them."""
    without_workers = images_of_two_epochs(
        FineTuningDataset(ten_training_rows, with_random_steps=True, run_seed=0), run_seed=0, num_workers=0)
    with_two_workers = images_of_two_epochs(
        FineTuningDataset(ten_training_rows, with_random_steps=True, run_seed=0), run_seed=0, num_workers=2)
    assert len(without_workers) == 20          # 10 images in each of 2 epochs
    assert with_two_workers.keys() == without_workers.keys()
    assert all(torch.equal(with_two_workers[key], without_workers[key]) for key in without_workers)


def test_rotation_and_flip_differ_between_epochs_images_and_seeds(ten_training_rows):
    """In 2024 every epoch repeated the same draws, and all workers drew alike (code review, F4)."""
    images = images_of_two_epochs(
        FineTuningDataset(ten_training_rows, with_random_steps=True, run_seed=0), run_seed=0, num_workers=2)
    images_of_another_seed = images_of_two_epochs(
        FineTuningDataset(ten_training_rows, with_random_steps=True, run_seed=1), run_seed=1, num_workers=2)
    plain = FineTuningDataset(ten_training_rows, with_random_steps=False, run_seed=0)

    changed_in_epoch_1 = [not torch.equal(images[(1, position)], plain[position][0]) for position in range(10)]
    changed_in_epoch_2 = [not torch.equal(images[(2, position)], plain[position][0]) for position in range(10)]
    differs_between_epochs = [not torch.equal(images[(1, position)], images[(2, position)]) for position in range(10)]
    differs_between_seeds = [not torch.equal(images[(1, position)], images_of_another_seed[(1, position)]) for position in range(10)]

    # Rotation and flip each happen with probability 0.5, so about three images in four are changed.
    assert 4 <= sum(changed_in_epoch_1) <= 10 and 4 <= sum(changed_in_epoch_2) <= 10
    assert sum(differs_between_epochs) >= 4        # an epoch does not repeat the one before
    assert sum(differs_between_seeds) >= 4         # and another seed gives other draws


def test_training_images_cannot_be_asked_for_before_the_epoch_is_known(ten_training_rows):
    dataset = FineTuningDataset(ten_training_rows, with_random_steps=True, run_seed=0)
    with pytest.raises(RuntimeError, match="set_epoch"):
        dataset[0]


def test_an_image_that_cannot_be_used_stops_the_run_without_naming_the_file(ten_training_rows, tmp_path):
    cut_short = tmp_path / "cut_short_madeup.jpg"
    whole_file = open(ten_training_rows[3]["image_path"], "rb").read()
    cut_short.write_bytes(whole_file[: len(whole_file) // 2])
    rows = [dict(row) for row in ten_training_rows]
    rows[3]["image_path"] = str(cut_short)        # this file can no longer be read in full
    rows[5]["x2"] = 5000                          # this box no longer lies inside its image

    dataset = FineTuningDataset(rows, with_random_steps=False, run_seed=0)
    dataset[2]                                    # the rows around them are served as usual
    with pytest.raises(ImageCouldNotBeUsed, match="position 3 .* could not be used: OSError") as error:
        dataset[3]
    assert "madeup" not in str(error.value) and ".jpg" not in str(error.value)
    assert error.value.__cause__ is None and error.value.__suppress_context__      # the original message is not shown either
    with pytest.raises(ImageCouldNotBeUsed, match="position 5 .* could not be used: BoxOutsideImage"):
        dataset[5]


def test_validation_images_have_no_random_step(ten_training_rows):
    first = FineTuningDataset(ten_training_rows, with_random_steps=False, run_seed=0)
    second = FineTuningDataset(ten_training_rows, with_random_steps=False, run_seed=99)
    assert all(torch.equal(first[position][0], second[position][0]) for position in range(10))
    assert [first[position][1] for position in range(10)] == [0, 1, 2, 0, 1, 2, 0, 1, 2, 0]
    assert [first[position][2] for position in range(10)] == list(range(10))
