"""
Everything random in a fine-tuning run comes from the run's seed. This file says how.

Why this file exists
--------------------
In 2024 the "seed" of a run set NumPy's random numbers and nothing else
(`gray_zone/records.py`; code review, finding F3). The starting values of the
head, the order of the images and the dropout masks were different in every
run, so no run could be repeated. Chris decided on 2026-11-13: seed everything.

What is random in a run, and where its numbers come from
--------------------------------------------------------
    the head's starting values            torch, seeded for this purpose before the network is built
    the order of the training images      a generator of its own, handed to the data loader
    dropout masks during training         torch, seeded for this purpose just before the first epoch
    the rotation of one training image    a generator made for that image in that epoch
    the up-down flip of one image         likewise

Each purpose gets its own stream of random numbers, derived from the run's
seed and the purpose's number below. So a run with seed 3 does not use "3" for
everything, which would replay one stream in several places.

A consequence worth knowing: for a given seed, the two arms of an architecture
get the same head, the same order of images, the same rotations and flips and
the same dropout masks. They differ in the backbone's starting weights only.

Why every stream is described by four numbers
---------------------------------------------
NumPy treats a short list of numbers as if it were padded with zeros: [3, 4]
and [3, 4, 0, 0] give the same stream. Always passing four numbers, with a
purpose that is never zero, rules out two different uses getting one stream.
"""

import random

import numpy as np
import torch

# The purposes. The numbers are part of the recipe: changing one changes every run.
PURPOSE_HEAD_STARTING_VALUES = 1
PURPOSE_ORDER_OF_TRAINING_IMAGES = 2
PURPOSE_DROPOUT_DURING_TRAINING = 3
PURPOSE_ROTATION_OF_ONE_IMAGE = 4
PURPOSE_FLIP_OF_ONE_IMAGE = 5


def seed_sequence_for(run_seed, purpose, epoch, image_position):
    """The starting point of one stream of random numbers.

    `epoch` and `image_position` are 0 for the purposes that do not concern a single image.
    """
    return np.random.SeedSequence([run_seed, purpose, epoch, image_position])


def whole_number_for(run_seed, purpose):
    """One whole number (below 2**32) derived from the run's seed and a purpose, to seed torch with."""
    return int(seed_sequence_for(run_seed, purpose, 0, 0).generate_state(1)[0])


def seed_torch_python_and_numpy(run_seed, purpose):
    """Seed torch (CPU and every GPU), Python's `random` and NumPy's global generator. Returns the number used.

    The code of this repo draws from torch only. Python's and NumPy's global
    generators are seeded as well so that a library that uses them cannot
    bring in numbers that differ from run to run.
    """
    number = whole_number_for(run_seed, purpose)
    random.seed(number)
    np.random.seed(number)
    torch.manual_seed(number)
    return number


def generator_for_the_order_of_training_images(run_seed):
    """The generator the training data loader shuffles with. It lives in the main process, not in the workers."""
    generator = torch.Generator()
    generator.manual_seed(whole_number_for(run_seed, PURPOSE_ORDER_OF_TRAINING_IMAGES))
    return generator


def random_state_for_one_image(run_seed, purpose, epoch, image_position):
    """The generator for one random step (rotation or flip) of one image in one epoch.

    It depends on the seed, the step, the epoch and the image's position in the
    list, and on nothing else: not on the number of data-loading workers, and
    not on which worker loads the image.
    """
    return np.random.RandomState(np.random.MT19937(seed_sequence_for(run_seed, purpose, epoch, image_position)))


def switch_on_repeatable_computation():
    """Make torch use only operations that give the same result every time, and stop if one cannot.

    With this switch, torch raises an error on any operation that has no
    repeatable version, instead of running it. There is no fallback here.
    On a GPU, torch additionally needs the environment variable
    CUBLAS_WORKSPACE_CONFIG, which the launch script sets.
    """
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def describe_repeatability_switches():
    """Read the switches back, for the run records."""
    return {
        "torch_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
    }
