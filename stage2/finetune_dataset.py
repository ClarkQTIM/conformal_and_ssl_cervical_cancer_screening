"""
Serve images to the fine-tuning loop: read, crop, resize, rescale, and for training rotate and flip.

Why this file exists
--------------------
It replaces the dataset class of the 2024 code (`gray_zone/loader.py` lines
54-113). The steps themselves are in `stage2/image_steps.py`. What this file
adds is how the random rotation and flip are drawn.

How the random steps are drawn, and why
---------------------------------------
In 2024 the random rotation and flip drew from a random state that every
loading worker inherited in the same condition at the start of every epoch.
All workers therefore drew the same sequence, and every epoch repeated it
(code review, finding F4). Chris decided on 2026-11-13 that each epoch and
each worker gets its own draws, and that everything is seeded.

Here the draws for an image are fixed by three numbers: the run's seed, the
epoch, and the image's position in the list (`stage2/seeding.py`). So:
  * every epoch and every image gets its own draws;
  * a run with a given seed always makes the same draws;
  * the draws do not depend on how many workers load the data, or on which
    worker happens to load which image.

For this to work, the loader must start its workers anew at every epoch, which
is what a torch data loader does unless told otherwise (`persistent_workers`
is left at its default, False): a worker learns the epoch when it is started.

An image that cannot be read, or whose box no longer lies inside it, stops the
run. Nothing is skipped or replaced. The error names the image's position in
the list and the kind of error, not the file, so that no image name reaches a log.
"""

import torch
from monai.data import MetaTensor

from stage2.image_steps import (
    apply_steps,
    build_fixed_steps,
    build_random_flip,
    build_random_rotation,
    read_image_and_crop_to_box,
)
from stage2.seeding import PURPOSE_FLIP_OF_ONE_IMAGE, PURPOSE_ROTATION_OF_ONE_IMAGE, random_state_for_one_image


def as_plain_tensor(image):
    """MONAI returns its own kind of tensor, which carries extra information. The loop needs the numbers only."""
    if isinstance(image, MetaTensor):
        image = image.as_tensor()
    return torch.as_tensor(image, dtype=torch.float32).contiguous()


class ImageCouldNotBeUsed(RuntimeError):
    """An image of the input list could not be read, or its box no longer lies inside it."""


class FineTuningDataset(torch.utils.data.Dataset):
    """One item per image: (image as a 3 x 256 x 256 tensor, label, position of the image in the list)."""

    def __init__(self, rows, with_random_steps, run_seed):
        """
        rows: rows of the input list (each with image_path, label, x1, x2, y1, y2).
        with_random_steps: True for training; False for validation and prediction.
        run_seed: the run's seed; only used when with_random_steps is True.
        """
        self.rows = rows
        self.with_random_steps = with_random_steps
        self.run_seed = run_seed
        self.epoch = None
        self.fixed_steps = build_fixed_steps()
        self.random_rotation = build_random_rotation()
        self.random_flip = build_random_flip()

    def set_epoch(self, epoch):
        """Tell the dataset which epoch is starting. Call it before the epoch's first image is asked for."""
        self.epoch = epoch

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, position):
        row = self.rows[position]
        try:
            cropped = read_image_and_crop_to_box(row["image_path"], row["x1"], row["x2"], row["y1"], row["y2"])
        except Exception as error:
            # The run stops here. The original message is not passed on, because it can hold the file's
            # name, and a run's log must not hold image names. The position finds the row on the server.
            which_rows = "training rows" if self.with_random_steps else "rows without random steps (validation or prediction)"
            raise ImageCouldNotBeUsed(
                f"the image at position {position} (counted from 0) of the {which_rows} could not be used: "
                f"{type(error).__name__}. Every image was checked when the input list was built, "
                "so a file has changed since then."
            ) from None
        image = apply_steps(cropped, self.fixed_steps)

        if self.with_random_steps:
            if self.epoch is None:
                raise RuntimeError("set_epoch() was not called before training images were requested")
            self.random_rotation.set_random_state(state=random_state_for_one_image(
                self.run_seed, PURPOSE_ROTATION_OF_ONE_IMAGE, self.epoch, position))
            self.random_flip.set_random_state(state=random_state_for_one_image(
                self.run_seed, PURPOSE_FLIP_OF_ONE_IMAGE, self.epoch, position))
            # 2024 order (every `params.json`): RandRotate, then RandFlip
            image = self.random_rotation(image)
            image = self.random_flip(image)

        return as_plain_tensor(image), row["label"], position
