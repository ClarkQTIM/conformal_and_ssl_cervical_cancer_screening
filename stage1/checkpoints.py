"""
Saving checkpoints and resuming a run.

Why this file exists
--------------------
Three things about checkpoints went wrong or were fragile in 2024:

  * The loop stopped on a loss rule before saving, so the last trained epoch was
    never written (audit finding T4).
  * Resuming used `load_state_dict(strict=False)` (the fork's
    `utils.restart_from_checkpoint`), which loads whatever happens to match and
    reports nothing if something does not.
  * Each checkpoint stored a Python object (the argument namespace), so reading
    one required switching off torch's safe loading.

Here: a checkpoint is written after every epoch, to a temporary file first so
that a crash can never leave half a file; numbered copies are kept every N epochs
and at the end; loading is strict; and a checkpoint holds only tensors, numbers
and text, so it loads with `weights_only=True`.

The names inside a checkpoint are the fork's ('student', 'teacher', 'optimizer',
'epoch', 'dino_loss', 'fp16_scaler'), so 2024 and new checkpoints can be read by
the same code later. The fork's 'args' entry is replaced by 'config'.
"""

import os
import shutil

import numpy
import torch

from stage1.config import list_config_differences

LATEST_CHECKPOINT_NAME = "checkpoint.pth"

# On resume every setting must equal the original run's, except these.
# The number of data-loading workers changes how fast images arrive, not which
# images or settings are used, and it may have to change if the run moves machine.
SETTINGS_THAT_MAY_CHANGE_ON_RESUME = ["dino.num_workers"]


def numbered_checkpoint_name(completed_epochs):
    """File name of the numbered checkpoint written after `completed_epochs` epochs."""
    return f"checkpoint_epoch_{completed_epochs:04d}.pth"


def is_numbered_checkpoint_due(completed_epochs, checkpoint_every_epochs, total_epochs):
    """Say whether a numbered checkpoint is kept after this epoch.

    Kept after every `checkpoint_every_epochs` epochs and after the last epoch.
    With 100 epochs and every 10: after epochs 10, 20, ..., 100.
    """
    if completed_epochs % checkpoint_every_epochs == 0:
        return True
    if completed_epochs == total_epochs:
        return True
    return False


def optimizer_state_with_plain_numbers(optimizer):
    """Return the optimizer's state with numpy numbers turned into ordinary Python numbers.

    Why: the fork's training loop sets the learning rate and weight decay from
    numpy arrays (`param_group["lr"] = lr_schedule[it]`), so the optimizer's
    settings hold numpy numbers. torch's safe loading (`weights_only=True`)
    refuses numpy objects, and a checkpoint saved with them could not be resumed.
    The values themselves do not change: a numpy float64 and a Python float are
    the same 64-bit number.
    """
    state = optimizer.state_dict()
    for param_group in state["param_groups"]:
        for name in list(param_group.keys()):
            value = param_group[name]
            if isinstance(value, numpy.generic):
                param_group[name] = value.item()
    return state


def save_checkpoint_atomically(checkpoint_path, contents):
    """Write a checkpoint so that the file on disk is always a complete one.

    The contents go to a temporary file first; only when that is fully written is
    it renamed over the real name. A crash during writing leaves the previous
    checkpoint untouched.
    """
    temporary_path = checkpoint_path + ".tmp"
    torch.save(contents, temporary_path)
    os.replace(temporary_path, checkpoint_path)


def copy_checkpoint_atomically(source_path, destination_path):
    """Copy a checkpoint file under a new name, again through a temporary file."""
    temporary_path = destination_path + ".tmp"
    shutil.copyfile(source_path, temporary_path)
    os.replace(temporary_path, destination_path)


def load_checkpoint_for_resume(checkpoint_path, config, student, teacher, optimizer, fp16_scaler, dino_loss):
    """Load a checkpoint into the networks and optimizer, strictly, and return the number of completed epochs.

    Stops if the checkpoint was written under different settings from the current
    config (apart from SETTINGS_THAT_MAY_CHANGE_ON_RESUME), or if any tensor is
    missing or unexpected. Nothing is loaded partially.
    """
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

    differences = list_config_differences(checkpoint["config"], config, SETTINGS_THAT_MAY_CHANGE_ON_RESUME)
    if len(differences) > 0:
        raise ValueError(f"cannot resume: these settings differ from the run that wrote the checkpoint: {differences}")

    student.load_state_dict(checkpoint["student"])
    teacher.load_state_dict(checkpoint["teacher"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    dino_loss.load_state_dict(checkpoint["dino_loss"])
    if fp16_scaler is not None:
        fp16_scaler.load_state_dict(checkpoint["fp16_scaler"])

    return checkpoint["epoch"]
