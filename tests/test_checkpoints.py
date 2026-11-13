"""
Tests of checkpoint saving and resuming (stage1/checkpoints.py), with tiny networks on the CPU.
"""

import copy
import pickle

import numpy as np
import pytest
import torch

from stage1.checkpoints import (
    is_numbered_checkpoint_due,
    load_checkpoint_for_resume,
    numbered_checkpoint_name,
    optimizer_state_with_plain_numbers,
    save_checkpoint_atomically,
)

EXAMPLE_CONFIG = {
    "run": {"run_name": "example", "architecture": "resnet50", "maximum_number_of_images": None},
    "dino": {"epochs": 100, "lr": 0.03, "num_workers": 10},
}


class TinyLoss(torch.nn.Module):
    """Stands in for DINOLoss: like it, it keeps one running value (the 'center') that must survive a resume."""

    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.zeros(1, 4))


def make_training_objects(seed):
    torch.manual_seed(seed)
    student = torch.nn.Linear(4, 4)
    teacher = torch.nn.Linear(4, 4)
    optimizer = torch.optim.SGD(student.parameters(), lr=0.1, momentum=0.9)
    dino_loss = TinyLoss()
    return student, teacher, optimizer, dino_loss


def take_one_training_step(student, optimizer, dino_loss):
    loss = student(torch.ones(2, 4)).sum()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    dino_loss.center = dino_loss.center + 0.5


def write_example_checkpoint(checkpoint_path, completed_epochs):
    student, teacher, optimizer, dino_loss = make_training_objects(seed=0)
    take_one_training_step(student, optimizer, dino_loss)
    save_checkpoint_atomically(str(checkpoint_path), {
        "student": student.state_dict(),
        "teacher": teacher.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": completed_epochs,
        "config": EXAMPLE_CONFIG,
        "dino_loss": dino_loss.state_dict(),
    })
    return student, teacher, optimizer, dino_loss


def test_numbered_checkpoints_fall_on_the_expected_epochs():
    def epochs_with_a_numbered_checkpoint(checkpoint_every_epochs, total_epochs):
        return [epoch for epoch in range(1, total_epochs + 1) if is_numbered_checkpoint_due(epoch, checkpoint_every_epochs, total_epochs)]

    assert epochs_with_a_numbered_checkpoint(10, 100) == [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    assert epochs_with_a_numbered_checkpoint(10, 25) == [10, 20, 25]  # the last epoch is always kept
    assert epochs_with_a_numbered_checkpoint(1, 2) == [1, 2]
    assert numbered_checkpoint_name(10) == "checkpoint_epoch_0010.pth"
    assert numbered_checkpoint_name(100) == "checkpoint_epoch_0100.pth"


def test_resume_restores_everything_exactly(tmp_path):
    checkpoint_path = tmp_path / "checkpoint.pth"
    saved_student, saved_teacher, saved_optimizer, saved_loss = write_example_checkpoint(checkpoint_path, completed_epochs=7)
    assert not (tmp_path / "checkpoint.pth.tmp").exists()  # the temporary file was renamed away

    # fresh objects with different starting numbers
    student, teacher, optimizer, dino_loss = make_training_objects(seed=123)
    assert not torch.equal(student.weight, saved_student.weight)

    completed_epochs = load_checkpoint_for_resume(
        str(checkpoint_path), copy.deepcopy(EXAMPLE_CONFIG), student, teacher, optimizer, None, dino_loss
    )

    assert completed_epochs == 7
    assert torch.equal(student.weight, saved_student.weight)
    assert torch.equal(student.bias, saved_student.bias)
    assert torch.equal(teacher.weight, saved_teacher.weight)
    assert torch.equal(dino_loss.center, torch.full((1, 4), 0.5))
    # the optimizer's momentum is restored too
    saved_momentum = saved_optimizer.state_dict()["state"][0]["momentum_buffer"]
    restored_momentum = optimizer.state_dict()["state"][0]["momentum_buffer"]
    assert torch.equal(restored_momentum, saved_momentum)


def test_checkpoint_holds_only_plain_data(tmp_path):
    # `weights_only=True` refuses anything but tensors, numbers, text, lists and dictionaries.
    checkpoint_path = tmp_path / "checkpoint.pth"
    write_example_checkpoint(checkpoint_path, completed_epochs=3)
    checkpoint = torch.load(str(checkpoint_path), map_location="cpu", weights_only=True)
    assert sorted(checkpoint.keys()) == ["config", "dino_loss", "epoch", "optimizer", "student", "teacher"]
    assert checkpoint["config"] == EXAMPLE_CONFIG


def test_resume_is_refused_when_a_setting_differs(tmp_path):
    checkpoint_path = tmp_path / "checkpoint.pth"
    write_example_checkpoint(checkpoint_path, completed_epochs=3)
    student, teacher, optimizer, dino_loss = make_training_objects(seed=1)

    changed_config = copy.deepcopy(EXAMPLE_CONFIG)
    changed_config["dino"]["lr"] = 0.5
    with pytest.raises(ValueError) as error:
        load_checkpoint_for_resume(str(checkpoint_path), changed_config, student, teacher, optimizer, None, dino_loss)
    assert "dino.lr" in str(error.value)


def test_resume_allows_a_different_number_of_workers(tmp_path):
    checkpoint_path = tmp_path / "checkpoint.pth"
    write_example_checkpoint(checkpoint_path, completed_epochs=3)
    student, teacher, optimizer, dino_loss = make_training_objects(seed=1)

    changed_config = copy.deepcopy(EXAMPLE_CONFIG)
    changed_config["dino"]["num_workers"] = 48
    assert load_checkpoint_for_resume(str(checkpoint_path), changed_config, student, teacher, optimizer, None, dino_loss) == 3


def test_resume_is_strict_about_missing_tensors(tmp_path):
    checkpoint_path = tmp_path / "checkpoint.pth"
    student, teacher, optimizer, dino_loss = make_training_objects(seed=0)
    student_tensors_with_one_missing = student.state_dict()
    del student_tensors_with_one_missing["bias"]
    save_checkpoint_atomically(str(checkpoint_path), {
        "student": student_tensors_with_one_missing,
        "teacher": teacher.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": 1,
        "config": EXAMPLE_CONFIG,
        "dino_loss": dino_loss.state_dict(),
    })
    with pytest.raises(RuntimeError):
        load_checkpoint_for_resume(str(checkpoint_path), copy.deepcopy(EXAMPLE_CONFIG), student, teacher, optimizer, None, dino_loss)


def test_numpy_numbers_in_the_optimizer_do_not_block_safe_loading(tmp_path):
    # The fork's loop writes numpy numbers into the optimizer's settings, like this:
    student, teacher, optimizer, dino_loss = make_training_objects(seed=0)
    schedule = np.array([0.0075, 0.0074])
    for param_group in optimizer.param_groups:
        param_group["lr"] = schedule[0]
        param_group["weight_decay"] = schedule[1]

    # Saved as they are, such settings cannot be read back with safe loading ...
    unsafe_path = tmp_path / "with_numpy_numbers.pth"
    save_checkpoint_atomically(str(unsafe_path), {"optimizer": optimizer.state_dict()})
    with pytest.raises(pickle.UnpicklingError):
        torch.load(str(unsafe_path), map_location="cpu", weights_only=True)

    # ... so the checkpoint stores them as ordinary numbers, with the same values.
    safe_path = tmp_path / "with_plain_numbers.pth"
    save_checkpoint_atomically(str(safe_path), {"optimizer": optimizer_state_with_plain_numbers(optimizer)})
    loaded = torch.load(str(safe_path), map_location="cpu", weights_only=True)
    assert type(loaded["optimizer"]["param_groups"][0]["lr"]) is float
    assert loaded["optimizer"]["param_groups"][0]["lr"] == 0.0075
    assert loaded["optimizer"]["param_groups"][0]["weight_decay"] == 0.0074
