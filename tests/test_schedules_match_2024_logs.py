"""
Check that the redo's settings give the learning rates the 2024 runs actually logged.

Each 2024 run wrote one line per epoch with the mean learning rate and the mean
weight decay of that epoch (`log.txt`). The schedules are computed by the fork's
`cosine_scheduler` from: the learning rate, the batch size, the number of warm-up
epochs, the final learning rate, the planned number of epochs, and the number of
steps per epoch (images // batch size, because the last incomplete batch is dropped).

So if the redo's config and the copied scheduler reproduce the logged values for
every logged epoch, all of those settings are confirmed at once.
"""

import json

import numpy as np
import pytest

import utils  # dino_core/utils.py, from the fork

CONFIG_FILE_OF_ARCHITECTURE = {
    "densenet121": "stage1_densenet121.json",
    "resnet50": "stage1_resnet50.json",
    "efficientnet_v2_s": "stage1_efficientnet_v2_s.json",
}


def read_json(path):
    with open(path) as json_file:
        return json.load(json_file)


def read_log_lines(path):
    lines = []
    with open(path) as log_file:
        for line in log_file:
            if line.strip() != "":
                lines.append(json.loads(line))
    return lines


@pytest.mark.parametrize("architecture", ["densenet121", "resnet50", "efficientnet_v2_s"])
def test_schedules_reproduce_the_logged_learning_rate_and_weight_decay(repo_root, architecture):
    records_folder = repo_root / "provenance" / "dino_runs_2024" / architecture
    images_in_2024 = read_json(records_folder / "training_records")["Num_Images"]
    logged_epochs = read_log_lines(records_folder / "log.txt")
    settings = read_json(repo_root / "configs" / CONFIG_FILE_OF_ARCHITECTURE[architecture])["dino"]

    steps_per_epoch = images_in_2024 // settings["batch_size_per_gpu"]
    number_of_gpus = 1

    # the same calls as in stage1/pretrain_dino.py (fork lines 509-520)
    lr_schedule = utils.cosine_scheduler(
        settings["lr"] * (settings["batch_size_per_gpu"] * number_of_gpus) / 256.,
        settings["min_lr"],
        settings["epochs"], steps_per_epoch,
        warmup_epochs=settings["warmup_epochs"],
    )
    wd_schedule = utils.cosine_scheduler(
        settings["weight_decay"],
        settings["weight_decay_end"],
        settings["epochs"], steps_per_epoch,
    )

    assert len(logged_epochs) >= 10
    for log_line in logged_epochs:
        epoch = log_line["epoch"]
        steps_of_this_epoch = slice(epoch * steps_per_epoch, (epoch + 1) * steps_per_epoch)
        np.testing.assert_allclose(np.mean(lr_schedule[steps_of_this_epoch]), log_line["train_lr"], rtol=1e-9)
        np.testing.assert_allclose(np.mean(wd_schedule[steps_of_this_epoch]), log_line["train_wd"], rtol=1e-9)

    # by hand: the highest learning rate is 0.03 * 64 / 256 = 0.0075, reached at the end of the warm-up
    assert lr_schedule.max() == pytest.approx(0.0075)
    assert lr_schedule[10 * steps_per_epoch - 1] == pytest.approx(0.0075)
    assert lr_schedule[0] == 0.0
