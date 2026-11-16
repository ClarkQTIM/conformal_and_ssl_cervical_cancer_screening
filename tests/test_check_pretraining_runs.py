"""
Tests of the check of pretraining runs (stage2/check_pretraining_runs.py).

The run folders here are made up (tests/made_up_pretraining_run.py): 10 images,
batches of 4, 6 epochs. Every expected number below can be worked out by hand
from that file's first lines.

One test uses real numbers instead: the learning rates and weight decays that
the 2024 runs logged (provenance/dino_runs_2024/). The checker has to accept
them, and has to object when they are shifted by one epoch.
"""

import copy
import json
import math
import os

import pytest
import torch

from common.environment_record import collect_environment
from common.run_records import sha256_of_file
from made_up_pretraining_run import (
    MADE_UP_COMMIT,
    MADE_UP_MANIFEST_SHA256,
    made_up_checkpoint_contents,
    made_up_environment,
    made_up_records,
    made_up_start,
    write_json,
    write_run_folder,
)
from stage2.check_pretraining_runs import (
    LIBRARY_VERSION_KEYS,
    build_report,
    check_epoch_log,
    check_one_run,
    format_report,
    read_json_lines,
    read_losses_of_2024_run,
    read_run_records,
    schedule_means_of_each_epoch,
    split_long_text,
    without_memory_addresses,
)
from stage1.pretrain_dataset import build_dino_augmentation, describe_dino_augmentation

PEAK_LEARNING_RATE = 0.03 * 4 / 256  # 0.00046875


def checks_by_letter(run_report):
    """Return {"A": check, "B": check, ...} from a run's report."""
    return {check["check"][0]: check for check in run_report["checks"]}


def letters_that_failed(run_report):
    return sorted(letter for letter, check in checks_by_letter(run_report).items() if not check["passed"])


def check_made_up_run(tmp_path, records, read_checkpoint_files=False):
    run_folder = write_run_folder(tmp_path / "run", records)
    run_report, _ = check_one_run(run_folder, read_checkpoint_files)
    return run_report


# --------------------------------------------------------------------------- the schedule

def test_schedule_means_are_the_ones_worked_out_by_hand():
    dino_settings = made_up_records()["config"]["dino"]
    lr_means, wd_means, peak = schedule_means_of_each_epoch(dino_settings, steps_per_epoch=2)

    assert peak == pytest.approx(0.00046875)
    assert len(lr_means) == 6

    # Warm-up: 2 epochs of 2 steps = 4 steps, evenly spaced from 0 to the peak:
    # 0, peak/3, 2 peak/3, peak. Epoch 1 has the first two, epoch 2 the last two.
    assert lr_means[0] == pytest.approx(PEAK_LEARNING_RATE / 6)
    assert lr_means[1] == pytest.approx(PEAK_LEARNING_RATE * 5 / 6)

    # After the warm-up: 8 steps on half a cosine wave from the peak down to 1e-6.
    # Step i of the 8 has the value  low + (peak - low) x (1 + cos(pi x i / 8)) / 2.
    low = 1e-6
    def value_of_cosine_step(i):
        return low + (PEAK_LEARNING_RATE - low) * (1 + math.cos(math.pi * i / 8)) / 2
    assert lr_means[2] == pytest.approx((value_of_cosine_step(0) + value_of_cosine_step(1)) / 2)
    assert lr_means[5] == pytest.approx((value_of_cosine_step(6) + value_of_cosine_step(7)) / 2)

    # The weight decay starts and ends at 0.0001, so it never moves.
    assert wd_means == pytest.approx([0.0001] * 6)


@pytest.mark.parametrize("architecture", ["densenet121", "resnet50", "efficientnet_v2_s"])
def test_values_a_real_run_logged_in_2024_pass_and_shifted_ones_do_not(repo_root, architecture):
    # The 2024 runs used the same loop and the same schedule function. Their log
    # lines hold the fork's four fields; the two that the redo adds are filled in.
    records_folder = repo_root / "provenance" / "dino_runs_2024" / architecture
    with open(records_folder / "training_records") as records_file:
        images_in_2024 = json.load(records_file)["Num_Images"]
    with open(repo_root / "configs" / f"stage1_{architecture}.json") as config_file:
        config = json.load(config_file)
    steps_per_epoch = images_in_2024 // config["dino"]["batch_size_per_gpu"]

    epochs = read_json_lines(records_folder / "log.txt")
    for line in epochs:
        line["epoch_seconds"] = 1.0
        line["iterations"] = steps_per_epoch
    records = {"epochs": epochs, "config": config, "manifest": {"images_used_by_this_run": images_in_2024}}

    checks = {check["check"][0]: check for check in check_epoch_log(records)}
    assert [checks[letter]["passed"] for letter in "ABCDE"] == [True, True, True, True, True]
    assert f"{len(epochs)} of {len(epochs)} epochs agree" in checks["D"]["found"]

    # A resume that began the schedule again would log an earlier epoch's learning rate.
    shifted = copy.deepcopy(records)
    shifted["epochs"][5]["train_lr"] = records["epochs"][4]["train_lr"]
    checks = {check["check"][0]: check for check in check_epoch_log(shifted)}
    assert checks["D"]["passed"] is False
    assert "first that does not: epoch 6" in checks["D"]["found"]
    assert checks["E"]["passed"] is True


# --------------------------------------------------------------------------- a run without faults

def test_a_finished_run_passes_every_check_and_is_described_as_worked_out_by_hand(tmp_path, repo_root):
    run_report = check_made_up_run(tmp_path, made_up_records(), read_checkpoint_files=True)

    assert letters_that_failed(run_report) == []
    assert sorted(checks_by_letter(run_report).keys()) == list("ABCDEFGHIJKLMN")
    assert run_report["finished"] is True
    assert run_report["epochs_logged"] == 6
    assert run_report["epochs_planned"] == 6
    assert run_report["steps_per_epoch_by_config"] == 2  # 10 images // 4
    assert run_report["starting_weights"] == "supervised_imagenet"
    assert run_report["loss_if_every_image_got_the_same_output"] == pytest.approx(11.0903548889591)  # ln(65536) = 16 ln(2)

    # losses 11.0, 8.0, 5.0, 4.0, 4.5, 3.0
    assert run_report["loss"] == {
        "after_first_logged_epoch": 11.0,
        "lowest": 3.0,
        "lowest_was_after_epoch": 6,
        "after_last_logged_epoch": 3.0,
        "epochs_whose_loss_was_above_the_epoch_before": 1,
        "largest_rise_from_one_epoch_to_the_next": 0.5,
        "largest_rise_was_after_epoch": 5,
    }
    # seconds 60, 120, 60, 60, 60, 240: 600 seconds are 10 minutes, a sixth of an hour
    assert run_report["time"]["hours_in_logged_epochs"] == pytest.approx(1 / 6)
    assert run_report["time"]["mean_minutes_per_epoch"] == pytest.approx(10 / 6)
    assert run_report["time"]["shortest_epoch_minutes"] == pytest.approx(1.0)
    assert run_report["time"]["longest_epoch_minutes"] == pytest.approx(4.0)
    assert run_report["time"]["longest_epoch_was_epoch"] == 6
    # The made-up run started at 00:00:00 and finished at 00:10:00.
    assert run_report["time"]["hours_from_first_start_to_the_end"] == pytest.approx(1 / 6)

    assert [row["after_epoch"] for row in run_report["epochs"]] == [1, 2, 3, 4, 5, 6]
    assert run_report["epochs"][0]["learning_rate"] == pytest.approx(PEAK_LEARNING_RATE / 6)
    assert run_report["epochs"][1]["minutes"] == pytest.approx(2.0)

    # Next to each epoch stands the loss the 2024 ResNet50 run logged after the same epoch.
    losses_of_2024 = read_losses_of_2024_run("resnet50")
    assert len(losses_of_2024) == 15
    assert losses_of_2024[0] == pytest.approx(11.0411, abs=0.0001)
    assert [row["loss_of_2024_run_after_same_epoch"] for row in run_report["epochs"]] == losses_of_2024[:6]
    assert run_report["epochs_in_2024_log"] == 15
    assert run_report["last_loss_in_2024_log"] == losses_of_2024[14]

    assert run_report["starts"] == [{
        "started_at_utc": "2026-01-02T00:00:00+00:00", "resumed": False, "epochs_already_completed": 0,
        "host": "server_a", "gpus": ["Made-up GPU 80GB"], "num_workers": 4,
        "git_commit": MADE_UP_COMMIT, "stop_after_epoch": None,
    }]


def test_an_architecture_without_a_2024_log_is_an_error():
    with pytest.raises(FileNotFoundError):
        read_losses_of_2024_run("an_architecture_that_was_never_run")


def test_a_run_in_progress_has_no_problem_but_is_not_finished(tmp_path):
    run_folder = write_run_folder(tmp_path / "run", made_up_records(number_of_logged_epochs=4))
    report = build_report([run_folder], read_checkpoint_files=True, git_commit="made-up commit")

    run_report = report["runs"][0]
    assert letters_that_failed(run_report) == []
    assert run_report["finished"] is False
    assert "not finished: 4 of 6 epochs" in checks_by_letter(run_report)["L"]["found"]
    assert run_report["time"]["hours_from_first_start_to_the_end"] is None
    assert "2 checkpoints" in checks_by_letter(run_report)["K"]["found"]
    assert report["number_of_runs_finished"] == 0
    assert report["every_run_is_finished_and_every_check_passed"] is False


def test_a_run_that_has_logged_no_epoch_yet(tmp_path):
    run_folder = write_run_folder(tmp_path / "run", made_up_records(number_of_logged_epochs=0))
    assert not os.path.exists(os.path.join(run_folder, "log.txt"))

    report = build_report([run_folder], read_checkpoint_files=True, git_commit="made-up commit")
    run_report = report["runs"][0]
    assert letters_that_failed(run_report) == []
    assert run_report["epochs_logged"] == 0
    assert run_report["loss"] is None and run_report["time"] is None
    assert "LOSS and TIME: not shown" in format_report(report)


def test_a_resumed_run_passes_and_both_starts_are_listed(tmp_path):
    # Killed after 4 epochs, resumed on another server with another GPU: allowed, and reported.
    records = made_up_records()
    records["starts"].append(made_up_start(
        resumed=True, epochs_already_completed=4, started_at_utc="2026-01-02T00:07:00+00:00",
        environment=made_up_environment(host="server_b", gpu_name="Another made-up GPU"),
    ))
    run_report = check_made_up_run(tmp_path, records)

    assert letters_that_failed(run_report) == []
    assert "2 start(s): 1 fresh, 1 resume(s)" in checks_by_letter(run_report)["F"]["found"]
    assert [start["host"] for start in run_report["starts"]] == ["server_a", "server_b"]
    assert [start["epochs_already_completed"] for start in run_report["starts"]] == [0, 4]


# --------------------------------------------------------------------------- one planted fault at a time

def test_a_missing_epoch_line_is_found(tmp_path):
    # What a run killed between saving its checkpoint and writing its log line would leave after a resume.
    records = made_up_records()
    del records["epochs"][3]
    run_report = check_made_up_run(tmp_path, records)

    check = checks_by_letter(run_report)["A"]
    assert check["passed"] is False
    assert "line 4 should be for epoch 4" in check["found"]
    # The lines that are there still carry the right learning rate for their own epoch.
    assert checks_by_letter(run_report)["D"]["passed"] is True


def test_a_repeated_epoch_line_is_found(tmp_path):
    # What a resume from an older checkpoint would leave.
    records = made_up_records()
    records["epochs"].insert(4, copy.deepcopy(records["epochs"][3]))
    run_report = check_made_up_run(tmp_path, records)
    assert checks_by_letter(run_report)["A"]["passed"] is False


def test_a_wrong_number_of_steps_is_found(tmp_path):
    records = made_up_records()
    records["epochs"][2]["iterations"] = 3
    run_report = check_made_up_run(tmp_path, records)
    assert letters_that_failed(run_report) == ["B"]
    assert "2 steps = 10 images // 4 per batch" in checks_by_letter(run_report)["B"]["found"]
    assert "1 lines say otherwise" in checks_by_letter(run_report)["B"]["found"]


def test_a_loss_that_is_not_a_number_is_found_and_nothing_is_summarised(tmp_path):
    records = made_up_records()
    records["epochs"][2]["train_loss"] = float("nan")
    run_report = check_made_up_run(tmp_path, records)

    assert letters_that_failed(run_report) == ["C", "D", "E"]
    assert "not compared" in checks_by_letter(run_report)["D"]["found"]
    assert run_report["loss"] is None
    assert run_report["epochs"] == []


def test_a_learning_rate_from_another_epoch_is_found(tmp_path):
    # A resume after epoch 4 that began the schedule again would log epoch 1's rate in epoch 5.
    records = made_up_records()
    records["epochs"][4]["train_lr"] = records["epochs"][0]["train_lr"]
    run_report = check_made_up_run(tmp_path, records)

    assert letters_that_failed(run_report) == ["D"]
    found = checks_by_letter(run_report)["D"]["found"]
    assert "5 of 6 epochs agree" in found
    assert "first that does not: epoch 5" in found
    assert "the schedule peaks at 0.00046875 (= 0.03 x 4 / 256) when the 2 warm-up epochs end" in found


def test_a_learning_rate_that_is_off_in_the_seventh_digit_is_found(tmp_path):
    records = made_up_records()
    records["epochs"][1]["train_lr"] = records["epochs"][1]["train_lr"] * (1 + 1e-6)
    run_report = check_made_up_run(tmp_path, records)
    assert letters_that_failed(run_report) == ["D"]


def test_a_wrong_weight_decay_is_found(tmp_path):
    records = made_up_records()
    records["epochs"][5]["train_wd"] = 0.0002
    run_report = check_made_up_run(tmp_path, records)
    assert letters_that_failed(run_report) == ["E"]


def test_starts_that_do_not_begin_fresh_or_do_not_continue_as_resumes_are_found(tmp_path):
    records = made_up_records()
    records["starts"][0]["resumed"] = True
    assert "F" in letters_that_failed(check_made_up_run(tmp_path / "first_is_a_resume", records))

    records = made_up_records()
    records["starts"].append(made_up_start(resumed=False, epochs_already_completed=0, started_at_utc="2026-01-02T00:05:00+00:00"))
    assert letters_that_failed(check_made_up_run(tmp_path / "second_is_fresh", records)) == ["F"]


def test_a_resume_that_goes_backwards_or_past_the_log_is_found(tmp_path):
    records = made_up_records()
    records["starts"].append(made_up_start(resumed=True, epochs_already_completed=4, started_at_utc="2026-01-02T00:05:00+00:00"))
    records["starts"].append(made_up_start(resumed=True, epochs_already_completed=2, started_at_utc="2026-01-02T00:06:00+00:00"))
    run_report = check_made_up_run(tmp_path / "backwards", records)
    assert letters_that_failed(run_report) == ["G"]
    assert "[0, 4, 2]" in checks_by_letter(run_report)["G"]["found"]

    records = made_up_records()
    records["starts"].append(made_up_start(resumed=True, epochs_already_completed=7, started_at_utc="2026-01-02T00:05:00+00:00"))
    assert letters_that_failed(check_made_up_run(tmp_path / "past_the_log", records)) == ["G"]


def test_a_start_at_another_commit_manifest_or_library_version_is_found(tmp_path):
    def records_with_second_start():
        records = made_up_records()
        records["starts"].append(made_up_start(resumed=True, epochs_already_completed=4, started_at_utc="2026-01-02T00:05:00+00:00"))
        return records

    records = records_with_second_start()
    records["starts"][1]["git_commit"] = "2" * 40
    run_report = check_made_up_run(tmp_path / "commit", records)
    assert letters_that_failed(run_report) == ["H"]
    assert checks_by_letter(run_report)["H"]["found"] == "1111111, 2222222"

    records = records_with_second_start()
    records["starts"][1]["manifest_sha256"] = "b" * 64
    assert letters_that_failed(check_made_up_run(tmp_path / "manifest", records)) == ["I"]

    # The case of 2026-11-16: a shell that would have resumed a run with another torch.
    records = records_with_second_start()
    records["starts"][1]["environment"] = made_up_environment(torch_version="2.7.1+cu126")
    run_report = check_made_up_run(tmp_path / "library", records)
    assert letters_that_failed(run_report) == ["J"]
    found = checks_by_letter(run_report)["J"]["found"]
    assert "torch 2.2.2+cu121" in found and "torch 2.7.1+cu126" in found


def test_missing_extra_or_wrongly_recorded_checkpoints_are_found(tmp_path):
    run_folder = write_run_folder(tmp_path / "missing_file", made_up_records())
    os.remove(os.path.join(run_folder, "checkpoint_epoch_0004.pth"))
    run_report, _ = check_one_run(run_folder, read_checkpoint_files=False)
    assert letters_that_failed(run_report) == ["K"]
    assert "missing on disk: ['checkpoint_epoch_0004.pth']" in checks_by_letter(run_report)["K"]["found"]

    run_folder = write_run_folder(tmp_path / "missing_hash", made_up_records())
    hashes_path = os.path.join(run_folder, "checkpoint_hashes.json")
    with open(hashes_path) as hashes_file:
        hashes = json.load(hashes_file)
    del hashes["checkpoint_epoch_0002.pth"]
    write_json(hashes_path, hashes)
    run_report, _ = check_one_run(run_folder, read_checkpoint_files=False)
    assert letters_that_failed(run_report) == ["K"]

    # A numbered checkpoint after epoch 3 should not exist when one is kept every 2 epochs.
    run_folder = write_run_folder(tmp_path / "extra_file", made_up_records())
    torch.save({}, os.path.join(run_folder, "checkpoint_epoch_0003.pth"))
    run_report, _ = check_one_run(run_folder, read_checkpoint_files=False)
    assert letters_that_failed(run_report) == ["K"]
    assert "not expected: ['checkpoint_epoch_0003.pth']" in checks_by_letter(run_report)["K"]["found"]

    run_folder = write_run_folder(tmp_path / "wrong_epoch_on_record", made_up_records())
    hashes_path = os.path.join(run_folder, "checkpoint_hashes.json")
    with open(hashes_path) as hashes_file:
        hashes = json.load(hashes_file)
    hashes["checkpoint_epoch_0006.pth"]["completed_epochs"] = 5
    write_json(hashes_path, hashes)
    run_report, _ = check_one_run(run_folder, read_checkpoint_files=False)
    assert letters_that_failed(run_report) == ["K"]


def test_a_finished_record_that_disagrees_with_the_log_is_found(tmp_path):
    records = made_up_records()
    records["finished"]["epochs_completed"] = 5
    run_report = check_made_up_run(tmp_path / "wrong_number", records)
    assert letters_that_failed(run_report) == ["L"]
    assert run_report["finished"] is False

    # Every epoch is logged but the run was stopped before it wrote run_finished.json.
    records = made_up_records()
    records["finished"] = None
    run_report = check_made_up_run(tmp_path / "no_record", records)
    assert letters_that_failed(run_report) == ["L"]
    assert run_report["finished"] is False
    assert "run_finished.json is missing" in checks_by_letter(run_report)["L"]["found"]


def test_a_checkpoint_file_that_changed_after_it_was_hashed_is_found(tmp_path):
    run_folder = write_run_folder(tmp_path / "run", made_up_records())
    with open(os.path.join(run_folder, "checkpoint_epoch_0002.pth"), "ab") as checkpoint_file:
        checkpoint_file.write(b"one more byte")

    # Without reading the files the change cannot be seen ...
    run_report, _ = check_one_run(run_folder, read_checkpoint_files=False)
    assert letters_that_failed(run_report) == []
    assert sorted(checks_by_letter(run_report).keys()) == list("ABCDEFGHIJKL")
    # ... with it, it is.
    run_report, _ = check_one_run(run_folder, read_checkpoint_files=True)
    assert letters_that_failed(run_report) == ["M"]
    assert "changed: ['checkpoint_epoch_0002.pth']" in checks_by_letter(run_report)["M"]["found"]


def rewrite_last_checkpoint(run_folder, records, change):
    """Write the made-up last checkpoint again after `change` has altered its contents, and record its new hash."""
    contents = made_up_checkpoint_contents(records["config"], 6)
    change(contents)
    checkpoint_path = os.path.join(run_folder, "checkpoint_epoch_0006.pth")
    torch.save(contents, checkpoint_path)
    hashes_path = os.path.join(run_folder, "checkpoint_hashes.json")
    with open(hashes_path) as hashes_file:
        hashes = json.load(hashes_file)
    hashes["checkpoint_epoch_0006.pth"]["sha256"] = sha256_of_file(checkpoint_path)
    write_json(hashes_path, hashes)


def test_a_last_checkpoint_with_a_bad_number_a_wrong_epoch_or_another_config_is_found(tmp_path):
    def put_a_nan_into_the_teacher(contents):
        contents["teacher"]["module.backbone.weight"][0, 0] = float("nan")

    def put_an_infinity_into_the_student(contents):
        contents["student"]["module.head.weight"][1, 1] = float("inf")

    def say_another_epoch(contents):
        contents["epoch"] = 5

    def change_a_setting(contents):
        contents["config"]["dino"]["lr"] = 0.3

    expected_text = {
        put_a_nan_into_the_teacher: "teacher: 3 tensors, 11 numbers, 1 tensors with a number that is not finite",
        put_an_infinity_into_the_student: "student: 2 tensors, 10 numbers, 1 tensors with a number that is not finite",
        say_another_epoch: "epoch field 5",
        change_a_setting: "settings that differ from effective_config.json: ['dino.lr']",
    }
    for position, (change, text) in enumerate(expected_text.items()):
        records = made_up_records()
        run_folder = write_run_folder(tmp_path / f"run_{position}", records)
        rewrite_last_checkpoint(run_folder, records, change)
        run_report, _ = check_one_run(run_folder, read_checkpoint_files=True)
        assert letters_that_failed(run_report) == ["N"]
        assert text in checks_by_letter(run_report)["N"]["found"]


def test_the_last_checkpoint_of_a_run_without_faults_is_described(tmp_path):
    run_report = check_made_up_run(tmp_path, made_up_records(), read_checkpoint_files=True)
    found = checks_by_letter(run_report)["N"]["found"]
    # The made-up teacher holds 3 x 2 + 2 x 2 + 1 = 11 numbers, the student 3 x 2 + 2 x 2 = 10.
    assert "checkpoint_epoch_0006.pth: epoch field 6" in found
    assert "settings that differ from effective_config.json: []" in found
    assert "student: 2 tensors, 10 numbers, 0 tensors with a number that is not finite" in found
    assert "teacher: 3 tensors, 11 numbers, 0 tensors with a number that is not finite" in found
    assert "3 files hashed again; changed: []; missing: []" in checks_by_letter(run_report)["M"]["found"]


# --------------------------------------------------------------------------- several runs

def two_made_up_runs(tmp_path, change_second_run=None):
    first = made_up_records(architecture="resnet50", run_name="made_up_resnet50")
    second = made_up_records(architecture="densenet121", run_name="made_up_densenet121")
    if change_second_run is not None:
        change_second_run(second)
    return [write_run_folder(tmp_path / "first", first), write_run_folder(tmp_path / "second", second)]


def test_runs_that_agree_are_reported_as_ready_on_record(tmp_path):
    report = build_report(two_made_up_runs(tmp_path), read_checkpoint_files=True, git_commit="made-up commit")

    assert [check["passed"] for check in report["runs_compared_with_each_other"]] == [True] * 5
    # As with real runs, the two augmentation records are not equal as written: they hold different memory addresses.
    records_as_written = [read_run_records(run_folder)["transforms"] for run_folder in (tmp_path / "first", tmp_path / "second")]
    assert records_as_written[0] != records_as_written[1]
    assert report["number_of_runs_finished"] == 2
    assert report["number_of_checks"] == 14 + 14 + 5
    assert report["number_of_checks_passed"] == 33
    assert report["every_run_is_finished_and_every_check_passed"] is True

    text = format_report(report)
    assert "git commit of this script: made-up commit" in text
    assert "checkpoint files were read: yes" in text
    assert "made_up_resnet50          6 of 6       yes       1       0.2     11.000, 3.000, 3.000        all 14 ok" in text
    assert "RESULT: 2 of 2 runs finished; 33 of 33 checks ok." in text
    assert "Every run is finished and every check passed." in text
    assert "PROBLEM" not in text
    assert "effective_transforms.json compared, memory addresses left out" in text
    assert "The '2024 log' columns: same settings, nearly the same images." in text
    # the whole curve of the made-up run, ten epochs to a line
    assert "      1 to 6    11.000  8.000  5.000  4.000  4.500  3.000" in text
    assert "the 2024 log of this architecture has 15 epochs, the last at 3.356" in text
    assert "the 2024 log of this architecture has 10 epochs, the last at 3.830" in text
    # started 00:00:00, finished 00:10:00: a sixth of an hour on the clock, printed with one decimal
    assert "0.2 hours on the clock from the first start to the end" in text


@pytest.mark.parametrize("name_of_check, change", [
    ("every run ran at the same git commit", lambda records: records["starts"][0].update(git_commit="2" * 40)),
    ("every run used the same manifest", lambda records: (records["manifest"].update(manifest_sha256="b" * 64),
                                                             records["starts"][0].update(manifest_sha256="b" * 64))),
    ("every run ran with the same library versions",
     lambda records: records["starts"][0].update(environment=made_up_environment(torch_version="2.7.1+cu126"))),
    ("every run used the same DINO settings", lambda records: records["config"]["dino"].update(momentum_teacher=0.99)),
    ("every run used the same augmentation", lambda records: records["transforms"].update(local_crops_number=6)),
    ("every run used the same augmentation",
     lambda records: records["transforms"]["global_transfo2"]["gaussian_blur_settings"][0].update(probability=0.5)),
    ("every run used the same augmentation",
     lambda records: records["transforms"]["local_transfo"].update(
         text=records["transforms"]["local_transfo"]["text"].replace("size=(96, 96)", "size=(128, 128)"))),
])
def test_a_difference_between_runs_is_found(tmp_path, name_of_check, change):
    report = build_report(two_made_up_runs(tmp_path, change), read_checkpoint_files=False, git_commit="made-up commit")

    failed = [check["check"] for check in report["runs_compared_with_each_other"] if not check["passed"]]
    assert failed == [name_of_check]
    # Each run on its own is still in order: the fault lies between them.
    assert letters_that_failed(report["runs"][0]) == []
    assert letters_that_failed(report["runs"][1]) == []
    assert report["every_run_is_finished_and_every_check_passed"] is False
    assert "NOT every run is finished with every check passed." in format_report(report)


def test_one_run_alone_is_not_compared_with_anything(tmp_path):
    run_folder = write_run_folder(tmp_path / "run", made_up_records())
    report = build_report([run_folder], read_checkpoint_files=False, git_commit="made-up commit")
    assert report["runs_compared_with_each_other"] is None
    assert report["number_of_checks"] == 12
    assert "one run was given, so there is nothing to compare" in format_report(report)
    assert "checkpoint files were read: no (records only)" in format_report(report)


# --------------------------------------------------------------------------- what the script must never do, and what it relies on

def test_checking_a_run_changes_nothing_in_its_folder(tmp_path):
    run_folder = write_run_folder(tmp_path / "run", made_up_records())

    def hashes_of_every_file():
        return {name: sha256_of_file(os.path.join(run_folder, name)) for name in sorted(os.listdir(run_folder))}

    before = hashes_of_every_file()
    build_report([run_folder], read_checkpoint_files=True, git_commit="made-up commit")
    assert hashes_of_every_file() == before


def test_the_report_can_be_saved_as_json_and_read_back(tmp_path):
    run_folder = write_run_folder(tmp_path / "run", made_up_records())
    report = build_report([run_folder], read_checkpoint_files=True, git_commit="made-up commit")
    assert json.loads(json.dumps(report)) == report


def test_the_field_names_read_here_are_the_ones_a_real_run_writes(repo_root):
    # The made-up folders of these tests are only as good as their field names.
    # The environment record is produced for real:
    environment = collect_environment()
    for name in LIBRARY_VERSION_KEYS + ["host", "gpus_visible_to_this_run"]:
        assert name in environment
    assert sorted(made_up_environment().keys()) == sorted(environment.keys())

    # The other records are written by the pretraining script, which needs a GPU,
    # so its text is searched for the very names instead.
    script_text = (repo_root / "stage1" / "pretrain_dino.py").read_text()
    for name in ["started_at_utc", "git_commit", "resumed", "epochs_already_completed", "stop_after_epoch", "num_workers",
                 "open_file_limit", "manifest_sha256", "environment",                       # run_starts.jsonl
                 "images_in_manifest", "images_used_by_this_run",                            # manifest_used.json
                 "finished_at_utc", "epochs_completed", "git_commit_of_the_last_start",      # run_finished.json
                 "completed_epochs", "sha256",                                               # checkpoint_hashes.json
                 "source"]:                                                                  # starting_weights.json
        assert f'"{name}":' in script_text, name
    for line_of_the_epoch_log in ['log_stats = {f"train_{name}": value for name, value in train_stats.items()}',
                                  'log_stats["epoch"] = epoch',
                                  'log_stats["epoch_seconds"] = epoch_seconds',
                                  'log_stats["iterations"] = len(data_loader)']:
        assert line_of_the_epoch_log in script_text
    for record_file in ["effective_config.json", "effective_transforms.json", "manifest_used.json", "starting_weights.json",
                        "run_starts.jsonl", "log.txt", "checkpoint_hashes.json", "run_finished.json"]:
        assert f'"{record_file}"' in script_text, record_file

    # train_loss, train_lr and train_wd come from the names the fork's loop gives its three meters.
    loop_text = (repo_root / "dino_core" / "dino.py").read_text()
    for meter in ["metric_logger.update(loss=", "metric_logger.update(lr=", "metric_logger.update(wd="]:
        assert meter in loop_text


def test_made_up_records_are_read_back_as_written(tmp_path):
    records = made_up_records()
    run_folder = write_run_folder(tmp_path / "run", records)
    read_back = read_run_records(run_folder)
    assert read_back["epochs"] == records["epochs"]
    assert read_back["starts"] == records["starts"]
    assert read_back["config"] == records["config"]
    assert read_back["finished"]["epochs_completed"] == 6
    assert read_back["numbered_checkpoint_files"] == ["checkpoint_epoch_0002.pth", "checkpoint_epoch_0004.pth", "checkpoint_epoch_0006.pth"]
    assert MADE_UP_MANIFEST_SHA256 == read_back["manifest"]["manifest_sha256"]


def test_a_long_finding_is_printed_one_part_per_line():
    assert split_long_text("short; text") == ["short; text"]
    long_text = "a" * 60 + "; " + "b" * 60 + " | " + "c" * 60
    assert split_long_text(long_text) == ["a" * 60, "b" * 60, "c" * 60]


def test_memory_addresses_are_left_out_of_a_record_and_nothing_else_is():
    record = {
        "text": "Compose(\n    <utils.GaussianBlur object at 0x7f3a5c1d2b50>\n    <utils.Solarization object at 0x7F3A5C1D2C10>\n)",
        "gaussian_blur_settings": [{"probability": 0.1, "radius_min": 0.1}],
        "local_crops_number": 8,
        "list_of_texts": ["at 0xabc", "no address here"],
    }
    assert without_memory_addresses(record) == {
        "text": "Compose(\n    <utils.GaussianBlur object at ADDRESS>\n    <utils.Solarization object at ADDRESS>\n)",
        "gaussian_blur_settings": [{"probability": 0.1, "radius_min": 0.1}],
        "local_crops_number": 8,
        "list_of_texts": ["at ADDRESS", "no address here"],
    }
    # the record that was passed in is left as it was
    assert "0x7f3a5c1d2b50" in record["text"]


def test_two_descriptions_of_the_real_augmentation_differ_only_in_memory_addresses():
    # The real thing, built twice as two runs build it: the same settings give two
    # records that are not equal as written, and equal once the addresses are left out.
    first = describe_dino_augmentation(build_dino_augmentation([0.14, 1.0], [0.05, 0.14], 8))
    second = describe_dino_augmentation(build_dino_augmentation([0.14, 1.0], [0.05, 0.14], 8))
    assert " object at 0x" in first["global_transfo1"]["text"]
    assert without_memory_addresses(first) == without_memory_addresses(second)

    # Other settings are still seen as other settings.
    other_crops = describe_dino_augmentation(build_dino_augmentation([0.25, 1.0], [0.05, 0.25], 8))
    assert without_memory_addresses(other_crops) != without_memory_addresses(first)
    fewer_crops = describe_dino_augmentation(build_dino_augmentation([0.14, 1.0], [0.05, 0.14], 6))
    assert without_memory_addresses(fewer_crops) != without_memory_addresses(first)


# --------------------------------------------------------------------------- how far the weights moved

def test_relative_distance_by_hand_and_batch_norm_statistics_are_left_out():
    from stage2.check_pretraining_runs import relative_distance
    earlier = {
        "module.backbone.conv.weight": torch.full((2, 2), 1.0),
        "module.backbone.bn.weight": torch.full((4,), 1.0),
        "module.backbone.bn.running_mean": torch.full((4,), 5.0),          # a running statistic: left out
        "module.backbone.bn.num_batches_tracked": torch.tensor(7),         # a whole number: left out
        "module.head.weight": torch.full((3,), 2.0),
    }
    now = {
        "module.backbone.conv.weight": torch.full((2, 2), 1.1),
        "module.backbone.bn.weight": torch.full((4,), 1.1),
        "module.backbone.bn.running_mean": torch.full((4,), 50.0),
        "module.backbone.bn.num_batches_tracked": torch.tensor(700),
        "module.head.weight": torch.full((3,), 2.0),
    }
    # backbone: 8 weights went from 1.0 to 1.1, so the difference has length 0.1 x sqrt(8) and the earlier weights sqrt(8)
    assert relative_distance(now, earlier, "module.backbone.") == pytest.approx(0.1, rel=1e-5)
    # head: nothing moved
    assert relative_distance(now, earlier, "module.head.") == 0.0


def test_the_numbered_checkpoints_of_a_made_up_run_are_described_as_worked_out_by_hand(tmp_path):
    run_folder = write_run_folder(tmp_path / "run", made_up_records())
    report = build_report([run_folder], read_checkpoint_files=True, git_commit="made-up commit")
    rows = report["runs"][0]["numbered_checkpoints"]

    assert [row["after_epoch"] for row in rows] == [2, 4, 6]
    # The student's backbone weights are 1.1, 1.2 and 1.3 after epochs 2, 4 and 6 (held in single precision, hence rel=1e-5).
    assert rows[0]["student_backbone_moved_since_checkpoint_before"] is None
    assert rows[1]["student_backbone_moved_since_checkpoint_before"] == pytest.approx(0.1 / 1.1, rel=1e-5)
    assert rows[2]["student_backbone_moved_since_checkpoint_before"] == pytest.approx(0.1 / 1.2, rel=1e-5)
    # Its head stands still.
    assert [row["student_head_moved_since_checkpoint_before"] for row in rows] == [None, 0.0, 0.0]
    # The teacher's backbone is 0.05 below the student's, and its head is the student's.
    assert rows[0]["teacher_backbone_differs_from_student"] == pytest.approx(0.05 / 1.1, rel=1e-5)
    assert rows[2]["teacher_backbone_differs_from_student"] == pytest.approx(0.05 / 1.3, rel=1e-5)
    assert [row["teacher_head_differs_from_student"] for row in rows] == [0.0, 0.0, 0.0]
    assert [row["mixed_precision_scale"] for row in rows] == [32768.0, 32768.0, 32768.0]
    assert [row["steps_since_mixed_precision_scale_changed"] for row in rows] == [20, 40, 60]

    text = format_report(report)
    assert "WEIGHTS AT THE NUMBERED CHECKPOINTS (shown, not checked)" in text
    assert "            4         0.09091           0                      0.04167           0   3.277e+04                      40" in text

    # Without reading the checkpoint files there is no such table.
    report = build_report([run_folder], read_checkpoint_files=False, git_commit="made-up commit")
    assert report["runs"][0]["numbered_checkpoints"] is None
    assert "WEIGHTS AT THE NUMBERED CHECKPOINTS" not in format_report(report)
