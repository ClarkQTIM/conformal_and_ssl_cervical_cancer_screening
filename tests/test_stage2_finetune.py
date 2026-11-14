"""
Tests of the fine-tuning run itself (stage2/finetune.py, stage2/compare_two_runs.py).

Three groups:
  * the two rules of the loop (which epoch is kept, when to stop) and the 2024 learning-rate
    rule, on made-up sequences of numbers that can be followed by hand;
  * whole runs on made-up images with a made-up Stage 1 checkpoint, on the CPU: the same seed
    twice gives the same weights, another seed does not, and the records say what happened;
  * the checks a run makes before it starts.

The whole runs take about a minute together. They train real networks for a few steps on noise,
so their losses and metrics mean nothing; what is tested is the bookkeeping around them.
"""

import contextlib
import io
import json
import os

import pytest
import torch

from common.run_records import sha256_of_file
from made_up_stage2_inputs import (
    made_up_finetuning_config,
    write_made_up_images_and_input_list,
    write_made_up_stage1_checkpoint,
)
from stage2 import finetune
from stage2.compare_two_runs import compare_two_runs
from stage2.finetune import (
    BEST_MODEL_NAME,
    check_launch_environment,
    claim_empty_run_folder,
    is_new_best,
    load_rows_for_training,
    run_fine_tuning,
    should_stop_early,
    stop_unless_finite,
)
from stage2.input_list import write_input_list
from stage2.models import build_finetuning_model, sha256_of_tensors

# torch 2.2 announces that the `verbose` argument of the 2024 scheduler line will go away. The line is kept
# word for word, and the argument only makes the scheduler print a line when it cuts the learning rate.
pytestmark = pytest.mark.filterwarnings("ignore:The verbose parameter is deprecated:UserWarning")

RECORD_FILES_OF_A_FINISHED_RUN = [
    "best_metric_model.pth",
    "effective_config.json",
    "effective_recipe.json",
    "effective_transforms.json",
    "environment.json",
    "input_list_used.json",
    "log.txt",
    "model_architecture.txt",
    "pip_freeze.txt",
    "run_finished.json",
    "run_start.json",
    "seeds.json",
    "skipped_images.json",
    "starting_weights.json",
]


@pytest.fixture(scope="module", autouse=True)
def torch_switches_restored_afterwards():
    """A run switches torch to repeatable operations for the whole process. Put the switches back after this file."""
    before = (torch.are_deterministic_algorithms_enabled(), torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
    yield
    torch.use_deterministic_algorithms(before[0])
    torch.backends.cudnn.deterministic = before[1]
    torch.backends.cudnn.benchmark = before[2]


def read_json(path):
    with open(path) as json_file:
        return json.load(json_file)


def read_log(run_folder):
    with open(os.path.join(run_folder, "log.txt")) as log_file:
        return [json.loads(line) for line in log_file]


# --------------------------------------------------------------------------- the two rules of the loop

def follow_the_rules(metric_of_each_epoch, early_stopping_patience):
    """Apply the loop's two rules to a made-up list of selection metrics, as the loop does.

    Returns (the best epoch, the epoch after which training stops). Epochs are counted from 1.
    """
    best_metric = -float("inf")
    best_metric_epoch = -1
    for epoch, metric_value in enumerate(metric_of_each_epoch, start=1):
        if is_new_best(metric_value, best_metric):
            best_metric = metric_value
            best_metric_epoch = epoch
        if should_stop_early(epoch, best_metric_epoch, early_stopping_patience):
            return best_metric_epoch, epoch
    return best_metric_epoch, len(metric_of_each_epoch)


def test_a_tie_keeps_the_earlier_epoch():
    assert is_new_best(0.80, 0.79)
    assert not is_new_best(0.80, 0.80)
    assert not is_new_best(0.79, 0.80)
    assert is_new_best(0.0, -float("inf"))            # the first epoch is always a new best


def test_stopping_rule_on_the_example_of_its_docstring():
    """Patience 20, best metric at epoch 12: epochs 13 to 32 bring no new best, and training stops after epoch 32."""
    assert not should_stop_early(epoch=31, best_metric_epoch=12, early_stopping_patience=20)
    assert should_stop_early(epoch=32, best_metric_epoch=12, early_stopping_patience=20)
    assert not should_stop_early(epoch=12, best_metric_epoch=12, early_stopping_patience=20)


def test_the_rules_on_made_up_sequences():
    #                 epoch:  1     2     3     4     5     6     7
    metrics =               [0.70, 0.75, 0.74, 0.75, 0.73, 0.72, 0.90]
    # Patience 3: epoch 2 is the best (epoch 4 only ties it). Epochs 3, 4 and 5 bring no new best: stop after 5.
    assert follow_the_rules(metrics, early_stopping_patience=3) == (2, 5)
    # Patience 5: the 0.90 of epoch 7 arrives just in time (epochs 3 to 6 are only four epochs without a new best).
    assert follow_the_rules(metrics, early_stopping_patience=5) == (7, 7)
    # A metric that improves every epoch never triggers the rule: all epochs are run, the last one is kept.
    assert follow_the_rules([0.5, 0.6, 0.7, 0.8], early_stopping_patience=1) == (4, 4)
    # A metric that never improves after the first epoch: with patience 20, training stops after epoch 21.
    assert follow_the_rules([0.6] * 75, early_stopping_patience=20) == (1, 21)


def test_a_loss_or_metric_that_is_not_a_number_stops_the_run():
    stop_unless_finite("selection metric", 0.5, epoch=3)
    with pytest.raises(FloatingPointError, match="selection metric of epoch 3"):
        stop_unless_finite("selection metric", float("nan"), epoch=3)
    with pytest.raises(FloatingPointError):
        stop_unless_finite("validation loss", float("inf"), epoch=3)


def test_the_2024_learning_rate_rule_on_a_made_up_sequence_of_validation_losses():
    """The two lines of the 2024 run script, fed a made-up validation loss.

    The loss improves in epochs 1 to 3 and then stays at 0.5000. The rule tolerates 10 epochs
    without improvement and cuts the rate on the 11th: that is epoch 14. It then counts anew
    and cuts again 11 epochs later, at epoch 25. An improvement of less than 0.01 percent
    (0.50000 to 0.49999) does not count as one.
    """
    param_dict = {"lr": 1e-05}
    model = torch.nn.Linear(2, 2)
    # gray_zone/run_model.py lines 169-170, word for word
    optimizer = torch.optim.Adam(model.parameters(), param_dict['lr'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=10, verbose=True)

    validation_losses = [0.8, 0.6, 0.5] + [0.5] * 9 + [0.49999] + [0.5] * 13       # 26 epochs
    rate_after_epoch = {}
    for epoch, loss in enumerate(validation_losses, start=1):
        scheduler.step(torch.tensor(loss))           # the loop hands over a tensor, as in 2024
        rate_after_epoch[epoch] = optimizer.param_groups[0]["lr"]

    assert all(rate_after_epoch[epoch] == pytest.approx(1e-05) for epoch in range(1, 14))
    assert all(rate_after_epoch[epoch] == pytest.approx(1e-06) for epoch in range(14, 25))
    assert all(rate_after_epoch[epoch] == pytest.approx(1e-07) for epoch in range(25, 27))


# --------------------------------------------------------------------------- whole runs on made-up data

def start_made_up_run(folder, name, architecture, seed, num_workers, n_epochs, early_stopping_patience,
                      input_list=None, arm="dino"):
    """Run the real fine-tuning function on made-up inputs. Returns (the run's folder, what it printed).

    The DINO arm starts from a made-up Stage 1 checkpoint with random weights. The supervised arm
    downloads the ImageNet weights, so only a test marked `needs_internet` may ask for it.
    """
    if input_list is None:
        input_list = write_made_up_images_and_input_list(os.path.join(folder, "inputs"), {"train": 12, "val": 9, "test2": 3})
    input_list_csv, input_list_sha256, _rows = input_list
    if arm == "dino":
        checkpoint_path = write_made_up_stage1_checkpoint(os.path.join(folder, "stage1_run"), architecture, completed_epochs=2)
        checkpoint_epochs = 2
    else:
        checkpoint_path, checkpoint_epochs = None, None
    config = made_up_finetuning_config(
        architecture, arm, input_list_csv, checkpoint_path, checkpoint_epochs, os.path.join(folder, "runs"),
        n_epochs, early_stopping_patience)

    run_folder = os.path.join(folder, "runs", name)
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        run_fine_tuning(config, seed, input_list_sha256, num_workers, "cpu", "made-up commit", run_folder)
    return run_folder, printed.getvalue()


@pytest.fixture(scope="module")
def resnet50_runs(tmp_path_factory):
    """Three runs of the ResNet50, sharing one set of made-up inputs:
    seed 0 without workers, seed 0 again with two workers, and seed 1."""
    folder = str(tmp_path_factory.mktemp("resnet50_runs"))
    input_list = write_made_up_images_and_input_list(os.path.join(folder, "inputs"), {"train": 12, "val": 9, "test2": 3})
    runs = {}
    runs["seed 0"] = start_made_up_run(folder, "seed0_first_time", "resnet50", 0, 0, 3, 20, input_list)
    runs["seed 0 again"] = start_made_up_run(folder, "seed0_second_time", "resnet50", 0, 2, 3, 20, input_list)
    runs["seed 1"] = start_made_up_run(folder, "seed1", "resnet50", 1, 0, 1, 20, input_list)
    return runs


def test_a_run_writes_its_records_and_they_agree_with_each_other(resnet50_runs):
    run_folder, _printed = resnet50_runs["seed 0"]
    assert sorted(os.listdir(run_folder)) == RECORD_FILES_OF_A_FINISHED_RUN

    log = read_log(run_folder)
    end = read_json(os.path.join(run_folder, "run_finished.json"))
    assert [line["epoch"] for line in log] == [1, 2, 3]
    assert all(line["lr"] == 1e-05 and line["lr_after_this_epoch"] == 1e-05 for line in log)
    assert end["epochs_completed"] == 3 and end["maximum_epochs"] == 3
    assert end["stopped_early"] is False
    assert end["why_training_stopped"] == "the maximum number of epochs was reached"
    assert end["learning_rate_cuts"] == []

    # The kept epoch is the first epoch with the highest selection metric, by the log's own numbers.
    metrics = [line["val_metric"] for line in log]
    expected_best_epoch = metrics.index(max(metrics)) + 1
    assert end["best_metric_epoch"] == expected_best_epoch
    assert end["best_metric"] == max(metrics)
    assert [line["is_best_so_far"] for line in log].count(True) >= 1
    assert log[expected_best_epoch - 1]["is_best_so_far"] is True
    assert [line["epochs_without_improvement"] for line in log] == [line["epoch"] - line["best_metric_epoch"] for line in log]

    # The kept file holds the weights the network had after that epoch, and a fresh network takes them strictly.
    kept = torch.load(os.path.join(run_folder, BEST_MODEL_NAME), map_location="cpu", weights_only=True)
    assert sha256_of_tensors(kept) == log[expected_best_epoch - 1]["weights_sha256"] == end["best_metric_model_weights_sha256"]
    build_finetuning_model("resnet50", dropout_rate=0.1, number_of_classes=3).load_state_dict(kept, strict=True)
    assert len({line["weights_sha256"] for line in log}) == 3          # the weights changed in every epoch


def test_the_records_say_what_the_run_used(resnet50_runs):
    run_folder, _printed = resnet50_runs["seed 0"]

    used = read_json(os.path.join(run_folder, "input_list_used.json"))
    assert used["used_for_training"] == {"images": 12, "women": 12, "images by class": {"0": 4, "1": 4, "2": 4}}
    assert used["used_for_validation"] == {"images": 9, "women": 9, "images by class": {"0": 3, "1": 3, "2": 3}}
    assert used["rows_in_the_input_list"] == 24                        # the 3 test2 rows are in the list and are not used
    assert used["women_in_both_training_and_validation"] == 0

    weights = read_json(os.path.join(run_folder, "starting_weights.json"))
    assert weights["arm"] == "dino" and weights["architecture"] == "resnet50"
    assert weights["checkpoint_completed_epochs"] == 2
    assert weights["loading"] == {
        "backbone_tensors_loaded": 318,
        "head_tensors_left_at_their_seeded_starting_values": ["fc.weight", "fc.bias"],
    }
    assert len(weights["first_row_of_first_convolution_kernel"]) == 7      # a 7 x 7 kernel

    recipe = read_json(os.path.join(run_folder, "effective_recipe.json"))
    assert recipe["optimizer"]["class"] == "Adam"
    assert recipe["optimizer"]["settings"]["lr"] == 1e-05
    assert recipe["optimizer"]["settings"]["betas"] == [0.9, 0.999]
    assert recipe["optimizer"]["settings"]["weight_decay"] == 0
    assert recipe["scheduler"]["class"] == "ReduceLROnPlateau"
    assert (recipe["scheduler"]["mode"], recipe["scheduler"]["factor"], recipe["scheduler"]["patience"]) == ("min", 0.1, 10)
    assert recipe["loss"] == {"class": "KappaLoss", "n_classes": 3}
    assert recipe["dropout_layers_by_kind"] == {"Dropout2d": 16}
    assert recipe["early_stopping_patience"] == 20

    assert read_json(os.path.join(run_folder, "seeds.json"))["seed"] == 0
    assert read_json(os.path.join(run_folder, "effective_config.json"))["command_line"]["num_workers"] == 0
    assert read_json(os.path.join(run_folder, "skipped_images.json"))["images_skipped_during_training"] == 0
    switches = read_json(os.path.join(run_folder, "environment.json"))["repeatability_switches"]
    assert switches == {"torch_deterministic_algorithms": True, "cudnn_deterministic": True, "cudnn_benchmark": False}


def test_a_run_prints_and_records_no_image_name(resnet50_runs):
    run_folder, printed = resnet50_runs["seed 0"]
    assert "Training rows" in printed and "epoch 3/3" in printed and "Fine-tuning finished" in printed
    assert ".jpg" not in printed and "MADE_UP|" not in printed
    for file_name in RECORD_FILES_OF_A_FINISHED_RUN:
        if file_name.endswith(".json") or file_name.endswith(".txt"):
            with open(os.path.join(run_folder, file_name)) as record_file:
                text = record_file.read()
            assert ".jpg" not in text and "MADE_UP|" not in text, file_name


def test_the_same_seed_gives_the_same_run_whatever_the_number_of_workers(resnet50_runs):
    """The repeatability test of the analysis plan, here on the CPU. On the server it is done on the GPU."""
    result = compare_two_runs(resnet50_runs["seed 0"][0], resnet50_runs["seed 0 again"][0])
    assert result["workers_of_the_two_runs"] == [0, 2]
    assert result["epochs_in_the_first_run"] == result["epochs_in_the_second_run"] == 3
    assert result["first_epoch_that_differs"] is None
    assert result["weights_sha256_of_the_kept_model"][0] == result["weights_sha256_of_the_kept_model"][1]
    assert result["identical"] is True


def test_another_seed_gives_another_run(resnet50_runs):
    first = read_json(os.path.join(resnet50_runs["seed 0"][0], "starting_weights.json"))
    other = read_json(os.path.join(resnet50_runs["seed 1"][0], "starting_weights.json"))
    assert first["sha256_of_backbone_tensors"] == other["sha256_of_backbone_tensors"]     # the same pretrained backbone
    assert first["sha256_of_head_tensors"] != other["sha256_of_head_tensors"]             # another head
    assert read_log(resnet50_runs["seed 0"][0])[0]["weights_sha256"] != read_log(resnet50_runs["seed 1"][0])[0]["weights_sha256"]

    result = compare_two_runs(resnet50_runs["seed 0"][0], resnet50_runs["seed 1"][0])
    assert result["identical"] is False
    assert "the command lines differ in seed" in result["differences_in_what_the_runs_were_asked_to_do"]


@pytest.mark.parametrize("architecture, expected_dropout_layers", [
    ("densenet121", {"Dropout2d": 58}),
    ("efficientnet_v2_s", {"Dropout2d": 38, "Dropout": 1}),
])
def test_the_other_two_architectures_run_from_end_to_end(tmp_path, architecture, expected_dropout_layers):
    run_folder, _printed = start_made_up_run(str(tmp_path), "one_epoch", architecture, 0, 0, 1, 20)
    assert sorted(os.listdir(run_folder)) == RECORD_FILES_OF_A_FINISHED_RUN
    assert read_json(os.path.join(run_folder, "run_finished.json"))["epochs_completed"] == 1
    assert read_json(os.path.join(run_folder, "effective_recipe.json"))["dropout_layers_by_kind"] == expected_dropout_layers


def test_training_stops_when_the_selection_metric_stops_improving(tmp_path):
    """Every validation row points to one and the same image, with labels 0, 1, 2, 0, 1, 2.

    The network then gives every validation case the same scores, so both AUCs are exactly 0.5 in
    every epoch, whatever the weights. Epoch 1 is the best (0.5 beats nothing), epochs 2 and 3 only
    tie it, and with a patience of 2 training stops after epoch 3 of the 6 that were allowed.
    """
    inputs_folder = str(tmp_path / "inputs")
    input_list_csv, _sha256, rows = write_made_up_images_and_input_list(inputs_folder, {"train": 6, "val": 6})
    one_validation_image = [row for row in rows if row["partition"] == "val"][0]["image_path"]
    for row in rows:
        if row["partition"] == "val":
            row["image_path"] = one_validation_image
    write_input_list(input_list_csv, rows)
    input_list = (input_list_csv, sha256_of_file(input_list_csv), rows)

    run_folder, printed = start_made_up_run(str(tmp_path), "stops_early", "resnet50", 0, 0, 6, 2, input_list)

    log = read_log(run_folder)
    end = read_json(os.path.join(run_folder, "run_finished.json"))
    assert [line["val_metric"] for line in log] == [0.5, 0.5, 0.5]
    assert [line["is_best_so_far"] for line in log] == [True, False, False]
    assert [line["epochs_without_improvement"] for line in log] == [0, 1, 2]
    assert end["epochs_completed"] == 3 and end["maximum_epochs"] == 6
    assert end["stopped_early"] is True
    assert end["why_training_stopped"] == "the selection metric had not improved for 2 epochs"
    assert end["best_metric_epoch"] == 1 and end["best_metric"] == 0.5
    # The kept weights are those after epoch 1, not the later ones.
    assert end["best_metric_model_weights_sha256"] == log[0]["weights_sha256"] != log[2]["weights_sha256"]
    assert "the selection metric had not improved for 2 epochs" in printed

    # If the patience runs out at the very last epoch that was allowed, the run was not cut short.
    run_folder, _printed = start_made_up_run(str(tmp_path), "runs_to_the_end", "resnet50", 0, 0, 2, 1, input_list)
    end = read_json(os.path.join(run_folder, "run_finished.json"))
    assert end["epochs_completed"] == 2 and end["maximum_epochs"] == 2
    assert end["stopped_early"] is False
    assert end["why_training_stopped"] == "the maximum number of epochs was reached"


@pytest.mark.needs_internet
def test_for_one_seed_the_two_arms_differ_in_the_backbone_only(tmp_path):
    """Both arms of the ResNet50, seed 0, one epoch each. The supervised arm downloads the ImageNet weights.

    The head is the same in both arms, because the network is built in the same way after the same
    seeding. The backbone is not: ImageNet weights in one arm, the (here made-up) teacher in the other.
    """
    input_list = write_made_up_images_and_input_list(str(tmp_path / "inputs"), {"train": 6, "val": 6})
    supervised_folder, _printed = start_made_up_run(str(tmp_path), "supervised", "resnet50", 0, 0, 1, 20, input_list, arm="supervised")
    dino_folder, _printed = start_made_up_run(str(tmp_path), "dino", "resnet50", 0, 0, 1, 20, input_list, arm="dino")

    supervised = read_json(os.path.join(supervised_folder, "starting_weights.json"))
    dino = read_json(os.path.join(dino_folder, "starting_weights.json"))
    assert (supervised["arm"], dino["arm"]) == ("supervised", "dino")
    assert supervised["sha256_of_head_tensors"] == dino["sha256_of_head_tensors"]
    assert supervised["sha256_of_backbone_tensors"] != dino["sha256_of_backbone_tensors"]
    assert supervised["loading"] == dino["loading"]                    # the same 318 tensors were loaded in both
    assert read_json(os.path.join(supervised_folder, "seeds.json")) == read_json(os.path.join(dino_folder, "seeds.json"))
    assert read_json(os.path.join(supervised_folder, "effective_recipe.json")) == read_json(os.path.join(dino_folder, "effective_recipe.json"))


# --------------------------------------------------------------------------- the checks before a run

def test_a_run_must_be_started_with_the_launch_script(monkeypatch):
    for name, value in finetune.LAUNCH_VARIABLES.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    check_launch_environment()                                        # everything is set: no error

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")                 # two GPUs
    with pytest.raises(RuntimeError, match="exactly one GPU"):
        check_launch_environment()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")

    monkeypatch.delenv("NUMPY_MADVISE_HUGEPAGE")
    with pytest.raises(RuntimeError, match="NUMPY_MADVISE_HUGEPAGE"):
        check_launch_environment()
    monkeypatch.setenv("NUMPY_MADVISE_HUGEPAGE", "1")                 # set, but not as needed
    with pytest.raises(RuntimeError, match="NUMPY_MADVISE_HUGEPAGE"):
        check_launch_environment()


def test_launch_script_sets_every_variable_the_run_checks(repo_root):
    script = (repo_root / "launch" / "stage2_with_gpu.sh").read_text()
    for name, value in finetune.LAUNCH_VARIABLES.items():
        assert f"export {name}={value}\n" in script
    assert 'export CUDA_VISIBLE_DEVICES="$GPU_INDEX"\n' in script


def test_a_run_folder_is_claimed_once_and_a_second_start_is_refused(tmp_path, monkeypatch):
    run_folder = str(tmp_path / "new_run")
    claim_empty_run_folder(run_folder, "made-up commit")
    assert os.listdir(run_folder) == ["run_start.json"]                # the first record is there at once
    assert read_json(os.path.join(run_folder, "run_start.json"))["git_commit"] == "made-up commit"

    with pytest.raises(RuntimeError, match="A run is never resumed"):   # a second start of the same run
        claim_empty_run_folder(run_folder, "made-up commit")

    # Two starts at the same moment could both find the folder empty. Only one can create the first record.
    racing_folder = tmp_path / "started_twice_at_once"
    monkeypatch.setattr(os, "listdir", lambda folder: [])              # both starts "see" an empty folder
    claim_empty_run_folder(str(racing_folder), "first start")
    with pytest.raises(FileExistsError):
        claim_empty_run_folder(str(racing_folder), "second start")
    monkeypatch.undo()
    assert read_json(racing_folder / "run_start.json")["git_commit"] == "first start"


def test_a_mistyped_input_list_hash_stops_the_run_before_it_writes_anything(tmp_path):
    input_list_csv, _sha256, _rows = write_made_up_images_and_input_list(str(tmp_path / "inputs"), {"train": 6, "val": 6})
    config = made_up_finetuning_config("resnet50", "dino", input_list_csv, "/no/such/checkpoint.pth", 2, str(tmp_path / "runs"), 1, 20)
    run_folder = str(tmp_path / "runs" / "never_started")
    with pytest.raises(ValueError, match="not the expected one"):
        run_fine_tuning(config, 0, "0" * 64, 0, "cpu", "made-up commit", run_folder)
    assert not os.path.exists(run_folder)             # nothing was claimed, so the corrected command can simply be run


def run_settings_for(input_list_csv, maximum_per_class):
    return {"input_list_csv": input_list_csv, "maximum_number_of_images_per_class": maximum_per_class}


def test_rows_for_training_come_from_the_pinned_list_and_only_from_train_and_val(tmp_path):
    input_list_csv, sha256, _rows = write_made_up_images_and_input_list(str(tmp_path), {"train": 12, "val": 9, "test": 3, "test2": 3})

    train_rows, val_rows, record = load_rows_for_training(run_settings_for(input_list_csv, None), 3, sha256)
    assert {row["partition"] for row in train_rows} == {"train"} and len(train_rows) == 12
    assert {row["partition"] for row in val_rows} == {"val"} and len(val_rows) == 9
    assert record["rows_in_the_input_list"] == 27 and record["input_list_sha256"] == sha256

    with pytest.raises(ValueError, match="not the expected one"):
        load_rows_for_training(run_settings_for(input_list_csv, None), 3, "0" * 64)

    # A smoke test takes the first rows of each class: 2 per class is 6 training and 6 validation rows.
    train_rows, val_rows, record = load_rows_for_training(run_settings_for(input_list_csv, 2), 3, sha256)
    assert [row["label"] for row in train_rows] == [0, 1, 2, 0, 1, 2]
    assert record["used_for_training"]["images"] == 6 and record["used_for_validation"]["images"] == 6
    assert record["maximum_number_of_images_per_class"] == 2


def test_a_list_that_cannot_be_trained_on_stops_the_run_with_counts_only(tmp_path):
    input_list_csv, _sha256, rows = write_made_up_images_and_input_list(str(tmp_path), {"train": 6, "val": 6})

    one_woman_in_both = [dict(row) for row in rows]
    one_woman_in_both[7]["woman"] = one_woman_in_both[0]["woman"]
    write_input_list(input_list_csv, one_woman_in_both)
    with pytest.raises(ValueError, match="1 women have images in both") as error:
        load_rows_for_training(run_settings_for(input_list_csv, None), 3, sha256_of_file(input_list_csv))
    assert "MADE_UP" not in str(error.value)

    one_file_gone = [dict(row) for row in rows]
    one_file_gone[2]["image_path"] = str(tmp_path / "images" / "not_there.jpg")
    write_input_list(input_list_csv, one_file_gone)
    with pytest.raises(FileNotFoundError, match="1 image files of the input list are not on disk") as error:
        load_rows_for_training(run_settings_for(input_list_csv, None), 3, sha256_of_file(input_list_csv))
    assert "not_there" not in str(error.value)

    no_validation_rows = [dict(row) for row in rows if row["partition"] == "train"]
    write_input_list(input_list_csv, no_validation_rows)
    with pytest.raises(ValueError, match="no training rows or no validation rows"):
        load_rows_for_training(run_settings_for(input_list_csv, None), 3, sha256_of_file(input_list_csv))
