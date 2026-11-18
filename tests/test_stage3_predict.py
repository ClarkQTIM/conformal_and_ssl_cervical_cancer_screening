"""
Tests of the prediction script (stage3/predict.py), on the CPU with made-up images.

One made-up ResNet50 is fine-tuned for one epoch on noise (the real fine-tuning function, a made-up
Stage 1 checkpoint), and its made-up `test2` images are predicted twice: once without loading
workers and once with two. The network has learnt nothing, so its probabilities mean nothing;
what is tested is that the file holds what the network gives, for the right images, repeatably,
and that the script refuses inputs that are not what the run recorded.

The made-up partition has 7 images and the batch size is 4, so the second batch is a short one.
"""

import contextlib
import io
import json
import os
import shutil

import pytest
import torch

from common.run_records import sha256_of_file
from finetune_core.loop import monte_carlo_it
from made_up_stage2_inputs import write_made_up_images_and_input_list
from stage2.finetune import BEST_MODEL_NAME
from stage2.finetune_dataset import FineTuningDataset
from stage2.input_list import rows_of_partition
from stage2.models import build_finetuning_model
from stage3.predict import (
    PREDICTION_FILE_NAME,
    load_prediction_config,
    predict_run,
    read_finished_run,
    seed_monte_carlo_passes_of_batch,
)
from stage3.prediction_file import mean_of_passes, read_prediction_file
from test_stage2_finetune import start_made_up_run

pytestmark = pytest.mark.filterwarnings("ignore:The verbose parameter is deprecated:UserWarning")

NUMBER_OF_PASSES = 5
BATCH_SIZE = 4


@pytest.fixture(scope="module", autouse=True)
def torch_switches_restored_afterwards():
    """A prediction switches torch to repeatable operations for the whole process. Put the switches back after this file."""
    before = (torch.are_deterministic_algorithms_enabled(), torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
    yield
    torch.use_deterministic_algorithms(before[0])
    torch.backends.cudnn.deterministic = before[1]
    torch.backends.cudnn.benchmark = before[2]


def made_up_prediction_config(predictions_folder, partition="test2"):
    return {
        "partition": partition,
        "monte_carlo_passes": NUMBER_OF_PASSES,
        "batch_size": BATCH_SIZE,
        "predictions_folder": predictions_folder,
        "maximum_number_of_images_per_class": None,
    }


def predict_quietly(config, run_folder, input_list_sha256, num_workers, output_folder):
    """Run the real prediction function. Returns (its record, what it printed)."""
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        record = predict_run(config, run_folder, input_list_sha256, num_workers, "cpu", "made-up commit", output_folder)
    return record, printed.getvalue()


@pytest.fixture(scope="module")
def made_up(tmp_path_factory):
    """A finished made-up run and two predictions of its `test2` images (no workers; two workers)."""
    folder = str(tmp_path_factory.mktemp("stage3"))
    input_list = write_made_up_images_and_input_list(os.path.join(folder, "inputs"), {"train": 12, "val": 9, "test2": 7})
    input_list_csv, input_list_sha256, all_rows = input_list
    run_folder, _printed = start_made_up_run(folder, "resnet50_dino_seed0", "resnet50", 0, 0, 1, 20, input_list)

    predictions_folder = os.path.join(folder, "predictions")
    config = made_up_prediction_config(predictions_folder)
    first_folder = os.path.join(predictions_folder, "first_time")
    second_folder = os.path.join(predictions_folder, "second_time_two_workers")
    first_record, first_printed = predict_quietly(config, run_folder, input_list_sha256, 0, first_folder)
    second_record, _second_printed = predict_quietly(config, run_folder, input_list_sha256, 2, second_folder)
    return {
        "folder": folder, "run_folder": run_folder, "config": config,
        "input_list_sha256": input_list_sha256, "test2_rows": rows_of_partition(all_rows, "test2"), "all_rows": all_rows,
        "first_folder": first_folder, "second_folder": second_folder,
        "first_record": first_record, "second_record": second_record, "first_printed": first_printed,
        "predictions": read_prediction_file(os.path.join(first_folder, PREDICTION_FILE_NAME), 3, NUMBER_OF_PASSES),
    }


def kept_network_of(run_folder):
    """Build the run's network and load its kept weights, independently of the prediction script."""
    model = build_finetuning_model("resnet50", 0.1, 3)
    model.load_state_dict(torch.load(os.path.join(run_folder, BEST_MODEL_NAME), map_location="cpu", weights_only=True))
    return model


# --------------------------------------------------------------------------- what the file holds

def test_the_file_has_one_row_for_every_image_of_the_partition_and_for_no_other(made_up):
    predictions = made_up["predictions"]
    expected = {row["image_name"]: row for row in made_up["test2_rows"]}
    assert len(predictions) == 7
    assert {row["image_name"] for row in predictions} == set(expected.keys())
    for row in predictions:
        assert row["partition"] == "test2"                               # the true partition name (handoff A5)
        assert row["label"] == expected[row["image_name"]]["label"]
        assert row["woman"] == expected[row["image_name"]]["woman"]


def test_the_plain_pass_is_what_the_kept_network_gives_for_that_image(made_up):
    """Image number 5 of the partition sits in the short second batch. Run it alone through the kept network."""
    model = kept_network_of(made_up["run_folder"])
    model.eval()
    dataset = FineTuningDataset(made_up["test2_rows"], with_random_steps=False, run_seed=0)
    image, label, position = dataset[5]
    with torch.no_grad():
        expected = torch.nn.Softmax(dim=1)(model(image.unsqueeze(0)))[0].tolist()
    row = {r["image_name"]: r for r in made_up["predictions"]}[made_up["test2_rows"][5]["image_name"]]
    assert row["label"] == label and position == 5
    assert row["plain"] == pytest.approx(expected, abs=1e-5)


def test_the_stored_mean_is_the_mean_of_the_passes_and_the_passes_are_not_all_alike(made_up):
    predictions = made_up["predictions"]
    for row in predictions:
        assert len(row["passes"]) == NUMBER_OF_PASSES
        assert row["mc_mean"] == mean_of_passes(row["passes"])
        # by hand for the first class: add the five numbers and divide by five
        assert row["mc_mean"][0] == pytest.approx(sum(one_pass[0] for one_pass in row["passes"]) / 5)
    # Dropout is on in the Monte Carlo passes: for at least one image two passes differ, and a pass differs from the plain pass.
    assert any(row["passes"][0] != row["passes"][1] for row in predictions)
    assert any(row["passes"][0] != row["plain"] for row in predictions)
    assert made_up["first_record"]["what_was_written"]["rows_whose_first_monte_carlo_pass_differs_from_the_plain_pass"] > 0


def test_the_passes_of_the_second_batch_follow_from_the_seed_and_the_batch_number_alone(made_up):
    """Redo the 5 passes of the second batch (images 4, 5 and 6) by hand: seed for batch number 1, then the 2024 function."""
    model = kept_network_of(made_up["run_folder"])
    model.eval()
    dataset = FineTuningDataset(made_up["test2_rows"], with_random_steps=False, run_seed=0)
    images = torch.stack([dataset[position][0] for position in (4, 5, 6)])

    run_seed = read_finished_run(made_up["run_folder"])["seed"]
    assert run_seed == 0
    seed_monte_carlo_passes_of_batch(run_seed, batch_number=1)
    passes_by_hand = monte_carlo_it(model, images, NUMBER_OF_PASSES, torch.nn.Softmax(dim=1))     # 5 passes x 3 images x 3 classes

    by_name = {row["image_name"]: row for row in made_up["predictions"]}
    for index_in_batch, position in enumerate((4, 5, 6)):
        row = by_name[made_up["test2_rows"][position]["image_name"]]
        for pass_number in range(NUMBER_OF_PASSES):
            assert row["passes"][pass_number] == pytest.approx(passes_by_hand[pass_number][index_in_batch], abs=1e-6)
    # another batch number gives other masks
    assert seed_monte_carlo_passes_of_batch(0, 1) != seed_monte_carlo_passes_of_batch(0, 2)
    assert seed_monte_carlo_passes_of_batch(0, 1) != seed_monte_carlo_passes_of_batch(1, 1)


def test_predicting_again_gives_the_same_file_whatever_the_number_of_workers(made_up):
    first = sha256_of_file(os.path.join(made_up["first_folder"], PREDICTION_FILE_NAME))
    second = sha256_of_file(os.path.join(made_up["second_folder"], PREDICTION_FILE_NAME))
    assert first == second
    assert made_up["first_record"]["prediction_file_sha256"] == first
    assert made_up["second_record"]["prediction_file_sha256"] == second


# --------------------------------------------------------------------------- the records and what is printed

def test_the_record_says_what_was_predicted_with_what(made_up):
    record = made_up["first_record"]
    end_of_run = json.load(open(os.path.join(made_up["run_folder"], "run_finished.json")))
    assert record["rows_written"] == 7 and record["images_skipped"] == 0
    assert record["model"]["best_metric_model_file_sha256"] == end_of_run["best_metric_model_file_sha256"]
    assert record["model"]["best_metric_model_weights_sha256"] == end_of_run["best_metric_model_weights_sha256"]
    assert record["model"]["architecture"] == "resnet50" and record["model"]["arm"] == "dino" and record["model"]["seed"] == 0
    assert record["model"]["dropout_layers_by_kind"] == {"Dropout2d": 16}
    assert record["input_list"]["input_list_sha256"] == made_up["input_list_sha256"]
    assert record["input_list"]["partition"] == "test2"
    assert record["monte_carlo"]["passes"] == NUMBER_OF_PASSES and record["monte_carlo"]["batch_size"] == BATCH_SIZE
    assert record["monte_carlo"]["batches"] == 2                          # 7 images, 4 at a time
    assert record["what_was_written"]["probability_columns_per_row"] == 3 + 3 + 3 * NUMBER_OF_PASSES
    assert record["what_was_written"]["largest_distance_of_a_plain_pass_sum_from_1"] < 1e-5
    for name in ["prediction_record.json", "effective_config.json", "effective_transforms.json", "environment.json",
                 "pip_freeze.txt", "run_start.json", PREDICTION_FILE_NAME]:
        assert os.path.isfile(os.path.join(made_up["first_folder"], name))


def test_the_analysis_can_read_what_the_prediction_wrote(made_up):
    """The analysis (stage4/six_experiments.py) checks a prediction file against the record written with it.

    This test hands it a folder written by the real prediction function, so that a change to the
    record's entries here cannot go unnoticed there.
    """
    from stage4.six_experiments import read_predictions_of_one_model

    expected_run = {"run_name": "resnet50_dino_seed0", "architecture": "resnet50", "arm": "dino"}
    rows_by_image_name, about_the_model = read_predictions_of_one_model(
        made_up["first_folder"], expected_run, "test2", 3, NUMBER_OF_PASSES, smoke_test=False)
    assert sorted(rows_by_image_name.keys()) == sorted(row["image_name"] for row in made_up["test2_rows"])
    record = made_up["first_record"]
    assert about_the_model["seed"] == 0
    assert about_the_model["prediction_file_sha256"] == record["prediction_file_sha256"]
    assert about_the_model["best_metric_model_weights_sha256"] == record["model"]["best_metric_model_weights_sha256"]
    assert about_the_model["best_metric_epoch"] == record["model"]["best_metric_epoch"]
    assert about_the_model["input_list_sha256"] == made_up["input_list_sha256"]
    assert about_the_model["whole_partition_was_predicted"] is True
    assert about_the_model["git_commit_of_the_prediction"] == "made-up commit"
    assert about_the_model["rows"] == 7

    with pytest.raises(ValueError, match="the prediction record says arm 'dino', the config expects 'supervised'"):
        read_predictions_of_one_model(made_up["first_folder"], dict(expected_run, arm="supervised"), "test2", 3,
                                      NUMBER_OF_PASSES, smoke_test=False)


def test_nothing_printed_names_an_image_or_gives_a_result(made_up):
    printed = made_up["first_printed"]
    assert "partition test2" in printed and "Wrote 7 rows" in printed and "No image was skipped" in printed
    for row in made_up["all_rows"]:
        assert row["image_name"] not in printed
        assert row["woman"] not in printed
    assert "accuracy" not in printed.lower() and "auc" not in printed.lower()


# --------------------------------------------------------------------------- inputs that are refused

def copy_of_the_run(made_up, tmp_path):
    copy = str(tmp_path / "copy_of_run")
    shutil.copytree(made_up["run_folder"], copy)
    return copy


def test_a_kept_model_file_that_was_changed_is_refused_and_nothing_is_written(made_up, tmp_path):
    run_copy = copy_of_the_run(made_up, tmp_path)
    model_path = os.path.join(run_copy, BEST_MODEL_NAME)
    content = bytearray(open(model_path, "rb").read())
    content[-1] ^= 1                                                     # change one bit of the last byte
    open(model_path, "wb").write(bytes(content))
    output_folder = str(tmp_path / "predictions")
    with pytest.raises(ValueError, match="is not the file the run recorded"):
        predict_quietly(made_up["config"], run_copy, made_up["input_list_sha256"], 0, output_folder)
    assert not os.path.exists(output_folder)


def test_a_run_that_did_not_finish_is_refused(made_up, tmp_path):
    run_copy = copy_of_the_run(made_up, tmp_path)
    os.remove(os.path.join(run_copy, "run_finished.json"))
    with pytest.raises(FileNotFoundError, match="is not a finished fine-tuning run"):
        predict_quietly(made_up["config"], run_copy, made_up["input_list_sha256"], 0, str(tmp_path / "predictions"))


def test_another_input_list_than_the_one_the_run_was_trained_from_is_refused(made_up, tmp_path):
    output_folder = str(tmp_path / "predictions")
    with pytest.raises(ValueError, match="trained from another input list"):
        predict_quietly(made_up["config"], made_up["run_folder"], "0" * 64, 0, output_folder)
    assert not os.path.exists(output_folder)


def test_a_folder_that_already_holds_a_prediction_is_refused(made_up):
    with pytest.raises(RuntimeError, match="already holds"):
        predict_quietly(made_up["config"], made_up["run_folder"], made_up["input_list_sha256"], 0, made_up["first_folder"])


def test_the_config_has_no_defaults_and_names_the_partitions_that_may_be_predicted(tmp_path, repo_root):
    assert load_prediction_config(str(repo_root / "configs" / "stage3_test2.json"))["partition"] == "test2"
    assert load_prediction_config(str(repo_root / "configs" / "stage3_test2.json"))["monte_carlo_passes"] == 50
    assert load_prediction_config(str(repo_root / "configs" / "stage3_smoke_test_val.json"))["partition"] == "val"

    def config_file(changes, without=None):
        config = made_up_prediction_config("/made/up")
        config.update(changes)
        if without is not None:
            del config[without]
        path = str(tmp_path / "config.json")
        json.dump(config, open(path, "w"))
        return path

    with pytest.raises(ValueError, match="missing keys \\['batch_size'\\]"):
        load_prediction_config(config_file({}, without="batch_size"))
    with pytest.raises(ValueError, match="unexpected keys \\['mc_passes'\\]"):
        load_prediction_config(config_file({"mc_passes": 50}))
    for partition in ["test", "train"]:                                   # Test Set 1 and the training images are never predicted
        with pytest.raises(ValueError, match="partition must be one of"):
            load_prediction_config(config_file({"partition": partition}))
    with pytest.raises(ValueError, match="at least 1"):
        load_prediction_config(config_file({"monte_carlo_passes": 0}))
