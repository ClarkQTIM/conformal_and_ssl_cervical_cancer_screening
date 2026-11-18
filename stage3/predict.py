"""
Predict one partition with one fine-tuned network: a plain pass and the Monte Carlo passes.

    launch/stage2_with_gpu.sh 0 python stage3/predict.py \
        --config configs/stage3_test2.json \
        --run-folder <a finished fine-tuning run, for example .../stage2/runs/densenet121_supervised_seed0> \
        --input-list-sha256 <SHA-256 of the input list> \
        --num-workers 8 --device cuda:0

It writes into <predictions_folder>/<name of the run>, which must be new or empty.

THE GATE: the analysis plan must be approved by Chris before this script is run on
`test2`. On `val` (the smoke config) it may be run at any time: `val` was already
used to choose each run's kept epoch.

Why this file exists
--------------------
It replaces `gray_zone/evaluate.py` lines 27 to 101, the 2024 function that ran a
model over the test table and saved its predictions. Two lines of that function
are kept as they were (marked below), and the function that makes the Monte
Carlo passes is the 2024 one (`finetune_core/loop.py`, copied word for word from
evaluate.py lines 108 to 130).

What differs from 2024
----------------------
  * The network is the one the run trained: the kept file is checked against the
    two hashes in the run's own record, and every tensor must load (handoff T8).
  * Images are prepared by the one definition of `stage2/image_steps.py`, the same
    as in training (handoff T1, T2). Nothing depends on a model's name.
  * The Monte Carlo passes are seeded (analysis plan, section 7: "a seed fixes
    everything random"). Before the 50 passes of each batch, torch's random numbers
    are set from the run's seed and the batch's number, so predicting again gives
    the same file. In 2024 the passes were not seeded.
  * A row is matched to its image by the image's position, which the dataset
    hands back with every image, and every position must arrive exactly once.
    2024 joined on the image name after collecting names batch by batch.
  * The file carries the true partition name (handoff A5), every probability in a
    column of its own, and the mean of the Monte Carlo passes (see
    `stage3/prediction_file.py`).
  * The `try`/bare `except` that guessed whether a model returns a dictionary is
    gone (evaluate.py lines 66 to 69): the three networks return a plain tensor.
  * This script computes no accuracy and no AUC and prints none. It prints
    counts. What the predictions say is the business of the analysis, which
    follows the analysis plan.

Repeatability
-------------
For a given run, input list, batch size and kind of GPU, the file comes out the
same every time, whatever the number of loading workers. With another batch size
the Monte Carlo passes draw other dropout masks: the batch size is a setting of
the config and is recorded.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from common.environment_record import pip_freeze_text  # noqa: E402
from common.run_records import current_git_commit_of_clean_repo, sha256_of_file, write_json_file  # noqa: E402
from finetune_core.loop import monte_carlo_it  # noqa: E402
from stage2.finetune import (  # noqa: E402
    BEST_MODEL_NAME,
    check_launch_environment,
    claim_empty_run_folder,
    collect_stage2_environment,
    count_images_women_and_classes,
    utc_now_text,
)
from stage2.finetune_dataset import FineTuningDataset  # noqa: E402
from stage2.image_steps import describe_image_steps  # noqa: E402
from stage2.input_list import first_rows_of_each_class, read_input_list, rows_of_partition  # noqa: E402
from stage2.models import build_finetuning_model, check_every_dropout_layer_has_the_rate, count_dropout_layers_by_kind, sha256_of_tensors  # noqa: E402
from stage2.seeding import describe_repeatability_switches, seed_sequence_for, switch_on_repeatable_computation  # noqa: E402
from stage3.prediction_file import IDENTITY_COLUMNS, build_prediction_row, prediction_file_columns, write_prediction_file  # noqa: E402

PREDICTION_FILE_NAME = "predictions.csv"

CONFIG_KEYS = ["partition", "monte_carlo_passes", "batch_size", "predictions_folder", "maximum_number_of_images_per_class"]
# `test2` is what the paper's experiments use. `val` exists for smoke tests of this script.
# `test` (PAVE Test Set 1) is not predicted (analysis plan, section 8), and `train` never.
PARTITIONS_THAT_MAY_BE_PREDICTED = ["test2", "val"]

# The purposes 1 to 5 are in `stage2/seeding.py`. This one continues that list; it is defined here so
# that no file a fine-tuning run executes had to change for it.
PURPOSE_MONTE_CARLO_PASSES_OF_ONE_BATCH = 6


# --------------------------------------------------------------------------- settings

def load_prediction_config(config_path):
    """Read a prediction config file and stop if anything about it is not as expected. There are no defaults."""
    with open(config_path) as config_file:
        config = json.load(config_file)
    missing_keys = sorted(set(CONFIG_KEYS) - set(config.keys()))
    extra_keys = sorted(set(config.keys()) - set(CONFIG_KEYS))
    if len(missing_keys) > 0 or len(extra_keys) > 0:
        raise ValueError(f"prediction config: missing keys {missing_keys}, unexpected keys {extra_keys}")
    if config["partition"] not in PARTITIONS_THAT_MAY_BE_PREDICTED:
        raise ValueError(f"partition must be one of {PARTITIONS_THAT_MAY_BE_PREDICTED}, not {config['partition']!r}")
    if config["monte_carlo_passes"] < 1 or config["batch_size"] < 1:
        raise ValueError("monte_carlo_passes and batch_size must be at least 1")
    maximum_per_class = config["maximum_number_of_images_per_class"]
    if maximum_per_class is not None and maximum_per_class < 1:
        raise ValueError("maximum_number_of_images_per_class must be null (use every image) or a positive number")
    return config


# --------------------------------------------------------------------------- the fine-tuning run that is predicted with

def read_json(path):
    with open(path) as json_file:
        return json.load(json_file)


def read_finished_run(run_folder):
    """Read from a fine-tuning run's own records what a prediction needs. Stops if the run did not finish.

    Returns a dictionary with the run's config (as the run recorded it), its seed, its end record and
    the SHA-256 of the input list it was trained from.
    """
    needed_files = ["effective_config.json", "input_list_used.json", "run_finished.json", BEST_MODEL_NAME]
    missing_files = [name for name in needed_files if not os.path.isfile(os.path.join(run_folder, name))]
    if len(missing_files) > 0:
        raise FileNotFoundError(
            f"{run_folder} is not a finished fine-tuning run: it has no {missing_files}"
        )
    end_record = read_json(os.path.join(run_folder, "run_finished.json"))
    return {
        "name": os.path.basename(os.path.normpath(run_folder)),
        "config": read_json(os.path.join(run_folder, "effective_config.json"))["config"],
        "seed": end_record["seed"],
        "end_record": end_record,
        "input_list_sha256": read_json(os.path.join(run_folder, "input_list_used.json"))["input_list_sha256"],
    }


def load_kept_model(run_folder, finished_run):
    """Build the run's network and load the weights it kept. Returns (the network, a record).

    The kept file is checked twice against the run's end record before it is used: the hash of the
    file, and the hash of the tensors in it. Then every tensor must fit the network: torch's
    `load_state_dict` is strict unless told otherwise, and it is not told otherwise here.
    """
    end_record = finished_run["end_record"]
    model_path = os.path.join(run_folder, BEST_MODEL_NAME)
    file_sha256 = sha256_of_file(model_path)
    if file_sha256 != end_record["best_metric_model_file_sha256"]:
        raise ValueError(f"{BEST_MODEL_NAME} is not the file the run recorded: its SHA-256 differs from run_finished.json")
    kept_weights = torch.load(model_path, map_location="cpu", weights_only=True)
    weights_sha256 = sha256_of_tensors(kept_weights)
    if weights_sha256 != end_record["best_metric_model_weights_sha256"]:
        raise ValueError(f"{BEST_MODEL_NAME} does not hold the weights the run recorded for its best epoch")

    run_settings = finished_run["config"]["run"]
    recipe = finished_run["config"]["recipe"]
    model = build_finetuning_model(run_settings["architecture"], recipe["dropout_rate"], recipe["n_class"])
    model.load_state_dict(kept_weights)
    check_every_dropout_layer_has_the_rate(model, recipe["dropout_rate"])

    record = {
        "run_folder": os.path.abspath(run_folder),
        "run_name": finished_run["name"],
        "architecture": run_settings["architecture"],
        "arm": run_settings["arm"],
        "seed": finished_run["seed"],
        "git_commit_of_the_run": end_record["git_commit"],
        "best_metric_epoch": end_record["best_metric_epoch"],
        "epochs_completed": end_record["epochs_completed"],
        "best_metric_model_file_sha256": file_sha256,
        "best_metric_model_weights_sha256": weights_sha256,
        "tensors_loaded": len(kept_weights),
        "dropout_rate": recipe["dropout_rate"],
        "dropout_layers_by_kind": count_dropout_layers_by_kind(model),
    }
    return model, record


# --------------------------------------------------------------------------- the rows that are predicted

def load_rows_to_predict(finished_run, partition, maximum_per_class, expected_input_list_sha256):
    """Read the input list (checking its SHA-256) and return the rows of one partition and a record.

    The list must be the one the run was trained from: the run's own record names its SHA-256.
    """
    if finished_run["input_list_sha256"] != expected_input_list_sha256:
        raise ValueError("the run was trained from another input list than the one named on the command line")
    run_settings = finished_run["config"]["run"]
    number_of_classes = finished_run["config"]["recipe"]["n_class"]
    all_rows, input_list_sha256 = read_input_list(run_settings["input_list_csv"], expected_input_list_sha256)
    rows = rows_of_partition(all_rows, partition)
    if maximum_per_class is not None:
        # Smoke tests only. The config for the real predictions has null here.
        rows = first_rows_of_each_class(rows, maximum_per_class, number_of_classes)
    if len(rows) == 0:
        raise ValueError(f"the input list has no rows of the partition {partition!r}")
    labels_outside_the_classes = sum(1 for row in rows if not (0 <= row["label"] < number_of_classes))
    if labels_outside_the_classes > 0:
        raise ValueError(f"{labels_outside_the_classes} rows have a label outside 0 to {number_of_classes - 1}")
    files_not_on_disk = sum(1 for row in rows if not os.path.isfile(row["image_path"]))
    if files_not_on_disk > 0:
        raise FileNotFoundError(f"{files_not_on_disk} image files of the input list are not on disk")
    record = {
        "input_list_csv": run_settings["input_list_csv"],
        "input_list_sha256": input_list_sha256,
        "partition": partition,
        "maximum_number_of_images_per_class": maximum_per_class,
        "predicted": count_images_women_and_classes(rows, number_of_classes),
        "rows_with_a_cut_box": sum(row["box_was_cut"] for row in rows),
    }
    return rows, record


# --------------------------------------------------------------------------- the passes

def seed_monte_carlo_passes_of_batch(run_seed, batch_number):
    """Set torch's random numbers for the Monte Carlo passes of one batch. Returns the number used.

    The dropout masks of a batch's 50 passes then depend on the run's seed and on the batch's
    number (counted from 0), and on nothing that happened before.
    """
    number = int(seed_sequence_for(run_seed, PURPOSE_MONTE_CARLO_PASSES_OF_ONE_BATCH, 0, batch_number).generate_state(1)[0])
    torch.manual_seed(number)
    return number


def predict_every_image(model, loader, number_of_rows, number_of_passes, run_seed, device, act):
    """Run every image through the network: once plainly, and `number_of_passes` times with dropout on.

    Returns two dictionaries keyed by the image's position in the rows:
        plain[position]    the probabilities of the plain pass, one per class
        passes[position]   one list per Monte Carlo pass, each with one probability per class
    Stops if a position arrives twice or is missing at the end.
    """
    plain = {}
    passes = {}
    model.eval()
    with torch.no_grad():
        for batch_number, (images, _labels, positions) in enumerate(loader):
            images = images.to(device)

            # gray_zone/evaluate.py line 69: the plain pass, dropout off
            pred_prob = act(model(images)).detach().cpu().numpy().tolist()

            seed_monte_carlo_passes_of_batch(run_seed, batch_number)
            # gray_zone/evaluate.py line 81, with the number of passes named instead of a bare 50.
            # The result has one entry per pass, each with one entry per image of the batch.
            mc_pred = monte_carlo_it(model, images, number_of_passes, act)

            for index_in_batch, position in enumerate(positions.tolist()):
                if position in plain:
                    raise RuntimeError(f"the image at position {position} was predicted twice")
                plain[position] = pred_prob[index_in_batch]
                passes[position] = [one_pass[index_in_batch] for one_pass in mc_pred]

    if sorted(plain.keys()) != list(range(number_of_rows)):
        raise RuntimeError("not every image was predicted exactly once")
    return plain, passes


def describe_probabilities(prediction_rows, number_of_classes, number_of_passes):
    """Aggregate facts about the written probabilities, for the record. No accuracy, no image names."""
    probability_names = prediction_file_columns(number_of_classes, number_of_passes)[len(IDENTITY_COLUMNS):]
    every_value = [row[name] for row in prediction_rows for name in probability_names]
    sums_of_plain = [sum(row[f"plain_p{k}"] for k in range(number_of_classes)) for row in prediction_rows]
    sums_of_mean = [sum(row[f"mc_mean_p{k}"] for k in range(number_of_classes)) for row in prediction_rows]
    passes_that_differ_from_the_plain_pass = sum(
        1 for row in prediction_rows
        if any(row[f"mc00_p{k}"] != row[f"plain_p{k}"] for k in range(number_of_classes))
    )
    return {
        "probability_columns_per_row": len(probability_names),
        "smallest_probability": min(every_value),
        "largest_probability": max(every_value),
        "largest_distance_of_a_plain_pass_sum_from_1": max(abs(total - 1.0) for total in sums_of_plain),
        "largest_distance_of_a_monte_carlo_mean_sum_from_1": max(abs(total - 1.0) for total in sums_of_mean),
        "rows_whose_first_monte_carlo_pass_differs_from_the_plain_pass": passes_that_differ_from_the_plain_pass,
    }


# --------------------------------------------------------------------------- the whole prediction

def predict_run(config, run_folder, expected_input_list_sha256, num_workers, device, git_commit, output_folder):
    """Predict one partition with one finished run and write the file and its records into `output_folder`."""
    started_at = time.time()
    switch_on_repeatable_computation()

    # Everything that can be wrong with the inputs is checked before anything is written.
    finished_run = read_finished_run(run_folder)
    rows, input_list_record = load_rows_to_predict(
        finished_run, config["partition"], config["maximum_number_of_images_per_class"], expected_input_list_sha256)
    model, model_record = load_kept_model(run_folder, finished_run)
    number_of_classes = finished_run["config"]["recipe"]["n_class"]

    claim_empty_run_folder(output_folder, git_commit)
    print(f"Predicting with {model_record['run_name']} (best epoch {model_record['best_metric_epoch']} of "
          f"{model_record['epochs_completed']}): partition {config['partition']}, {input_list_record['predicted']}")

    dataset = FineTuningDataset(rows, with_random_steps=False, run_seed=finished_run["seed"])
    # Rows go through in the order of the input list. The number of workers changes speed only.
    loader = torch.utils.data.DataLoader(dataset, batch_size=config["batch_size"], num_workers=num_workers)
    model = model.to(device)
    # gray_zone/models/model.py line 777: the activation of a classification model with more than two classes
    act = torch.nn.Softmax(dim=1)

    plain, passes = predict_every_image(
        model, loader, len(rows), config["monte_carlo_passes"], finished_run["seed"], device, act)
    prediction_rows = [build_prediction_row(rows[position], plain[position], passes[position]) for position in range(len(rows))]

    prediction_csv = os.path.join(output_folder, PREDICTION_FILE_NAME)
    write_prediction_file(prediction_csv, prediction_rows, number_of_classes, config["monte_carlo_passes"])

    command_line_record = {
        "run_folder": os.path.abspath(run_folder), "input_list_sha256": expected_input_list_sha256,
        "num_workers": num_workers, "device": device,
    }
    write_json_file(os.path.join(output_folder, "effective_config.json"), {"config": config, "command_line": command_line_record})
    write_json_file(os.path.join(output_folder, "effective_transforms.json"), describe_image_steps())
    write_json_file(os.path.join(output_folder, "environment.json"), collect_stage2_environment())
    with open(os.path.join(output_folder, "pip_freeze.txt"), "w") as freeze_file:
        freeze_file.write(pip_freeze_text())
    record = {
        "finished_at_utc": utc_now_text(),
        "git_commit": git_commit,
        "model": model_record,
        "input_list": input_list_record,
        "monte_carlo": {
            "passes": config["monte_carlo_passes"],
            "batch_size": config["batch_size"],
            "batches": len(loader),
            "seeding": "before the passes of each batch torch is seeded from [the run's seed, purpose, 0, the batch's number]",
            "purpose_number": PURPOSE_MONTE_CARLO_PASSES_OF_ONE_BATCH,
            "function": "finetune_core/loop.py monte_carlo_it (gray_zone/evaluate.py lines 108 to 130)",
        },
        "probabilities_the_experiments_use": "mc_mean_p0, mc_mean_p1, ...: the mean of the Monte Carlo passes",
        "repeatability_switches": describe_repeatability_switches(),
        "images_skipped": 0,
        "rows_written": len(prediction_rows),
        "what_was_written": describe_probabilities(prediction_rows, number_of_classes, config["monte_carlo_passes"]),
        "prediction_file": PREDICTION_FILE_NAME,
        "prediction_file_sha256": sha256_of_file(prediction_csv),
        "total_seconds": time.time() - started_at,
    }
    write_json_file(os.path.join(output_folder, "prediction_record.json"), record)
    print(f"Wrote {len(prediction_rows)} rows with {record['what_was_written']['probability_columns_per_row']} probability "
          f"columns each. SHA-256 of {PREDICTION_FILE_NAME}: {record['prediction_file_sha256']}")
    print(f"Prediction finished in {record['total_seconds']:.0f} s. No image was skipped.")
    return record


def main():
    parser = argparse.ArgumentParser(description="Predict one partition with one finished fine-tuning run.")
    parser.add_argument("--config", required=True, help="path to a prediction config, for example configs/stage3_test2.json")
    parser.add_argument("--run-folder", required=True, help="the folder of a finished fine-tuning run")
    parser.add_argument("--input-list-sha256", required=True, help="the input list's SHA-256, as printed in its report")
    parser.add_argument("--num-workers", required=True, type=int, help="number of data-loading processes; changes speed only")
    parser.add_argument("--device", required=True, choices=["cuda:0", "cpu"],
                        help="cuda:0 for every real prediction (the launch script picks the GPU); cpu exists for tests")
    command_line = parser.parse_args()

    if command_line.num_workers < 0:
        raise ValueError("the number of workers cannot be negative")
    config = load_prediction_config(command_line.config)
    check_launch_environment()
    if command_line.device == "cuda:0" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda:0 was asked for, but torch cannot see a GPU")

    git_commit = current_git_commit_of_clean_repo(REPO_ROOT)
    run_name = os.path.basename(os.path.normpath(command_line.run_folder))
    output_folder = os.path.join(config["predictions_folder"], run_name)

    predict_run(config, command_line.run_folder, command_line.input_list_sha256, command_line.num_workers,
                command_line.device, git_commit, output_folder)


if __name__ == "__main__":
    main()
