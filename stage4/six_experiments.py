"""
The paper's six experiments, redone, and the test of its central claim
(analysis plan, sections 9.1 to 9.7).

Usage, from the repo root, with the dr_ssl_sl environment active:

    python stage4/six_experiments.py --config configs/stage4_six_experiments_supervised_seed0.json

It needs no GPU, and hides the GPUs from itself so that it cannot touch one. It reads prediction
files written by `stage3/predict.py` and nothing else: no image, no network, no input list.

THE GATE. A config that names predictions of `test2` is run only after Chris has approved the
analysis plan. The script cannot know whether he has; whoever runs it must. (He approved it for
the six experiments and the test of the central claim on 2026-11-18.)

What the script does, in order
------------------------------
1. Reads the prediction file of every configured model. Each file is first checked against the
   record written with it (its SHA-256, which run, which partition), then read by
   `stage3/prediction_file.py`, which checks every row.
2. Lays the models side by side BY IMAGE NAME and stops unless all of them predicted the same
   images, with the same label and the same woman for each.
3. Takes the mean of the Monte Carlo passes as each model's probabilities (Chris, 2026-11-18).
   The predicted class is the class with the largest of them.
4. Draws the splits by woman (`stage4/splits.py`) and checks each for a woman on both sides.
5. Computes every number twice over:
     * once with every woman counted once: the reported value;
     * once for each resampling of the women: for the intervals and the tests.
   The numbers are
     E1                    the AUC of a class against the rest, from all images (no prediction sets);
     E2 to E6, section 9.7 everything `stage4/count_table.py` reads off the count table of each
                           split, averaged over the splits; for the paper's conformal version
                           ("marginal") and for the class-conditional one. Empty prediction sets
                           are counted and set aside: they enter no mean set length and not the
                           tested number of the central claim (Chris, 2026-11-18).
6. Forms the comparisons of each experiment (a comparison is one number minus another), their
   intervals and p-values, and Holm's correction within each family.
7. Writes, into the output folder named in the config:
     numbers.csv            every number with its interval
     comparisons.csv        every comparison
     thresholds.csv         q_hat of every split, model, version and class
     splits.csv             which woman calibrates in which split. IT NAMES WOMEN AND STAYS ON THE SERVER.
     analysis_record.json   what was read (with hashes), counts, settings, families, timings
     effective_config.json, environment.json, pip_freeze.txt, run_start.json
     report.txt             the tables, for reading, made from numbers.csv and comparisons.csv
                            by `stage4/report.py`

Everything except splits.csv holds counts, means and shares only. The script prints counts and
timings; it prints no number of the report.

A run with fewer than both arms of every architecture is PARTIAL: the comparisons between the
arms (E1, E6, section 9.7) are not made for an architecture with one arm, and Holm's correction
is taken within the comparisons that exist, which are fewer than the plan's families. The
record and the report say so.
"""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from common.environment_record import collect_environment, pip_freeze_text  # noqa: E402
from common.run_records import current_git_commit_of_clean_repo, sha256_of_file, write_json_file  # noqa: E402
from stage2.finetune import claim_empty_run_folder, utc_now_text  # noqa: E402
from stage3.prediction_file import read_prediction_file  # noqa: E402
from stage4.conformal import CLASS_CONDITIONAL, KNOWN_VERSIONS, MARGINAL, scores_of_every_class  # noqa: E402
from stage4.count_table import (  # noqa: E402
    average_over_splits,
    names_of_the_numbers,
    numbers_in_one_row,
    statistics_of_tables,
    tables_of_every_split,
)
from stage4.report import write_report  # noqa: E402
from stage4.resampling import (  # noqa: E402
    draw_weights_of_women,
    groups_of_equal_scores,
    holm_adjusted,
    percentile_interval,
    two_sided_p_value,
    weighted_auc,
)
from stage4.splits import (  # noqa: E402
    PURPOSE_RESAMPLING_OF_WOMEN,
    check_no_woman_is_on_both_sides,
    describe_splits,
    draw_splits,
    images_that_calibrate,
    random_numbers_for,
    stratum_of_each_woman,
    write_splits,
)

ARMS = ["supervised", "dino"]              # the paper's SL and SSL

# E1 uses no prediction sets. In the files its numbers carry this in the place of a conformal version.
WITHOUT_CONFORMAL = "none"
AUC_STATISTIC = "auc_against_the_rest"

# Section 9.7 of the analysis plan asks whether the prediction set tells wrong predictions from right
# ones. `stage4/count_table.py` has two numbers for that and explains how they differ. ONE of them is
# tested between the arms; the config says which (Chris, 2026-11-18: the one by the length of
# non-empty sets). Everything else below is reported with its interval and without a test.
ERROR_DETECTION_STATISTICS = ["error_detection_by_length_of_nonempty_sets", "error_detection_by_sets_of_one"]
STATISTICS_OF_THE_CENTRAL_CLAIM = ERROR_DETECTION_STATISTICS + [
    "share_of_empty_sets", "share_of_sets_of_one", "accuracy_among_sets_of_one",
    "share_of_wrong_without_a_set_of_one", "share_of_right_with_a_set_of_one",
]

# The mean set lengths of E2, E3, E4 and E6 are taken over the images whose set is not empty
# (Chris, 2026-11-18; `stage4/count_table.py` says why).
MEAN_LENGTH_BY_PREDICTED = "mean_length_of_nonempty_sets_by_predicted"
MEAN_LENGTH_BY_PREDICTED_AND_TRUE = "mean_length_of_nonempty_sets_by_predicted_and_true"

CONFIG_KEYS = [
    "smoke_test",
    "predictions_folder", "partition", "class_names", "monte_carlo_passes",
    "models",
    "leave_out_images_whose_box_was_cut",
    "alpha", "calibration_share", "number_of_splits",
    "number_of_resamplings_of_women", "analysis_seed",
    "classes_of_experiment_1", "classes_of_experiment_4",
    "tested_statistic_of_the_central_claim",
    "output_folder",
]

NUMBERS_FILE_COLUMNS = [
    "conformal_version", "architecture", "arm", "run_name", "statistic", "predicted_class", "true_class", "set_length",
    "value", "interval_low", "interval_high", "splits_in_which_it_existed", "draws_in_which_it_existed",
]
COMPARISONS_FILE_COLUMNS = [
    "family", "tested", "conformal_version", "architecture", "statistic",
    "first_arm", "first_predicted_class", "first_true_class",
    "second_arm", "second_predicted_class", "second_true_class",
    "first_value", "second_value", "difference", "interval_low", "interval_high", "draws_in_which_it_existed",
    "p_value", "p_value_holm", "comparisons_in_family",
]
THRESHOLDS_FILE_COLUMNS = [
    "conformal_version", "architecture", "arm", "run_name", "split", "class", "q_hat", "calibration_images_behind_it",
]


# --------------------------------------------------------------------------- settings

def is_whole_number(value):
    return type(value) is int


def load_analysis_config(config_path):
    """Read an analysis config file and stop if anything about it is not as expected. There are no defaults."""
    with open(config_path) as config_file:
        config = json.load(config_file)
    missing_keys = sorted(set(CONFIG_KEYS) - set(config.keys()))
    extra_keys = sorted(set(config.keys()) - set(CONFIG_KEYS))
    if len(missing_keys) > 0 or len(extra_keys) > 0:
        raise ValueError(f"analysis config: missing keys {missing_keys}, unexpected keys {extra_keys}")

    for name in ["smoke_test", "leave_out_images_whose_box_was_cut"]:
        if type(config[name]) is not bool:
            raise ValueError(f"{name} must be true or false")
    class_names = config["class_names"]
    if len(class_names) < 2 or len(set(class_names)) != len(class_names):
        raise ValueError("class_names must be at least two different names, in the order of the labels 0, 1, ...")
    for name in ["classes_of_experiment_1", "classes_of_experiment_4"]:
        classes = config[name]
        if len(classes) == 0 or len(set(classes)) != len(classes) or not set(classes) <= set(class_names):
            raise ValueError(f"{name} must name some of the classes {class_names}, each once")
    if not (0.0 < config["alpha"] < 1.0) or not (0.0 < config["calibration_share"] < 1.0):
        raise ValueError("alpha and calibration_share must lie between 0 and 1")
    for name in ["monte_carlo_passes", "number_of_splits", "number_of_resamplings_of_women"]:
        if not is_whole_number(config[name]) or config[name] < 1:
            raise ValueError(f"{name} must be a whole number of at least 1")
    if not is_whole_number(config["analysis_seed"]) or config["analysis_seed"] < 0:
        raise ValueError("analysis_seed must be a whole number, 0 or more")
    if config["tested_statistic_of_the_central_claim"] not in ERROR_DETECTION_STATISTICS:
        raise ValueError(f"tested_statistic_of_the_central_claim must be one of {ERROR_DETECTION_STATISTICS}")

    if len(config["models"]) == 0:
        raise ValueError("models must name at least one architecture")
    for model in config["models"]:
        if sorted(model.keys()) != sorted(["architecture"] + ARMS):
            raise ValueError(f"every entry of models must have exactly the keys architecture, {ARMS[0]} and {ARMS[1]}")
        if all(model[arm] is None for arm in ARMS):
            raise ValueError(f"models: {model['architecture']} names no run")
    architectures = [model["architecture"] for model in config["models"]]
    run_names = [run["run_name"] for run in configured_runs(config)]
    if len(set(architectures)) != len(architectures) or len(set(run_names)) != len(run_names):
        raise ValueError("models: an architecture or a run is named twice")
    return config


def configured_runs(config):
    """The runs the config names, in its order, each as a dictionary with run_name, architecture and arm."""
    runs = []
    for model in config["models"]:
        for arm in ARMS:
            if model[arm] is not None:
                runs.append({"run_name": model[arm], "architecture": model["architecture"], "arm": arm})
    return runs


def architectures_with_one_arm_only(config):
    return [model["architecture"] for model in config["models"] if any(model[arm] is None for arm in ARMS)]


def labels_of_classes(config, names):
    """The labels (0, 1, ...) of the named classes."""
    return [config["class_names"].index(name) for name in names]


# --------------------------------------------------------------------------- reading the predictions

def read_json(path):
    with open(path) as json_file:
        return json.load(json_file)


def read_predictions_of_one_model(prediction_folder, run, partition, number_of_classes, number_of_passes, smoke_test):
    """Read one model's prediction file, after checking it against the record written with it.

    `run` says which run the config expects in this folder: its run_name, architecture and arm.
    Returns (the rows by image name, what the analysis record says about this model).
    """
    record = read_json(os.path.join(prediction_folder, "prediction_record.json"))
    prediction_csv = os.path.join(prediction_folder, record["prediction_file"])
    file_sha256 = sha256_of_file(prediction_csv)
    if file_sha256 != record["prediction_file_sha256"]:
        raise ValueError(f"{prediction_csv} is not the file its prediction record describes: the SHA-256 differs")
    for key in ["run_name", "architecture", "arm"]:
        if record["model"][key] != run[key]:
            raise ValueError(
                f"{prediction_folder}: the prediction record says {key} {record['model'][key]!r}, the config expects {run[key]!r}")
    if record["input_list"]["partition"] != partition:
        raise ValueError(f"{prediction_folder} holds predictions of {record['input_list']['partition']!r}, not of {partition!r}")
    if record["monte_carlo"]["passes"] != number_of_passes:
        raise ValueError(f"{prediction_folder} holds {record['monte_carlo']['passes']} Monte Carlo passes, not {number_of_passes}")
    whole_partition = record["input_list"]["maximum_number_of_images_per_class"] is None
    if not whole_partition and not smoke_test:
        raise ValueError(
            f"{prediction_folder} holds predictions of a part of the partition only (a smoke test of the prediction "
            "script). Only a config with smoke_test true may read it.")

    rows = read_prediction_file(prediction_csv, number_of_classes, number_of_passes)
    rows_of_another_partition = sum(1 for row in rows if row["partition"] != partition)
    if rows_of_another_partition > 0:
        raise ValueError(f"{prediction_csv}: {rows_of_another_partition} rows are not of the partition {partition!r}")
    if len(rows) != record["rows_written"]:
        raise ValueError(f"{prediction_csv} has {len(rows)} rows and its record says {record['rows_written']}")

    about_the_model = {
        "run_name": run["run_name"],
        "architecture": run["architecture"],
        "arm": run["arm"],
        "seed": record["model"]["seed"],
        "best_metric_epoch": record["model"]["best_metric_epoch"],
        "epochs_completed": record["model"]["epochs_completed"],
        "best_metric_model_weights_sha256": record["model"]["best_metric_model_weights_sha256"],
        "prediction_folder": os.path.abspath(prediction_folder),
        "prediction_file_sha256": file_sha256,
        "git_commit_of_the_prediction": record["git_commit"],
        "input_list_sha256": record["input_list"]["input_list_sha256"],
        "whole_partition_was_predicted": whole_partition,
        "rows": len(rows),
    }
    return {row["image_name"]: row for row in rows}, about_the_model


def check_models_belong_together(config, about_each_model):
    """Stop unless all predictions come from one input list, and the two arms of an architecture from one seed.

    The comparison of the two arms is taken within a seed (analysis plan, section 9.8).
    """
    input_lists = {about["input_list_sha256"] for about in about_each_model}
    if len(input_lists) != 1:
        raise ValueError(f"the predictions were made from {len(input_lists)} different input lists")
    for model in config["models"]:
        seeds = {about["seed"] for about in about_each_model if about["architecture"] == model["architecture"]}
        if len(seeds) != 1:
            raise ValueError(f"the two arms of {model['architecture']} were trained with different seeds: {sorted(seeds)}")


def lay_models_side_by_side(rows_of_each_model):
    """Put the models' predictions into one common order BY IMAGE NAME, never by the order of rows in a file.

    Stops unless every model predicted exactly the same images, with the same partition, label,
    woman and box flag for each. The messages give counts only.

    Returns a dictionary with, in the order of the sorted image names:
        "labels"         the label of each image
        "women"          the woman of each image
        "box_was_cut"    1 where the image's box passed the image's edge and was cut
        "probabilities"  for each run name: images x classes, the mean of the Monte Carlo passes
    """
    run_names = list(rows_of_each_model.keys())
    first_run = run_names[0]
    first_rows = rows_of_each_model[first_run]
    image_names = sorted(first_rows.keys())
    for run_name in run_names[1:]:
        rows = rows_of_each_model[run_name]
        in_one_file_only = len(set(rows.keys()) ^ set(image_names))
        if in_one_file_only > 0:
            raise ValueError(
                f"{run_name} and {first_run} did not predict the same images: {in_one_file_only} images are in one file only")
        for column in ["partition", "label", "woman", "box_was_cut"]:
            differing = sum(1 for image_name in image_names if rows[image_name][column] != first_rows[image_name][column])
            if differing > 0:
                raise ValueError(f"{run_name} and {first_run} give a different {column} for {differing} images")
    return {
        "labels": np.array([first_rows[image_name]["label"] for image_name in image_names], dtype=np.int64),
        "women": [first_rows[image_name]["woman"] for image_name in image_names],
        "box_was_cut": np.array([first_rows[image_name]["box_was_cut"] for image_name in image_names], dtype=np.int64),
        "probabilities": {
            run_name: np.array([rows_of_each_model[run_name][image_name]["mc_mean"] for image_name in image_names], dtype=np.float64)
            for run_name in run_names
        },
    }


def keep_images(images, keep):
    """The same dictionary as `lay_models_side_by_side` returns, with only the images where `keep` is True."""
    return {
        "labels": images["labels"][keep],
        "women": [woman for woman, kept in zip(images["women"], keep) if kept],
        "box_was_cut": images["box_was_cut"][keep],
        "probabilities": {run_name: probabilities[keep] for run_name, probabilities in images["probabilities"].items()},
    }


def count_images_and_women(images, class_names):
    return {
        "images": int(len(images["labels"])),
        "women": len(set(images["women"])),
        "images_by_class": {name: int((images["labels"] == label).sum()) for label, name in enumerate(class_names)},
        "images_whose_box_was_cut": int(images["box_was_cut"].sum()),
    }


# --------------------------------------------------------------------------- what is prepared once

def predicted_classes(probabilities):
    """The predicted class of each image: the class with the largest probability.

    If two classes share the largest probability, numpy takes the one with the lower label. That
    should not happen with real probabilities; the number of such images is returned to be recorded.
    Returns (the predicted class of each image, the number of images with such a tie).
    """
    predicted = probabilities.argmax(axis=1)
    largest = probabilities.max(axis=1)
    images_with_a_tie = int(((probabilities == largest[:, np.newaxis]).sum(axis=1) > 1).sum())
    return predicted, images_with_a_tie


def prepare_model(probabilities, labels_of_experiment_1):
    """What is needed of one model in every resampling, computed once: scores, predicted classes, and
    for the AUCs the images grouped by equal probability."""
    predicted, images_with_a_tie = predicted_classes(probabilities)
    return {
        "scores": scores_of_every_class(probabilities),
        "predicted": predicted,
        "images_with_a_tie_for_the_largest_probability": images_with_a_tie,
        "groups_for_the_auc": {
            label: groups_of_equal_scores(probabilities[:, label]) for label in labels_of_experiment_1
        },
    }


def prepare_splits(women, labels, config):
    """Draw the splits and turn each into the positions of its calibration images and of its evaluation images.

    Every split is checked for a woman on both sides.
    Returns (stratum of each woman, the splits as sets of calibration women,
             calibration images of each split, evaluation images of each split).
    """
    stratum_of_woman = stratum_of_each_woman(women, labels)
    splits = draw_splits(stratum_of_woman, config["calibration_share"], config["number_of_splits"], config["analysis_seed"])
    calibration_images_of_each_split, evaluation_images_of_each_split = [], []
    for calibration_women in splits:
        calibrates = images_that_calibrate(women, calibration_women)
        check_no_woman_is_on_both_sides(women, calibrates)
        if calibrates.sum() == 0 or (~calibrates).sum() == 0:
            raise ValueError("a split has no calibration image or no evaluation image: there are too few women for these settings")
        calibration_images_of_each_split.append(np.flatnonzero(calibrates))
        evaluation_images_of_each_split.append(np.flatnonzero(~calibrates))
    return stratum_of_woman, splits, calibration_images_of_each_split, evaluation_images_of_each_split


def position_of_the_woman_of_each_image(women):
    """Number the women 0, 1, ... in alphabetical order. Returns (the number of women, the number of each image's woman)."""
    position_of_woman = {woman: position for position, woman in enumerate(sorted(set(women)))}
    return len(position_of_woman), np.array([position_of_woman[woman] for woman in women], dtype=np.int64)


# --------------------------------------------------------------------------- every number, for one set of weights

def names_of_the_numbers_of(version, number_of_classes, labels_of_experiment_1):
    """The names of the numbers computed for one model and one conformal version, in the order they are stored.

    A name is (statistic, predicted class, true class, set length). For E1 the "true class" is
    the class that is told from the rest.
    """
    if version == WITHOUT_CONFORMAL:
        return [(AUC_STATISTIC, None, label, None) for label in labels_of_experiment_1]
    return names_of_the_numbers(number_of_classes)


def numbers_with_these_weights(prepared_models, labels, calibration_images_of_each_split, evaluation_images_of_each_split,
                               image_weights, config, labels_of_experiment_1):
    """Every number of the analysis, with each image counting as many times as `image_weights` says.

    With all weights 1 these are the reported values. With the weights of a resampling of the
    women they are one draw.

    Returns three dictionaries with the key (run name, conformal version):
        numbers      one row of numbers, in the order of `names_of_the_numbers_of`
        existed      for the conformal versions: in how many splits each number existed
        thresholds   for the conformal versions: q_hat of each split and class
    """
    number_of_classes = len(config["class_names"])
    numbers, existed, thresholds = {}, {}, {}
    for run_name, model in prepared_models.items():
        # E1: the AUC of each class against the rest, from all images
        numbers[(run_name, WITHOUT_CONFORMAL)] = np.array([
            weighted_auc(*model["groups_for_the_auc"][label], labels == label, image_weights)
            for label in labels_of_experiment_1
        ])
        # E2 to E6 and section 9.7: one count table per split, the statistics read off it, averaged over the splits
        for version in KNOWN_VERSIONS:
            tables, thresholds[(run_name, version)] = tables_of_every_split(
                model["scores"], labels, model["predicted"], calibration_images_of_each_split,
                evaluation_images_of_each_split, image_weights, config["alpha"], version, number_of_classes)
            averages, splits_in_which_it_existed = average_over_splits(statistics_of_tables(tables))
            numbers[(run_name, version)] = numbers_in_one_row(averages)
            existed[(run_name, version)] = numbers_in_one_row(splits_in_which_it_existed)
    return numbers, existed, thresholds


def numbers_of_every_draw(prepared_models, labels, women, calibration_images_of_each_split, evaluation_images_of_each_split,
                          config, labels_of_experiment_1, report_progress):
    """Resample the women and compute every number again, as many times as the config says.

    Draw number d takes its random numbers from the analysis seed and d alone, so it gives the
    same women whatever the number of draws and whichever models are analysed. All models see
    the same draws, so a difference between two models is taken within a draw.

    Returns a dictionary with the key (run name, conformal version): an array draws x numbers.
    """
    number_of_draws = config["number_of_resamplings_of_women"]
    number_of_women, woman_of_each_image = position_of_the_woman_of_each_image(women)
    draws = None
    started_at = time.time()
    for draw_number in range(number_of_draws):
        random_generator = random_numbers_for(config["analysis_seed"], PURPOSE_RESAMPLING_OF_WOMEN, draw_number)
        weights_of_women = draw_weights_of_women(number_of_women, random_generator)
        image_weights = weights_of_women[woman_of_each_image]          # every image of a woman counts as often as she was drawn
        numbers, _existed, _thresholds = numbers_with_these_weights(
            prepared_models, labels, calibration_images_of_each_split, evaluation_images_of_each_split,
            image_weights, config, labels_of_experiment_1)
        if draws is None:
            draws = {key: np.full((number_of_draws, len(row)), np.nan) for key, row in numbers.items()}
        for key, row in numbers.items():
            draws[key][draw_number] = row
        report_progress(draw_number + 1, number_of_draws, time.time() - started_at)
    return draws


# --------------------------------------------------------------------------- comparisons

def list_comparisons(config):
    """Every comparison of the analysis plan's sections 9.6 and 9.7: which number minus which, and in which family.

    Returns a list of dictionaries. "first" and "second" each name one number: the arm, the run
    and the name of the number; the comparison is first minus second.

        E2     within a model: the mean set length of one predicted class minus that of another (three pairs)
        E4     within a model, among the images predicted Normal and among those predicted Severe:
               the mean set length of a wrong true class minus that of the correct one
        E1     dino minus supervised: the AUC of a class against the rest
        E6     dino minus supervised: the mean set length of a predicted class
        claim  dino minus supervised: how well the prediction set tells wrong predictions from right ones,
               by the one of the two error-detection numbers that the config names as the tested one
        claim_reported_without_a_test   dino minus supervised: the other error-detection number, the share of
               empty sets, the share of sets of one, the accuracy among them, and the two shares the
               error-detection number by sets of one is made of

    Every mean set length is taken over the images whose set is not empty.
    """
    number_of_classes = len(config["class_names"])
    labels_of_experiment_1 = labels_of_classes(config, config["classes_of_experiment_1"])
    labels_of_experiment_4 = labels_of_classes(config, config["classes_of_experiment_4"])
    comparisons = []

    def add(family, tested, version, architecture, statistic, first, second):
        """first, second: (arm, run name, predicted class, true class)."""
        comparisons.append({
            "family": family, "tested": tested, "conformal_version": version, "architecture": architecture, "statistic": statistic,
            "first": {"arm": first[0], "run_name": first[1], "name": (statistic, first[2], first[3], None)},
            "second": {"arm": second[0], "run_name": second[1], "name": (statistic, second[2], second[3], None)},
        })

    for model in config["models"]:
        architecture = model["architecture"]

        # comparisons within one model
        for arm in ARMS:
            run_name = model[arm]
            if run_name is None:
                continue
            for version in KNOWN_VERSIONS:
                for lower_label in range(number_of_classes):
                    for higher_label in range(lower_label + 1, number_of_classes):
                        add("E2", True, version, architecture, MEAN_LENGTH_BY_PREDICTED,
                            (arm, run_name, higher_label, None), (arm, run_name, lower_label, None))
                for predicted in labels_of_experiment_4:
                    for true in range(number_of_classes):
                        if true != predicted:
                            add("E4", True, version, architecture, MEAN_LENGTH_BY_PREDICTED_AND_TRUE,
                                (arm, run_name, predicted, true), (arm, run_name, predicted, predicted))

        # comparisons between the two arms of an architecture
        if model["supervised"] is None or model["dino"] is None:
            continue
        dino, supervised = model["dino"], model["supervised"]
        for label in labels_of_experiment_1:
            add("E1", True, WITHOUT_CONFORMAL, architecture, AUC_STATISTIC,
                ("dino", dino, None, label), ("supervised", supervised, None, label))
        for version in KNOWN_VERSIONS:
            for predicted in range(number_of_classes):
                add("E6", True, version, architecture, MEAN_LENGTH_BY_PREDICTED,
                    ("dino", dino, predicted, None), ("supervised", supervised, predicted, None))
            for statistic in STATISTICS_OF_THE_CENTRAL_CLAIM:
                is_the_tested_one = statistic == config["tested_statistic_of_the_central_claim"]
                add("claim" if is_the_tested_one else "claim_reported_without_a_test", is_the_tested_one, version,
                    architecture, statistic, ("dino", dino, None, None), ("supervised", supervised, None, None))
    return comparisons


def planned_family_sizes(config):
    """How many comparisons each family has when every architecture has both arms (analysis plan, section 9.5).

    With three architectures, three classes, two classes in E1 and two in E4: E1 6, E2 18, E4 24, E6 9, claim 3.
    """
    architectures = len(config["models"])
    number_of_classes = len(config["class_names"])
    pairs_of_classes = number_of_classes * (number_of_classes - 1) // 2
    return {
        "E1": architectures * len(config["classes_of_experiment_1"]),
        "E2": architectures * len(ARMS) * pairs_of_classes,
        "E4": architectures * len(ARMS) * len(config["classes_of_experiment_4"]) * (number_of_classes - 1),
        "E6": architectures * number_of_classes,
        "claim": architectures,
    }


def evaluate_comparisons(comparisons, values, draws, position_of_name):
    """Give every comparison its two values, their difference with its interval, and its p-values.

    values[(run name, version)] is the row of reported values, draws[(run name, version)] the
    array draws x numbers, and position_of_name[version][name] the place of a number in a row.
    Holm's correction is taken within each family and conformal version, over the tested comparisons.
    """
    for comparison in comparisons:
        version = comparison["conformal_version"]
        of_each_side = {}
        for side in ["first", "second"]:
            key = (comparison[side]["run_name"], version)
            position = position_of_name[version][comparison[side]["name"]]
            of_each_side[side] = (values[key][position], draws[key][:, position])
        difference_in_each_draw = of_each_side["first"][1] - of_each_side["second"][1]
        comparison["first_value"] = float(of_each_side["first"][0])
        comparison["second_value"] = float(of_each_side["second"][0])
        comparison["difference"] = comparison["first_value"] - comparison["second_value"]
        comparison["interval_low"], comparison["interval_high"] = percentile_interval(difference_in_each_draw)
        comparison["draws_in_which_it_existed"] = int((~np.isnan(difference_in_each_draw)).sum())
        comparison["p_value"] = two_sided_p_value(difference_in_each_draw) if comparison["tested"] else float("nan")
        comparison["p_value_holm"] = float("nan")
        comparison["comparisons_in_family"] = 0

    families = sorted({(comparison["family"], comparison["conformal_version"]) for comparison in comparisons if comparison["tested"]})
    for family, version in families:
        members = [comparison for comparison in comparisons
                   if comparison["family"] == family and comparison["conformal_version"] == version]
        corrected = holm_adjusted([member["p_value"] for member in members])
        with_a_p_value = int((~np.isnan(corrected)).sum())
        for member, corrected_p_value in zip(members, corrected):
            member["p_value_holm"] = float(corrected_p_value)
            member["comparisons_in_family"] = with_a_p_value
    return comparisons


def describe_families(comparisons, config):
    """For each family and conformal version: how many comparisons this run has, and how many the plan's family has."""
    planned = planned_family_sizes(config)
    families = {}
    for comparison in comparisons:
        if not comparison["tested"]:
            continue
        key = f"{comparison['family']}, {comparison['conformal_version']}"
        families.setdefault(key, {"comparisons_in_this_run": 0, "comparisons_in_the_plan": planned[comparison["family"]]})
        families[key]["comparisons_in_this_run"] += 1
    return families


# --------------------------------------------------------------------------- writing

def text_of(value):
    """A number as text with every digit, so that reading the file gives back the same number."""
    return repr(float(value))


def class_name_or_blank(config, label):
    return "" if label is None else config["class_names"][label]


def rows_of_the_numbers_file(runs, values, existed, draws, config):
    """One row for every number of every model: its value, its interval, and in how many splits and draws it existed."""
    number_of_classes = len(config["class_names"])
    labels_of_experiment_1 = labels_of_classes(config, config["classes_of_experiment_1"])
    rows = []
    for run in runs:
        for version in [WITHOUT_CONFORMAL] + KNOWN_VERSIONS:
            key = (run["run_name"], version)
            names = names_of_the_numbers_of(version, number_of_classes, labels_of_experiment_1)
            for position, (statistic, predicted, true, length) in enumerate(names):
                values_of_the_draws = draws[key][:, position]
                interval_low, interval_high = percentile_interval(values_of_the_draws)
                rows.append({
                    "conformal_version": version,
                    "architecture": run["architecture"],
                    "arm": run["arm"],
                    "run_name": run["run_name"],
                    "statistic": statistic,
                    "predicted_class": class_name_or_blank(config, predicted),
                    "true_class": class_name_or_blank(config, true),
                    "set_length": "" if length is None else length,
                    "value": text_of(values[key][position]),
                    "interval_low": text_of(interval_low),
                    "interval_high": text_of(interval_high),
                    "splits_in_which_it_existed": "" if version == WITHOUT_CONFORMAL else int(existed[key][position]),
                    "draws_in_which_it_existed": int((~np.isnan(values_of_the_draws)).sum()),
                })
    return rows


def rows_of_the_comparisons_file(comparisons, config):
    rows = []
    for comparison in comparisons:
        row = {name: comparison[name] for name in ["family", "conformal_version", "architecture", "statistic"]}
        row["tested"] = "yes" if comparison["tested"] else "no"
        for side in ["first", "second"]:
            _statistic, predicted, true, _length = comparison[side]["name"]
            row[f"{side}_arm"] = comparison[side]["arm"]
            row[f"{side}_predicted_class"] = class_name_or_blank(config, predicted)
            row[f"{side}_true_class"] = class_name_or_blank(config, true)
        for name in ["first_value", "second_value", "difference", "interval_low", "interval_high"]:
            row[name] = text_of(comparison[name])
        row["draws_in_which_it_existed"] = comparison["draws_in_which_it_existed"]
        row["p_value"] = text_of(comparison["p_value"]) if comparison["tested"] else ""
        row["p_value_holm"] = text_of(comparison["p_value_holm"]) if comparison["tested"] else ""
        row["comparisons_in_family"] = comparison["comparisons_in_family"] if comparison["tested"] else ""
        rows.append(row)
    return rows


def rows_of_the_thresholds_file(runs, thresholds, labels, calibration_images_of_each_split, config):
    """One row for every q_hat of the reported values: split, model, version and class, and how many calibration images stand behind it."""
    rows = []
    for run in runs:
        for version in KNOWN_VERSIONS:
            for split_number, calibration in enumerate(calibration_images_of_each_split):
                for label, class_name in enumerate(config["class_names"]):
                    if version == MARGINAL:
                        images_behind_it = len(calibration)                                # one q_hat from all calibration images
                    else:
                        images_behind_it = int((labels[calibration] == label).sum())       # one q_hat per true class
                    rows.append({
                        "conformal_version": version, "architecture": run["architecture"], "arm": run["arm"],
                        "run_name": run["run_name"], "split": split_number, "class": class_name,
                        "q_hat": text_of(thresholds[(run["run_name"], version)][split_number, label]),
                        "calibration_images_behind_it": images_behind_it,
                    })
    return rows


def describe_thresholds(runs, thresholds, config):
    """For the record: the smallest, mean and largest q_hat over the splits, and in how many splits it was infinite."""
    description = {}
    for run in runs:
        for version in KNOWN_VERSIONS:
            for label, class_name in enumerate(config["class_names"]):
                over_the_splits = thresholds[(run["run_name"], version)][:, label]
                finite = over_the_splits[np.isfinite(over_the_splits)]
                description[f"{run['run_name']}, {version}, {class_name}"] = {
                    "smallest": float(finite.min()) if len(finite) > 0 else None,
                    "mean_of_the_finite_ones": float(finite.mean()) if len(finite) > 0 else None,
                    "largest_finite": float(finite.max()) if len(finite) > 0 else None,
                    "splits_in_which_it_was_infinite": int(len(over_the_splits) - len(finite)),
                }
    return description


def write_csv_file(path, columns, rows):
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            if sorted(row.keys()) != sorted(columns):
                raise ValueError(f"a row for {os.path.basename(path)} does not have exactly the columns of the file")
            writer.writerow(row)


# --------------------------------------------------------------------------- the whole analysis

def print_progress(draws_done, draws_in_all, seconds_so_far):
    """Say how far the resampling is: after the first draw, then every 500 draws, and at the end."""
    if draws_done == 1 or draws_done % 500 == 0 or draws_done == draws_in_all:
        seconds_to_go = seconds_so_far / draws_done * (draws_in_all - draws_done)
        print(f"  resampling of the women: {draws_done} of {draws_in_all} done after {seconds_so_far:.0f} s, "
              f"about {seconds_to_go:.0f} s to go", flush=True)


def run_analysis(config, git_commit, report_progress=print_progress):
    """Do everything the module's docstring lists, and write the output folder. Returns the analysis record."""
    started_at = time.time()
    number_of_classes = len(config["class_names"])
    labels_of_experiment_1 = labels_of_classes(config, config["classes_of_experiment_1"])
    runs = configured_runs(config)

    # 1 and 2: read every model and lay them side by side. Everything that can be wrong with the
    # inputs is found before anything is written.
    rows_of_each_model, about_each_model = {}, []
    for run in runs:
        prediction_folder = os.path.join(config["predictions_folder"], run["run_name"])
        rows_of_each_model[run["run_name"]], about_the_model = read_predictions_of_one_model(
            prediction_folder, run, config["partition"], number_of_classes, config["monte_carlo_passes"], config["smoke_test"])
        about_each_model.append(about_the_model)
    check_models_belong_together(config, about_each_model)
    images = lay_models_side_by_side(rows_of_each_model)
    counts_as_read = count_images_and_women(images, config["class_names"])
    if config["leave_out_images_whose_box_was_cut"]:
        images = keep_images(images, images["box_was_cut"] == 0)
    counts_as_analysed = count_images_and_women(images, config["class_names"])
    labels, women = images["labels"], images["women"]

    output_folder = config["output_folder"]
    claim_empty_run_folder(output_folder, git_commit)
    print(f"Read the predictions of {len(runs)} models: partition {config['partition']}, {counts_as_analysed['images']} images "
          f"of {counts_as_analysed['women']} women are analysed.", flush=True)

    # 3: probabilities, scores and predicted classes
    prepared_models = {
        run["run_name"]: prepare_model(images["probabilities"][run["run_name"]], labels_of_experiment_1) for run in runs
    }

    # 4: the splits
    stratum_of_woman, splits, calibration_images_of_each_split, evaluation_images_of_each_split = prepare_splits(women, labels, config)
    split_csv = os.path.join(output_folder, "splits.csv")
    write_splits(split_csv, stratum_of_woman, splits)

    # 5: every number, once with every woman counted once, and once for each resampling of the women
    every_image_once = np.ones(len(labels), dtype=np.int64)
    values, existed, thresholds = numbers_with_these_weights(
        prepared_models, labels, calibration_images_of_each_split, evaluation_images_of_each_split,
        every_image_once, config, labels_of_experiment_1)
    resampling_started_at = time.time()
    draws = numbers_of_every_draw(
        prepared_models, labels, women, calibration_images_of_each_split, evaluation_images_of_each_split,
        config, labels_of_experiment_1, report_progress)
    resampling_seconds = time.time() - resampling_started_at

    # 6: the comparisons
    position_of_name = {
        version: {name: position for position, name in
                  enumerate(names_of_the_numbers_of(version, number_of_classes, labels_of_experiment_1))}
        for version in [WITHOUT_CONFORMAL] + KNOWN_VERSIONS
    }
    comparisons = evaluate_comparisons(list_comparisons(config), values, draws, position_of_name)

    # 7: write
    write_csv_file(os.path.join(output_folder, "numbers.csv"), NUMBERS_FILE_COLUMNS,
                   rows_of_the_numbers_file(runs, values, existed, draws, config))
    write_csv_file(os.path.join(output_folder, "comparisons.csv"), COMPARISONS_FILE_COLUMNS,
                   rows_of_the_comparisons_file(comparisons, config))
    write_csv_file(os.path.join(output_folder, "thresholds.csv"), THRESHOLDS_FILE_COLUMNS,
                   rows_of_the_thresholds_file(runs, thresholds, labels, calibration_images_of_each_split, config))
    write_json_file(os.path.join(output_folder, "effective_config.json"), {"config": config})
    write_json_file(os.path.join(output_folder, "environment.json"), collect_environment())
    with open(os.path.join(output_folder, "pip_freeze.txt"), "w") as freeze_file:
        freeze_file.write(pip_freeze_text())

    record = {
        "finished_at_utc": utc_now_text(),
        "git_commit": git_commit,
        "smoke_test": config["smoke_test"],
        "architectures_with_one_arm_only": architectures_with_one_arm_only(config),
        "partition": config["partition"],
        "class_names_in_the_order_of_the_labels": config["class_names"],
        "probabilities_used": "mc_mean_p0, mc_mean_p1, ...: the mean of the Monte Carlo passes",
        "models": about_each_model,
        "images_with_a_tie_for_the_largest_probability": {
            run["run_name"]: prepared_models[run["run_name"]]["images_with_a_tie_for_the_largest_probability"] for run in runs
        },
        "as_read": counts_as_read,
        "images_whose_box_was_cut_were_left_out": config["leave_out_images_whose_box_was_cut"],
        "as_analysed": counts_as_analysed,
        "splits": describe_splits(women, labels, splits, number_of_classes),
        "split_file": "splits.csv",
        "split_file_sha256": sha256_of_file(split_csv),
        "conformal": {
            "alpha": config["alpha"],
            "score": "1 - the probability of the class",
            "q_hat": "the k-th smallest calibration score of the true class, k = ceil((1 - alpha)(n + 1)); infinite if k > n",
            "versions": {MARGINAL: "one q_hat from all calibration images (the paper's)",
                         CLASS_CONDITIONAL: "one q_hat for each true class"},
            "empty_sets": "counted, and left out of every mean set length and of the tested number of the central claim "
                          "(Chris, 2026-11-18)",
            "q_hat_over_the_splits": describe_thresholds(runs, thresholds, config),
        },
        "resampling": {
            "draws": config["number_of_resamplings_of_women"],
            "unit": "the woman: a woman drawn twice brings all her images twice, on her side of each split",
            "interval": "2.5th and 97.5th percentiles of the draws",
            "p_value": "two-sided: twice the smaller share of draws at or below zero and at or above zero, one added to each count",
            "analysis_seed": config["analysis_seed"],
        },
        "central_claim": {
            "tested_statistic": config["tested_statistic_of_the_central_claim"],
            "reported_without_a_test": [statistic for statistic in STATISTICS_OF_THE_CENTRAL_CLAIM
                                        if statistic != config["tested_statistic_of_the_central_claim"]],
        },
        "families_for_holms_correction": describe_families(comparisons, config),
        "numbers_written": {"numbers.csv": len(runs) * sum(len(names) for names in position_of_name.values()),
                            "comparisons.csv": len(comparisons)},
        "resampling_seconds": resampling_seconds,
        "total_seconds": time.time() - started_at,
    }
    write_json_file(os.path.join(output_folder, "analysis_record.json"), record)
    write_report(output_folder)
    print(f"Wrote {record['numbers_written']['numbers.csv']} numbers and {len(comparisons)} comparisons to {output_folder}. "
          f"The tables are in report.txt.")
    print(f"SHA-256 of splits.csv: {record['split_file_sha256']}")
    print(f"Analysis finished in {record['total_seconds']:.0f} s.")
    return record


def main():
    parser = argparse.ArgumentParser(description="The paper's six experiments, redone, from saved prediction files.")
    parser.add_argument("--config", required=True, help="path to an analysis config, for example "
                                                       "configs/stage4_six_experiments_supervised_seed0.json")
    command_line = parser.parse_args()

    # The analysis needs no GPU and must not touch one: the server's cards hold training runs, and some
    # hold other people's jobs. The environment record asks torch which GPUs it sees; with this line,
    # set before anything has asked, torch sees none.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    config = load_analysis_config(command_line.config)
    git_commit = current_git_commit_of_clean_repo(REPO_ROOT)
    run_analysis(config, git_commit)


if __name__ == "__main__":
    main()
