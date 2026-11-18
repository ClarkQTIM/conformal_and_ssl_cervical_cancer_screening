"""
Tests of the analysis script (stage4/six_experiments.py) and of its report (stage4/report.py), on
made-up prediction folders (tests/made_up_predictions.py).

The made-up study: 150 women with one to three images each, and five made-up models: both arms
of resnet50 and densenet121, and the supervised arm of efficientnet_v2_s alone, so that the run
is a partial one. The models' rows are written in different orders.

What is tested:
  * the reported values equal values computed here again in the plainest way, image by image,
    without weights and without the count table;
  * one resampling of the women equals the same computation on a study in which every image is
    listed as often as its woman was drawn;
  * intervals, p-values and families are wired to the right numbers;
  * the analysis can be run again and gives the same files, whatever the order of rows;
  * nothing that leaves the server names a woman or an image;
  * inputs that do not belong together are refused.
"""

import contextlib
import csv
import io
import json
import math
import os
import shutil

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from made_up_predictions import (
    NUMBER_OF_PASSES,
    made_up_analysis_config,
    made_up_images,
    made_up_passes,
    write_made_up_prediction_folder,
)
from stage3.prediction_file import read_prediction_file
from stage4.count_table import names_of_the_numbers
from stage4.resampling import draw_weights_of_women, two_sided_p_value
from stage4.six_experiments import (
    CONFIG_KEYS,
    lay_models_side_by_side,
    list_comparisons,
    load_analysis_config,
    numbers_of_every_draw,
    planned_family_sizes,
    predicted_classes,
    prepare_model,
    prepare_splits,
    read_predictions_of_one_model,
    run_analysis,
)
from stage4.splits import PURPOSE_RESAMPLING_OF_WOMEN, random_numbers_for

NUMBER_OF_SPLITS = 8
NUMBER_OF_DRAWS = 40
MODELS = [
    {"architecture": "resnet50", "supervised": "resnet50_supervised_seed0", "dino": "resnet50_dino_seed0"},
    {"architecture": "densenet121", "supervised": "densenet121_supervised_seed0", "dino": "densenet121_dino_seed0"},
    {"architecture": "efficientnet_v2_s", "supervised": "efficientnet_v2_s_supervised_seed0", "dino": None},
]
# how strongly each made-up network leans towards the true class (tests/made_up_predictions.py)
SHARPNESS = {
    "resnet50_supervised_seed0": 1.0, "resnet50_dino_seed0": 3.0,
    "densenet121_supervised_seed0": 1.5, "densenet121_dino_seed0": 1.5,
    "efficientnet_v2_s_supervised_seed0": 0.5,
}


def write_the_made_up_models(predictions_folder, rows, order_seed_offset=0):
    for number, (run_name, sharpness) in enumerate(SHARPNESS.items()):
        architecture, arm = run_name.rsplit("_", 2)[0], run_name.rsplit("_", 2)[1]
        write_made_up_prediction_folder(
            predictions_folder, run_name, architecture, arm, rows,
            made_up_passes(rows, seed=100 + number, sharpness=sharpness), order_seed=number + order_seed_offset)


def analyse_quietly(config):
    """Run the real analysis. Returns (its record, what it printed)."""
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        record = run_analysis(config, "made-up commit")
    return record, printed.getvalue()


def read_csv_rows(path):
    with open(path, newline="") as file:
        return list(csv.DictReader(file))


@pytest.fixture(scope="module")
def made_up(tmp_path_factory):
    """The made-up study, analysed once."""
    folder = str(tmp_path_factory.mktemp("stage4"))
    predictions_folder = os.path.join(folder, "predictions")
    rows = made_up_images(150, seed=1)
    write_the_made_up_models(predictions_folder, rows)
    config = made_up_analysis_config(predictions_folder, os.path.join(folder, "analysis"), MODELS, NUMBER_OF_SPLITS, NUMBER_OF_DRAWS)
    record, printed = analyse_quietly(config)
    output_folder = config["output_folder"]
    return {
        "folder": folder, "predictions_folder": predictions_folder, "rows": rows, "config": config,
        "record": record, "printed": printed, "output_folder": output_folder,
        "numbers": read_csv_rows(os.path.join(output_folder, "numbers.csv")),
        "comparisons": read_csv_rows(os.path.join(output_folder, "comparisons.csv")),
        "thresholds": read_csv_rows(os.path.join(output_folder, "thresholds.csv")),
        "splits": read_csv_rows(os.path.join(output_folder, "splits.csv")),
        "report": open(os.path.join(output_folder, "report.txt")).read(),
    }


def number_of(made_up, run_name, version, statistic, predicted="", true="", length=""):
    """One row of numbers.csv, found by what it is."""
    found = [row for row in made_up["numbers"]
             if (row["run_name"], row["conformal_version"], row["statistic"]) == (run_name, version, statistic)
             and (row["predicted_class"], row["true_class"], row["set_length"]) == (predicted, true, str(length))]
    assert len(found) == 1
    return found[0]


# --------------------------------------------------------------------------- the same values, computed in the plainest way

def predictions_of(made_up, run_name):
    """The made-up model's rows as the real reader gives them, by image name."""
    rows = read_prediction_file(os.path.join(made_up["predictions_folder"], run_name, "predictions.csv"), 3, NUMBER_OF_PASSES)
    return {row["image_name"]: row for row in rows}


def calibration_women_of_each_split(made_up):
    women = [set() for _ in range(NUMBER_OF_SPLITS)]
    for row in made_up["splits"]:
        if row["side"] == "calibration":
            women[int(row["split"])].add(row["woman"])
    return women


def plain_q_hat(scores, alpha=0.10):
    """The k-th smallest score, k = ceil(0.9 (n + 1)), or infinity: written out once more, with exact whole numbers."""
    number = len(scores)
    rank = -(-9 * (number + 1) // 10) if alpha == 0.10 else None           # ceil(9 (n + 1) / 10)
    if number == 0 or rank > number:
        return math.inf
    return sorted(scores)[rank - 1]


def plain_sets_of_one_split(images, calibration_women, version):
    """For one split: a list with, for every evaluation image, (predicted class, true class, the classes in its set).

    `images` is a list of prediction rows; an image listed twice counts twice.
    """
    calibration = [image for image in images if image["woman"] in calibration_women]
    evaluation = [image for image in images if image["woman"] not in calibration_women]
    if version == "marginal":
        q_hat = plain_q_hat([1 - image["mc_mean"][image["label"]] for image in calibration])
        q_hat_of_class = [q_hat, q_hat, q_hat]
    else:
        q_hat_of_class = [
            plain_q_hat([1 - image["mc_mean"][label] for image in calibration if image["label"] == label]) for label in range(3)]
    result = []
    for image in evaluation:
        probabilities = image["mc_mean"]
        predicted = max(range(3), key=lambda label: probabilities[label])
        in_the_set = [label for label in range(3) if 1 - probabilities[label] <= q_hat_of_class[label]]
        result.append((predicted, image["label"], in_the_set))
    return result


def mean_or_nothing(values):
    return sum(values) / len(values) if len(values) > 0 else None


def average_of_what_exists(value_of_each_split):
    existing = [value for value in value_of_each_split if value is not None]
    return sum(existing) / len(existing) if len(existing) > 0 else float("nan")


def plain_statistics(images, calibration_women_of_splits, version):
    """A few statistics of the analysis, split by split and then averaged, in the plainest way.

    Empty sets are set aside as the analysis sets them aside: they are counted, and left out of the mean
    set lengths and of the error detection by length.
    """
    of_each_split = {name: [] for name in [
        "mean_length_predicted_0", "mean_length_predicted_2_truly_0", "count_predicted_1_truly_1", "with_a_set_predicted_1_truly_1",
        "count_predicted_0_length_2", "accuracy_predicted_2_length_1", "share_of_empty_sets", "share_of_sets_of_one",
        "accuracy_among_sets_of_one", "by_sets_of_one", "by_length_of_nonempty_sets"]}
    for calibration_women in calibration_women_of_splits:
        evaluated = plain_sets_of_one_split(images, calibration_women, version)
        with_a_set = [(predicted, true, in_the_set) for predicted, true, in_the_set in evaluated if len(in_the_set) > 0]

        of_each_split["mean_length_predicted_0"].append(
            mean_or_nothing([len(in_the_set) for predicted, true, in_the_set in with_a_set if predicted == 0]))
        of_each_split["mean_length_predicted_2_truly_0"].append(
            mean_or_nothing([len(in_the_set) for predicted, true, in_the_set in with_a_set if predicted == 2 and true == 0]))
        of_each_split["count_predicted_1_truly_1"].append(sum(1 for predicted, true, in_the_set in evaluated if predicted == 1 and true == 1))
        of_each_split["with_a_set_predicted_1_truly_1"].append(
            sum(1 for predicted, true, in_the_set in with_a_set if predicted == 1 and true == 1))
        of_each_split["count_predicted_0_length_2"].append(
            sum(1 for predicted, true, in_the_set in evaluated if predicted == 0 and len(in_the_set) == 2))
        of_each_split["accuracy_predicted_2_length_1"].append(
            mean_or_nothing([true == 2 for predicted, true, in_the_set in evaluated if predicted == 2 and len(in_the_set) == 1]))
        of_each_split["share_of_empty_sets"].append((len(evaluated) - len(with_a_set)) / len(evaluated))
        sets_of_one = [predicted == true for predicted, true, in_the_set in evaluated if len(in_the_set) == 1]
        of_each_split["share_of_sets_of_one"].append(len(sets_of_one) / len(evaluated))
        of_each_split["accuracy_among_sets_of_one"].append(mean_or_nothing(sets_of_one))

        # error detection, with scikit-learn's AUC: is the prediction wrong?
        #   by sets of one: against the mark "not exactly one class", over every image
        is_wrong = [predicted != true for predicted, true, in_the_set in evaluated]
        not_a_set_of_one = [len(in_the_set) != 1 for predicted, true, in_the_set in evaluated]
        of_each_split["by_sets_of_one"].append(roc_auc_score(is_wrong, not_a_set_of_one) if len(set(is_wrong)) == 2 else None)
        #   by length: against the set length, over the images whose set is not empty
        is_wrong = [predicted != true for predicted, true, in_the_set in with_a_set]
        set_length = [len(in_the_set) for predicted, true, in_the_set in with_a_set]
        of_each_split["by_length_of_nonempty_sets"].append(roc_auc_score(is_wrong, set_length) if len(set(is_wrong)) == 2 else None)
    return {name: average_of_what_exists(values) for name, values in of_each_split.items()}


@pytest.mark.parametrize("version", ["marginal", "class_conditional"])
@pytest.mark.parametrize("run_name", ["resnet50_supervised_seed0", "resnet50_dino_seed0", "efficientnet_v2_s_supervised_seed0"])
def test_reported_values_equal_the_plainest_computation(made_up, run_name, version):
    images = list(predictions_of(made_up, run_name).values())
    plain = plain_statistics(images, calibration_women_of_each_split(made_up), version)

    def reported(statistic, predicted="", true="", length=""):
        return float(number_of(made_up, run_name, version, statistic, predicted, true, length)["value"])

    def same(first, second):
        return (math.isnan(first) and math.isnan(second)) or first == pytest.approx(second, abs=1e-12)

    assert same(reported("mean_length_of_nonempty_sets_by_predicted", predicted="Normal"), plain["mean_length_predicted_0"])
    assert same(reported("mean_length_of_nonempty_sets_by_predicted_and_true", predicted="Severe", true="Normal"),
                plain["mean_length_predicted_2_truly_0"])
    assert same(reported("count_by_predicted_and_true", predicted="Indeterminate", true="Indeterminate"), plain["count_predicted_1_truly_1"])
    assert same(reported("nonempty_sets_by_predicted_and_true", predicted="Indeterminate", true="Indeterminate"),
                plain["with_a_set_predicted_1_truly_1"])
    assert same(reported("share_of_empty_sets"), plain["share_of_empty_sets"])
    assert same(reported("count_by_predicted_and_length", predicted="Normal", length=2), plain["count_predicted_0_length_2"])
    assert same(reported("accuracy_by_predicted_and_length", predicted="Severe", length=1), plain["accuracy_predicted_2_length_1"])
    assert same(reported("share_of_sets_of_one"), plain["share_of_sets_of_one"])
    assert same(reported("accuracy_among_sets_of_one"), plain["accuracy_among_sets_of_one"])
    assert same(reported("error_detection_by_sets_of_one"), plain["by_sets_of_one"])
    assert same(reported("error_detection_by_length_of_nonempty_sets"), plain["by_length_of_nonempty_sets"])


def test_the_auc_of_experiment_1_equals_scikit_learn_on_all_images(made_up):
    for run_name in SHARPNESS:
        images = list(predictions_of(made_up, run_name).values())
        for label, class_name in [(0, "Normal"), (2, "Severe")]:
            expected = roc_auc_score([image["label"] == label for image in images], [image["mc_mean"][label] for image in images])
            reported = float(number_of(made_up, run_name, "none", "auc_against_the_rest", true=class_name)["value"])
            assert reported == pytest.approx(expected, abs=1e-12)


def test_the_made_up_study_exercises_what_it_should(made_up):
    """The tests above mean little if, say, no set were ever empty. Check that the made-up study has the cases."""
    numbers = made_up["numbers"]
    empty_sets = sum(float(row["value"]) for row in numbers
                     if row["statistic"] == "count_by_predicted_and_length" and row["set_length"] == "0")
    sets_of_three = sum(float(row["value"]) for row in numbers
                        if row["statistic"] == "count_by_predicted_and_length" and row["set_length"] == "3")
    assert empty_sets > 0 and sets_of_three > 0
    assert made_up["record"]["splits"]["women_with_images_of_more_than_one_label"] > 0
    assert made_up["record"]["as_read"]["images_whose_box_was_cut"] > 0


# --------------------------------------------------------------------------- one resampling of the women

def prepared_as_the_analysis_prepares(made_up):
    """Read and prepare the made-up models with the analysis's own functions."""
    config = made_up["config"]
    rows_of_each_model = {}
    for run_name in SHARPNESS:
        architecture, arm = run_name.rsplit("_", 2)[0], run_name.rsplit("_", 2)[1]
        rows_of_each_model[run_name], _about = read_predictions_of_one_model(
            os.path.join(made_up["predictions_folder"], run_name),
            {"run_name": run_name, "architecture": architecture, "arm": arm}, "test2", 3, NUMBER_OF_PASSES, smoke_test=False)
    images = lay_models_side_by_side(rows_of_each_model)
    prepared_models = {run_name: prepare_model(images["probabilities"][run_name], [0, 2]) for run_name in SHARPNESS}
    _strata, _splits, calibration_images, evaluation_images = prepare_splits(images["women"], images["labels"], config)
    draws = numbers_of_every_draw(prepared_models, images["labels"], images["women"], calibration_images, evaluation_images,
                                  config, [0, 2], report_progress=lambda done, in_all, seconds: None)
    return images, draws


@pytest.fixture(scope="module")
def every_draw(made_up):
    return prepared_as_the_analysis_prepares(made_up)


def test_a_draw_equals_the_plainest_computation_on_the_women_it_drew(made_up, every_draw):
    """Draw number 3: every image is listed as often as its woman was drawn, and the plain computation is run on that list."""
    _images, draws = every_draw
    women_in_order = sorted({row["woman"] for row in made_up["rows"]})
    weights = draw_weights_of_women(len(women_in_order), random_numbers_for(0, PURPOSE_RESAMPLING_OF_WOMEN, 3))
    times_drawn = dict(zip(women_in_order, weights))
    assert sum(times_drawn.values()) == len(women_in_order) and max(times_drawn.values()) >= 2

    names = names_of_the_numbers(3)
    for run_name in ["resnet50_supervised_seed0", "densenet121_dino_seed0"]:
        listed = []
        for image in predictions_of(made_up, run_name).values():
            listed += [image] * int(times_drawn[image["woman"]])
        for version in ["marginal", "class_conditional"]:
            plain = plain_statistics(listed, calibration_women_of_each_split(made_up), version)
            of_the_draw = dict(zip(names, draws[(run_name, version)][3]))
            assert of_the_draw[("mean_length_of_nonempty_sets_by_predicted", 0, None, None)] == pytest.approx(
                plain["mean_length_predicted_0"], abs=1e-12)
            assert of_the_draw[("share_of_empty_sets", None, None, None)] == pytest.approx(plain["share_of_empty_sets"], abs=1e-12)
            assert of_the_draw[("count_by_predicted_and_true", 1, 1, None)] == pytest.approx(plain["count_predicted_1_truly_1"], abs=1e-12)
            assert of_the_draw[("share_of_sets_of_one", None, None, None)] == pytest.approx(plain["share_of_sets_of_one"], abs=1e-12)
            assert of_the_draw[("error_detection_by_sets_of_one", None, None, None)] == pytest.approx(plain["by_sets_of_one"], abs=1e-12)
            assert of_the_draw[("error_detection_by_length_of_nonempty_sets", None, None, None)] == pytest.approx(
                plain["by_length_of_nonempty_sets"], abs=1e-12)
        # E1 in the same draw
        expected_auc = roc_auc_score([image["label"] == 2 for image in listed], [image["mc_mean"][2] for image in listed])
        assert draws[(run_name, "none")][3][1] == pytest.approx(expected_auc, abs=1e-12)          # position 1: Severe


def test_the_first_draws_do_not_depend_on_how_many_draws_are_made(made_up, every_draw):
    images, draws = every_draw
    fewer = dict(made_up["config"], number_of_resamplings_of_women=5)
    prepared_models = {run_name: prepare_model(images["probabilities"][run_name], [0, 2]) for run_name in SHARPNESS}
    _strata, _splits, calibration_images, evaluation_images = prepare_splits(images["women"], images["labels"], fewer)
    five_draws = numbers_of_every_draw(prepared_models, images["labels"], images["women"], calibration_images, evaluation_images,
                                       fewer, [0, 2], report_progress=lambda done, in_all, seconds: None)
    for key in draws:
        assert np.array_equal(five_draws[key], draws[key][:5], equal_nan=True)


def test_intervals_are_the_percentiles_of_the_draws_of_the_same_number(made_up, every_draw):
    _images, draws = every_draw
    names = names_of_the_numbers(3)
    for run_name, version, name in [
        ("resnet50_dino_seed0", "marginal", ("mean_length_of_nonempty_sets_by_predicted", 2, None, None)),
        ("densenet121_supervised_seed0", "class_conditional", ("count_by_predicted_and_length", 0, None, 1)),
        ("efficientnet_v2_s_supervised_seed0", "marginal", ("error_detection_by_sets_of_one", None, None, None)),
    ]:
        values_of_the_draws = draws[(run_name, version)][:, names.index(name)]
        statistic, predicted, true, length = name
        class_names = made_up["config"]["class_names"]
        row = number_of(made_up, run_name, version, statistic,
                        "" if predicted is None else class_names[predicted], "" if true is None else class_names[true],
                        "" if length is None else length)
        low, high = np.percentile(values_of_the_draws[~np.isnan(values_of_the_draws)], [2.5, 97.5])
        assert float(row["interval_low"]) == pytest.approx(low, abs=1e-12)
        assert float(row["interval_high"]) == pytest.approx(high, abs=1e-12)
        assert int(row["draws_in_which_it_existed"]) == int((~np.isnan(values_of_the_draws)).sum())
        assert float(row["interval_low"]) <= float(row["interval_high"])


# --------------------------------------------------------------------------- comparisons and families

def comparisons_of(made_up, family, version=None):
    return [row for row in made_up["comparisons"]
            if row["family"] == family and (version is None or row["conformal_version"] == version)]


def test_the_plan_s_families_have_the_sizes_the_plan_gives():
    config = made_up_analysis_config("unused", "unused", MODELS)
    assert planned_family_sizes(config) == {"E1": 6, "E2": 18, "E4": 24, "E6": 9, "claim": 3}
    every_arm = [{"architecture": name, "supervised": f"{name}_s", "dino": f"{name}_d"} for name in ["a", "b", "c"]]
    comparisons = list_comparisons(dict(config, models=every_arm))
    for family, size in planned_family_sizes(config).items():
        for version in (["none"] if family == "E1" else ["marginal", "class_conditional"]):
            members = [comparison for comparison in comparisons
                       if comparison["family"] == family and comparison["conformal_version"] == version]
            assert len(members) == size, (family, version)
            assert all(comparison["tested"] for comparison in members)


def test_a_partial_run_has_the_comparisons_that_can_be_made_and_says_how_many(made_up):
    # two architectures with both arms, one with the supervised arm only: five models
    assert len(comparisons_of(made_up, "E1")) == 2 * 2                                 # two architectures x two classes
    for version in ["marginal", "class_conditional"]:
        assert len(comparisons_of(made_up, "E2", version)) == 5 * 3                     # five models x three pairs of classes
        assert len(comparisons_of(made_up, "E4", version)) == 5 * 2 * 2                 # five models x two predicted x two wrong
        assert len(comparisons_of(made_up, "E6", version)) == 2 * 3
        assert len(comparisons_of(made_up, "claim", version)) == 2
        assert len(comparisons_of(made_up, "claim_reported_without_a_test", version)) == 2 * 6
    assert not any(row["architecture"] == "efficientnet_v2_s" for row in made_up["comparisons"] if row["family"] in ["E1", "E6", "claim"])
    families = made_up["record"]["families_for_holms_correction"]
    assert families["E2, marginal"] == {"comparisons_in_this_run": 15, "comparisons_in_the_plan": 18}
    assert families["claim, class_conditional"] == {"comparisons_in_this_run": 2, "comparisons_in_the_plan": 3}
    assert made_up["record"]["architectures_with_one_arm_only"] == ["efficientnet_v2_s"]
    assert "PARTIAL RUN. One arm only: efficientnet_v2_s." in made_up["report"]


def test_the_tested_statistic_of_the_central_claim_is_the_one_the_config_names(made_up):
    assert {row["statistic"] for row in comparisons_of(made_up, "claim")} == {"error_detection_by_length_of_nonempty_sets"}
    not_tested = comparisons_of(made_up, "claim_reported_without_a_test")
    assert {row["statistic"] for row in not_tested} == {
        "error_detection_by_sets_of_one", "share_of_empty_sets", "share_of_sets_of_one", "accuracy_among_sets_of_one",
        "share_of_wrong_without_a_set_of_one", "share_of_right_with_a_set_of_one"}
    assert all(row["tested"] == "no" and row["p_value"] == "" and row["p_value_holm"] == "" for row in not_tested)
    assert made_up["record"]["central_claim"]["tested_statistic"] == "error_detection_by_length_of_nonempty_sets"

    other_way = list_comparisons(dict(made_up["config"], tested_statistic_of_the_central_claim="error_detection_by_sets_of_one"))
    assert {comparison["statistic"] for comparison in other_way if comparison["family"] == "claim"} == {"error_detection_by_sets_of_one"}


def test_every_comparison_is_first_minus_second_of_the_numbers_in_the_numbers_file(made_up):
    run_name_of = {(model["architecture"], arm): model[arm] for model in MODELS for arm in ["supervised", "dino"]}
    for row in made_up["comparisons"]:
        values = {}
        for side in ["first", "second"]:
            run_name = run_name_of[(row["architecture"], row[f"{side}_arm"])]
            values[side] = float(number_of(made_up, run_name, row["conformal_version"], row["statistic"],
                                           row[f"{side}_predicted_class"], row[f"{side}_true_class"])["value"])
            assert float(row[f"{side}_value"]) == values[side] or (math.isnan(values[side]) and math.isnan(float(row[f"{side}_value"])))
        if not math.isnan(values["first"] - values["second"]):
            assert float(row["difference"]) == pytest.approx(values["first"] - values["second"], abs=1e-15)


def test_which_number_is_compared_with_which(made_up):
    e2 = comparisons_of(made_up, "E2", "marginal")[:3]
    assert [(row["first_predicted_class"], row["second_predicted_class"]) for row in e2] == [
        ("Indeterminate", "Normal"), ("Severe", "Normal"), ("Severe", "Indeterminate")]
    assert all(row["first_arm"] == row["second_arm"] == "supervised" and row["architecture"] == "resnet50" for row in e2)

    e4 = comparisons_of(made_up, "E4", "marginal")[:4]
    assert [(row["first_predicted_class"], row["first_true_class"], row["second_predicted_class"], row["second_true_class"])
            for row in e4] == [
        ("Normal", "Indeterminate", "Normal", "Normal"), ("Normal", "Severe", "Normal", "Normal"),
        ("Severe", "Normal", "Severe", "Severe"), ("Severe", "Indeterminate", "Severe", "Severe")]

    for family in ["E1", "E6", "claim"]:
        assert all((row["first_arm"], row["second_arm"]) == ("dino", "supervised") for row in comparisons_of(made_up, family))
    assert [row["first_true_class"] for row in comparisons_of(made_up, "E1")] == ["Normal", "Severe", "Normal", "Severe"]


def test_p_values_come_from_the_draws_and_holm_s_correction_from_the_family(made_up, every_draw):
    _images, draws = every_draw
    names = names_of_the_numbers(3)
    position = names.index(("mean_length_of_nonempty_sets_by_predicted", 2, None, None))             # predicted Severe
    difference_in_each_draw = (draws[("resnet50_dino_seed0", "marginal")][:, position]
                               - draws[("resnet50_supervised_seed0", "marginal")][:, position])
    row = [row for row in comparisons_of(made_up, "E6", "marginal")
           if row["architecture"] == "resnet50" and row["first_predicted_class"] == "Severe"][0]
    assert float(row["p_value"]) == pytest.approx(two_sided_p_value(difference_in_each_draw))
    low, high = np.percentile(difference_in_each_draw, [2.5, 97.5])
    assert (float(row["interval_low"]), float(row["interval_high"])) == (pytest.approx(low), pytest.approx(high))

    for family in ["E1", "E2", "E4", "E6", "claim"]:
        for version in {row["conformal_version"] for row in comparisons_of(made_up, family)}:
            members = comparisons_of(made_up, family, version)
            p_values = [float(row["p_value"]) for row in members]
            corrected = [float(row["p_value_holm"]) for row in members]
            with_a_p_value = sum(1 for p_value in p_values if not math.isnan(p_value))
            assert all(int(row["comparisons_in_family"]) == with_a_p_value for row in members)
            assert all(c >= p or math.isnan(p) for c, p in zip(corrected, p_values))
            smallest = min(p for p in p_values if not math.isnan(p))
            assert min(c for c in corrected if not math.isnan(c)) == pytest.approx(min(1.0, smallest * with_a_p_value))


def test_a_much_sharper_arm_shows_and_two_equal_arms_do_not(made_up):
    """resnet50's made-up dino arm leans three times as strongly towards the truth as its supervised arm;
    densenet121's two arms lean equally (they are different made-up networks of the same quality)."""
    smallest_possible = 2 / (NUMBER_OF_DRAWS + 1)
    for row in comparisons_of(made_up, "E1"):
        if row["architecture"] == "resnet50":
            assert float(row["difference"]) > 0.05
            assert float(row["interval_low"]) > 0
            assert float(row["p_value"]) == pytest.approx(smallest_possible)
        else:
            assert abs(float(row["difference"])) < 0.05
            assert float(row["interval_low"]) < 0 < float(row["interval_high"])
            assert float(row["p_value"]) > 0.05


def test_two_arms_with_the_same_predictions_differ_by_exactly_nothing(tmp_path):
    rows = made_up_images(60, seed=2)
    passes = made_up_passes(rows, seed=3, sharpness=1.5)
    predictions_folder = str(tmp_path / "predictions")
    write_made_up_prediction_folder(predictions_folder, "resnet50_supervised_seed0", "resnet50", "supervised", rows, passes, order_seed=1)
    write_made_up_prediction_folder(predictions_folder, "resnet50_dino_seed0", "resnet50", "dino", rows, passes, order_seed=2)
    models = [{"architecture": "resnet50", "supervised": "resnet50_supervised_seed0", "dino": "resnet50_dino_seed0"}]
    config = made_up_analysis_config(predictions_folder, str(tmp_path / "analysis"), models, 4, 20)
    analyse_quietly(config)
    between_the_arms = [row for row in read_csv_rows(tmp_path / "analysis" / "comparisons.csv") if row["first_arm"] != row["second_arm"]]
    assert len(between_the_arms) == 2 + 2 * (3 + 7)          # E1: 2. For each version: E6 3, and the 7 numbers of the central claim
    for row in between_the_arms:
        if row["difference"] != "nan":
            assert float(row["difference"]) == 0.0 and float(row["interval_low"]) == 0.0 and float(row["interval_high"]) == 0.0
        if row["tested"] == "yes":
            assert float(row["p_value"]) == 1.0 and float(row["p_value_holm"]) == 1.0


# --------------------------------------------------------------------------- the files

def test_the_numbers_file_has_every_number_of_every_model_once(made_up):
    assert len(made_up["numbers"]) == 5 * (2 + 103 + 103)                 # five models: 2 AUCs, 103 numbers for each conformal version
    keys = [(row["run_name"], row["conformal_version"], row["statistic"], row["predicted_class"], row["true_class"], row["set_length"])
            for row in made_up["numbers"]]
    assert len(set(keys)) == len(keys)
    assert made_up["record"]["numbers_written"] == {"numbers.csv": 1040, "comparisons.csv": len(made_up["comparisons"])}
    for row in made_up["numbers"]:
        if row["conformal_version"] != "none":
            assert 0 <= int(row["splits_in_which_it_existed"]) <= NUMBER_OF_SPLITS
        assert 0 <= int(row["draws_in_which_it_existed"]) <= NUMBER_OF_DRAWS


def test_counts_of_the_evaluation_images_add_up(made_up):
    """In every split the evaluation images are counted once by predicted class, so the three averages add up to the average
    number of evaluation images: all images minus the average number of calibration images."""
    record = made_up["record"]
    evaluation_images = record["as_analysed"]["images"] - record["splits"]["calibration_images_in_a_split"]["mean"]
    for run_name in SHARPNESS:
        for version in ["marginal", "class_conditional"]:
            by_predicted = sum(float(number_of(made_up, run_name, version, "count_by_predicted", predicted=name)["value"])
                               for name in ["Normal", "Indeterminate", "Severe"])
            assert by_predicted == pytest.approx(evaluation_images)


def test_the_empty_and_the_non_empty_sets_of_a_predicted_class_add_up_to_its_images(made_up):
    """Empty sets are counted and set aside: for each predicted class, images = sets that are not empty + empty sets."""
    for run_name in SHARPNESS:
        for version in ["marginal", "class_conditional"]:
            for class_name in ["Normal", "Indeterminate", "Severe"]:
                images = float(number_of(made_up, run_name, version, "count_by_predicted", predicted=class_name)["value"])
                with_a_set = float(number_of(made_up, run_name, version, "nonempty_sets_by_predicted", predicted=class_name)["value"])
                empty = float(number_of(made_up, run_name, version, "count_by_predicted_and_length", predicted=class_name, length=0)["value"])
                assert images == pytest.approx(with_a_set + empty)
                by_true_class = sum(
                    float(number_of(made_up, run_name, version, "nonempty_sets_by_predicted_and_true", predicted=class_name, true=true)["value"])
                    for true in ["Normal", "Indeterminate", "Severe"])
                assert by_true_class == pytest.approx(with_a_set)


def test_the_thresholds_file_has_one_q_hat_for_every_split_model_version_and_class(made_up):
    assert len(made_up["thresholds"]) == 5 * 2 * NUMBER_OF_SPLITS * 3
    marginal = [row for row in made_up["thresholds"] if row["conformal_version"] == "marginal" and row["split"] == "0"
                and row["run_name"] == "resnet50_supervised_seed0"]
    assert len({row["q_hat"] for row in marginal}) == 1                    # one q_hat for the three classes
    assert len({row["calibration_images_behind_it"] for row in marginal}) == 1
    by_class = [row for row in made_up["thresholds"] if row["conformal_version"] == "class_conditional" and row["split"] == "0"
                and row["run_name"] == "resnet50_supervised_seed0"]
    assert sum(int(row["calibration_images_behind_it"]) for row in by_class) == int(marginal[0]["calibration_images_behind_it"])
    # and a q_hat of the file against the plainest computation
    images = list(predictions_of(made_up, "resnet50_supervised_seed0").values())
    calibration_women = calibration_women_of_each_split(made_up)[0]
    expected = plain_q_hat([1 - image["mc_mean"][image["label"]] for image in images if image["woman"] in calibration_women])
    assert float(marginal[0]["q_hat"]) == expected


def test_the_split_file_keeps_every_woman_on_one_side_and_its_hash_is_recorded(made_up):
    from common.run_records import sha256_of_file
    assert made_up["record"]["split_file_sha256"] == sha256_of_file(os.path.join(made_up["output_folder"], "splits.csv"))
    women = {row["woman"] for row in made_up["rows"]}
    assert len(made_up["splits"]) == NUMBER_OF_SPLITS * len(women)
    for split_number in range(NUMBER_OF_SPLITS):
        sides = {}
        for row in made_up["splits"]:
            if int(row["split"]) == split_number:
                assert row["woman"] not in sides
                sides[row["woman"]] = row["side"]
        assert set(sides.keys()) == women


def test_the_record_says_what_was_read_and_how(made_up):
    record = made_up["record"]
    assert record["git_commit"] == "made-up commit"
    assert record["partition"] == "test2" and record["smoke_test"] is False
    assert [model["run_name"] for model in record["models"]] == list(SHARPNESS.keys())
    from common.run_records import sha256_of_file
    for model in record["models"]:
        assert model["prediction_file_sha256"] == sha256_of_file(os.path.join(model["prediction_folder"], "predictions.csv"))
        assert model["whole_partition_was_predicted"] is True
    assert record["as_read"]["images"] == len(made_up["rows"]) == record["as_analysed"]["images"]
    assert record["as_read"]["women"] == 150
    assert sum(record["as_read"]["images_by_class"].values()) == len(made_up["rows"])
    assert record["splits"]["number_of_splits"] == NUMBER_OF_SPLITS
    assert record["splits"]["different_splits"] == NUMBER_OF_SPLITS
    assert record["conformal"]["alpha"] == 0.10
    assert record["resampling"]["draws"] == NUMBER_OF_DRAWS
    assert set(record["images_with_a_tie_for_the_largest_probability"].values()) == {0}
    for name in ["effective_config.json", "environment.json", "pip_freeze.txt", "run_start.json", "analysis_record.json"]:
        assert os.path.isfile(os.path.join(made_up["output_folder"], name))


def test_nothing_but_the_split_file_names_a_woman_or_an_image(made_up):
    for name in sorted(os.listdir(made_up["output_folder"])):
        content = open(os.path.join(made_up["output_folder"], name)).read()
        if name == "splits.csv":
            assert "MADE_UP" in content
        else:
            assert "MADE_UP" not in content, name
    assert "MADE_UP" not in made_up["printed"]


def test_what_is_printed_is_counts_and_times_and_no_number_of_the_report(made_up):
    known_beginnings = ["Read the predictions of 5 models: partition test2, ", "  resampling of the women: ",
                        "Wrote 1040 numbers and ", "SHA-256 of splits.csv: ", "Analysis finished in "]
    lines = [line for line in made_up["printed"].split("\n") if line != ""]
    assert len(lines) >= 5
    for line in lines:
        assert any(line.startswith(beginning) for beginning in known_beginnings), line


def test_the_report_shows_the_numbers_of_the_files(made_up):
    report = made_up["report"]
    assert "SMOKE TEST" not in report
    auc = number_of(made_up, "resnet50_dino_seed0", "none", "auc_against_the_rest", true="Severe")
    expected = f"{float(auc['value']):.3f} [{float(auc['interval_low']):.3f}, {float(auc['interval_high']):.3f}]"
    assert expected in report
    length = number_of(made_up, "densenet121_supervised_seed0", "class_conditional", "mean_length_of_nonempty_sets_by_predicted",
                       predicted="Indeterminate")
    assert f"{float(length['value']):.3f} [{float(length['interval_low']):.3f}, {float(length['interval_high']):.3f}]" in report
    for heading in ["E1 (the paper's Table 1)", "E2 (Table 2)", "E3 (Figure 1)", "E4 (Table 3)", "E5 (Figure 2)", "E6 (Table 4)",
                    "The central claim", "CONFORMAL VERSION: marginal", "CONFORMAL VERSION: class_conditional",
                    "Families for Holm's correction", "TESTED between the arms: error_detection_by_length_of_nonempty_sets",
                    "EMPTY SETS ARE SET ASIDE"]:
        assert heading in report, heading
    assert "Labels: 0 = Normal, 1 = Indeterminate, 2 = Severe." in report
    assert f"(Normal {made_up['record']['as_analysed']['images_by_class']['Normal']}, Indeterminate " in report


# --------------------------------------------------------------------------- running again, and the order of rows

def test_the_analysis_run_again_gives_the_same_files_whatever_the_order_of_rows(made_up, tmp_path):
    predictions_folder = str(tmp_path / "predictions")
    write_the_made_up_models(predictions_folder, made_up["rows"], order_seed_offset=50)          # other orders of rows
    config = dict(made_up["config"], predictions_folder=predictions_folder, output_folder=str(tmp_path / "analysis"))
    analyse_quietly(config)
    for name in ["numbers.csv", "comparisons.csv", "thresholds.csv", "splits.csv"]:
        first = open(os.path.join(made_up["output_folder"], name)).read()
        again = open(os.path.join(config["output_folder"], name)).read()
        assert first == again, name
    report_lines_first = [line for line in made_up["report"].split("\n") if "Finished" not in line]
    report_lines_again = [line for line in open(tmp_path / "analysis" / "report.txt").read().split("\n") if "Finished" not in line]
    assert report_lines_first == report_lines_again


def test_a_model_gets_the_same_numbers_whichever_other_models_are_analysed_with_it(made_up, tmp_path):
    """What a partial run reports for a model is what the full run reports for it later: the splits and the
    resamplings do not depend on which models are analysed. Only Holm's correction changes with the family."""
    only_one = [{"architecture": "densenet121", "supervised": "densenet121_supervised_seed0", "dino": None}]
    config = dict(made_up["config"], models=only_one, output_folder=str(tmp_path / "analysis"))
    record, _printed = analyse_quietly(config)
    assert record["split_file_sha256"] == made_up["record"]["split_file_sha256"]
    alone = read_csv_rows(tmp_path / "analysis" / "numbers.csv")
    with_the_others = [row for row in made_up["numbers"] if row["run_name"] == "densenet121_supervised_seed0"]
    assert alone == with_the_others

    def within_the_model(rows):
        return [{key: value for key, value in row.items() if key not in ["p_value_holm", "comparisons_in_family"]}
                for row in rows if row["architecture"] == "densenet121" and row["first_arm"] == row["second_arm"] == "supervised"]

    comparisons_alone = read_csv_rows(tmp_path / "analysis" / "comparisons.csv")
    assert within_the_model(comparisons_alone) == within_the_model(made_up["comparisons"])
    assert len(within_the_model(comparisons_alone)) == len(comparisons_alone) == 2 * (3 + 4)
    assert {row["comparisons_in_family"] for row in comparisons_alone if row["family"] == "E2"} == {"3"}


def test_another_analysis_seed_gives_other_splits(made_up, tmp_path):
    config = dict(made_up["config"], analysis_seed=1, output_folder=str(tmp_path / "analysis"))
    record, _printed = analyse_quietly(config)
    assert record["split_file_sha256"] != made_up["record"]["split_file_sha256"]


# --------------------------------------------------------------------------- settings of the analysis

def test_leaving_out_the_images_whose_box_was_cut(made_up, tmp_path):
    config = dict(made_up["config"], leave_out_images_whose_box_was_cut=True, output_folder=str(tmp_path / "analysis"),
                  number_of_resamplings_of_women=3)
    record, _printed = analyse_quietly(config)
    cut = sum(row["box_was_cut"] for row in made_up["rows"])
    assert cut > 0
    assert record["as_read"]["images"] == len(made_up["rows"])
    assert record["as_analysed"]["images"] == len(made_up["rows"]) - cut
    assert record["as_analysed"]["images_whose_box_was_cut"] == 0
    assert record["images_whose_box_was_cut_were_left_out"] is True
    assert f"LEFT OUT: {cut} of {len(made_up['rows'])} images read" in open(tmp_path / "analysis" / "report.txt").read()


def test_a_smoke_test_is_marked_as_one_and_may_read_a_part_of_a_partition(tmp_path):
    rows = made_up_images(40, seed=4)
    predictions_folder = str(tmp_path / "predictions")
    write_made_up_prediction_folder(predictions_folder, "resnet50_supervised_seed0", "resnet50", "supervised", rows,
                                    made_up_passes(rows, 5, 1.0), maximum_number_of_images_per_class=16)
    models = [{"architecture": "resnet50", "supervised": "resnet50_supervised_seed0", "dino": None}]
    config = made_up_analysis_config(predictions_folder, str(tmp_path / "analysis"), models, 3, 5)
    with pytest.raises(ValueError, match="a part of the partition only"):
        analyse_quietly(config)
    assert not os.path.exists(tmp_path / "analysis")                       # refused before anything was written
    record, _printed = analyse_quietly(dict(config, smoke_test=True))
    assert record["smoke_test"] is True
    assert "SMOKE TEST. This run only shows that the code runs. ITS NUMBERS MEAN NOTHING." in open(tmp_path / "analysis" / "report.txt").read()


def test_too_few_calibration_images_give_infinite_thresholds_and_sets_of_every_class(tmp_path):
    """Twelve women: one fifth of each stratum is two or three women with at most three images each, fewer than
    the nine images that alpha = 0.10 needs. q_hat is then infinite, every class is in every set, and the record
    says in how many splits that happened."""
    rows = made_up_images(12, seed=6)
    predictions_folder = str(tmp_path / "predictions")
    write_made_up_prediction_folder(predictions_folder, "resnet50_supervised_seed0", "resnet50", "supervised", rows, made_up_passes(rows, 7, 1.0))
    models = [{"architecture": "resnet50", "supervised": "resnet50_supervised_seed0", "dino": None}]
    config = made_up_analysis_config(predictions_folder, str(tmp_path / "analysis"), models, 4, 5)
    record, _printed = analyse_quietly(config)
    assert record["splits"]["calibration_images_in_a_split"]["largest"] < 9
    q_hat = record["conformal"]["q_hat_over_the_splits"]["resnet50_supervised_seed0, marginal, Normal"]
    assert q_hat == {"smallest": None, "mean_of_the_finite_ones": None, "largest_finite": None, "splits_in_which_it_was_infinite": 4}
    numbers = read_csv_rows(tmp_path / "analysis" / "numbers.csv")
    lengths = [float(row["value"]) for row in numbers
               if row["statistic"] == "mean_length_of_nonempty_sets_by_predicted" and row["value"] != "nan"]
    assert len(lengths) > 0 and set(lengths) == {3.0}
    by_length = [row for row in numbers
                 if row["statistic"] == "error_detection_by_length_of_nonempty_sets" and row["conformal_version"] == "marginal"]
    assert float(by_length[0]["value"]) == 0.5                              # every set has three classes: length says nothing
    assert {float(row["value"]) for row in numbers if row["statistic"] == "share_of_empty_sets"} == {0.0}


# --------------------------------------------------------------------------- inputs that are refused

def copy_of_the_predictions(made_up, tmp_path):
    predictions_folder = str(tmp_path / "predictions")
    shutil.copytree(made_up["predictions_folder"], predictions_folder)
    config = dict(made_up["config"], predictions_folder=predictions_folder, output_folder=str(tmp_path / "analysis"),
                  number_of_resamplings_of_women=2)
    return predictions_folder, config


def change_the_record(predictions_folder, run_name, change):
    path = os.path.join(predictions_folder, run_name, "prediction_record.json")
    with open(path) as record_file:
        record = json.load(record_file)
    change(record)
    with open(path, "w") as record_file:
        json.dump(record, record_file)


def test_a_prediction_file_that_was_changed_is_refused_and_nothing_is_written(made_up, tmp_path):
    predictions_folder, config = copy_of_the_predictions(made_up, tmp_path)
    with open(os.path.join(predictions_folder, "densenet121_dino_seed0", "predictions.csv"), "a") as file:
        file.write("\n")
    with pytest.raises(ValueError, match="not the file its prediction record describes"):
        analyse_quietly(config)
    assert not os.path.exists(config["output_folder"])


def test_a_run_in_the_place_of_another_is_refused(made_up, tmp_path):
    predictions_folder, config = copy_of_the_predictions(made_up, tmp_path)
    swapped = [dict(MODELS[0], supervised="resnet50_dino_seed0", dino="resnet50_supervised_seed0")] + MODELS[1:]
    with pytest.raises(ValueError, match="the prediction record says arm 'dino', the config expects 'supervised'"):
        analyse_quietly(dict(config, models=swapped))
    # and a folder whose record names another run than the folder's name
    change_the_record(predictions_folder, "resnet50_supervised_seed0", lambda record: record["model"].update(run_name="resnet50_supervised_seed3"))
    with pytest.raises(ValueError, match="the prediction record says run_name"):
        analyse_quietly(config)


def test_predictions_of_another_partition_or_with_other_passes_are_refused(made_up, tmp_path):
    predictions_folder, config = copy_of_the_predictions(made_up, tmp_path)
    with pytest.raises(ValueError, match="holds predictions of 'test2', not of 'val'"):
        analyse_quietly(dict(config, partition="val"))
    with pytest.raises(ValueError, match="holds 3 Monte Carlo passes, not 50"):
        analyse_quietly(dict(config, monte_carlo_passes=50))


def test_models_trained_from_different_lists_or_two_arms_with_different_seeds_are_refused(made_up, tmp_path):
    predictions_folder, config = copy_of_the_predictions(made_up, tmp_path)
    change_the_record(predictions_folder, "densenet121_dino_seed0", lambda record: record["model"].update(seed=1))
    with pytest.raises(ValueError, match="the two arms of densenet121 were trained with different seeds"):
        analyse_quietly(config)
    change_the_record(predictions_folder, "densenet121_dino_seed0", lambda record: record["model"].update(seed=0))
    change_the_record(predictions_folder, "resnet50_dino_seed0", lambda record: record["input_list"].update(input_list_sha256="another list"))
    with pytest.raises(ValueError, match="made from 2 different input lists"):
        analyse_quietly(config)
    assert not os.path.exists(config["output_folder"])


def rewrite_one_model(made_up, tmp_path, run_name, rows):
    """A copy of the made-up predictions in which one model's folder is written again from other rows."""
    predictions_folder, config = copy_of_the_predictions(made_up, tmp_path)
    shutil.rmtree(os.path.join(predictions_folder, run_name))
    architecture, arm = run_name.rsplit("_", 2)[0], run_name.rsplit("_", 2)[1]
    write_made_up_prediction_folder(predictions_folder, run_name, architecture, arm, rows, made_up_passes(rows, 9, 1.0))
    return config


def test_models_that_did_not_predict_the_same_images_are_refused_with_counts_only(made_up, tmp_path):
    config = rewrite_one_model(made_up, tmp_path, "densenet121_supervised_seed0", made_up["rows"][:-2])
    with pytest.raises(ValueError, match="did not predict the same images: 2 images are in one file only") as refusal:
        analyse_quietly(config)
    assert "MADE_UP" not in str(refusal.value)


def test_models_that_disagree_about_a_label_or_a_woman_are_refused_with_counts_only(made_up, tmp_path):
    other_label = [dict(row) for row in made_up["rows"]]
    other_label[0]["label"] = (other_label[0]["label"] + 1) % 3
    config = rewrite_one_model(made_up, tmp_path / "label", "densenet121_supervised_seed0", other_label)
    with pytest.raises(ValueError, match="give a different label for 1 images") as refusal:
        analyse_quietly(config)
    assert "MADE_UP" not in str(refusal.value)

    other_woman = [dict(row) for row in made_up["rows"]]
    other_woman[3]["woman"] = "MADE_UP|someone_else"
    other_woman[4]["woman"] = "MADE_UP|someone_else"
    config = rewrite_one_model(made_up, tmp_path / "woman", "densenet121_supervised_seed0", other_woman)
    with pytest.raises(ValueError, match="give a different woman for 2 images"):
        analyse_quietly(config)


def test_an_output_folder_that_holds_an_analysis_is_refused(made_up):
    with pytest.raises(RuntimeError, match="already holds"):
        analyse_quietly(made_up["config"])


def test_predicted_class_and_ties():
    predicted, images_with_a_tie = predicted_classes(np.array([[0.2, 0.5, 0.3], [0.4, 0.4, 0.2], [0.1, 0.2, 0.7]]))
    assert predicted.tolist() == [1, 0, 2]                                 # the tie goes to the lower label
    assert images_with_a_tie == 1


# --------------------------------------------------------------------------- the config

def test_the_config_has_no_defaults(tmp_path, repo_root):
    def config_file(changes, without=None):
        config = made_up_analysis_config("predictions", "analysis", MODELS)
        config.update(changes)
        if without is not None:
            del config[without]
        path = tmp_path / "config.json"
        path.write_text(json.dumps(config))
        return str(path)

    assert sorted(load_analysis_config(config_file({})).keys()) == sorted(CONFIG_KEYS)
    for key in CONFIG_KEYS:
        with pytest.raises(ValueError, match="missing keys"):
            load_analysis_config(config_file({}, without=key))
    with pytest.raises(ValueError, match="unexpected keys"):
        load_analysis_config(config_file({"something_else": 1}))

    refused = [
        ({"smoke_test": "no"}, "smoke_test must be true or false"),
        ({"leave_out_images_whose_box_was_cut": 0}, "must be true or false"),
        ({"class_names": ["Normal", "Normal", "Severe"]}, "class_names"),
        ({"classes_of_experiment_1": ["Normal", "Mild"]}, "classes_of_experiment_1"),
        ({"classes_of_experiment_4": []}, "classes_of_experiment_4"),
        ({"alpha": 0}, "alpha"),
        ({"calibration_share": 1.0}, "calibration_share"),
        ({"number_of_splits": 0}, "number_of_splits"),
        ({"number_of_resamplings_of_women": 2.5}, "number_of_resamplings_of_women"),
        ({"monte_carlo_passes": True}, "monte_carlo_passes"),
        ({"analysis_seed": -1}, "analysis_seed"),
        ({"tested_statistic_of_the_central_claim": "share_of_sets_of_one"}, "tested_statistic_of_the_central_claim"),
        ({"models": []}, "at least one architecture"),
        ({"models": [{"architecture": "resnet50", "supervised": None, "dino": None}]}, "names no run"),
        ({"models": [{"architecture": "resnet50", "supervised": "a"}]}, "exactly the keys"),
        ({"models": [{"architecture": "resnet50", "supervised": "a", "dino": "a"}]}, "named twice"),
        ({"models": [{"architecture": "resnet50", "supervised": "a", "dino": None},
                     {"architecture": "resnet50", "supervised": "b", "dino": None}]}, "named twice"),
    ]
    for changes, message in refused:
        with pytest.raises(ValueError, match=message):
            load_analysis_config(config_file(changes))


def test_the_configs_of_the_repo_are_valid_and_differ_only_where_they_should(repo_root):
    supervised = load_analysis_config(repo_root / "configs" / "stage4_six_experiments_supervised_seed0.json")
    all_six = load_analysis_config(repo_root / "configs" / "stage4_six_experiments_seed0.json")
    smoke = load_analysis_config(repo_root / "configs" / "stage4_smoke_test_val.json")

    def differing_keys(first, second):
        return sorted(key for key in CONFIG_KEYS if first[key] != second[key])

    assert differing_keys(supervised, all_six) == ["models", "output_folder"]
    assert differing_keys(supervised, smoke) == [
        "number_of_resamplings_of_women", "number_of_splits", "output_folder", "partition", "predictions_folder", "smoke_test"]

    # the analysis plan's settings (sections 8 and 9)
    for config in [supervised, all_six]:
        assert config["partition"] == "test2" and config["smoke_test"] is False
        assert config["class_names"] == ["Normal", "Indeterminate", "Severe"]
        assert config["monte_carlo_passes"] == 50
        assert (config["alpha"], config["calibration_share"]) == (0.1, 0.2)
        assert (config["number_of_splits"], config["number_of_resamplings_of_women"]) == (100, 10000)
        assert config["leave_out_images_whose_box_was_cut"] is False
        assert [model["architecture"] for model in config["models"]] == ["resnet50", "densenet121", "efficientnet_v2_s"]
        assert planned_family_sizes(config) == {"E1": 6, "E2": 18, "E4": 24, "E6": 9, "claim": 3}
    assert all(model["dino"] is None for model in supervised["models"])
    assert [model["dino"] for model in all_six["models"]] == ["resnet50_dino_seed0", "densenet121_dino_seed0", "efficientnet_v2_s_dino_seed0"]
    assert smoke["partition"] == "val" and smoke["smoke_test"] is True
