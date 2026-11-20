"""
Tests of the reviewers' additions (stage4/reviewer_additions.py) on made-up prediction folders.

The made-up study is the one of tests/test_stage4_six_experiments.py: 150 women and five made-up
models. It is analysed by the real analysis of the six experiments, and the additions are then
pointed at that analysis, as they are on the server.

What is tested:
  * the reported values equal values computed here again in the plainest way, image by image,
    without weights and without the table by set;
  * one resampling of the women equals the same computation on a study in which every image is
    listed as often as its woman was drawn;
  * where the additions and the six experiments hold the same number under two names, the two
    files agree, intervals included: the additions stand on the same splits and the same draws;
  * the additions refuse an analysis whose prediction files, images or splits are not theirs;
  * report_of_everything.txt is the report of the six experiments, byte for byte, and then the additions;
  * nothing that leaves the server names a woman or an image.
"""

import contextlib
import io
import json
import os
import shutil

import numpy as np
import pytest

from common.run_records import sha256_of_file
from made_up_predictions import (
    NUMBER_OF_PASSES,
    made_up_analysis_config,
    made_up_images,
    made_up_passes,
    write_made_up_prediction_folder,
)
from stage4.conformal import scores_of_every_class
from stage4.reviewer_additions import (
    ADDITIONS_FILE_COLUMNS,
    CONFIG_KEYS,
    LINE_BETWEEN_THE_TWO_REPORTS,
    additions_of_every_draw,
    load_additions_config,
    names_of_the_additions,
    run_additions,
)
from stage4.resampling import draw_weights_of_women
from stage4.six_experiments import lay_models_side_by_side, predicted_classes, prepare_splits, read_predictions_of_one_model
from stage4.splits import PURPOSE_RESAMPLING_OF_WOMEN, random_numbers_for
from test_stage4_six_experiments import (
    MODELS,
    NUMBER_OF_DRAWS,
    NUMBER_OF_SPLITS,
    SHARPNESS,
    analyse_quietly,
    average_of_what_exists,
    calibration_women_of_each_split,
    mean_or_nothing,
    plain_sets_of_one_split,
    predictions_of,
    read_csv_rows,
    write_the_made_up_models,
)

CLASS_NAMES = ["Normal", "Indeterminate", "Severe"]
NAMED_CLASSES = {"class_between_the_two_others": "Indeterminate", "class_not_to_miss": "Severe", "class_that_needs_no_review": "Normal"}
LABELS_OF_THE_NAMED_CLASSES = {"class_between_the_two_others": 1, "class_not_to_miss": 2, "class_that_needs_no_review": 0}
VERSIONS = ["marginal", "class_conditional"]


def additions_config(six_experiments_folder, output_folder):
    return dict(NAMED_CLASSES, six_experiments_folder=six_experiments_folder, output_folder=output_folder)


def add_quietly(config):
    """Run the real additions. Returns (their record, what was printed)."""
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        record = run_additions(config, "made-up commit of the additions")
    return record, printed.getvalue()


@pytest.fixture(scope="module")
def made_up(tmp_path_factory):
    """The made-up study, analysed once by the six experiments, and the additions made for that analysis."""
    folder = str(tmp_path_factory.mktemp("stage4_additions"))
    predictions_folder = os.path.join(folder, "predictions")
    rows = made_up_images(150, seed=1)
    write_the_made_up_models(predictions_folder, rows)
    analysis_folder = os.path.join(folder, "analysis")
    analysis_config = made_up_analysis_config(predictions_folder, analysis_folder, MODELS, NUMBER_OF_SPLITS, NUMBER_OF_DRAWS)
    analysis_record, _printed = analyse_quietly(analysis_config)
    config = additions_config(analysis_folder, os.path.join(folder, "additions"))
    record, printed = add_quietly(config)
    output_folder = config["output_folder"]
    return {
        "folder": folder, "predictions_folder": predictions_folder, "rows": rows,
        "analysis_folder": analysis_folder, "analysis_config": analysis_config, "analysis_record": analysis_record,
        "numbers_of_the_six_experiments": read_csv_rows(os.path.join(analysis_folder, "numbers.csv")),
        "config": config, "record": record, "printed": printed, "output_folder": output_folder,
        "additions": read_csv_rows(os.path.join(output_folder, "additions.csv")),
        "splits": read_csv_rows(os.path.join(output_folder, "splits.csv")),
        "report": open(os.path.join(output_folder, "additions_report.txt")).read(),
    }


def addition(made_up, run_name, version, statistic, predicted="", true="", set_name=""):
    """One row of additions.csv, found by what it is."""
    found = [row for row in made_up["additions"]
             if (row["run_name"], row["conformal_version"], row["statistic"]) == (run_name, version, statistic)
             and (row["predicted_class"], row["true_class"], row["set"]) == (predicted, true, set_name)]
    assert len(found) == 1, (run_name, version, statistic, predicted, true, set_name, len(found))
    return found[0]


def value_of(made_up, *name, **parts):
    return float(addition(made_up, *name, **parts)["value"])


def same(first, second):
    return (np.isnan(first) and np.isnan(second)) or first == pytest.approx(second, abs=1e-12)


# --------------------------------------------------------------------------- the same values, computed in the plainest way

def plain_additions_from_the_sets(images, calibration_women_of_splits, version):
    """Items 3 to 6, split by split and then averaged, in the plainest way.

    `images` is a list of prediction rows; an image listed twice counts twice. For every evaluation
    image of a split there is (predicted class, true class, the classes in its set, in rising order).
    """
    of_each_split = {}

    def note(name, value):
        of_each_split.setdefault(name, []).append(value)

    for calibration_women in calibration_women_of_splits:
        evaluated = plain_sets_of_one_split(images, calibration_women, version)
        note("coverage", mean_or_nothing([true in in_the_set for predicted, true, in_the_set in evaluated]))
        for label in range(3):
            truly = [(predicted, true, in_the_set) for predicted, true, in_the_set in evaluated if true == label]
            note(f"coverage_truly_{label}", mean_or_nothing([true in in_the_set for predicted, true, in_the_set in truly]))
            note(f"mean_length_truly_{label}", mean_or_nothing([len(in_the_set) for predicted, true, in_the_set in truly if len(in_the_set) > 0]))
            note(f"share_of_truly_{label}_with_normal_indeterminate",
                 mean_or_nothing([in_the_set == [0, 1] for predicted, true, in_the_set in truly]))
        note("images_with_normal_severe", sum(1 for predicted, true, in_the_set in evaluated if in_the_set == [0, 2]))
        note("share_with_normal_severe", mean_or_nothing([in_the_set == [0, 2] for predicted, true, in_the_set in evaluated]))
        note("share_with_every_class", mean_or_nothing([in_the_set == [0, 1, 2] for predicted, true, in_the_set in evaluated]))
        note("images_truly_severe_with_an_empty_set", sum(1 for predicted, true, in_the_set in evaluated if true == 2 and in_the_set == []))
        note("two_or_three_with_indeterminate",
             mean_or_nothing([1 in in_the_set for predicted, true, in_the_set in evaluated if len(in_the_set) >= 2]))

        # the review rule
        accepted = [(predicted, true, in_the_set) for predicted, true, in_the_set in evaluated if len(in_the_set) == 1]
        reviewed = [(predicted, true, in_the_set) for predicted, true, in_the_set in evaluated if len(in_the_set) != 1]
        wrong = [(predicted, true, in_the_set) for predicted, true, in_the_set in evaluated if predicted != true]
        right = [(predicted, true, in_the_set) for predicted, true, in_the_set in evaluated if predicted == true]
        severe = [(predicted, true, in_the_set) for predicted, true, in_the_set in evaluated if true == 2]
        note("share_sent_to_review", len(reviewed) / len(evaluated))
        note("accuracy_without_the_rule", len(right) / len(evaluated))
        note("accuracy_among_accepted", mean_or_nothing([predicted == true for predicted, true, in_the_set in accepted]))
        note("reviewed_misclassified", mean_or_nothing([predicted != true for predicted, true, in_the_set in reviewed]))
        note("reviewed_truly_indeterminate", mean_or_nothing([true == 1 for predicted, true, in_the_set in reviewed]))
        note("reviewed_warranted", mean_or_nothing([predicted != true or true != 0 for predicted, true, in_the_set in reviewed]))
        note("misclassified_sent_to_review", mean_or_nothing([len(in_the_set) != 1 for predicted, true, in_the_set in wrong]))
        note("correct_accepted", mean_or_nothing([len(in_the_set) == 1 for predicted, true, in_the_set in right]))
        note("severe_accepted_as_severe", mean_or_nothing([len(in_the_set) == 1 and predicted == 2 for predicted, true, in_the_set in severe]))
        note("severe_sent_to_review", mean_or_nothing([len(in_the_set) != 1 for predicted, true, in_the_set in severe]))
        note("severe_accepted_as_another", mean_or_nothing([len(in_the_set) == 1 and predicted != 2 for predicted, true, in_the_set in severe]))
        note("sets_of_one_without_the_predicted_class", mean_or_nothing([in_the_set != [predicted] for predicted, true, in_the_set in accepted]))
    return {name: average_of_what_exists(values) for name, values in of_each_split.items()}


# Which number of the additions each plain number above is: (statistic, predicted class, true class, set).
NAME_OF_EACH_PLAIN_NUMBER = {
    "coverage": ("coverage", None, None, None),
    "coverage_truly_0": ("coverage_by_true", None, 0, None),
    "coverage_truly_1": ("coverage_by_true", None, 1, None),
    "coverage_truly_2": ("coverage_by_true", None, 2, None),
    "mean_length_truly_0": ("mean_length_of_nonempty_sets_by_true", None, 0, None),
    "mean_length_truly_1": ("mean_length_of_nonempty_sets_by_true", None, 1, None),
    "mean_length_truly_2": ("mean_length_of_nonempty_sets_by_true", None, 2, None),
    "share_of_truly_0_with_normal_indeterminate": ("share_of_set_within_true", None, 0, 3),
    "share_of_truly_1_with_normal_indeterminate": ("share_of_set_within_true", None, 1, 3),
    "share_of_truly_2_with_normal_indeterminate": ("share_of_set_within_true", None, 2, 3),
    "images_with_normal_severe": ("count_by_set", None, None, 5),
    "share_with_normal_severe": ("share_of_sets_with_every_class_but_the_middle_one", None, None, None),
    "share_with_every_class": ("share_by_set", None, None, 7),
    "images_truly_severe_with_an_empty_set": ("count_by_true_and_set", None, 2, 0),
    "two_or_three_with_indeterminate": ("share_of_sets_of_two_or_three_with_the_middle_class", None, None, None),
    "share_sent_to_review": ("share_sent_to_review", None, None, None),
    "accuracy_without_the_rule": ("accuracy_without_the_rule", None, None, None),
    "accuracy_among_accepted": ("accuracy_among_accepted", None, None, None),
    "reviewed_misclassified": ("share_of_reviewed_that_are_misclassified", None, None, None),
    "reviewed_truly_indeterminate": ("share_of_reviewed_by_true", None, 1, None),
    "reviewed_warranted": ("share_of_reviewed_that_warranted_review", None, None, None),
    "misclassified_sent_to_review": ("share_of_misclassified_sent_to_review", None, None, None),
    "correct_accepted": ("share_of_correct_accepted", None, None, None),
    "severe_accepted_as_severe": ("of_the_class_not_to_miss_accepted_as_it", None, None, None),
    "severe_sent_to_review": ("of_the_class_not_to_miss_sent_to_review", None, None, None),
    "severe_accepted_as_another": ("of_the_class_not_to_miss_accepted_as_another", None, None, None),
    "sets_of_one_without_the_predicted_class": ("share_of_sets_of_one_without_the_predicted_class", None, None, None),
}
NAME_OF_EACH_SET = ["{}", "{Normal}", "{Indeterminate}", "{Normal, Indeterminate}",
                    "{Severe}", "{Normal, Severe}", "{Indeterminate, Severe}", "{Normal, Indeterminate, Severe}"]


def plain_numbers_of_all_images(images):
    """Item 7 in the plainest way: from the predicted class of every image, with yes-or-no answers."""
    predicted = [max(range(3), key=lambda label: image["mc_mean"][label]) for image in images]
    true = [image["label"] for image in images]
    numbers = {("accuracy", None, None, None): mean_or_nothing([p == t for p, t in zip(predicted, true)])}
    for first in range(3):
        for second in range(3):
            numbers[("count_by_predicted_and_true", first, second, None)] = sum(1 for p, t in zip(predicted, true) if (p, t) == (first, second))
    for label in range(3):
        numbers[("sensitivity", None, label, None)] = mean_or_nothing([p == label for p, t in zip(predicted, true) if t == label])
        numbers[("specificity", None, label, None)] = mean_or_nothing([p != label for p, t in zip(predicted, true) if t != label])
        numbers[("positive_predictive_value", None, label, None)] = mean_or_nothing([t == label for p, t in zip(predicted, true) if p == label])
        numbers[("negative_predictive_value", None, label, None)] = mean_or_nothing([t != label for p, t in zip(predicted, true) if p != label])
    return numbers


def row_of_the_file(made_up, run_name, version, name):
    statistic, predicted, true, set_code = name
    return addition(made_up, run_name, version, statistic,
                    "" if predicted is None else CLASS_NAMES[predicted], "" if true is None else CLASS_NAMES[true],
                    "" if set_code is None else NAME_OF_EACH_SET[set_code])


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("run_name", ["resnet50_supervised_seed0", "resnet50_dino_seed0", "efficientnet_v2_s_supervised_seed0"])
def test_items_3_to_6_equal_the_plainest_computation(made_up, run_name, version):
    images = list(predictions_of(made_up, run_name).values())
    plain = plain_additions_from_the_sets(images, calibration_women_of_each_split(made_up), version)
    assert set(plain.keys()) == set(NAME_OF_EACH_PLAIN_NUMBER.keys())
    for plain_name, name in NAME_OF_EACH_PLAIN_NUMBER.items():
        reported = float(row_of_the_file(made_up, run_name, version, name)["value"])
        assert same(reported, plain[plain_name]), (plain_name, reported, plain[plain_name])


@pytest.mark.parametrize("run_name", list(SHARPNESS.keys()))
def test_item_7_equals_the_plainest_computation_on_all_images(made_up, run_name):
    images = list(predictions_of(made_up, run_name).values())
    plain = plain_numbers_of_all_images(images)
    assert len(plain) == 22
    for name, expected in plain.items():
        assert same(float(row_of_the_file(made_up, run_name, "none", name)["value"]), expected), name


def test_the_made_up_study_exercises_what_it_should(made_up):
    """The tests above mean little if, say, no set were ever empty or every Severe image were sent to review."""
    def summed_over_the_models(version, statistic, **parts):
        return sum(value_of(made_up, run_name, version, statistic, **parts) for run_name in SHARPNESS)

    for version in VERSIONS:
        assert summed_over_the_models(version, "count_by_set", set_name="{}") > 0
        assert summed_over_the_models(version, "count_by_set", set_name="{Normal, Severe}") > 0
        assert summed_over_the_models(version, "count_by_set", set_name="{Normal, Indeterminate, Severe}") > 0
        assert summed_over_the_models(version, "of_the_class_not_to_miss_accepted_as_another") > 0
    assert summed_over_the_models("marginal", "share_of_sets_of_one_without_the_predicted_class") == 0
    assert summed_over_the_models("class_conditional", "share_of_sets_of_one_without_the_predicted_class") > 0


# --------------------------------------------------------------------------- one resampling of the women

@pytest.fixture(scope="module")
def every_draw(made_up):
    """Read and prepare the made-up models with the analysis's own functions, and make every draw of the additions."""
    analysis_config = made_up["analysis_config"]
    rows_of_each_model = {}
    for run_name in SHARPNESS:
        architecture, arm = run_name.rsplit("_", 2)[0], run_name.rsplit("_", 2)[1]
        rows_of_each_model[run_name], _about = read_predictions_of_one_model(
            os.path.join(made_up["predictions_folder"], run_name),
            {"run_name": run_name, "architecture": architecture, "arm": arm}, "test2", 3, NUMBER_OF_PASSES, smoke_test=False)
    images = lay_models_side_by_side(rows_of_each_model)
    prepared_models = {}
    for run_name in SHARPNESS:
        predicted, _ties = predicted_classes(images["probabilities"][run_name])
        prepared_models[run_name] = {"scores": scores_of_every_class(images["probabilities"][run_name]), "predicted": predicted}
    _strata, _splits, calibration_images, evaluation_images = prepare_splits(images["women"], images["labels"], analysis_config)
    return additions_of_every_draw(prepared_models, images["labels"], images["women"], calibration_images, evaluation_images,
                                   analysis_config, LABELS_OF_THE_NAMED_CLASSES, report_progress=lambda done, in_all, seconds: None)


def test_a_draw_equals_the_plainest_computation_on_the_women_it_drew(made_up, every_draw):
    """Draw number 3: every image is listed as often as its woman was drawn, and the plain computations are run on that list."""
    women_in_order = sorted({row["woman"] for row in made_up["rows"]})
    weights = draw_weights_of_women(len(women_in_order), random_numbers_for(0, PURPOSE_RESAMPLING_OF_WOMEN, 3))
    times_drawn = dict(zip(women_in_order, weights))
    assert sum(times_drawn.values()) == len(women_in_order) and max(times_drawn.values()) >= 2

    for run_name in ["resnet50_supervised_seed0", "densenet121_dino_seed0"]:
        listed = []
        for image in predictions_of(made_up, run_name).values():
            listed += [image] * int(times_drawn[image["woman"]])
        for version in VERSIONS:
            plain = plain_additions_from_the_sets(listed, calibration_women_of_each_split(made_up), version)
            of_the_draw = dict(zip(names_of_the_additions(version, 3), every_draw[(run_name, version)][3]))
            for plain_name, name in NAME_OF_EACH_PLAIN_NUMBER.items():
                assert same(of_the_draw[name], plain[plain_name]), (run_name, version, plain_name)
        of_the_draw = dict(zip(names_of_the_additions("none", 3), every_draw[(run_name, "none")][3]))
        for name, expected in plain_numbers_of_all_images(listed).items():
            assert same(of_the_draw[name], expected), (run_name, name)


def test_intervals_are_the_percentiles_of_the_draws_of_the_same_number(made_up, every_draw):
    for run_name, version, name in [
        ("resnet50_dino_seed0", "marginal", ("coverage_by_true", None, 2, None)),
        ("densenet121_supervised_seed0", "class_conditional", ("share_by_set", None, None, 5)),
        ("efficientnet_v2_s_supervised_seed0", "marginal", ("of_the_class_not_to_miss_sent_to_review", None, None, None)),
        ("resnet50_supervised_seed0", "none", ("positive_predictive_value", None, 2, None)),
    ]:
        values_of_the_draws = every_draw[(run_name, version)][:, names_of_the_additions(version, 3).index(name)]
        row = row_of_the_file(made_up, run_name, version, name)
        low, high = np.percentile(values_of_the_draws[~np.isnan(values_of_the_draws)], [2.5, 97.5])
        assert float(row["interval_low"]) == pytest.approx(low, abs=1e-12)
        assert float(row["interval_high"]) == pytest.approx(high, abs=1e-12)
        assert int(row["draws_in_which_it_existed"]) == int((~np.isnan(values_of_the_draws)).sum())
        assert float(row["interval_low"]) <= float(row["value"]) + 0.2 and float(row["interval_low"]) <= float(row["interval_high"])


# --------------------------------------------------------------------------- the additions against the six experiments

def number_of_the_six_experiments(made_up, run_name, version, statistic, predicted="", length=""):
    found = [row for row in made_up["numbers_of_the_six_experiments"]
             if (row["run_name"], row["conformal_version"], row["statistic"]) == (run_name, version, statistic)
             and (row["predicted_class"], row["true_class"], row["set_length"]) == (predicted, "", str(length))]
    assert len(found) == 1
    return found[0]


@pytest.mark.parametrize("version", VERSIONS)
def test_a_number_both_files_hold_is_the_same_in_both_with_its_interval(made_up, version):
    """Four numbers of the review rule and the share of empty sets are in numbers.csv under another name.
    Value and interval must agree: the additions stand on the splits and the draws of the six experiments."""
    same_number_under_two_names = [
        ("accuracy_among_accepted", {}, "accuracy_among_sets_of_one"),
        ("share_of_misclassified_sent_to_review", {}, "share_of_wrong_without_a_set_of_one"),
        ("share_of_correct_accepted", {}, "share_of_right_with_a_set_of_one"),
        ("share_by_set", {"set_name": "{}"}, "share_of_empty_sets"),
    ]
    for run_name in SHARPNESS:
        for statistic_here, parts, statistic_there in same_number_under_two_names:
            here = addition(made_up, run_name, version, statistic_here, **parts)
            there = number_of_the_six_experiments(made_up, run_name, version, statistic_there)
            for column in ["value", "interval_low", "interval_high"]:
                assert same(float(here[column]), float(there[column])), (run_name, statistic_here, column)
            assert here["draws_in_which_it_existed"] == there["draws_in_which_it_existed"]
        sent_to_review = addition(made_up, run_name, version, "share_sent_to_review")
        sets_of_one = number_of_the_six_experiments(made_up, run_name, version, "share_of_sets_of_one")
        assert float(sent_to_review["value"]) == pytest.approx(1 - float(sets_of_one["value"]), abs=1e-12)
        assert float(sent_to_review["interval_low"]) == pytest.approx(1 - float(sets_of_one["interval_high"]), abs=1e-12)
        assert float(sent_to_review["interval_high"]) == pytest.approx(1 - float(sets_of_one["interval_low"]), abs=1e-12)


@pytest.mark.parametrize("version", VERSIONS)
def test_the_sets_of_each_length_add_up_to_the_counts_of_experiment_5(made_up, version):
    length_of = dict(zip(NAME_OF_EACH_SET, [0, 1, 1, 2, 1, 2, 2, 3]))
    for run_name in SHARPNESS:
        for length in range(4):
            here = sum(value_of(made_up, run_name, version, "count_by_set", set_name=set_name)
                       for set_name in NAME_OF_EACH_SET if length_of[set_name] == length)
            there = sum(float(number_of_the_six_experiments(made_up, run_name, version, "count_by_predicted_and_length",
                                                            predicted=name, length=length)["value"]) for name in CLASS_NAMES)
            assert here == pytest.approx(there, abs=1e-9)


@pytest.mark.parametrize("version", VERSIONS)
def test_shares_that_must_add_up_to_one_do(made_up, version):
    for run_name in SHARPNESS:
        assert sum(value_of(made_up, run_name, version, "share_by_set", set_name=set_name) for set_name in NAME_OF_EACH_SET) == pytest.approx(1)
        assert sum(value_of(made_up, run_name, version, "share_of_reviewed_by_true", true=name) for name in CLASS_NAMES) == pytest.approx(1)
        assert sum(value_of(made_up, run_name, version, statistic) for statistic in [
            "of_the_class_not_to_miss_accepted_as_it", "of_the_class_not_to_miss_sent_to_review",
            "of_the_class_not_to_miss_accepted_as_another"]) == pytest.approx(1)
        for name in CLASS_NAMES:
            within_true = sum(value_of(made_up, run_name, version, "share_of_set_within_true", true=name, set_name=set_name)
                              for set_name in NAME_OF_EACH_SET)
            assert within_true == pytest.approx(1)


# --------------------------------------------------------------------------- the files

def test_the_additions_file_has_every_number_of_every_model_once(made_up):
    assert len(made_up["additions"]) == 5 * (22 + 90 + 90)             # five models: item 7, and 90 numbers for each conformal version
    assert made_up["record"]["numbers_written"] == 1010
    assert list(made_up["additions"][0].keys()) == ADDITIONS_FILE_COLUMNS
    keys = [(row["run_name"], row["conformal_version"], row["statistic"], row["predicted_class"], row["true_class"], row["set"])
            for row in made_up["additions"]]
    assert len(set(keys)) == len(keys)
    for row in made_up["additions"]:
        if row["conformal_version"] != "none":
            assert 0 <= int(row["splits_in_which_it_existed"]) <= NUMBER_OF_SPLITS
        assert 0 <= int(row["draws_in_which_it_existed"]) <= NUMBER_OF_DRAWS


def test_the_record_says_what_the_additions_belong_to_and_what_was_checked(made_up):
    record = made_up["record"]
    assert record["git_commit"] == "made-up commit of the additions"
    assert record["six_experiments"]["folder"] == os.path.abspath(made_up["analysis_folder"])
    assert record["six_experiments"]["git_commit"] == "made-up commit"
    assert record["six_experiments"]["report_sha256"] == sha256_of_file(os.path.join(made_up["analysis_folder"], "report.txt"))
    assert record["six_experiments"]["analysis_record_sha256"] == sha256_of_file(os.path.join(made_up["analysis_folder"], "analysis_record.json"))
    assert record["split_file_sha256"] == made_up["analysis_record"]["split_file_sha256"]
    assert record["split_file_sha256"] == sha256_of_file(os.path.join(made_up["output_folder"], "splits.csv"))
    assert record["as_analysed"] == made_up["analysis_record"]["as_analysed"]
    assert [model["prediction_file_sha256"] for model in record["models"]] == [
        model["prediction_file_sha256"] for model in made_up["analysis_record"]["models"]]
    assert record["resampling"]["draws"] == NUMBER_OF_DRAWS and record["number_of_splits"] == NUMBER_OF_SPLITS
    assert len(record["checked_against_the_six_experiments"]) == 3
    assert (record["class_between_the_two_others"], record["class_not_to_miss"], record["class_that_needs_no_review"]) == (
        "Indeterminate", "Severe", "Normal")
    effective = json.load(open(os.path.join(made_up["output_folder"], "effective_config.json")))
    assert effective["config"] == made_up["config"]
    assert effective["settings_taken_from_the_six_experiments"] == made_up["analysis_config"]
    for name in ["environment.json", "pip_freeze.txt", "run_start.json", "additions_record.json", "additions_report.txt",
                 "report_of_everything.txt"]:
        assert os.path.isfile(os.path.join(made_up["output_folder"], name))


def test_the_report_of_everything_is_the_report_of_the_six_experiments_and_then_the_additions(made_up):
    everything = open(os.path.join(made_up["output_folder"], "report_of_everything.txt"), "rb").read()
    of_the_six = open(os.path.join(made_up["analysis_folder"], "report.txt"), "rb").read()
    of_the_additions = open(os.path.join(made_up["output_folder"], "additions_report.txt"), "rb").read()
    assert everything.startswith(of_the_six)                             # byte for byte
    assert everything.endswith(of_the_additions)
    between = everything[len(of_the_six):len(everything) - len(of_the_additions)].decode()
    assert between.strip().split("\n") == [LINE_BETWEEN_THE_TWO_REPORTS, LINE_BETWEEN_THE_TWO_REPORTS]
    assert everything.decode().index("THE PAPER'S SIX EXPERIMENTS, REDONE") < everything.decode().index("THE REVIEWERS' ADDITIONS")


def test_the_report_shows_the_numbers_of_the_file(made_up):
    report = made_up["report"]
    assert "SMOKE TEST" not in report

    def cell(row):
        return f"{float(row['value']):.3f} [{float(row['interval_low']):.3f}, {float(row['interval_high']):.3f}]"

    assert cell(addition(made_up, "resnet50_dino_seed0", "marginal", "coverage_by_true", true="Severe")) in report
    assert cell(addition(made_up, "densenet121_supervised_seed0", "class_conditional", "share_by_set", set_name="{Normal, Severe}")) in report
    assert cell(addition(made_up, "efficientnet_v2_s_supervised_seed0", "marginal", "share_of_reviewed_that_warranted_review")) in report
    assert cell(addition(made_up, "resnet50_supervised_seed0", "none", "negative_predictive_value", true="Indeterminate")) in report
    for expected in ["THE REVIEWERS' ADDITIONS", "Item 3. Coverage", "Nominal: 0.90", "Item 4. Every possible set",
                     "Item 5. The class between the two others (Indeterminate)", "Item 6. A review rule by set length",
                     "Item 7. Each class against the two others", "CONFORMAL VERSION: marginal", "CONFORMAL VERSION: class_conditional",
                     "WITHOUT PREDICTION SETS", "NOTHING HERE IS TESTED", "share of all images whose set is {Normal, Severe}",
                     "share predicted wrongly or truly not Normal", "accepted as Severe", "{Normal, Indeterminate, Severe}",
                     f"Splits: {NUMBER_OF_SPLITS}. Resamplings of the women: {NUMBER_OF_DRAWS}."]:
        assert expected in report, expected
    assert report.index("Item 3.") < report.index("Item 4.") < report.index("Item 5.") < report.index("Item 6.") < report.index("Item 7.")
    assert report.count("Item 6. A review rule") == 2 and report.count("Item 7.") == 1


def test_a_coverage_whose_interval_lies_on_one_side_of_the_nominal_one_is_marked(made_up):
    """Every coverage cell of the report carries "below" or "above" exactly when its interval does not hold 0.90."""
    lines = made_up["report"].split("\n")
    checked = 0
    for version in VERSIONS:
        for run_name in SHARPNESS:
            for parts in [{}] + [{"true": name} for name in CLASS_NAMES]:
                row = addition(made_up, run_name, version, "coverage" if parts == {} else "coverage_by_true", **parts)
                cell = f"{float(row['value']):.3f} [{float(row['interval_low']):.3f}, {float(row['interval_high']):.3f}]"
                expected = cell + (" below" if float(row["interval_high"]) < 0.9 else " above" if float(row["interval_low"]) > 0.9 else "")
                with_this_cell = [line for line in lines if cell in line]
                assert len(with_this_cell) >= 1
                assert any((expected + "   ") in (line + "   ") for line in with_this_cell), expected
                checked += 1
    assert checked == 2 * 5 * 4
    assert " below" in made_up["report"] or " above" in made_up["report"]


def test_nothing_but_the_split_file_names_a_woman_or_an_image(made_up):
    for name in sorted(os.listdir(made_up["output_folder"])):
        content = open(os.path.join(made_up["output_folder"], name)).read()
        if name == "splits.csv":
            assert "MADE_UP" in content
        else:
            assert "MADE_UP" not in content, name
    assert "MADE_UP" not in made_up["printed"]


def test_what_is_printed_is_counts_and_times_and_no_number_of_the_report(made_up):
    known_beginnings = ["Read the predictions of 5 models: partition test2, ",
                        "The prediction files, the images and the splits are those of the six experiments.",
                        "  resampling of the women: ", "Wrote 1010 numbers to ", "Additions finished in "]
    lines = [line for line in made_up["printed"].split("\n") if line != ""]
    assert len(lines) >= 5
    for line in lines:
        assert any(line.startswith(beginning) for beginning in known_beginnings), line


def test_the_additions_run_again_give_the_same_numbers(made_up, tmp_path):
    again = additions_config(made_up["analysis_folder"], str(tmp_path / "additions"))
    add_quietly(again)
    for name in ["additions.csv", "splits.csv"]:
        assert open(os.path.join(made_up["output_folder"], name)).read() == open(tmp_path / "additions" / name).read(), name
    first = [line for line in made_up["report"].split("\n") if "Finished" not in line]
    second = [line for line in open(tmp_path / "additions" / "additions_report.txt").read().split("\n") if "Finished" not in line]
    assert first == second


def test_the_analysis_is_left_as_it_was(made_up):
    """The additions read the folder of the six experiments and write nothing into it."""
    assert sorted(os.listdir(made_up["analysis_folder"])) == sorted([
        "analysis_record.json", "comparisons.csv", "effective_config.json", "environment.json", "numbers.csv", "pip_freeze.txt",
        "report.txt", "run_start.json", "splits.csv", "thresholds.csv"])
    assert made_up["record"]["six_experiments"]["analysis_record_sha256"] == sha256_of_file(
        os.path.join(made_up["analysis_folder"], "analysis_record.json"))


# --------------------------------------------------------------------------- what the additions refuse

def a_small_analysis(folder, leave_out_cut_boxes=False, smoke_test=False):
    """Two made-up models of 60 women, analysed by the six experiments. Returns (predictions folder, rows, analysis folder)."""
    rows = made_up_images(60, seed=2)
    predictions_folder = os.path.join(folder, "predictions")
    maximum = 16 if smoke_test else None
    write_made_up_prediction_folder(predictions_folder, "resnet50_supervised_seed0", "resnet50", "supervised", rows,
                                    made_up_passes(rows, seed=3, sharpness=1.0), order_seed=1, maximum_number_of_images_per_class=maximum)
    write_made_up_prediction_folder(predictions_folder, "resnet50_dino_seed0", "resnet50", "dino", rows,
                                    made_up_passes(rows, seed=4, sharpness=2.0), order_seed=2, maximum_number_of_images_per_class=maximum)
    models = [{"architecture": "resnet50", "supervised": "resnet50_supervised_seed0", "dino": "resnet50_dino_seed0"}]
    analysis_folder = os.path.join(folder, "analysis")
    config = made_up_analysis_config(predictions_folder, analysis_folder, models, 4, 20)
    config = dict(config, leave_out_images_whose_box_was_cut=leave_out_cut_boxes, smoke_test=smoke_test)
    analyse_quietly(config)
    return predictions_folder, rows, analysis_folder


def change_the_analysis_record(analysis_folder, change):
    path = os.path.join(analysis_folder, "analysis_record.json")
    record = json.load(open(path))
    change(record)
    with open(path, "w") as record_file:
        json.dump(record, record_file)


def test_a_prediction_file_that_is_not_the_one_of_the_analysis_is_refused(tmp_path):
    predictions_folder, rows, analysis_folder = a_small_analysis(str(tmp_path))
    # the same model predicted again, differently: a valid prediction folder, but not the one that was analysed
    shutil.rmtree(os.path.join(predictions_folder, "resnet50_dino_seed0"))
    write_made_up_prediction_folder(predictions_folder, "resnet50_dino_seed0", "resnet50", "dino", rows,
                                    made_up_passes(rows, seed=99, sharpness=2.0), order_seed=2)
    with pytest.raises(ValueError, match="resnet50_dino_seed0 is not the one the six experiments were made from"):
        add_quietly(additions_config(analysis_folder, str(tmp_path / "additions")))
    assert not os.path.exists(tmp_path / "additions")                      # refused before anything was written


def test_other_models_than_those_of_the_analysis_are_refused(tmp_path):
    _predictions_folder, _rows, analysis_folder = a_small_analysis(str(tmp_path))
    change_the_analysis_record(analysis_folder, lambda record: record["models"].pop())
    with pytest.raises(ValueError, match="the models read now are"):
        add_quietly(additions_config(analysis_folder, str(tmp_path / "additions")))
    assert not os.path.exists(tmp_path / "additions")


def test_other_images_than_those_of_the_analysis_are_refused(tmp_path):
    _predictions_folder, _rows, analysis_folder = a_small_analysis(str(tmp_path))

    def one_image_fewer(record):
        record["as_analysed"]["images"] -= 1

    change_the_analysis_record(analysis_folder, one_image_fewer)
    with pytest.raises(ValueError, match="the images analysed here are not those of the six experiments"):
        add_quietly(additions_config(analysis_folder, str(tmp_path / "additions")))
    assert not os.path.exists(tmp_path / "additions")


def test_other_splits_than_those_of_the_analysis_are_refused_before_anything_is_computed(tmp_path):
    _predictions_folder, _rows, analysis_folder = a_small_analysis(str(tmp_path))

    def another_split_file(record):
        record["split_file_sha256"] = "0" * 64

    change_the_analysis_record(analysis_folder, another_split_file)
    with pytest.raises(ValueError, match="the splits drawn here are not those of the six experiments"):
        add_quietly(additions_config(analysis_folder, str(tmp_path / "additions")))
    assert sorted(os.listdir(tmp_path / "additions")) == ["run_start.json", "splits.csv"]          # no number was written


def test_a_folder_that_is_not_a_finished_analysis_is_refused(tmp_path):
    _predictions_folder, _rows, analysis_folder = a_small_analysis(str(tmp_path))
    os.remove(os.path.join(analysis_folder, "report.txt"))
    with pytest.raises(FileNotFoundError, match="is not the folder of a finished analysis of the six experiments: it has no report.txt"):
        add_quietly(additions_config(analysis_folder, str(tmp_path / "additions")))
    assert not os.path.exists(tmp_path / "additions")


def test_an_output_folder_that_holds_files_is_refused(tmp_path):
    _predictions_folder, _rows, analysis_folder = a_small_analysis(str(tmp_path))
    config = additions_config(analysis_folder, str(tmp_path / "additions"))
    add_quietly(config)
    with pytest.raises(RuntimeError, match="already holds"):
        add_quietly(config)


def test_a_class_the_analysis_does_not_have_is_refused(tmp_path):
    _predictions_folder, _rows, analysis_folder = a_small_analysis(str(tmp_path))
    config = dict(additions_config(analysis_folder, str(tmp_path / "additions")), class_not_to_miss="Cancer")
    with pytest.raises(ValueError, match="class_not_to_miss: 'Cancer' is not one of the classes of the analysis"):
        add_quietly(config)
    assert not os.path.exists(tmp_path / "additions")


def write_config_file(tmp_path, config):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    return str(path)


def test_the_config_must_have_exactly_its_keys_and_three_different_classes(tmp_path):
    good = additions_config("some folder", "another folder")
    assert load_additions_config(write_config_file(tmp_path, good)) == good
    with pytest.raises(ValueError, match="missing keys \\['class_not_to_miss'\\]"):
        load_additions_config(write_config_file(tmp_path, {key: value for key, value in good.items() if key != "class_not_to_miss"}))
    with pytest.raises(ValueError, match="unexpected keys \\['alpha'\\]"):
        load_additions_config(write_config_file(tmp_path, dict(good, alpha=0.05)))
    with pytest.raises(ValueError, match="must name three different classes"):
        load_additions_config(write_config_file(tmp_path, dict(good, class_that_needs_no_review="Severe")))


# --------------------------------------------------------------------------- other analyses the additions can be pointed at

def test_additions_to_the_analysis_without_the_cut_boxes_leave_the_same_images_out(tmp_path):
    _predictions_folder, rows, analysis_folder = a_small_analysis(str(tmp_path), leave_out_cut_boxes=True)
    record, _printed = add_quietly(additions_config(analysis_folder, str(tmp_path / "additions")))
    cut = sum(row["box_was_cut"] for row in rows)
    assert cut > 0
    assert record["images_whose_box_was_cut_were_left_out"] is True
    assert record["as_analysed"]["images"] == len(rows) - cut and record["as_analysed"]["images_whose_box_was_cut"] == 0
    # item 7 counts every analysed image once
    additions = read_csv_rows(tmp_path / "additions" / "additions.csv")
    counted = sum(float(row["value"]) for row in additions
                  if row["run_name"] == "resnet50_dino_seed0" and row["statistic"] == "count_by_predicted_and_true")
    assert counted == len(rows) - cut


def test_additions_to_a_smoke_test_are_marked_as_a_smoke_test(tmp_path):
    _predictions_folder, _rows, analysis_folder = a_small_analysis(str(tmp_path), smoke_test=True)
    record, _printed = add_quietly(additions_config(analysis_folder, str(tmp_path / "additions")))
    assert record["smoke_test"] is True
    banner = "SMOKE TEST. This run only shows that the code runs. ITS NUMBERS MEAN NOTHING."
    assert banner in open(tmp_path / "additions" / "additions_report.txt").read()
    assert open(tmp_path / "additions" / "report_of_everything.txt").read().count(banner) == 2


# --------------------------------------------------------------------------- the configs in the repo

@pytest.mark.parametrize("name", ["seed0", "seed0_without_cut_boxes", "seed1", "seed2", "seed3", "seed4"])
def test_each_config_in_the_repo_points_at_the_analysis_of_the_same_name(repo_root, name):
    config = load_additions_config(repo_root / "configs" / f"stage4_reviewer_additions_{name}.json")
    assert sorted(config.keys()) == sorted(CONFIG_KEYS)
    six_experiments = json.load(open(repo_root / "configs" / f"stage4_six_experiments_{name}.json"))
    assert config["six_experiments_folder"] == six_experiments["output_folder"]
    assert config["output_folder"] == os.path.join(os.path.dirname(six_experiments["output_folder"]), f"reviewer_additions_{name}")
    assert {key: config[key] for key in NAMED_CLASSES} == NAMED_CLASSES
    assert set(NAMED_CLASSES.values()) == set(six_experiments["class_names"])
