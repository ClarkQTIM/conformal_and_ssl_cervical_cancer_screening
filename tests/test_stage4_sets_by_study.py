"""
Tests of coverage and mean set length within each study (stage4/sets_by_study.py; plan, amendment 8).

The made-up study is the one of tests/test_stage4_by_study.py (150 women in three interleaved
made-up studies, five made-up models), with one change: one woman is a fourth study of her own,
so that there are splits and draws in which a study has no evaluation image. The study is
analysed by the real analysis of the six experiments, and the script is then pointed at that
analysis and at the made-up table, as it is on the server.

What is tested:
  * eight images in two studies whose every number can be followed by hand, the expected numbers
    and the differences included;
  * the studies' differences from the expected numbers, weighted by their images, add up to zero,
    and the script's own check of that notices when they do not;
  * a study without an image in a split has no number there, and that split is left out of its average;
  * the tables by study, added up over the studies, are the tables the reviewers' additions count,
    with the same thresholds, and the numbers of all studies together are the additions' numbers;
  * the reported values equal values computed here again in the plainest way, image by image,
    and one resampling equals that computation on the women it drew;
  * the numbers of all studies together are, digit for digit, those in the additions' file,
    intervals included: the script stands on the same splits and the same draws;
  * Wilson's interval of a study's coverage is the one its value and its women give;
  * with ONE study that holds every image, the study's numbers are those of all studies and every
    difference is zero;
  * the script refuses another table, prediction files or splits that are not those of the
    analysis, and a folder that is not empty;
  * nothing but the split file names a woman or an image.
"""

import contextlib
import io
import json
import math
import os

import numpy as np
import pytest

import stage4.sets_by_study as sets_by_study
from common.run_records import sha256_of_file
from made_up_predictions import NUMBER_OF_PASSES, made_up_analysis_config
from stage4.by_study import image_names_in_the_order_of_the_analysis
from stage4.conformal import MARGINAL, scores_of_every_class
from stage4.count_table import average_over_splits
from stage4.resampling import draw_weights_of_women
from stage4.reviewer_additions import run_additions
from stage4.set_table import set_tables_of_every_split, statistics_of_set_tables
from stage4.sets_by_study import (
    ALL_STUDIES,
    COLUMNS_ABOUT_THE_EVALUATION_PART,
    CONFIG_KEYS,
    SETS_BY_STUDY_FILE_COLUMNS,
    STATISTICS_OF_A_STUDY,
    check_the_differences_cancel,
    expected_from_the_class_mix,
    load_sets_by_study_config,
    names_of_the_numbers,
    numbers_of_every_draw,
    run_sets_by_study,
    statistics_of_tables_by_study,
    table_by_study,
    tables_by_study_of_every_split,
)
from stage4.six_experiments import lay_models_side_by_side, prepare_splits, read_predictions_of_one_model
from stage4.splits import PURPOSE_RESAMPLING_OF_WOMEN, random_numbers_for
from test_stage4_by_study import (
    made_up_images_in_studies,
    made_up_study_of_woman_number,
    plain_wilson,
    study_of,
    write_table,
)
from test_stage4_six_experiments import (
    MODELS,
    NUMBER_OF_DRAWS,
    NUMBER_OF_SPLITS,
    SHARPNESS,
    analyse_quietly,
    average_of_what_exists,
    calibration_women_of_each_split,
    mean_or_nothing,
    plain_q_hat,
    predictions_of,
    read_csv_rows,
    write_the_made_up_models,
)

CLASS_NAMES = ["Normal", "Indeterminate", "Severe"]
STUDIES = ["ALPHA", "BETA B", "DELTA", "GAMMA"]                # in alphabetical order, as the script numbers them
THE_WOMAN_WHO_IS_A_STUDY_OF_HER_OWN = 22


def study_with_a_tiny_one(woman_number):
    """The three interleaved studies of the by-study tests, and a fourth, DELTA, that is one woman.

    DELTA is there so that a study has no evaluation image in some splits (when its woman
    calibrates) and no image at all in some draws (when she is not drawn).
    """
    if woman_number == THE_WOMAN_WHO_IS_A_STUDY_OF_HER_OWN:
        return "DELTA"
    return made_up_study_of_woman_number(woman_number)


def run_quietly(config):
    """Run the real script. Returns (its record, what was printed)."""
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        record = run_sets_by_study(config, "made-up commit of sets by study")
    return record, printed.getvalue()


def build_made_up(folder, study_of_woman_number=study_with_a_tiny_one):
    predictions_folder = os.path.join(folder, "predictions")
    rows, table_rows = made_up_images_in_studies(150, seed=1, study_of_woman_number=study_of_woman_number)
    write_the_made_up_models(predictions_folder, rows)
    table_csv = os.path.join(folder, "table.csv")
    table_sha256 = write_table(table_csv, table_rows)
    analysis_folder = os.path.join(folder, "analysis")
    analysis_config = made_up_analysis_config(predictions_folder, analysis_folder, MODELS, NUMBER_OF_SPLITS, NUMBER_OF_DRAWS)
    analyse_quietly(analysis_config)
    config = {"six_experiments_folder": analysis_folder, "table_csv": table_csv, "table_sha256": table_sha256,
              "output_folder": os.path.join(folder, "sets_by_study")}
    return {"folder": folder, "predictions_folder": predictions_folder, "rows": rows, "table_rows": table_rows,
            "analysis_folder": analysis_folder, "analysis_config": analysis_config, "config": config}


@pytest.fixture(scope="module")
def made_up(tmp_path_factory):
    """The made-up study in four studies, analysed by the six experiments, and then by this script."""
    made_up = build_made_up(str(tmp_path_factory.mktemp("stage4_sets_by_study")))
    made_up["record"], made_up["printed"] = run_quietly(made_up["config"])
    output_folder = made_up["config"]["output_folder"]
    made_up["numbers"] = read_csv_rows(os.path.join(output_folder, "sets_by_study.csv"))
    made_up["counts"] = read_csv_rows(os.path.join(output_folder, "counts_by_study.csv"))
    made_up["splits"] = read_csv_rows(os.path.join(output_folder, "splits.csv"))
    made_up["report"] = open(os.path.join(output_folder, "sets_by_study_report.txt")).read()
    return made_up


def number_row(made_up, run_name, study, statistic, true=""):
    found = [row for row in made_up["numbers"]
             if (row["run_name"], row["study"], row["statistic"], row["true_class"]) == (run_name, study, statistic, true)]
    assert len(found) == 1, (run_name, study, statistic, true, len(found))
    return found[0]


def same(first, second):
    return (np.isnan(first) and np.isnan(second)) or first == pytest.approx(second, abs=1e-12)


# --------------------------------------------------------------------------- eight images in two studies, by hand
#
# The sets by their codes (stage4/set_table.py): 0 {}, 1 {N}, 2 {I}, 3 {N,I}, 4 {S}, 5 {N,S}, 6 {I,S}, 7 {N,I,S}.
#
#   study A (number 0)                           study B (number 1)
#   image  true  set        covered  length      image  true  set        covered  length
#   a1     N     {N}        yes      1           b1     N     {}         no       (empty)
#   a2     N     {N,I}      yes      2           b2     I     {N,I,S}    yes      3
#   a3     N     {I}        no       1           b3     S     {S}        yes      1
#   a4     S     {I,S}      yes      2           b4     S     {N}        no       1
EIGHT_STUDIES = np.array([0, 0, 0, 0, 1, 1, 1, 1])
EIGHT_LABELS = np.array([0, 0, 0, 2, 0, 1, 2, 2])
EIGHT_SETS = np.array([1, 3, 2, 6, 0, 7, 4, 1])


def eight_images_table(number_of_studies=2):
    return table_by_study(EIGHT_STUDIES, EIGHT_LABELS, EIGHT_SETS, np.ones(8, dtype=np.int64), number_of_studies, 3)


def test_the_table_by_study_has_each_image_in_its_cell_as_often_as_its_weight_says():
    table = eight_images_table()
    assert table.shape == (2, 3, 8) and table.sum() == 8
    assert table[0, 0, 1] == 1 and table[0, 0, 3] == 1 and table[0, 0, 2] == 1 and table[0, 2, 6] == 1
    assert table[1, 0, 0] == 1 and table[1, 1, 7] == 1 and table[1, 2, 4] == 1 and table[1, 2, 1] == 1
    weighted = table_by_study(EIGHT_STUDIES, EIGHT_LABELS, EIGHT_SETS, np.array([2, 0, 1, 1, 3, 1, 1, 0]), 2, 3)
    assert weighted[0, 0, 1] == 2 and weighted[0, 0, 3] == 0 and weighted[1, 0, 0] == 3 and weighted[1, 2, 1] == 0
    assert weighted.sum() == 9


def test_eight_images_in_two_studies_by_hand():
    of_each_study, of_all_studies = statistics_of_tables_by_study(eight_images_table())
    # the studies themselves
    assert list(of_each_study["evaluation_images"]) == [4, 4]
    assert list(of_each_study["evaluation_images_with_an_empty_set"]) == [0, 1]
    assert list(of_each_study["coverage"]) == [3 / 4, 2 / 4]
    assert of_each_study["mean_length_of_nonempty_sets"] == pytest.approx([(1 + 2 + 1 + 2) / 4, (3 + 1 + 1) / 3])
    # the classes over both studies. Normal: a1, a2 covered of a1, a2, a3, b1. Indeterminate: b2. Severe: a4, b3 of a4, b3, b4.
    assert of_all_studies["coverage_by_true"] == pytest.approx([2 / 4, 1.0, 2 / 3])
    # set lengths. Normal: 1, 2, 1 (b1 is empty and left out). Indeterminate: 3. Severe: 2, 1, 1.
    assert of_all_studies["mean_length_of_nonempty_sets_by_true"] == pytest.approx([4 / 3, 3.0, 4 / 3])
    assert of_all_studies["coverage"] == pytest.approx(5 / 8)
    assert of_all_studies["mean_length_of_nonempty_sets"] == pytest.approx(11 / 7)
    assert of_all_studies["evaluation_images"] == 8 and of_all_studies["evaluation_images_with_an_empty_set"] == 1
    # expected coverage. A is three quarters Normal and one quarter Severe; B a quarter Normal, a quarter Indeterminate, half Severe.
    expected_of_a = 0.75 * (2 / 4) + 0.25 * (2 / 3)
    expected_of_b = 0.25 * (2 / 4) + 0.25 * 1.0 + 0.5 * (2 / 3)
    assert of_each_study["coverage_expected_from_the_class_mix"] == pytest.approx([expected_of_a, expected_of_b])
    assert of_each_study["coverage_minus_expected"] == pytest.approx([3 / 4 - expected_of_a, 2 / 4 - expected_of_b])
    assert of_each_study["coverage_minus_expected"] == pytest.approx([5 / 24, -5 / 24])
    # expected set length, among the images whose set is not empty: A has three Normal and one Severe; B one Indeterminate
    # and two Severe (its Normal image has the empty set).
    expected_of_a = 0.75 * (4 / 3) + 0.25 * (4 / 3)
    expected_of_b = (1 / 3) * 3.0 + (2 / 3) * (4 / 3)
    assert of_each_study["mean_length_expected_from_the_class_mix"] == pytest.approx([expected_of_a, expected_of_b])
    assert of_each_study["mean_length_minus_expected"] == pytest.approx([1.5 - 4 / 3, 5 / 3 - 17 / 9])
    # the differences, each multiplied by the images it is about, add up to zero: 4 and 4 images; 4 and 3 with a set
    assert 4 * (5 / 24) + 4 * (-5 / 24) == pytest.approx(0)
    assert 4 * (1.5 - 4 / 3) + 3 * (5 / 3 - 17 / 9) == pytest.approx(0)
    check_the_differences_cancel(eight_images_table(), "the eight images")


def test_the_example_of_the_docstring_and_a_class_the_study_does_not_have():
    # 3 Normal and 1 Severe image; Normal covered at 0.9 and Severe at 0.5 in all studies together
    assert expected_from_the_class_mix(np.array([[3.0, 0.0, 1.0]]), np.array([0.9, 0.7, 0.5])) == pytest.approx([0.8])
    # the number of a class the study has no image of does not matter, even if it does not exist
    assert expected_from_the_class_mix(np.array([[3.0, 0.0, 1.0]]), np.array([0.9, np.nan, 0.5])) == pytest.approx([0.8])
    # but the number of a class the study does have must exist
    assert np.isnan(expected_from_the_class_mix(np.array([[3.0, 0.0, 1.0]]), np.array([0.9, 0.7, np.nan]))[0])
    # a study without an image has no expected number
    assert np.isnan(expected_from_the_class_mix(np.array([[0.0, 0.0, 0.0]]), np.array([0.9, 0.7, 0.5]))[0])


def test_a_study_without_an_image_has_no_number_and_changes_nothing_for_the_others():
    of_two, all_of_two = statistics_of_tables_by_study(eight_images_table(number_of_studies=2))
    of_three, all_of_three = statistics_of_tables_by_study(eight_images_table(number_of_studies=3))
    for statistic in STATISTICS_OF_A_STUDY:
        assert list(of_three[statistic][:2]) == list(of_two[statistic])
        if statistic.startswith("evaluation_images"):
            assert of_three[statistic][2] == 0                       # a count exists and is zero
        else:
            assert np.isnan(of_three[statistic][2])
    for statistic in all_of_two:
        assert np.array_equal(all_of_three[statistic], all_of_two[statistic])
    check_the_differences_cancel(eight_images_table(number_of_studies=3), "three studies, one of them without an image")


def test_a_split_without_the_study_is_left_out_of_its_average():
    # Two splits. In the first the eight images; in the second study B has no evaluation image.
    first = eight_images_table()
    second = first.copy()
    second[1] = 0
    of_each_study, _of_all = statistics_of_tables_by_study(np.stack([first, second]))
    averages, splits_in_which_it_existed = average_over_splits(of_each_study)
    assert list(splits_in_which_it_existed["coverage"]) == [2, 1]
    assert averages["coverage"][1] == 2 / 4                         # the value of the one split in which B has images
    assert list(averages["evaluation_images"]) == [4, 2] and list(splits_in_which_it_existed["evaluation_images"]) == [2, 2]
    # in the second split study A is all there is, so its numbers are what its mix gives
    assert of_each_study["coverage_minus_expected"][1, 0] == pytest.approx(0)
    assert of_each_study["mean_length_minus_expected"][1, 0] == pytest.approx(0)


def test_the_check_notices_expected_numbers_that_are_not_what_the_definition_says(monkeypatch):
    random_generator = np.random.default_rng(3)
    tables = random_generator.integers(0, 6, size=(5, 4, 3, 8)).astype(float)
    check_the_differences_cancel(tables, "made-up tables")
    as_defined = sets_by_study.expected_from_the_class_mix
    monkeypatch.setattr(sets_by_study, "expected_from_the_class_mix",
                        lambda images_of_each_class, number_of_each_class: as_defined(images_of_each_class, number_of_each_class) + 0.01)
    with pytest.raises(ValueError, match="made-up tables: coverage_minus_expected, multiplied by each study's images"):
        check_the_differences_cancel(tables, "made-up tables")


# --------------------------------------------------------------------------- the same sets as the reviewers' additions

def made_up_scores_and_splits(seed):
    """Made-up scores of 300 images in four studies, three splits, and whole-number weights as a resampling gives them."""
    random_generator = np.random.default_rng(seed)
    number_of_images = 300
    probabilities = random_generator.dirichlet([2.0, 1.0, 1.0], size=number_of_images)
    labels = random_generator.integers(0, 3, size=number_of_images)
    study_numbers = random_generator.integers(0, 4, size=number_of_images)
    weights = random_generator.integers(0, 3, size=number_of_images)
    calibration, evaluation = [], []
    for _split in range(3):
        calibrates = random_generator.random(number_of_images) < 0.2
        calibration.append(np.flatnonzero(calibrates))
        evaluation.append(np.flatnonzero(~calibrates))
    return scores_of_every_class(probabilities), labels, study_numbers, weights, calibration, evaluation


@pytest.mark.parametrize("seed", [0, 1])
def test_the_tables_by_study_add_up_to_the_tables_the_additions_count(seed):
    scores, labels, study_numbers, weights, calibration, evaluation = made_up_scores_and_splits(seed)
    by_study = tables_by_study_of_every_split(scores, labels, study_numbers, calibration, evaluation, weights, 0.10, 4, 3)
    predicted = scores.argmin(axis=1)
    of_the_additions, _thresholds = set_tables_of_every_split(scores, labels, predicted, calibration, evaluation, weights, 0.10, MARGINAL, 3)
    assert by_study.shape == (3, 4, 3, 8) and of_the_additions.shape == (3, 3, 3, 8)
    # added up over the studies here, and over the predicted classes there: images by true class and set
    assert np.array_equal(by_study.sum(axis=1), of_the_additions.sum(axis=1))
    # and the numbers of all studies together are the additions' numbers of the same names
    _of_each_study, of_all_studies = statistics_of_tables_by_study(by_study)
    additions = statistics_of_set_tables(of_the_additions, middle_class=1, class_not_to_miss=2, class_that_needs_no_review=0)
    assert np.array_equal(of_all_studies["coverage"], additions["coverage"])
    assert np.array_equal(of_all_studies["coverage_by_true"], additions["coverage_by_true"])
    assert np.array_equal(of_all_studies["mean_length_of_nonempty_sets_by_true"], additions["mean_length_of_nonempty_sets_by_true"])
    check_the_differences_cancel(by_study, "made-up scores")


# --------------------------------------------------------------------------- the reported values, in the plainest way

def plain_sets_of_one_split_with_the_study(images, calibration_women):
    """For one split: for every evaluation image (its study, its true class, the classes in its set), paper's version.

    `images` is a list of prediction rows; an image listed twice counts twice. q_hat is taken from
    the calibration images of all studies.
    """
    calibration = [image for image in images if image["woman"] in calibration_women]
    evaluation = [image for image in images if image["woman"] not in calibration_women]
    q_hat = plain_q_hat([1 - image["mc_mean"][image["label"]] for image in calibration])
    return [(study_of(image), image["label"], [label for label in range(3) if 1 - image["mc_mean"][label] <= q_hat])
            for image in evaluation]


def plain_numbers(images, calibration_women_of_splits):
    """Every number of the script, split by split and then averaged, in the plainest way.

    The expected numbers are formed in another way than in the script: every image of the study is
    given the number of its own true class (that class's coverage, or mean set length, over the
    images of all studies), and these are averaged over the study's images.

    Returns a dictionary with the key (study, statistic, true class or None).
    """
    of_each_split = {}

    def note(study, statistic, value, true=None):
        of_each_split.setdefault((study, statistic, true), []).append(value)

    for calibration_women in calibration_women_of_splits:
        evaluated = plain_sets_of_one_split_with_the_study(images, calibration_women)
        with_a_set = [(study, true, in_the_set) for study, true, in_the_set in evaluated if len(in_the_set) > 0]
        coverage_of_class = [mean_or_nothing([true in in_the_set for _study, true, in_the_set in evaluated if true == label])
                             for label in range(3)]
        mean_length_of_class = [mean_or_nothing([len(in_the_set) for _study, true, in_the_set in with_a_set if true == label])
                                for label in range(3)]
        note(ALL_STUDIES, "evaluation_images", len(evaluated))
        note(ALL_STUDIES, "evaluation_images_with_an_empty_set", len(evaluated) - len(with_a_set))
        note(ALL_STUDIES, "coverage", mean_or_nothing([true in in_the_set for _study, true, in_the_set in evaluated]))
        note(ALL_STUDIES, "mean_length_of_nonempty_sets", mean_or_nothing([len(in_the_set) for _study, _true, in_the_set in with_a_set]))
        for label in range(3):
            note(ALL_STUDIES, "coverage_by_true", coverage_of_class[label], true=label)
            note(ALL_STUDIES, "mean_length_of_nonempty_sets_by_true", mean_length_of_class[label], true=label)

        for study in STUDIES:
            of_the_study = [(true, in_the_set) for study_of_image, true, in_the_set in evaluated if study_of_image == study]
            of_the_study_with_a_set = [(true, in_the_set) for true, in_the_set in of_the_study if len(in_the_set) > 0]
            coverage = mean_or_nothing([true in in_the_set for true, in_the_set in of_the_study])
            expected_coverage = mean_or_nothing([coverage_of_class[true] for true, _in_the_set in of_the_study])
            mean_length = mean_or_nothing([len(in_the_set) for _true, in_the_set in of_the_study_with_a_set])
            expected_mean_length = mean_or_nothing([mean_length_of_class[true] for true, _in_the_set in of_the_study_with_a_set])
            note(study, "evaluation_images", len(of_the_study))
            note(study, "evaluation_images_with_an_empty_set", len(of_the_study) - len(of_the_study_with_a_set))
            note(study, "coverage", coverage)
            note(study, "coverage_expected_from_the_class_mix", expected_coverage)
            note(study, "coverage_minus_expected", None if coverage is None else coverage - expected_coverage)
            note(study, "mean_length_of_nonempty_sets", mean_length)
            note(study, "mean_length_expected_from_the_class_mix", expected_mean_length)
            note(study, "mean_length_minus_expected", None if mean_length is None else mean_length - expected_mean_length)
    averages = {name: average_of_what_exists(values) for name, values in of_each_split.items()}
    existed = {name: sum(1 for value in values if value is not None) for name, values in of_each_split.items()}
    return averages, existed


@pytest.mark.parametrize("run_name", list(SHARPNESS.keys()))
def test_the_reported_values_equal_the_plainest_computation(made_up, run_name):
    images = list(predictions_of(made_up, run_name).values())
    plain, existed = plain_numbers(images, calibration_women_of_each_split(made_up))
    assert len(plain) == 8 * 4 + 4 + 2 * 3                         # every number of one model
    for (study, statistic, true), expected in plain.items():
        reported = number_row(made_up, run_name, study, statistic, "" if true is None else CLASS_NAMES[true])
        assert same(float(reported["value"]), expected), (study, statistic, true, reported["value"], expected)
        assert int(reported["splits_in_which_it_existed"]) == existed[(study, statistic, true)], (study, statistic, true)


def test_the_made_up_study_exercises_what_it_should(made_up):
    """The tests mean little if no set were empty, every study were in every split, or a difference were always zero."""
    def value(run_name, study, statistic):
        return float(number_row(made_up, run_name, study, statistic)["value"])

    assert sum(value(run_name, study, "evaluation_images_with_an_empty_set") for run_name in SHARPNESS for study in STUDIES) > 0
    for run_name in SHARPNESS:
        # the one woman of DELTA calibrates in some splits and evaluates in others, and is not drawn in some draws
        coverage_of_delta = number_row(made_up, run_name, "DELTA", "coverage")
        assert 0 < int(coverage_of_delta["splits_in_which_it_existed"]) < NUMBER_OF_SPLITS
        assert 0 < int(coverage_of_delta["draws_in_which_it_existed"]) < NUMBER_OF_DRAWS
        for study in ["ALPHA", "BETA B", "GAMMA"]:
            assert int(number_row(made_up, run_name, study, "coverage")["splits_in_which_it_existed"]) == NUMBER_OF_SPLITS
            assert abs(value(run_name, study, "coverage_minus_expected")) > 1e-6
    # The sharpest made-up model gives only sets of one class or none, so every mean set length is 1 and every
    # difference in set length is zero. The four other models have sets of every length.
    models_with_differences_in_set_length = [
        run_name for run_name in SHARPNESS
        if all(abs(value(run_name, study, "mean_length_minus_expected")) > 1e-6 for study in ["ALPHA", "BETA B", "GAMMA"])]
    assert len(models_with_differences_in_set_length) == 4
    # the studies differ in their class mix, so the expected numbers differ between them
    expected = [value("resnet50_dino_seed0", study, "coverage_expected_from_the_class_mix") for study in ["ALPHA", "BETA B", "GAMMA"]]
    assert len({round(number, 6) for number in expected}) == 3


# --------------------------------------------------------------------------- one resampling of the women

@pytest.fixture(scope="module")
def every_draw(made_up):
    """Read the made-up models with the analysis's own functions, and make every draw of the script."""
    analysis_config = made_up["analysis_config"]
    rows_of_each_model = {}
    for run_name in SHARPNESS:
        architecture, arm = run_name.rsplit("_", 2)[0], run_name.rsplit("_", 2)[1]
        rows_of_each_model[run_name], _about = read_predictions_of_one_model(
            os.path.join(made_up["predictions_folder"], run_name),
            {"run_name": run_name, "architecture": architecture, "arm": arm}, "test2", 3, NUMBER_OF_PASSES, smoke_test=False)
    images = lay_models_side_by_side(rows_of_each_model)
    image_names = image_names_in_the_order_of_the_analysis(rows_of_each_model, images)
    study_of_image_name = {row["image_name"]: study_of(row) for row in made_up["rows"]}
    study_numbers = np.array([STUDIES.index(study_of_image_name[image_name]) for image_name in image_names])
    scores_of_each_model = {run_name: scores_of_every_class(images["probabilities"][run_name]) for run_name in SHARPNESS}
    _strata, _splits, calibration_images, evaluation_images = prepare_splits(images["women"], images["labels"], analysis_config)
    return numbers_of_every_draw(scores_of_each_model, images["labels"], images["women"], study_numbers, calibration_images,
                                 evaluation_images, analysis_config, len(STUDIES), report_progress=lambda done, in_all, seconds: None)


def name_in_the_file(name):
    """A name of `names_of_the_numbers` as the plain computation and the file know it: the study by its name."""
    statistic, study, true = name
    return (study if study == ALL_STUDIES else STUDIES[study]), statistic, true


def test_a_draw_equals_the_plainest_computation_on_the_women_it_drew(made_up, every_draw):
    """Draw number 3: every image is listed as often as its woman was drawn, and the plain computation is run on that list."""
    women_in_order = sorted({row["woman"] for row in made_up["rows"]})
    weights = draw_weights_of_women(len(women_in_order), random_numbers_for(0, PURPOSE_RESAMPLING_OF_WOMEN, 3))
    times_drawn = dict(zip(women_in_order, weights))
    assert sum(times_drawn.values()) == len(women_in_order) and max(times_drawn.values()) >= 2
    names = names_of_the_numbers(len(STUDIES), 3)
    for run_name in ["resnet50_supervised_seed0", "densenet121_dino_seed0"]:
        listed = []
        for image in predictions_of(made_up, run_name).values():
            listed += [image] * int(times_drawn[image["woman"]])
        plain, _existed = plain_numbers(listed, calibration_women_of_each_split(made_up))
        of_the_draw = {name_in_the_file(name): value for name, value in zip(names, every_draw[run_name][3])}
        assert set(of_the_draw.keys()) == set(plain.keys())
        for name, expected in plain.items():
            assert same(of_the_draw[name], expected), (run_name, name)


def test_the_resampling_intervals_are_the_percentiles_of_the_draws_of_the_same_number(made_up, every_draw):
    names = [name_in_the_file(name) for name in names_of_the_numbers(len(STUDIES), 3)]
    for run_name in SHARPNESS:
        for position, (study, statistic, true) in enumerate(names):
            values_of_the_draws = every_draw[run_name][:, position]
            existing = values_of_the_draws[~np.isnan(values_of_the_draws)]
            row = number_row(made_up, run_name, study, statistic, "" if true is None else CLASS_NAMES[true])
            assert int(row["draws_in_which_it_existed"]) == len(existing)
            low, high = np.percentile(existing, [2.5, 97.5])
            assert float(row["resampling_interval_low"]) == pytest.approx(low, abs=1e-12)
            assert float(row["resampling_interval_high"]) == pytest.approx(high, abs=1e-12)


# --------------------------------------------------------------------------- Wilson's interval, the counts, the file

def test_wilson_s_interval_of_a_study_s_coverage_is_the_one_its_value_and_its_women_give(made_up):
    with_wilson = [row for row in made_up["numbers"] if row["wilson_interval_low"] != ""]
    assert len(with_wilson) == len(SHARPNESS) * len(STUDIES)
    for row in with_wilson:
        assert row["statistic"] == "coverage" and row["study"] in STUDIES
        counts = [one for one in made_up["counts"] if one["study"] == row["study"]][0]
        assert row["women_behind_the_wilson_interval"] == counts["women_in_the_evaluation_part_of_some_split"]
        plain_low, plain_high = plain_wilson(float(row["value"]), int(row["women_behind_the_wilson_interval"]))
        assert float(row["wilson_interval_low"]) == pytest.approx(max(plain_low, 0.0), abs=1e-12)
        assert float(row["wilson_interval_high"]) == pytest.approx(min(plain_high, 1.0), abs=1e-12)
        assert float(row["wilson_interval_low"]) <= float(row["value"]) <= float(row["wilson_interval_high"])
    for row in made_up["numbers"]:
        if row["wilson_interval_low"] == "":
            assert row["women_behind_the_wilson_interval"] == "" and row["wilson_interval_high"] == ""


def test_the_counts_of_the_evaluation_part_equal_plain_counts(made_up):
    rows = made_up["rows"]
    calibration_women = calibration_women_of_each_split(made_up)
    assert [row["study"] for row in made_up["counts"]] == STUDIES
    assert list(made_up["counts"][0].keys())[-len(COLUMNS_ABOUT_THE_EVALUATION_PART):] == COLUMNS_ABOUT_THE_EVALUATION_PART
    for counts in made_up["counts"]:
        of_study = [row for row in rows if study_of(row) == counts["study"]]
        assert int(counts["images"]) == len(of_study) and int(counts["women"]) == len({row["woman"] for row in of_study})
        images_per_split = [sum(1 for row in of_study if row["woman"] not in calibrating) for calibrating in calibration_women]
        women_per_split = [len({row["woman"] for row in of_study if row["woman"] not in calibrating}) for calibrating in calibration_women]
        assert float(counts["evaluation_images_in_a_split_mean"]) == pytest.approx(sum(images_per_split) / NUMBER_OF_SPLITS)
        assert (int(counts["evaluation_images_in_a_split_smallest"]), int(counts["evaluation_images_in_a_split_largest"])) == (
            min(images_per_split), max(images_per_split))
        assert float(counts["evaluation_women_in_a_split_mean"]) == pytest.approx(sum(women_per_split) / NUMBER_OF_SPLITS)
        assert (int(counts["evaluation_women_in_a_split_smallest"]), int(counts["evaluation_women_in_a_split_largest"])) == (
            min(women_per_split), max(women_per_split))
        women_of_some_split = {row["woman"] for row in of_study if any(row["woman"] not in calibrating for calibrating in calibration_women)}
        assert int(counts["women_in_the_evaluation_part_of_some_split"]) == len(women_of_some_split)
    delta = [counts for counts in made_up["counts"] if counts["study"] == "DELTA"][0]
    assert (delta["women"], delta["evaluation_women_in_a_split_smallest"], delta["evaluation_women_in_a_split_largest"]) == ("1", "0", "1")
    # the mean number of evaluation images of a study is the count the main file reports for every model
    for run_name in SHARPNESS:
        for counts in made_up["counts"]:
            reported = number_row(made_up, run_name, counts["study"], "evaluation_images")
            assert float(reported["value"]) == pytest.approx(float(counts["evaluation_images_in_a_split_mean"]))
            assert (reported["images_of_the_study"], reported["women_of_the_study"]) == (counts["images"], counts["women"])


def test_the_file_has_every_number_of_every_model_once(made_up):
    assert list(made_up["numbers"][0].keys()) == SETS_BY_STUDY_FILE_COLUMNS
    keys = [(row["run_name"], row["study"], row["statistic"], row["true_class"]) for row in made_up["numbers"]]
    assert len(keys) == len(set(keys)) == len(SHARPNESS) * (8 * 4 + 4 + 2 * 3)
    assert made_up["record"]["numbers_written"] == len(keys)
    assert made_up["record"]["studies"] == STUDIES
    assert len(names_of_the_numbers(5, 3)) == 50                    # the real size: five studies
    for row in made_up["numbers"]:
        if row["study"] == ALL_STUDIES:
            assert (row["images_of_the_study"], row["women_of_the_study"]) == (str(len(made_up["rows"])), "150")
        assert 0 <= int(row["splits_in_which_it_existed"]) <= NUMBER_OF_SPLITS
        assert 0 <= int(row["draws_in_which_it_existed"]) <= NUMBER_OF_DRAWS


def test_the_record_says_what_was_read_and_what_was_checked(made_up):
    record = made_up["record"]
    analysis_record = json.load(open(os.path.join(made_up["analysis_folder"], "analysis_record.json")))
    assert record["git_commit"] == "made-up commit of sets by study"
    assert record["six_experiments"]["folder"] == os.path.abspath(made_up["analysis_folder"])
    assert record["six_experiments"]["analysis_record_sha256"] == sha256_of_file(os.path.join(made_up["analysis_folder"], "analysis_record.json"))
    assert record["split_file_sha256"] == analysis_record["split_file_sha256"]
    assert record["split_file_sha256"] == sha256_of_file(os.path.join(made_up["config"]["output_folder"], "splits.csv"))
    assert record["as_analysed"] == analysis_record["as_analysed"]
    assert record["table"]["sha256"] == made_up["config"]["table_sha256"]
    assert record["conformal_version"].startswith("marginal") and record["alpha"] == 0.10
    assert record["number_of_splits"] == NUMBER_OF_SPLITS and record["resampling"]["draws"] == NUMBER_OF_DRAWS
    assert len(record["checked"]) == 8
    effective = json.load(open(os.path.join(made_up["config"]["output_folder"], "effective_config.json")))
    assert effective["config"] == made_up["config"]
    assert effective["settings_taken_from_the_six_experiments"] == made_up["analysis_config"]


# --------------------------------------------------------------------------- against the reviewers' additions

def test_the_numbers_of_all_studies_are_those_in_the_additions_file_digit_for_digit(made_up, tmp_path):
    """Coverage, coverage by true class and mean set length by true class of all images are in additions.csv too.
    Value and interval must be the same text: this script stands on the splits and the draws of the additions."""
    with contextlib.redirect_stdout(io.StringIO()):
        run_additions({"six_experiments_folder": made_up["analysis_folder"], "class_between_the_two_others": "Indeterminate",
                       "class_not_to_miss": "Severe", "class_that_needs_no_review": "Normal",
                       "output_folder": os.path.join(str(tmp_path), "additions")}, "made-up commit of the additions")
    additions = {(row["run_name"], row["statistic"], row["true_class"]): row
                 for row in read_csv_rows(os.path.join(str(tmp_path), "additions", "additions.csv"))
                 if row["conformal_version"] == "marginal" and row["predicted_class"] == "" and row["set"] == ""}
    compared = 0
    for row in made_up["numbers"]:
        if row["study"] != ALL_STUDIES or row["statistic"] not in ["coverage", "coverage_by_true", "mean_length_of_nonempty_sets_by_true"]:
            continue
        there = additions[(row["run_name"], row["statistic"], row["true_class"])]
        assert (row["value"], row["resampling_interval_low"], row["resampling_interval_high"]) == (
            there["value"], there["interval_low"], there["interval_high"]), (row["run_name"], row["statistic"], row["true_class"])
        assert (row["splits_in_which_it_existed"], row["draws_in_which_it_existed"]) == (
            there["splits_in_which_it_existed"], there["draws_in_which_it_existed"])
        compared += 1
    assert compared == len(SHARPNESS) * 7


def test_with_one_study_its_numbers_are_those_of_all_studies_and_every_difference_is_zero(tmp_path):
    made_up = build_made_up(str(tmp_path), study_of_woman_number=lambda woman_number: "ONLY")
    run_quietly(made_up["config"])
    numbers = read_csv_rows(os.path.join(made_up["config"]["output_folder"], "sets_by_study.csv"))
    value = {(row["run_name"], row["study"], row["statistic"], row["true_class"]): float(row["value"]) for row in numbers}
    for run_name in SHARPNESS:
        for statistic in ["evaluation_images", "evaluation_images_with_an_empty_set", "coverage", "mean_length_of_nonempty_sets"]:
            assert value[(run_name, "ONLY", statistic, "")] == value[(run_name, ALL_STUDIES, statistic, "")]
        assert value[(run_name, "ONLY", "coverage_minus_expected", "")] == pytest.approx(0, abs=1e-12)
        assert value[(run_name, "ONLY", "mean_length_minus_expected", "")] == pytest.approx(0, abs=1e-12)
        assert value[(run_name, "ONLY", "coverage_expected_from_the_class_mix", "")] == pytest.approx(
            value[(run_name, "ONLY", "coverage", "")], abs=1e-12)


# --------------------------------------------------------------------------- what the script refuses

def fresh_config(made_up, tmp_path, **changes):
    return dict(made_up["config"], output_folder=os.path.join(str(tmp_path), "sets_by_study_again"), **changes)


def test_it_refuses_a_table_with_another_hash(made_up, tmp_path):
    config = fresh_config(made_up, tmp_path, table_sha256="0" * 64)
    with pytest.raises(ValueError, match="not the expected table"):
        run_quietly(config)
    assert not os.path.exists(config["output_folder"])


def test_it_refuses_a_table_that_lacks_an_analysed_image(made_up, tmp_path):
    table_rows = [dict(row) for row in made_up["table_rows"]]
    table_rows.remove([row for row in table_rows if row["dataset"] == "test2"][0])
    table_csv = os.path.join(str(tmp_path), "changed_table.csv")
    config = fresh_config(made_up, tmp_path, table_csv=table_csv, table_sha256=write_table(table_csv, table_rows))
    with pytest.raises(ValueError, match="1 of the .* analysed images are not in the table"):
        run_quietly(config)
    assert not os.path.exists(config["output_folder"])


def change_the_analysis_record(analysis_folder, change):
    path = os.path.join(analysis_folder, "analysis_record.json")
    record = json.load(open(path))
    change(record)
    with open(path, "w") as record_file:
        json.dump(record, record_file)


def test_it_refuses_prediction_files_that_are_not_those_of_the_analysis(tmp_path):
    made_up = build_made_up(str(tmp_path))

    def another_file(record):
        record["models"][0]["prediction_file_sha256"] = "0" * 64

    change_the_analysis_record(made_up["analysis_folder"], another_file)
    with pytest.raises(ValueError, match="is not the one the six experiments were made from"):
        run_quietly(made_up["config"])
    assert not os.path.exists(made_up["config"]["output_folder"])


def test_it_refuses_splits_that_are_not_those_of_the_analysis_before_anything_is_computed(tmp_path):
    made_up = build_made_up(str(tmp_path))

    def another_split_file(record):
        record["split_file_sha256"] = "0" * 64

    change_the_analysis_record(made_up["analysis_folder"], another_split_file)
    with pytest.raises(ValueError, match="the splits drawn here are not those of the six experiments"):
        run_quietly(made_up["config"])
    assert sorted(os.listdir(made_up["config"]["output_folder"])) == ["run_start.json", "splits.csv"]       # no number was written


def test_it_refuses_an_analysis_that_left_out_the_images_whose_box_was_cut(tmp_path):
    made_up = build_made_up(str(tmp_path))
    config_path = os.path.join(made_up["analysis_folder"], "effective_config.json")
    effective = json.load(open(config_path))
    effective["config"]["leave_out_images_whose_box_was_cut"] = True
    with open(config_path, "w") as config_file:
        json.dump(effective, config_file)
    with pytest.raises(ValueError, match="written for an analysis of all images"):
        run_quietly(made_up["config"])
    assert not os.path.exists(made_up["config"]["output_folder"])


def test_the_script_itself_stops_when_the_differences_do_not_cancel(tmp_path, monkeypatch):
    """The whole run makes the check of `check_the_differences_cancel` on the real tables, before any number is written."""
    made_up = build_made_up(str(tmp_path))
    as_defined = sets_by_study.expected_from_the_class_mix
    monkeypatch.setattr(sets_by_study, "expected_from_the_class_mix",
                        lambda images_of_each_class, number_of_each_class: as_defined(images_of_each_class, number_of_each_class) * 1.01)
    with pytest.raises(ValueError, match="multiplied by each study's images and added up over the studies, is not zero"):
        run_quietly(made_up["config"])
    assert "sets_by_study.csv" not in os.listdir(made_up["config"]["output_folder"])


def test_it_refuses_an_output_folder_that_is_not_empty(made_up):
    with pytest.raises(RuntimeError, match="already holds"):
        run_quietly(made_up["config"])


def test_the_config_has_exactly_its_keys(tmp_path):
    for config in [{key: "x" for key in CONFIG_KEYS[:-1]}, dict({key: "x" for key in CONFIG_KEYS}, one_more="x")]:
        path = os.path.join(str(tmp_path), "config.json")
        with open(path, "w") as config_file:
            json.dump(config, config_file)
        with pytest.raises(ValueError, match="sets-by-study config"):
            load_sets_by_study_config(path)


def test_the_configs_of_the_five_seeds_are_those_of_by_study_with_another_output_folder():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for seed in range(5):
        config = load_sets_by_study_config(os.path.join(repo_root, "configs", f"stage4_sets_by_study_seed{seed}.json"))
        by_study = json.load(open(os.path.join(repo_root, "configs", f"stage4_by_study_seed{seed}.json")))
        for key in ["six_experiments_folder", "table_csv", "table_sha256"]:
            assert config[key] == by_study[key]
        assert config["output_folder"] == os.path.join(os.path.dirname(by_study["output_folder"]), f"sets_by_study_seed{seed}")
        assert config["six_experiments_folder"].endswith(f"six_experiments_seed{seed}")
    assert sets_by_study.THE_VERSION == MARGINAL                    # the paper's version and no other (amendment 8, point 3)


# --------------------------------------------------------------------------- what leaves the server

def test_nothing_but_the_split_file_names_a_woman_or_an_image(made_up):
    output_folder = made_up["config"]["output_folder"]
    names_of_women = {row["woman"] for row in made_up["rows"]}
    assert sorted(os.listdir(output_folder)) == [
        "counts_by_study.csv", "effective_config.json", "environment.json", "pip_freeze.txt", "run_start.json",
        "sets_by_study.csv", "sets_by_study_record.json", "sets_by_study_report.txt", "splits.csv"]
    texts = {"printed": made_up["printed"]}
    for file_name in ["counts_by_study.csv", "effective_config.json", "run_start.json", "sets_by_study.csv",
                      "sets_by_study_record.json", "sets_by_study_report.txt"]:
        texts[file_name] = open(os.path.join(output_folder, file_name)).read()
    for name, text in texts.items():
        assert "MADE_UP_" not in text and "OTHER_" not in text, name            # no image name
        assert not any(woman in text for woman in names_of_women), name         # no woman
    assert any(woman in open(os.path.join(output_folder, "splits.csv")).read() for woman in names_of_women)


def test_what_is_printed_is_counts_and_times_and_no_number_of_the_report(made_up):
    known_beginnings = ["Read the predictions of 5 models: partition test2, ",
                        "The prediction files, the images and the splits are those of the six experiments, and the images are those",
                        "  resampling of the women: ", "Wrote 210 numbers to ", "Sets by study finished in "]
    lines = [line for line in made_up["printed"].split("\n") if line != ""]
    assert len(lines) >= 5
    for line in lines:
        assert any(line.startswith(beginning) for beginning in known_beginnings), line


def test_the_script_run_again_gives_the_same_numbers(made_up, tmp_path):
    again = fresh_config(made_up, tmp_path)
    run_quietly(again)
    for name in ["sets_by_study.csv", "counts_by_study.csv", "splits.csv"]:
        assert open(os.path.join(made_up["config"]["output_folder"], name)).read() == open(os.path.join(again["output_folder"], name)).read(), name


def test_the_report_shows_every_study_and_every_model_with_the_numbers_of_the_file(made_up):
    report = made_up["report"]
    for study in STUDIES + [ALL_STUDIES]:
        assert study in report
    for run_name in SHARPNESS:
        assert run_name in report
    for expected in ["COVERAGE AND MEAN SET LENGTH WITHIN EACH STUDY", "Nothing is tested and nothing is compared.",
                     "The nominal coverage of 0.90 holds over all images of the partition, not within a study.",
                     f"Splits: {NUMBER_OF_SPLITS}. Resamplings of the women: {NUMBER_OF_DRAWS}."]:
        assert expected in report, expected

    def cell(row, decimals=3):
        return (f"{float(row['value']):.{decimals}f} [{float(row['resampling_interval_low']):.{decimals}f}, "
                f"{float(row['resampling_interval_high']):.{decimals}f}]")

    coverage = number_row(made_up, "resnet50_dino_seed0", "GAMMA", "coverage")
    expected = number_row(made_up, "resnet50_dino_seed0", "GAMMA", "coverage_expected_from_the_class_mix")
    difference = number_row(made_up, "resnet50_dino_seed0", "GAMMA", "coverage_minus_expected")
    wilson = f"[{float(coverage['wilson_interval_low']):.3f}, {float(coverage['wilson_interval_high']):.3f}]"
    line = [line for line in report.split("\n") if cell(coverage) in line and wilson in line]
    assert len(line) == 1 and line[0].split()[0] == "GAMMA"
    assert f"{float(expected['value']):.3f}" in line[0] and cell(difference) in line[0]
    assert cell(number_row(made_up, "densenet121_supervised_seed0", "BETA B", "mean_length_minus_expected")) in report
    assert cell(number_row(made_up, "densenet121_supervised_seed0", ALL_STUDIES, "coverage_by_true", "Severe")) in report
    assert math.isfinite(float(coverage["value"]))
