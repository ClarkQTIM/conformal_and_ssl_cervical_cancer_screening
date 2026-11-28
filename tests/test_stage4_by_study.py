"""
Tests of the classification measures within each study (stage4/by_study.py; plan, amendment 7).

The made-up study is the one of tests/test_stage4_six_experiments.py (150 women, five made-up
models), with one change: its women are spread over three made-up studies, and a made-up table
says which. The study is analysed by the real analysis of the six experiments, and the script is
then pointed at that analysis and at the table, as it is on the server.

What is tested:
  * ten images of six women whose every share, numerator, denominator and number of women can be
    followed by hand;
  * Wilson's interval: its ends are where its definition puts them, and a share of 0 or of 1 gets
    the interval that can be written down by hand;
  * where every image is right, the resampling interval has no width and Wilson's has one;
  * the reported shares, numerators, denominators and numbers of women equal values computed here
    again in the plainest way, image by image, and each Wilson interval in the file is the one
    its share and its number of women give;
  * the counts of each study equal counts made here in the plainest way, and add up;
  * a resampling equals the same computation on a study in which every image is listed as often
    as its woman was drawn, and the women drawn are women of that study only;
  * a resampling interval is the percentiles of the draws of its own number;
  * with ONE study that holds every image, the values are those the reviewers' additions report
    for all images (item 7): the two scripts agree where they answer the same question;
  * the script refuses another table, a table that disagrees with the prediction files or holds
    an image of the partition that was not analysed, another analysis' prediction files and a
    folder that is not empty;
  * nothing that is written names a woman or an image.
"""

import contextlib
import csv
import io
import json
import math
import os

import numpy as np
import pytest

from common.run_records import sha256_of_file
from made_up_predictions import made_up_analysis_config, made_up_images
from stage4.by_study import (
    BY_STUDY_FILE_COLUMNS,
    CONFIG_KEYS,
    LEVEL_OF_THE_INTERVALS,
    PURPOSE_RESAMPLING_WITHIN_A_STUDY,
    load_by_study_config,
    numbers_and_draws_of_one_study,
    numbers_of_one_study,
    random_numbers_for_a_study,
    run_by_study,
    study_of_each_image,
    what_each_share_rests_on,
    wilson_interval,
)
from stage4.resampling import draw_weights_of_women, percentile_interval
from stage4.reviewer_additions import run_additions
from stage4.set_table import AXES_OF_EACH_CONFUSION_STATISTIC, names_of_the_numbers
from stage4.six_experiments import read_predictions_of_one_model
from stage4.splits import PURPOSE_RESAMPLING_OF_WOMEN, PURPOSE_SPLIT
from test_stage4_six_experiments import (
    MODELS,
    NUMBER_OF_DRAWS,
    NUMBER_OF_SPLITS,
    SHARPNESS,
    analyse_quietly,
    read_csv_rows,
    write_the_made_up_models,
)

CLASS_NAMES = ["Normal", "Indeterminate", "Severe"]
NAMES = names_of_the_numbers(AXES_OF_EACH_CONFUSION_STATISTIC, 3)
THE_COUNT = "count_by_predicted_and_true"
# 1.96, written out: the point below which 97.5 % of a normal distribution lies. The tests do not take it from the code.
Z = 1.959963984540054


def made_up_study_of_woman_number(woman_number):
    """Three made-up studies of different size: of 150 women, 80, 50 and 20. One name has a blank in it, as a real one has.

    The studies are interleaved on purpose. The analysis lays the images out in the order of their
    names, which is the order of the women's numbers. If the first women were one study and the
    next women another, code that took the study by position, and not by image name, could give
    the right answer by accident.
    """
    if woman_number % 3 == 1:
        return "BETA B"
    if woman_number % 15 in (0, 5):
        return "GAMMA"
    return "ALPHA"


def made_up_images_in_studies(number_of_women, seed, study_of_woman_number=made_up_study_of_woman_number):
    """The made-up images of the other Stage 4 tests, each woman named by her study and her number within it.

    Returns (the rows for the prediction files, the rows of the table that goes with them). The
    table also holds images of other partitions, and its rows are in another order.
    """
    rows = made_up_images(number_of_women, seed)
    table_rows = []
    for row in rows:
        woman_number = int(row["woman"].split("|")[1])
        study = study_of_woman_number(woman_number)
        row["woman"] = f"{study}|{woman_number:04d}"
        table_rows.append({"MASKED_IMG_ID": row["image_name"], "CC_ST": row["label"], "dataset": row["partition"],
                           "STUDY": study, "ID": f"{woman_number:04d}", "x1": 0, "x2": 10, "y1": 0, "y2": 10})
    for number in range(30):                                   # images of women who are not analysed
        table_rows.append({"MASKED_IMG_ID": f"OTHER_{number:04d}.jpg", "CC_ST": number % 3, "dataset": "train",
                           "STUDY": "ALPHA", "ID": f"9{number:03d}", "x1": 0, "x2": 10, "y1": 0, "y2": 10})
    order = np.random.default_rng(seed + 1000).permutation(len(table_rows))
    return rows, [table_rows[position] for position in order]


def write_table(path, table_rows):
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(table_rows[0].keys()))
        writer.writeheader()
        writer.writerows(table_rows)
    return sha256_of_file(path)


def by_study_quietly(config):
    """Run the real script. Returns (its record, what was printed)."""
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        record = run_by_study(config, "made-up commit of by study")
    return record, printed.getvalue()


def build_made_up(folder, study_of_woman_number=made_up_study_of_woman_number):
    predictions_folder = os.path.join(folder, "predictions")
    rows, table_rows = made_up_images_in_studies(150, seed=1, study_of_woman_number=study_of_woman_number)
    write_the_made_up_models(predictions_folder, rows)
    table_csv = os.path.join(folder, "table.csv")
    table_sha256 = write_table(table_csv, table_rows)
    analysis_folder = os.path.join(folder, "analysis")
    analysis_config = made_up_analysis_config(predictions_folder, analysis_folder, MODELS, NUMBER_OF_SPLITS, NUMBER_OF_DRAWS)
    analyse_quietly(analysis_config)
    config = {"six_experiments_folder": analysis_folder, "table_csv": table_csv, "table_sha256": table_sha256,
              "output_folder": os.path.join(folder, "by_study")}
    return {"folder": folder, "predictions_folder": predictions_folder, "rows": rows, "table_rows": table_rows,
            "analysis_folder": analysis_folder, "analysis_config": analysis_config, "config": config}


@pytest.fixture(scope="module")
def made_up(tmp_path_factory):
    """The made-up study in three studies, analysed by the six experiments, and then by study."""
    made_up = build_made_up(str(tmp_path_factory.mktemp("stage4_by_study")))
    made_up["record"], made_up["printed"] = by_study_quietly(made_up["config"])
    output_folder = made_up["config"]["output_folder"]
    made_up["numbers"] = read_csv_rows(os.path.join(output_folder, "by_study.csv"))
    made_up["counts"] = read_csv_rows(os.path.join(output_folder, "counts_by_study.csv"))
    made_up["report"] = open(os.path.join(output_folder, "by_study_report.txt")).read()
    return made_up


def number_row(made_up, run_name, study, statistic, predicted="", true=""):
    found = [row for row in made_up["numbers"]
             if (row["run_name"], row["study"], row["statistic"], row["predicted_class"], row["true_class"])
             == (run_name, study, statistic, predicted, true)]
    assert len(found) == 1, (run_name, study, statistic, predicted, true, len(found))
    return found[0]


def same(first, second):
    return (np.isnan(first) and np.isnan(second)) or first == pytest.approx(second, abs=1e-12)


def predictions_of(made_up, run_name):
    """One model's prediction rows, read from its file: a list with image_name, label, woman and the predicted class."""
    run = {"run_name": run_name, "architecture": run_name.rsplit("_", 2)[0], "arm": run_name.rsplit("_", 2)[1]}
    rows, _about = read_predictions_of_one_model(
        os.path.join(made_up["predictions_folder"], run_name), run, "test2", 3, made_up["analysis_config"]["monte_carlo_passes"], False)
    return [dict(row, predicted=int(np.argmax(row["mc_mean"]))) for row in rows.values()]


def study_of(image_row):
    return image_row["woman"].split("|")[0]


def plain_shares(image_rows):
    """Item 7 in the plainest way. `image_rows` have `predicted`, `label` and `woman`; an image listed twice counts twice.

    For each share, under (statistic, name of the class; "" for the accuracy):
    (images in the numerator, images in the denominator, women with an image in the denominator).
    """
    shares = {}

    def put(name, denominator, counts_if_in_it):
        shares[name] = (sum(1 for row in denominator if counts_if_in_it(row)), len(denominator), len({row["woman"] for row in denominator}))

    put(("accuracy", ""), image_rows, lambda row: row["predicted"] == row["label"])
    for class_label, class_name in enumerate(CLASS_NAMES):
        put(("sensitivity", class_name), [row for row in image_rows if row["label"] == class_label],
            lambda row: row["predicted"] == class_label)
        put(("specificity", class_name), [row for row in image_rows if row["label"] != class_label],
            lambda row: row["predicted"] != class_label)
        put(("positive_predictive_value", class_name), [row for row in image_rows if row["predicted"] == class_label],
            lambda row: row["label"] == class_label)
        put(("negative_predictive_value", class_name), [row for row in image_rows if row["predicted"] != class_label],
            lambda row: row["label"] != class_label)
    return shares


def share_of(numerator, denominator):
    return float("nan") if denominator == 0 else numerator / denominator


def plain_wilson(share, sample_size):
    """The two shares p with (share - p)^2 = Z^2 p (1 - p) / sample_size: the roots of a quadratic, written out."""
    a = 1 + Z * Z / sample_size
    b = -(2 * share + Z * Z / sample_size)
    c = share * share
    root = math.sqrt(b * b - 4 * a * c)
    return (-b - root) / (2 * a), (-b + root) / (2 * a)


# --------------------------------------------------------------------------- ten images of six women, by hand

# image:        0  1  2  3  4    5  6    7  8  9
# woman:        a  a  b  b  c    d  d    e  f  f
# true class:   N  N  N  N  N    I  I    S  S  S        (0 Normal, 1 Indeterminate, 2 Severe)
# predicted:    N  N  N  I  S    I  S    S  S  N
TEN_LABELS = np.array([0, 0, 0, 0, 0, 1, 1, 2, 2, 2])
TEN_PREDICTED = np.array([0, 0, 0, 1, 2, 1, 2, 2, 2, 0])
TEN_WOMEN = ["a", "a", "b", "b", "c", "d", "d", "e", "f", "f"]


def test_ten_images_by_hand():
    row = numbers_of_one_study(TEN_PREDICTED, TEN_LABELS, np.ones(10, dtype=np.int64), 3)
    number = {(statistic, true): row[position] for position, (statistic, _predicted, true, _set) in enumerate(NAMES)
              if statistic != THE_COUNT}
    # Severe: 3 truly Severe, 2 of them predicted Severe; 7 truly not Severe, 2 of them predicted Severe;
    #         4 predicted Severe, 2 truly; 6 not predicted Severe, 5 truly not Severe.
    assert number[("sensitivity", 2)] == pytest.approx(2 / 3)
    assert number[("specificity", 2)] == pytest.approx(5 / 7)
    assert number[("positive_predictive_value", 2)] == pytest.approx(2 / 4)
    assert number[("negative_predictive_value", 2)] == pytest.approx(5 / 6)
    # Normal: 5 truly Normal, 3 predicted Normal; 5 truly not Normal, 1 predicted Normal (a Severe one);
    #         4 predicted Normal, 3 truly; 6 not predicted Normal, 4 truly not Normal.
    assert number[("sensitivity", 0)] == pytest.approx(3 / 5)
    assert number[("specificity", 0)] == pytest.approx(4 / 5)
    assert number[("positive_predictive_value", 0)] == pytest.approx(3 / 4)
    assert number[("negative_predictive_value", 0)] == pytest.approx(4 / 6)
    # 3 + 1 + 2 of the 10 are predicted correctly
    assert number[("accuracy", None)] == pytest.approx(6 / 10)


def test_what_the_shares_of_the_ten_images_rest_on_by_hand():
    rests_on = what_each_share_rests_on(TEN_PREDICTED, TEN_LABELS, TEN_WOMEN, 3)

    def numerator_denominator_women(statistic, class_label):
        counts = rests_on[(statistic, class_label)]
        return counts["images_in_the_numerator"], counts["images_in_the_denominator"], counts["women_in_the_denominator"]

    # Severe. Truly Severe: images 7, 8, 9, of women e and f. Truly not Severe: images 0 to 6, of a, b, c, d.
    assert numerator_denominator_women("sensitivity", 2) == (2, 3, 2)
    assert numerator_denominator_women("specificity", 2) == (5, 7, 4)
    # Predicted Severe: images 4, 6, 7, 8, of c, d, e, f. Not predicted Severe: images 0, 1, 2, 3, 5, 9, of a, b, d, f.
    assert numerator_denominator_women("positive_predictive_value", 2) == (2, 4, 4)
    assert numerator_denominator_women("negative_predictive_value", 2) == (5, 6, 4)
    # Normal. Truly Normal: images 0 to 4, of a, b, c. Truly not Normal: images 5 to 9, of d, e, f.
    assert numerator_denominator_women("sensitivity", 0) == (3, 5, 3)
    assert numerator_denominator_women("specificity", 0) == (4, 5, 3)
    # Predicted Normal: images 0, 1, 2, 9, of a, b, f. Not predicted Normal: images 3 to 8, of b, c, d, e, f.
    assert numerator_denominator_women("positive_predictive_value", 0) == (3, 4, 3)
    assert numerator_denominator_women("negative_predictive_value", 0) == (4, 6, 5)
    assert numerator_denominator_women("accuracy", None) == (6, 10, 6)
    # thirteen shares in all: the accuracy, and four for each of the three classes
    assert len(rests_on) == 13


def test_a_number_that_cannot_be_formed_does_not_exist():
    # No image is truly Severe and none is predicted Severe: no sensitivity and no positive predictive value for Severe.
    labels = np.array([0, 0, 1, 1])
    predicted = np.array([0, 1, 1, 0])
    row = numbers_of_one_study(predicted, labels, np.ones(4, dtype=np.int64), 3)
    number = {(statistic, true): row[position] for position, (statistic, _predicted, true, _set) in enumerate(NAMES)}
    assert np.isnan(number[("sensitivity", 2)]) and np.isnan(number[("positive_predictive_value", 2)])
    assert number[("specificity", 2)] == 1.0 and number[("negative_predictive_value", 2)] == 1.0
    rests_on = what_each_share_rests_on(predicted, labels, ["a", "a", "b", "c"], 3)
    assert rests_on[("sensitivity", 2)] == {"images_in_the_numerator": 0, "images_in_the_denominator": 0, "women_in_the_denominator": 0}
    assert all(math.isnan(end) for end in wilson_interval(number[("sensitivity", 2)], 0, LEVEL_OF_THE_INTERVALS))


# --------------------------------------------------------------------------- Wilson's interval

def test_wilson_s_interval_for_a_share_of_0_and_of_1_can_be_written_down():
    # With no image right, the interval runs from 0 to Z^2 / (n + Z^2); with every image right, from n / (n + Z^2) to 1.
    for sample_size in [1, 7, 13, 100]:
        low, high = wilson_interval(0.0, sample_size, 0.95)
        assert low == 0.0 and high == pytest.approx(Z * Z / (sample_size + Z * Z), abs=1e-12)
        low, high = wilson_interval(1.0, sample_size, 0.95)
        assert low == pytest.approx(sample_size / (sample_size + Z * Z), abs=1e-12) and high == 1.0
    # the example of the docstring: every one of 13 right
    assert wilson_interval(1.0, 13, 0.95)[0] == pytest.approx(0.772, abs=0.0005)


def test_the_ends_of_wilson_s_interval_are_where_its_definition_puts_them():
    # At each end p, the share is exactly Z standard errors away, with the standard error that p gives.
    for sample_size in [1, 2, 7, 13, 36, 496]:
        for share in [0.0, 0.03, 0.25, 0.5, 2 / 3, 0.9, 1.0]:
            low, high = wilson_interval(share, sample_size, 0.95)
            assert 0.0 <= low <= share <= high <= 1.0
            for end in [low, high]:
                assert abs(share - end) == pytest.approx(Z * math.sqrt(end * (1 - end) / sample_size), abs=1e-9)
            # and they are the two roots of the quadratic, written out in another way
            plain_low, plain_high = plain_wilson(share, sample_size)
            assert low == pytest.approx(plain_low, abs=1e-12) and high == pytest.approx(plain_high, abs=1e-12)


def test_wilson_s_interval_is_narrower_on_more_units_and_mirrors_itself():
    widths = [high - low for low, high in [wilson_interval(0.8, sample_size, 0.95) for sample_size in [5, 10, 20, 40, 80]]]
    assert widths == sorted(widths, reverse=True)
    low, high = wilson_interval(0.8, 17, 0.95)
    mirrored_low, mirrored_high = wilson_interval(0.2, 17, 0.95)
    assert low == pytest.approx(1 - mirrored_high, abs=1e-12) and high == pytest.approx(1 - mirrored_low, abs=1e-12)
    # a higher level gives a wider interval
    assert wilson_interval(0.8, 17, 0.99)[0] < low and wilson_interval(0.8, 17, 0.99)[1] > high
    assert LEVEL_OF_THE_INTERVALS == 0.95


def test_wilson_s_interval_refuses_a_share_that_rests_on_nothing():
    with pytest.raises(ValueError, match="rests on at least one unit"):
        wilson_interval(0.5, 0, 0.95)


def test_where_every_image_is_right_the_resampling_interval_has_no_width_and_wilson_s_has_one():
    # Five women, eight images, every one predicted correctly: whichever women a resampling draws, the accuracy is 1.
    labels = np.array([0, 0, 1, 2, 2, 0, 1, 2])
    women = ["a", "a", "b", "c", "c", "d", "e", "e"]
    values, draws = numbers_and_draws_of_one_study({"model": labels.copy()}, labels, women, random_numbers_for_a_study(0, "TINY"), 200, 3)
    position_of_the_accuracy = [position for position, (statistic, _p, _t, _s) in enumerate(NAMES) if statistic == "accuracy"][0]
    assert values["model"][position_of_the_accuracy] == 1.0
    assert percentile_interval(draws["model"][:, position_of_the_accuracy]) == (1.0, 1.0)
    low, high = wilson_interval(1.0, 5, 0.95)
    assert low == pytest.approx(5 / (5 + Z * Z)) and low < 0.6 and high == 1.0


# --------------------------------------------------------------------------- the reported values and counts

@pytest.mark.parametrize("run_name", list(SHARPNESS.keys()))
def test_reported_shares_and_what_they_rest_on_equal_the_plainest_computation(made_up, run_name):
    image_rows = predictions_of(made_up, run_name)
    for study in ["ALPHA", "BETA B", "GAMMA"]:
        expected = plain_shares([row for row in image_rows if study_of(row) == study])
        assert len(expected) == 13
        for (statistic, class_name), (numerator, denominator, women) in expected.items():
            reported = number_row(made_up, run_name, study, statistic, true=class_name)
            what = (run_name, study, statistic, class_name)
            assert same(float(reported["value"]), share_of(numerator, denominator)), what
            assert (int(reported["images_in_the_numerator"]), int(reported["images_in_the_denominator"]),
                    int(reported["women_in_the_denominator"])) == (numerator, denominator, women), what
        for predicted_label, predicted_name in enumerate(CLASS_NAMES):
            for true_label, true_name in enumerate(CLASS_NAMES):
                count = sum(1 for row in image_rows
                            if study_of(row) == study and row["predicted"] == predicted_label and row["label"] == true_label)
                reported = number_row(made_up, run_name, study, THE_COUNT, predicted_name, true_name)
                assert float(reported["value"]) == count


def test_each_wilson_interval_in_the_file_is_the_one_its_share_and_its_women_give(made_up):
    shares = [row for row in made_up["numbers"] if row["statistic"] != THE_COUNT]
    assert len(shares) == 3 * len(SHARPNESS) * 13
    for row in shares:
        share, women = float(row["value"]), int(row["women_in_the_denominator"])
        if women == 0:
            assert math.isnan(share) and row["wilson_interval_low"] == row["wilson_interval_high"] == "nan"
            continue
        plain_low, plain_high = plain_wilson(share, women)
        assert float(row["wilson_interval_low"]) == pytest.approx(plain_low, abs=1e-12)
        assert float(row["wilson_interval_high"]) == pytest.approx(plain_high, abs=1e-12)
        assert float(row["wilson_interval_low"]) <= share <= float(row["wilson_interval_high"])
        # the women of a denominator are never more than its images, nor more than the women of the study
        assert women <= int(row["images_in_the_denominator"]) and women <= int(row["women_of_the_study"])
    # a count is no share: it has no numerator, no denominator and no Wilson interval
    for row in made_up["numbers"]:
        if row["statistic"] == THE_COUNT:
            assert [row[column] for column in ["images_in_the_numerator", "images_in_the_denominator", "women_in_the_denominator",
                                               "wilson_interval_low", "wilson_interval_high"]] == [""] * 5


def test_the_counts_of_each_study_equal_plain_counts_and_add_up(made_up):
    rows = made_up["rows"]
    assert [row["study"] for row in made_up["counts"]] == ["ALPHA", "BETA B", "GAMMA"]
    for counts in made_up["counts"]:
        of_study = [row for row in rows if study_of(row) == counts["study"]]
        assert int(counts["images"]) == len(of_study)
        assert int(counts["women"]) == len({row["woman"] for row in of_study})
        most_severe = {}
        for row in of_study:
            most_severe[row["woman"]] = max(most_severe.get(row["woman"], 0), row["label"])
        for label, class_name in enumerate(CLASS_NAMES):
            assert int(counts[f"images_truly_{class_name}"]) == sum(1 for row in of_study if row["label"] == label)
            assert int(counts[f"women_whose_most_severe_label_is_{class_name}"]) == sum(1 for value in most_severe.values() if value == label)
    assert sum(int(counts["images"]) for counts in made_up["counts"]) == len(rows)
    assert sum(int(counts["women"]) for counts in made_up["counts"]) == 150
    # every row of by_study.csv carries the counts of its study
    for row in made_up["numbers"]:
        counts = [one for one in made_up["counts"] if one["study"] == row["study"]][0]
        assert (row["images_of_the_study"], row["women_of_the_study"]) == (counts["images"], counts["women"])


def test_the_file_has_every_number_of_every_model_in_every_study_once(made_up):
    assert list(made_up["numbers"][0].keys()) == BY_STUDY_FILE_COLUMNS
    keys = [(row["study"], row["run_name"], row["statistic"], row["predicted_class"], row["true_class"]) for row in made_up["numbers"]]
    assert len(keys) == len(set(keys)) == 3 * len(SHARPNESS) * len(NAMES)
    assert made_up["record"]["numbers_written"] == len(keys)
    assert made_up["record"]["studies"] == ["ALPHA", "BETA B", "GAMMA"]


# --------------------------------------------------------------------------- the resampling

def images_of_one_study(made_up, run_name, study):
    """One study's images of one model, in the order of the image names: (image rows, predicted, labels, women)."""
    image_rows = sorted((row for row in predictions_of(made_up, run_name) if study_of(row) == study), key=lambda row: row["image_name"])
    return (image_rows, np.array([row["predicted"] for row in image_rows]), np.array([row["label"] for row in image_rows]),
            [row["woman"] for row in image_rows])


@pytest.mark.parametrize("study", ["ALPHA", "GAMMA"])
def test_a_draw_equals_the_plainest_computation_on_the_women_it_drew(made_up, study):
    run_name = "resnet50_supervised_seed0"
    image_rows, predicted, labels, women = images_of_one_study(made_up, run_name, study)
    _values, draws = numbers_and_draws_of_one_study(
        {run_name: predicted}, labels, women, random_numbers_for_a_study(0, study), 5, 3)
    # the same women again, drawn here with the same stream of random numbers
    women_in_order = sorted(set(women))
    random_generator = random_numbers_for_a_study(0, study)
    for draw_number in range(5):
        times_drawn = dict(zip(women_in_order, draw_weights_of_women(len(women_in_order), random_generator)))
        assert sum(times_drawn.values()) == len(women_in_order)            # the study keeps its number of women
        listed_as_often_as_drawn = [row for row in image_rows for _ in range(times_drawn[row["woman"]])]
        expected = plain_shares(listed_as_often_as_drawn)
        for position, (statistic, _predicted, true, _set) in enumerate(NAMES):
            if statistic == THE_COUNT:
                continue
            numerator, denominator, _women = expected[(statistic, "" if true is None else CLASS_NAMES[true])]
            assert same(draws[run_name][draw_number, position], share_of(numerator, denominator)), (draw_number, statistic, true)


def test_the_run_s_resampling_intervals_are_the_percentiles_of_its_own_draws(made_up):
    run_name, study = "densenet121_dino_seed0", "BETA B"
    _image_rows, predicted, labels, women = images_of_one_study(made_up, run_name, study)
    _values, draws = numbers_and_draws_of_one_study(
        {run_name: predicted}, labels, women, random_numbers_for_a_study(made_up["analysis_config"]["analysis_seed"], study),
        NUMBER_OF_DRAWS, 3)
    for position, (statistic, _predicted, true, _set) in enumerate(NAMES):
        if statistic == THE_COUNT:
            continue
        reported = number_row(made_up, run_name, study, statistic, true="" if true is None else CLASS_NAMES[true])
        existing = draws[run_name][:, position][~np.isnan(draws[run_name][:, position])]
        assert int(reported["draws_in_which_it_existed"]) == len(existing)
        low, high = np.percentile(existing, [2.5, 97.5])
        assert float(reported["resampling_interval_low"]) == pytest.approx(low, abs=1e-12)
        assert float(reported["resampling_interval_high"]) == pytest.approx(high, abs=1e-12)


def test_each_study_has_its_own_random_numbers_kept_apart_from_the_other_purposes():
    assert PURPOSE_RESAMPLING_WITHIN_A_STUDY not in [PURPOSE_SPLIT, PURPOSE_RESAMPLING_OF_WOMEN]
    first = random_numbers_for_a_study(0, "ALPHA").integers(0, 10**9, size=5)
    assert list(first) == list(random_numbers_for_a_study(0, "ALPHA").integers(0, 10**9, size=5))
    assert list(first) != list(random_numbers_for_a_study(0, "BETA B").integers(0, 10**9, size=5))
    assert list(first) != list(random_numbers_for_a_study(1, "ALPHA").integers(0, 10**9, size=5))


# --------------------------------------------------------------------------- one study with every image: item 7 of the additions

def test_with_one_study_the_values_are_those_of_item_7_of_the_additions(tmp_path):
    made_up = build_made_up(str(tmp_path), study_of_woman_number=lambda woman_number: "ONLY")
    by_study_quietly(made_up["config"])
    with contextlib.redirect_stdout(io.StringIO()):
        run_additions({"six_experiments_folder": made_up["analysis_folder"], "class_between_the_two_others": "Indeterminate",
                       "class_not_to_miss": "Severe", "class_that_needs_no_review": "Normal",
                       "output_folder": os.path.join(str(tmp_path), "additions")}, "made-up commit of the additions")
    additions = [row for row in read_csv_rows(os.path.join(str(tmp_path), "additions", "additions.csv"))
                 if row["conformal_version"] == "none"]
    by_study = read_csv_rows(os.path.join(made_up["config"]["output_folder"], "by_study.csv"))
    assert len(additions) == len(by_study) > 0
    value_in_the_additions = {(row["run_name"], row["statistic"], row["predicted_class"], row["true_class"]): row["value"]
                              for row in additions}
    for row in by_study:
        assert row["study"] == "ONLY"
        assert row["value"] == value_in_the_additions[(row["run_name"], row["statistic"], row["predicted_class"], row["true_class"])]


# --------------------------------------------------------------------------- what the script refuses

def fresh_config(made_up, tmp_path, **changes):
    return dict(made_up["config"], output_folder=os.path.join(str(tmp_path), "by_study_again"), **changes)


def refused_and_nothing_written(config, message):
    with pytest.raises(ValueError, match=message):
        by_study_quietly(config)
    assert not os.path.exists(config["output_folder"])


def test_it_refuses_a_table_with_another_hash(made_up, tmp_path):
    refused_and_nothing_written(fresh_config(made_up, tmp_path, table_sha256="0" * 64), "not the expected table")


def changed_table(made_up, tmp_path, change):
    """Write a copy of the made-up table in which `change` has altered the rows; returns the config that points at it."""
    table_rows = [dict(row) for row in made_up["table_rows"]]
    change(table_rows)
    table_csv = os.path.join(str(tmp_path), "changed_table.csv")
    return fresh_config(made_up, tmp_path, table_csv=table_csv, table_sha256=write_table(table_csv, table_rows))


def analysed(table_rows):
    return [row for row in table_rows if row["dataset"] == "test2"]


def test_it_refuses_a_table_that_lacks_an_analysed_image(made_up, tmp_path):
    def change(table_rows):
        table_rows.remove(analysed(table_rows)[0])
    refused_and_nothing_written(changed_table(made_up, tmp_path, change),
                                "1 of the .* analysed images are not in the table")


def test_it_refuses_a_table_with_an_image_of_the_partition_that_was_not_analysed(made_up, tmp_path):
    def change(table_rows):
        table_rows.append({"MASKED_IMG_ID": "ONE_MORE.jpg", "CC_ST": 0, "dataset": "test2",
                           "STUDY": "GAMMA", "ID": "8000", "x1": 0, "x2": 10, "y1": 0, "y2": 10})
    refused_and_nothing_written(changed_table(made_up, tmp_path, change),
                                "not every image of the partition was analysed")


def test_it_refuses_a_table_in_which_an_analysed_image_is_of_another_partition(made_up, tmp_path):
    def change(table_rows):
        # all images of one woman, so that the table itself stays in order (no woman in two partitions)
        woman = (analysed(table_rows)[0]["STUDY"], analysed(table_rows)[0]["ID"])
        for row in table_rows:
            if (row["STUDY"], row["ID"]) == woman:
                row["dataset"] = "test"
    refused_and_nothing_written(changed_table(made_up, tmp_path, change),
                                "analysed images are not in the table as images of the partition test2")


def test_it_refuses_a_table_with_another_label_for_an_image(made_up, tmp_path):
    def change(table_rows):
        row = analysed(table_rows)[0]
        row["CC_ST"] = (int(row["CC_ST"]) + 1) % 3
    refused_and_nothing_written(changed_table(made_up, tmp_path, change),
                                "1 images have another label and 0 another woman")


def test_it_refuses_a_table_with_another_study_for_a_woman(made_up, tmp_path):
    def change(table_rows):
        woman = ("ALPHA", analysed([row for row in table_rows if row["STUDY"] == "ALPHA"])[0]["ID"])
        for row in table_rows:
            if (row["STUDY"], row["ID"]) == woman and row["dataset"] == "test2":
                row["STUDY"] = "GAMMA"
    # The woman of a prediction file is her study together with her number, so another study is another woman.
    refused_and_nothing_written(changed_table(made_up, tmp_path, change),
                                "0 images have another label and [1-3] another woman")


def test_the_study_lookup_refuses_a_woman_with_images_in_two_studies():
    table_rows = [{"image_name": "a.jpg", "partition": "test2", "label": 0, "woman": "w", "study": "ALPHA"},
                  {"image_name": "b.jpg", "partition": "test2", "label": 0, "woman": "w", "study": "GAMMA"}]
    with pytest.raises(ValueError, match="1 women have images in more than one study"):
        study_of_each_image(["a.jpg", "b.jpg"], np.array([0, 0]), ["w", "w"], table_rows, "test2")


def test_the_study_comes_from_the_image_s_name_and_not_from_the_order_of_rows():
    # The table's rows are in another order than the images, and the studies are in no order at all.
    table_rows = [{"image_name": "b.jpg", "partition": "test2", "label": 1, "woman": "v", "study": "ALPHA"},
                  {"image_name": "e.jpg", "partition": "train", "label": 0, "woman": "u", "study": "ALPHA"},
                  {"image_name": "d.jpg", "partition": "test2", "label": 2, "woman": "x", "study": "ALPHA"},
                  {"image_name": "a.jpg", "partition": "test2", "label": 0, "woman": "w", "study": "GAMMA"},
                  {"image_name": "c.jpg", "partition": "test2", "label": 0, "woman": "y", "study": "BETA B"}]
    studies = study_of_each_image(["a.jpg", "b.jpg", "c.jpg", "d.jpg"], np.array([0, 1, 0, 2]), ["w", "v", "y", "x"], table_rows, "test2")
    assert studies == ["GAMMA", "ALPHA", "BETA B", "ALPHA"]


def test_it_refuses_prediction_files_that_are_not_those_of_the_analysis(tmp_path):
    made_up = build_made_up(str(tmp_path))
    record_path = os.path.join(made_up["analysis_folder"], "analysis_record.json")
    with open(record_path) as record_file:
        record = json.load(record_file)
    record["models"][0]["prediction_file_sha256"] = "0" * 64
    with open(record_path, "w") as record_file:
        json.dump(record, record_file)
    with pytest.raises(ValueError, match="is not the one the six experiments were made from"):
        by_study_quietly(made_up["config"])
    assert not os.path.exists(made_up["config"]["output_folder"])


def test_it_refuses_an_analysis_that_left_out_the_images_whose_box_was_cut(tmp_path):
    made_up = build_made_up(str(tmp_path))
    config_path = os.path.join(made_up["analysis_folder"], "effective_config.json")
    with open(config_path) as config_file:
        effective = json.load(config_file)
    effective["config"]["leave_out_images_whose_box_was_cut"] = True
    with open(config_path, "w") as config_file:
        json.dump(effective, config_file)
    with pytest.raises(ValueError, match="written for an analysis of all images"):
        by_study_quietly(made_up["config"])
    assert not os.path.exists(made_up["config"]["output_folder"])


def test_it_refuses_an_output_folder_that_is_not_empty(made_up):
    with pytest.raises(RuntimeError, match="already holds"):
        by_study_quietly(made_up["config"])


def test_the_config_has_exactly_its_keys(tmp_path):
    for config in [{key: "x" for key in CONFIG_KEYS[:-1]}, dict({key: "x" for key in CONFIG_KEYS}, one_more="x")]:
        path = os.path.join(str(tmp_path), "config.json")
        with open(path, "w") as config_file:
            json.dump(config, config_file)
        with pytest.raises(ValueError, match="by-study config"):
            load_by_study_config(path)


def test_the_configs_of_the_five_seeds_differ_in_the_seed_only():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    configs = [load_by_study_config(os.path.join(repo_root, "configs", f"stage4_by_study_seed{seed}.json")) for seed in range(5)]
    for seed, config in enumerate(configs):
        additions = json.load(open(os.path.join(repo_root, "configs", f"stage4_reviewer_additions_seed{seed}.json")))
        assert config["six_experiments_folder"] == additions["six_experiments_folder"]
        assert config["output_folder"] == os.path.join(os.path.dirname(additions["output_folder"]), f"by_study_seed{seed}")
        assert (config["table_csv"], config["table_sha256"]) == (configs[0]["table_csv"], configs[0]["table_sha256"])
    # the table of the analysis plan, section 2
    assert configs[0]["table_sha256"] == "7b26a7ae9cf8e814cf1f7d002e76560e450790568606f79bc06445e2d93a1757"


# --------------------------------------------------------------------------- what leaves the server

def test_nothing_that_is_written_or_printed_names_a_woman_or_an_image(made_up):
    output_folder = made_up["config"]["output_folder"]
    names_of_women = {row["woman"] for row in made_up["rows"]}
    texts = {"printed": made_up["printed"]}
    for file_name in sorted(os.listdir(output_folder)):
        if file_name in ["pip_freeze.txt", "environment.json"]:
            continue
        texts[file_name] = open(os.path.join(output_folder, file_name)).read()
    assert sorted(texts.keys()) == ["by_study.csv", "by_study_record.json", "by_study_report.txt", "counts_by_study.csv",
                                    "effective_config.json", "printed", "run_start.json"]
    for name, text in texts.items():
        assert "MADE_UP_" not in text and "OTHER_" not in text, name            # no image name
        assert not any(woman in text for woman in names_of_women), name         # no woman


def test_the_report_shows_every_study_and_every_model(made_up):
    report = made_up["report"]
    for study in ["ALPHA", "BETA B", "GAMMA"]:
        assert study in report
    for run_name in SHARPNESS:
        assert run_name in report
    for title in ["Normal against the two other classes", "Severe against the two other classes", "Accuracy over the three classes"]:
        assert title in report
    # a share of the report is the share of the file with its counts and its Wilson interval, rounded
    row = number_row(made_up, "resnet50_dino_seed0", "ALPHA", "sensitivity", true="Severe")
    assert (f"{row['images_in_the_numerator']}/{row['images_in_the_denominator']} = {float(row['value']):.3f} "
            f"[{float(row['wilson_interval_low']):.3f}, {float(row['wilson_interval_high']):.3f}]") in report
    row = number_row(made_up, "resnet50_dino_seed0", "GAMMA", "accuracy")
    assert f"{float(row['value']):.3f} [{float(row['wilson_interval_low']):.3f}, {float(row['wilson_interval_high']):.3f}]" in report
