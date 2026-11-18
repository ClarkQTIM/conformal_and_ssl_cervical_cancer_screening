"""
Tests of the splits by woman (stage4/splits.py): strata, how many women calibrate, that a split
keeps every woman on one side, that splits can be drawn again, and what is written about them.

All women here are made up.
"""

import csv
import json

import numpy as np
import pytest

from stage4.splits import (
    PURPOSE_RESAMPLING_OF_WOMEN,
    PURPOSE_SPLIT,
    check_no_woman_is_on_both_sides,
    describe_splits,
    draw_one_split,
    draw_splits,
    images_that_calibrate,
    number_of_calibration_women,
    random_numbers_for,
    stratum_of_each_woman,
    women_with_more_than_one_label,
    write_splits,
)

# Five made-up women with eight images. Woman C has images of two labels.
WOMEN_OF_IMAGES = ["MADE_UP|A", "MADE_UP|A", "MADE_UP|B", "MADE_UP|C", "MADE_UP|C", "MADE_UP|C", "MADE_UP|D", "MADE_UP|E"]
LABELS_OF_IMAGES = [0, 0, 1, 0, 2, 0, 2, 0]


def made_up_strata(women_in_each_stratum):
    """For example {0: 10, 1: 5}: ten women in stratum 0 and five in stratum 1, with made-up names."""
    return {
        f"MADE_UP|{stratum}_{number:03d}": stratum
        for stratum, how_many in women_in_each_stratum.items()
        for number in range(how_many)
    }


# --------------------------------------------------------------------------- strata

def test_the_stratum_of_a_woman_is_her_most_severe_label():
    assert stratum_of_each_woman(WOMEN_OF_IMAGES, LABELS_OF_IMAGES) == {
        "MADE_UP|A": 0, "MADE_UP|B": 1, "MADE_UP|C": 2, "MADE_UP|D": 2, "MADE_UP|E": 0,
    }


def test_the_stratum_does_not_depend_on_the_order_of_the_images():
    backwards = stratum_of_each_woman(list(reversed(WOMEN_OF_IMAGES)), list(reversed(LABELS_OF_IMAGES)))
    assert backwards == stratum_of_each_woman(WOMEN_OF_IMAGES, LABELS_OF_IMAGES)


def test_women_with_more_than_one_label_are_counted():
    assert women_with_more_than_one_label(WOMEN_OF_IMAGES, LABELS_OF_IMAGES) == 1          # woman C: labels 0 and 2


# --------------------------------------------------------------------------- how many women calibrate

def test_number_of_calibration_women_on_the_examples_of_its_docstring():
    assert number_of_calibration_women(10, 0.2) == 2
    assert number_of_calibration_women(7, 0.2) == 1        # 1.4
    assert number_of_calibration_women(8, 0.2) == 2        # 1.6
    assert number_of_calibration_women(2, 0.2) == 0        # 0.4
    assert number_of_calibration_women(0, 0.2) == 0


def test_a_half_is_rounded_up_also_when_it_comes_out_a_hair_below_itself():
    assert number_of_calibration_women(5, 0.5) == 3        # 2.5
    assert 0.29 * 50 < 14.5                                # it is 14.5, and comes out as 14.499999999999998
    assert number_of_calibration_women(50, 0.29) == 15


def test_with_one_fifth_the_small_addition_changes_nothing():
    for number_of_women in range(0, 5001):
        nearest = (2 * number_of_women + 5) // 10          # one fifth, rounded to the nearest, in whole numbers only
        assert number_of_calibration_women(number_of_women, 0.2) == nearest


# --------------------------------------------------------------------------- one split

def test_a_split_takes_one_fifth_of_each_stratum():
    strata = made_up_strata({0: 10, 1: 5, 2: 7})           # one fifth: 2, 1 and 1 (1.4)
    calibration_women = draw_one_split(strata, 0.2, random_numbers_for(0, PURPOSE_SPLIT, 0))
    assert len(calibration_women) == 4
    assert sum(1 for woman in calibration_women if strata[woman] == 0) == 2
    assert sum(1 for woman in calibration_women if strata[woman] == 1) == 1
    assert sum(1 for woman in calibration_women if strata[woman] == 2) == 1


def test_the_same_seed_and_number_give_the_same_split_and_another_number_another_split():
    strata = made_up_strata({0: 40, 1: 30, 2: 30})
    first = draw_one_split(strata, 0.2, random_numbers_for(0, PURPOSE_SPLIT, 3))
    again = draw_one_split(strata, 0.2, random_numbers_for(0, PURPOSE_SPLIT, 3))
    other_number = draw_one_split(strata, 0.2, random_numbers_for(0, PURPOSE_SPLIT, 4))
    other_seed = draw_one_split(strata, 0.2, random_numbers_for(1, PURPOSE_SPLIT, 3))
    assert first == again
    assert first != other_number
    assert first != other_seed


def test_a_split_does_not_depend_on_the_order_in_which_the_women_are_given():
    strata = made_up_strata({0: 40, 1: 30, 2: 30})
    backwards = dict(reversed(list(strata.items())))
    assert draw_one_split(strata, 0.2, random_numbers_for(0, PURPOSE_SPLIT, 3)) == \
        draw_one_split(backwards, 0.2, random_numbers_for(0, PURPOSE_SPLIT, 3))


def test_the_splits_and_the_resampling_of_women_do_not_share_random_numbers():
    for_a_split = random_numbers_for(0, PURPOSE_SPLIT, 0).random(5)
    for_a_resampling = random_numbers_for(0, PURPOSE_RESAMPLING_OF_WOMEN, 0).random(5)
    assert not np.array_equal(for_a_split, for_a_resampling)


# --------------------------------------------------------------------------- many splits

def test_split_number_17_is_the_same_whether_20_or_100_splits_are_drawn():
    strata = made_up_strata({0: 40, 1: 30, 2: 30})
    twenty = draw_splits(strata, 0.2, 20, analysis_seed=0)
    hundred = draw_splits(strata, 0.2, 100, analysis_seed=0)
    assert len(twenty) == 20 and len(hundred) == 100
    assert twenty == hundred[:20]
    assert len({frozenset(calibration_women) for calibration_women in hundred}) == 100          # all different


def test_every_woman_calibrates_in_about_one_fifth_of_many_splits():
    strata = made_up_strata({0: 20, 1: 10})
    splits = draw_splits(strata, 0.2, 2000, analysis_seed=0)
    for woman in strata:
        share = sum(1 for calibration_women in splits if woman in calibration_women) / 2000
        assert share == pytest.approx(0.2, abs=0.04)


# --------------------------------------------------------------------------- images follow their woman

def test_all_images_of_a_woman_go_where_she_goes():
    calibrates = images_that_calibrate(WOMEN_OF_IMAGES, {"MADE_UP|C", "MADE_UP|E"})
    assert calibrates.tolist() == [False, False, False, True, True, True, False, True]
    check_no_woman_is_on_both_sides(WOMEN_OF_IMAGES, calibrates)                # passes


def test_a_woman_on_both_sides_is_noticed():
    calibrates = images_that_calibrate(WOMEN_OF_IMAGES, {"MADE_UP|C"})
    calibrates[4] = False                                                       # one of woman C's three images moved by hand
    with pytest.raises(ValueError, match="1 women have images in both"):
        check_no_woman_is_on_both_sides(WOMEN_OF_IMAGES, calibrates)


def test_a_split_by_image_as_in_2024_would_be_refused():
    calibrates = np.array([True, False, False, False, False, False, False, False])        # woman A's two images on two sides
    with pytest.raises(ValueError, match="both the calibration and the evaluation part"):
        check_no_woman_is_on_both_sides(WOMEN_OF_IMAGES, calibrates)


# --------------------------------------------------------------------------- what is written about the splits

def test_the_description_holds_counts_and_names_no_woman():
    splits = [{"MADE_UP|C"}, {"MADE_UP|A"}, {"MADE_UP|C"}]
    description = describe_splits(WOMEN_OF_IMAGES, LABELS_OF_IMAGES, splits, number_of_classes=3)
    assert description["number_of_splits"] == 3
    assert description["women"] == 5
    assert description["images"] == 8
    assert description["women_in_each_stratum"] == {"0": 2, "1": 1, "2": 2}
    assert description["women_with_images_of_more_than_one_label"] == 1
    assert description["calibration_women_in_a_split"] == {"smallest": 1, "mean": 1.0, "largest": 1}
    # woman C has three images, woman A two
    assert description["calibration_images_in_a_split"] == {"smallest": 2, "mean": pytest.approx(8 / 3), "largest": 3}
    # woman C: two images of label 0 and one of label 2; woman A: two of label 0
    assert description["calibration_images_of_each_class_in_a_split"]["0"] == {"smallest": 2, "mean": 2.0, "largest": 2}
    assert description["calibration_images_of_each_class_in_a_split"]["2"] == {"smallest": 0, "mean": pytest.approx(2 / 3), "largest": 1}
    assert description["different_splits"] == 2
    assert "MADE_UP" not in json.dumps(description)


def test_the_split_file_has_one_row_for_every_woman_in_every_split(tmp_path):
    strata = stratum_of_each_woman(WOMEN_OF_IMAGES, LABELS_OF_IMAGES)
    split_csv = tmp_path / "splits.csv"
    write_splits(split_csv, strata, [{"MADE_UP|C"}, {"MADE_UP|A", "MADE_UP|D"}])
    with open(split_csv, newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 2 * 5
    assert rows[0] == {"split": "0", "woman": "MADE_UP|A", "stratum": "0", "side": "evaluation"}
    assert [row["woman"] for row in rows if row["side"] == "calibration"] == ["MADE_UP|C", "MADE_UP|A", "MADE_UP|D"]
    assert [row["split"] for row in rows if row["side"] == "calibration"] == ["0", "1", "1"]
