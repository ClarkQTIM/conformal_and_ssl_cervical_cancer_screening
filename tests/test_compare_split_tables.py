"""
Tests of the comparison of two split tables (stage2/compare_split_tables.py), on two small made-up tables
whose differences are planted one by one, so that every count can be checked by hand.
"""

import csv

from stage2.compare_split_tables import compare_the_pair, count_pairs, count_values, format_report, survey_one_table

COLUMNS = ["MASKED_IMG_ID", "CC_ST", "dataset", "STUDY", "ID", "x1", "x2", "y1", "y2"]

#            image name     label  partition  study  woman   x1    x2     y1    y2
FIRST_TABLE = [
    ["madeup_a.jpg", "0", "train", "S1", "w1", "10", "110", "20", "220"],
    ["madeup_b.jpg", "1", "train", "S1", "w1", "10", "110", "20", "220"],
    ["madeup_c.jpg", "2", "train", "S1", "w2", "10", "110", "20", "220"],
    ["madeup_d.jpg", "0", "val",   "S1", "w3", "10", "110", "20", "220"],
    ["madeup_e.jpg", "1", "test",  "S2", "w1", "10", "110", "20", "220"],     # woman w1 of ANOTHER study
    ["madeup_f.jpg", "2", "test2", "S2", "w4", "10", "110", "20", "220"],
    ["madeup_g.jpg", "0", "test2", "S2", "w5", "10", "110", "20", "220"],
    ["madeup_h.jpg", "1", "test2", "S2", "w6", "10", "110", "20", "220"],     # only in the first table
]
# The second table: seven of the same images, with four planted differences, and one image of its own.
SECOND_TABLE = [
    ["madeup_a.jpg", "0.0", "train", "S1", "w1", "10", "110", "20", "220"],   # the same label, written as 0.0
    ["madeup_b.jpg", "2",   "train", "S1", "w1", "10", "110", "20", "220"],   # another label
    ["madeup_c.jpg", "2",   "train", "S1", "w2", "10", "115", "20", "220"],   # box 5 pixels wider
    ["madeup_d.jpg", "0",   "val",   "S1", "w9", "10", "110", "20", "220"],   # another woman
    ["madeup_e.jpg", "1",   "test",  "S2", "w1", "10", "110", "20", "220"],
    ["madeup_f.jpg", "2",   "test",  "S2", "w4", "10", "110", "20", "220"],   # test2 in the first table, test here
    ["madeup_g.jpg", "0",   "test",  "S2", "w5", "10", "110.5", "20", "220"],  # test here too, and a box value with a fraction
    ["madeup_z.jpg", "-1",  "train", "S1", "w7", "", "110", "20", "220"],     # only in the second: label -1, an empty box cell
]


def write_table(path, rows, columns=COLUMNS):
    with open(path, "w", newline="") as table_file:
        writer = csv.writer(table_file)
        writer.writerow(columns)
        writer.writerows(rows)
    return str(path)


def test_count_values_lists_few_values_and_refuses_to_list_many():
    assert count_values(["train", "val", "train"]) == {"train": 2, "val": 1}
    many_different_values = [f"id{number}" for number in range(13)]
    assert count_values(many_different_values) == {"(more than 12 different values; not listed)": 13}
    assert count_pairs(["a", "a", "b"], ["x", "y", "y"], "first:", "second:") == {
        "first: a | second: x": 1, "first: a | second: y": 1, "first: b | second: y": 1}
    assert list(count_pairs(many_different_values, ["x"] * 13, "first:", "second:").values()) == [13]


def test_survey_of_one_table(tmp_path):
    survey, _table = survey_one_table(write_table(tmp_path / "second.csv", SECOND_TABLE))

    assert survey["rows"] == 8 and survey["number_of_columns"] == 9
    assert survey["columns_fine_tuning_needs_that_are_missing"] == []
    assert survey["rows_that_repeat_an_image_name"] == 0
    assert survey["partition_values"] == {"test": 3, "train": 4, "val": 1}
    assert survey["study_values"] == {"S1": 5, "S2": 3}
    assert survey["label_values"] == {"-1": 1, "0": 2, "0.0": 1, "1": 1, "2": 3}
    assert survey["labels_that_are_not_whole_numbers"] == 0            # "0.0" and "-1" are whole numbers
    assert survey["empty_cells_in_the_columns_fine_tuning_needs"]["x1"] == 1
    # Women are counted by study and ID together: w1 of S1 and w1 of S2 are two women.
    assert survey["women"] == 7
    assert survey["women_by_partition"] == {"test": 3, "train": 3, "val": 1}
    assert survey["women_in_more_than_one_partition"] == 0
    assert survey["bounding_boxes"]["x1"] == {"whole numbers": 7, "numbers with a fraction": 0, "empty or not a number": 1, "negative": 0}
    assert survey["bounding_boxes"]["x2"]["numbers with a fraction"] == 1
    assert survey["bounding_boxes"]["boxes with all four numbers"] == 7
    assert survey["bounding_boxes"]["boxes that are empty (x1 >= x2 or y1 >= y2)"] == 0


def test_a_table_without_box_columns_is_said_to_lack_them(tmp_path):
    rows_without_boxes = [row[:5] for row in FIRST_TABLE]
    survey, _table = survey_one_table(write_table(tmp_path / "first.csv", rows_without_boxes, COLUMNS[:5]))
    assert survey["columns_fine_tuning_needs_that_are_missing"] == ["x1", "x2", "y1", "y2"]
    assert "bounding_boxes" not in survey


def test_the_pair_is_compared_by_image_name_and_every_planted_difference_is_counted(tmp_path):
    _survey, first = survey_one_table(write_table(tmp_path / "first.csv", FIRST_TABLE))
    # The second table is written in reverse order: the comparison must not depend on the order of the rows.
    _survey, second = survey_one_table(write_table(tmp_path / "second.csv", list(reversed(SECOND_TABLE))))

    comparison = compare_the_pair(first, second)

    assert comparison["compared"] is True
    assert comparison["images_in_both"] == 7
    assert comparison["images_only_in_the_first"] == 1
    assert comparison["images_only_in_the_second"] == 1
    assert comparison["partition_of_images_only_in_the_first"] == {"test2": 1}
    assert comparison["partition_of_images_only_in_the_second"] == {"train": 1}
    assert comparison["partition_in_the_two_tables"] == {
        "first: test | second: test": 1,
        "first: test2 | second: test": 2,
        "first: train | second: train": 3,
        "first: val | second: val": 1,
    }
    assert comparison["images_with_the_same_label"] == 6               # madeup_b differs; "0" and "0.0" are the same
    assert comparison["label_in_the_two_tables"]["first: 1 | second: 2"] == 1
    assert comparison["images_with_the_same_woman"] == 6               # madeup_d differs
    assert comparison["images_with_the_same_box"] == 5                 # madeup_c and madeup_g differ
    assert comparison["images_with_a_different_box"] == 2
    assert comparison["images_whose_boxes_cannot_be_compared"] == 0
    assert comparison["largest_difference_between_two_boxes_in_pixels"] == 5.0


def test_tables_that_repeat_an_image_name_are_not_compared(tmp_path):
    _survey, first = survey_one_table(write_table(tmp_path / "first.csv", FIRST_TABLE + [FIRST_TABLE[0]]))
    _survey, second = survey_one_table(write_table(tmp_path / "second.csv", SECOND_TABLE))
    comparison = compare_the_pair(first, second)
    assert comparison["compared"] is False
    assert "repeats an image name" in comparison["reason"]


def test_the_report_holds_counts_and_no_image_name_or_id(tmp_path):
    first_survey, first = survey_one_table(write_table(tmp_path / "first.csv", FIRST_TABLE))
    second_survey, second = survey_one_table(write_table(tmp_path / "second.csv", SECOND_TABLE))
    report_text = format_report({
        "written_at_utc": "2026-11-13T00:00:00+00:00", "git_commit": "test",
        "first": first_survey, "second": second_survey, "pair": compare_the_pair(first, second),
    })

    assert "images_in_both: 7" in report_text
    assert "madeup" not in report_text
    for woman_id in ["w1", "w2", "w3", "w4", "w5", "w6", "w7", "w9"]:
        assert woman_id not in report_text
