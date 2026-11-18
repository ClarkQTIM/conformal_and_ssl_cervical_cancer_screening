"""
Tests of the prediction file (stage3/prediction_file.py): its columns, the mean of the Monte Carlo
passes, and the checks made when a file is read.

Every example has three classes and two Monte Carlo passes, with numbers that can be followed by hand.
"""

import csv

import pytest

from stage3.prediction_file import (
    build_prediction_row,
    mean_of_passes,
    prediction_file_columns,
    read_prediction_file,
    write_prediction_file,
)

INPUT_LIST_ROW = {
    "image_name": "made_up_a.jpg", "image_path": "/made/up/made_up_a.jpg", "partition": "test2", "label": 2,
    "x1": 1, "x2": 9, "y1": 1, "y2": 9, "woman": "MADE_UP|a", "box_was_cut": 0,
}
PLAIN = [0.5, 0.25, 0.25]
PASSES = [[0.6, 0.3, 0.1], [0.2, 0.5, 0.3]]            # their mean, class by class: 0.4, 0.4, 0.2


def made_up_rows():
    first = build_prediction_row(INPUT_LIST_ROW, PLAIN, PASSES)
    second_input = dict(INPUT_LIST_ROW, image_name="made_up_b.jpg", woman="MADE_UP|b", label=0, box_was_cut=1)
    second = build_prediction_row(second_input, [0.125, 0.75, 0.125], [[1.0, 0.0, 0.0], [0.5, 0.5, 0.0]])
    return [first, second]


def write_raw(path, rows):
    """Write rows as they are, without the writer's own checks, to make files that are wrong on purpose."""
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def test_columns_for_three_classes_and_two_passes():
    assert prediction_file_columns(number_of_classes=3, number_of_passes=2) == [
        "image_name", "partition", "label", "woman", "box_was_cut",
        "plain_p0", "plain_p1", "plain_p2",
        "mc_mean_p0", "mc_mean_p1", "mc_mean_p2",
        "mc00_p0", "mc00_p1", "mc00_p2",
        "mc01_p0", "mc01_p1", "mc01_p2",
    ]
    # the real file: 5 identity columns, 3 for the plain pass, 3 for the mean, 50 passes of 3
    assert len(prediction_file_columns(number_of_classes=3, number_of_passes=50)) == 5 + 3 + 3 + 150


def test_mean_of_passes_on_the_example_of_its_docstring():
    assert mean_of_passes(PASSES) == pytest.approx([0.4, 0.4, 0.2])
    assert mean_of_passes([[0.7, 0.2, 0.1]]) == [0.7, 0.2, 0.1]          # one pass: the mean is that pass


def test_a_row_holds_the_identity_the_plain_pass_the_mean_and_every_pass():
    row = build_prediction_row(INPUT_LIST_ROW, PLAIN, PASSES)
    assert row["image_name"] == "made_up_a.jpg" and row["partition"] == "test2" and row["label"] == 2
    assert "image_path" not in row                                      # the file does not repeat the path
    assert [row["plain_p0"], row["plain_p1"], row["plain_p2"]] == PLAIN
    assert [row["mc_mean_p0"], row["mc_mean_p1"], row["mc_mean_p2"]] == pytest.approx([0.4, 0.4, 0.2])
    assert [row["mc00_p0"], row["mc00_p1"], row["mc00_p2"]] == [0.6, 0.3, 0.1]
    assert [row["mc01_p0"], row["mc01_p1"], row["mc01_p2"]] == [0.2, 0.5, 0.3]


def test_what_is_written_is_read_back_digit_for_digit(tmp_path):
    path = str(tmp_path / "predictions.csv")
    rows = made_up_rows()
    write_prediction_file(path, rows, number_of_classes=3, number_of_passes=2)
    read_back = read_prediction_file(path, number_of_classes=3, number_of_passes=2)

    assert len(read_back) == 2
    assert read_back[0]["image_name"] == "made_up_a.jpg" and read_back[0]["label"] == 2 and read_back[0]["box_was_cut"] == 0
    assert read_back[1]["woman"] == "MADE_UP|b" and read_back[1]["label"] == 0 and read_back[1]["box_was_cut"] == 1
    assert read_back[0]["plain"] == PLAIN
    assert read_back[0]["passes"] == PASSES
    assert read_back[0]["mc_mean"] == mean_of_passes(PASSES)            # exactly: every digit was written
    # a number that has no short decimal form comes back unchanged too
    awkward = build_prediction_row(INPUT_LIST_ROW, [1 / 3, 1 / 3, 1 / 3], [[1 / 3, 1 / 3, 1 / 3], [0.1, 0.2, 0.7]])
    write_prediction_file(path, [awkward], number_of_classes=3, number_of_passes=2)
    assert read_prediction_file(path, 3, 2)[0]["plain"] == [1 / 3, 1 / 3, 1 / 3]


def test_a_file_with_other_columns_is_refused(tmp_path):
    path = str(tmp_path / "predictions.csv")
    write_prediction_file(path, made_up_rows(), number_of_classes=3, number_of_passes=2)
    with pytest.raises(ValueError, match="expected columns"):
        read_prediction_file(path, number_of_classes=3, number_of_passes=50)       # the file has 2 passes, not 50
    renamed = [{("soft_mc_prediction" if name == "mc_mean_p0" else name): value for name, value in row.items()}
               for row in made_up_rows()]
    write_raw(path, renamed)
    with pytest.raises(ValueError, match="expected columns"):
        read_prediction_file(path, number_of_classes=3, number_of_passes=2)


def test_an_image_that_appears_twice_is_refused(tmp_path):
    path = str(tmp_path / "predictions.csv")
    rows = made_up_rows()
    write_prediction_file(path, [rows[0], rows[1], rows[0]], number_of_classes=3, number_of_passes=2)
    with pytest.raises(ValueError, match="row 3: this image is in the prediction file more than once"):
        read_prediction_file(path, 3, 2)


def test_numbers_that_are_not_probabilities_are_refused(tmp_path):
    path = str(tmp_path / "predictions.csv")

    too_large = made_up_rows()
    too_large[1]["plain_p0"] = 1.5
    write_raw(path, too_large)
    with pytest.raises(ValueError, match="row 2: a probability of the plain pass is not a number between 0 and 1"):
        read_prediction_file(path, 3, 2)

    not_adding_up = made_up_rows()
    not_adding_up[0]["mc01_p2"] = 0.4                    # 0.2 + 0.5 + 0.4 = 1.1
    write_raw(path, not_adding_up)
    with pytest.raises(ValueError, match="row 1: the probabilities of the Monte Carlo passes do not add up to 1"):
        read_prediction_file(path, 3, 2)

    not_a_number = made_up_rows()
    not_a_number[0]["plain_p1"] = "nan"
    write_raw(path, not_a_number)
    with pytest.raises(ValueError, match="row 1: a probability of the plain pass"):
        read_prediction_file(path, 3, 2)


def test_a_stored_mean_that_is_not_the_mean_of_the_passes_is_refused(tmp_path):
    """The mean of the example is 0.4, 0.4, 0.2. A file that says 0.5, 0.3, 0.2 adds up to 1 and is still refused."""
    path = str(tmp_path / "predictions.csv")
    rows = made_up_rows()
    rows[0]["mc_mean_p0"] = 0.5
    rows[0]["mc_mean_p1"] = 0.3
    write_raw(path, rows)
    with pytest.raises(ValueError, match="row 1: the stored Monte Carlo mean is not the mean of the stored passes"):
        read_prediction_file(path, 3, 2)


def test_a_label_that_is_not_a_class_and_an_empty_file_are_refused(tmp_path):
    path = str(tmp_path / "predictions.csv")
    rows = made_up_rows()
    rows[1]["label"] = 3
    write_raw(path, rows)
    with pytest.raises(ValueError, match="row 2: the label is not one of the 3 classes"):
        read_prediction_file(path, 3, 2)
    write_prediction_file(path, [], number_of_classes=3, number_of_passes=2)
    with pytest.raises(ValueError, match="no rows"):
        read_prediction_file(path, 3, 2)


def test_the_writer_refuses_a_row_with_a_missing_or_an_extra_column(tmp_path):
    path = str(tmp_path / "predictions.csv")
    row = made_up_rows()[0]
    del row["mc01_p2"]
    with pytest.raises(ValueError, match="exactly the columns"):
        write_prediction_file(path, [row], number_of_classes=3, number_of_passes=2)
