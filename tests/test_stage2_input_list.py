"""
Tests of reading the table, building the input list and reading it back
(stage2/input_table.py, stage2/build_input_list.py, stage2/input_list.py).

Everything is made up: a small table, small images, invented names. The main points:
a table or an image that is not as expected stops the program with counts and without
names; a single problem row means that no input list is written; and what a run reads
back is what was checked.
"""

import csv
import json

import numpy as np
import pytest
from PIL import Image

from common.run_records import sha256_of_file
from made_up_stage2_inputs import save_made_up_jpeg
from stage2 import build_input_list as builder
from stage2.input_list import (
    INPUT_LIST_COLUMNS,
    first_rows_of_each_class,
    read_input_list,
    rows_of_partition,
    write_input_list,
)
from stage2.input_table import count_by_partition_and_class, read_fine_tuning_table, whole_number_or_none

TABLE_COLUMNS = ["MASKED_IMG_ID", "CC_ST", "dataset", "STUDY", "ID", "x1", "x2", "y1", "y2", "a_column_that_is_not_read"]

# 15 made-up rows: 6 for train, 3 each for val, test and test2. One woman per image, except that the
# first two train images are of one woman. Labels go 0, 1, 2, 0, 1, 2 within each partition.
PARTITION_OF_ROW = ["train"] * 6 + ["val"] * 3 + ["test"] * 3 + ["test2"] * 3


def made_up_table_rows():
    rows = []
    for row_number, partition in enumerate(PARTITION_OF_ROW):
        number_within_partition = sum(1 for earlier in PARTITION_OF_ROW[:row_number] if earlier == partition)
        rows.append({
            "MASKED_IMG_ID": f"madeup{row_number:02d}_1.jpg",
            "CC_ST": str(number_within_partition % 3),
            "dataset": partition,
            "STUDY": "STUDY_A",
            "ID": "woman00" if row_number == 1 else f"woman{row_number:02d}",
            "x1": "40", "x2": "440", "y1": "30", "y2": "410",
            "a_column_that_is_not_read": "x",
        })
    return rows


def write_table(path, rows):
    with open(path, "w", newline="") as table_file:
        writer = csv.DictWriter(table_file, fieldnames=TABLE_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return str(path)


def write_images_for(rows, image_root_folder):
    """Write one 640 x 480 image per row into <image root>/SOURCE_ONE/. Returns nothing."""
    folder = image_root_folder / "SOURCE_ONE"
    folder.mkdir(parents=True)
    for row_number, row in enumerate(rows):
        save_made_up_jpeg(folder / row["MASKED_IMG_ID"], width=640, height=480, seed=row_number)


def config_for(tmp_path):
    return {
        "image_root_folder": str(tmp_path / "image_root"),
        "number_of_classes": 3,
        "output_folder": str(tmp_path / "output"),
    }


def no_made_up_name_appears_in(text):
    return "madeup" not in text and "woman" not in text.replace("women", "")


# --------------------------------------------------------------------------- table cells

def test_whole_number_or_none():
    assert whole_number_or_none("2") == 2
    assert whole_number_or_none("2.0") == 2
    assert whole_number_or_none("-1") == -1
    assert whole_number_or_none("2.5") is None
    assert whole_number_or_none("") is None
    assert whole_number_or_none("nan") is None
    assert whole_number_or_none("inf") is None
    assert whole_number_or_none("abc") is None


# --------------------------------------------------------------------------- reading the table

def test_a_good_table_is_read_and_counted(tmp_path):
    table_csv = write_table(tmp_path / "table.csv", made_up_table_rows())
    rows = read_fine_tuning_table(table_csv, number_of_classes=3)

    assert len(rows) == 15
    assert rows[0] == {
        "image_name": "madeup00_1.jpg", "partition": "train", "label": 0, "woman": "STUDY_A|woman00",
        "x1": 40, "x2": 440, "y1": 30, "y2": 410,
    }
    counts = count_by_partition_and_class(rows, number_of_classes=3)
    assert counts["train"] == {"images": 6, "women": 5, "images by class": {"0": 2, "1": 2, "2": 2}}
    assert counts["val"] == {"images": 3, "women": 3, "images by class": {"0": 1, "1": 1, "2": 1}}
    assert counts["test"]["images"] == 3 and counts["test2"]["images"] == 3


def change_one_cell(row_number, column, value):
    def change(rows):
        rows[row_number][column] = value
    return change


@pytest.mark.parametrize("change, expected_message", [
    (change_one_cell(4, "CC_ST", "-1"), "1 of 15 rows have a label that is not a whole number from 0 to 2"),
    (change_one_cell(4, "CC_ST", "3"), "1 of 15 rows have a label"),
    (change_one_cell(4, "CC_ST", ""), "1 of 15 rows have a label"),
    (change_one_cell(4, "x2", "440.5"), "1 of 15 rows have a bounding box"),
    (change_one_cell(4, "x1", ""), "1 of 15 rows have a bounding box"),
    (change_one_cell(4, "x1", "-3"), "1 of 15 rows have a bounding box"),
    (change_one_cell(4, "y2", "30"), "1 of 15 rows have a bounding box"),          # y1 equals y2: empty
    (change_one_cell(4, "ID", ""), "1 of 15 rows have an empty cell in the column ID"),
    (change_one_cell(4, "STUDY", " "), "1 of 15 rows have an empty cell in the column STUDY"),
    (change_one_cell(4, "MASKED_IMG_ID", ""), "1 of 15 rows have an empty cell in the column MASKED_IMG_ID"),
    (change_one_cell(4, "MASKED_IMG_ID", "madeup03_1.jpg"), "1 rows repeat an image name"),
    (change_one_cell(4, "dataset", "holdout"), "1 rows have a partition that is not one of"),
    (change_one_cell(7, "ID", "woman00"), "1 women have images in more than one partition"),
])
def test_a_table_that_is_not_as_expected_stops_the_program_with_counts_only(tmp_path, change, expected_message):
    rows = made_up_table_rows()
    change(rows)
    table_csv = write_table(tmp_path / "table.csv", rows)
    with pytest.raises(ValueError, match=expected_message) as error:
        read_fine_tuning_table(table_csv, number_of_classes=3)
    assert no_made_up_name_appears_in(str(error.value))


def test_a_table_without_a_needed_column_is_refused(tmp_path):
    rows = [{name: value for name, value in row.items() if name != "y2"} for row in made_up_table_rows()]
    with open(tmp_path / "table.csv", "w", newline="") as table_file:
        writer = csv.DictWriter(table_file, fieldnames=[name for name in TABLE_COLUMNS if name != "y2"])
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="lacks these columns: \\['y2'\\]"):
        read_fine_tuning_table(str(tmp_path / "table.csv"), number_of_classes=3)


# --------------------------------------------------------------------------- building the list

def test_a_clean_table_gives_an_input_list_and_a_report_of_counts(tmp_path):
    table_rows = made_up_table_rows()
    table_csv = write_table(tmp_path / "table.csv", table_rows)
    write_images_for(table_rows, tmp_path / "image_root")
    config = config_for(tmp_path)
    builder.prepare_empty_output_folder(config["output_folder"])

    report = builder.build_input_list(config, table_csv, number_of_processes=2, git_commit="test")

    assert report["input_list_written"] is True
    assert report["rows_in_the_table"] == 15 and report["rows_with_a_problem"] == 0 and report["rows_in_the_input_list"] == 15
    assert report["table_sha256"] == sha256_of_file(table_csv)
    assert report["input_list_sha256"] == sha256_of_file(report["input_list_csv"])
    assert report["outcomes_by_partition"]["train"][builder.OUTCOME_IN_THE_LIST] == 6
    assert report["outcomes_by_partition"]["test2"][builder.OUTCOME_IN_THE_LIST] == 3
    assert report["times_found_on_disk"] == {"not found": 0, "found once": 15, "found several times": 0}
    assert report["source_folders_by_partition"] == {"SOURCE_ONE": {"train": 6, "val": 3, "test": 3, "test2": 3}}
    # every image is 640 x 480, and every box is 400 wide and 380 high: 152,000 of 307,200 pixels
    summary = report["images_and_boxes"]
    assert summary["image width in pixels"] == {"smallest": 640.0, "median": 640.0, "largest": 640.0}
    assert summary["box width in pixels"]["median"] == 400.0 and summary["box height in pixels"]["median"] == 380.0
    assert summary["box area as a share of the image area"]["median"] == pytest.approx(152000 / 307200)
    assert summary["boxes smaller than 256 pixels in width or height (enlarged by the resize)"] == 0
    assert summary["boxes that hold one single intensity value (they become black)"] == 0

    # What a run reads back is what was checked: same rows, in the table's order, each with its file.
    rows, sha256 = read_input_list(report["input_list_csv"], report["input_list_sha256"])
    assert sha256 == report["input_list_sha256"]
    assert [row["image_name"] for row in rows] == [row["MASKED_IMG_ID"] for row in table_rows]
    assert [row["label"] for row in rows] == [int(row["CC_ST"]) for row in table_rows]
    assert all(row["image_path"].endswith("/SOURCE_ONE/" + row["image_name"]) for row in rows)
    assert rows[0]["woman"] == rows[1]["woman"] == "STUDY_A|woman00"
    assert (rows[0]["x1"], rows[0]["x2"], rows[0]["y1"], rows[0]["y2"]) == (40, 440, 30, 410)

    # The report is aggregate: no image name and no woman's ID in it, in either form.
    output_folder = tmp_path / "output"
    assert sorted(path.name for path in output_folder.iterdir()) == ["input_list.csv", "input_list_report.json", "input_list_report.txt"]
    assert no_made_up_name_appears_in(output_folder.joinpath("input_list_report.txt").read_text())
    assert no_made_up_name_appears_in(output_folder.joinpath("input_list_report.json").read_text().replace(str(tmp_path), ""))


def test_one_problem_of_each_kind_is_counted_and_no_list_is_written(tmp_path):
    table_rows = made_up_table_rows()
    table_rows[2]["x2"] = "643"                      # train: the box ends 3 pixels past the right edge (the image is 640 wide)
    table_csv = write_table(tmp_path / "table.csv", table_rows)
    image_root = tmp_path / "image_root"
    write_images_for(table_rows, image_root)
    folder = image_root / "SOURCE_ONE"

    (folder / "madeup03_1.jpg").unlink()                                   # train: no file
    whole_file = (folder / "madeup06_1.jpg").read_bytes()
    (folder / "madeup06_1.jpg").write_bytes(whole_file[: len(whole_file) // 2])   # val: cut short
    Image.fromarray(np.full((480, 640), 128, dtype="uint8")).save(folder / "madeup09_1.jpg")   # test: stored as grey
    (image_root / "SOURCE_TWO").mkdir()
    save_made_up_jpeg(image_root / "SOURCE_TWO" / "madeup12_1.jpg", width=640, height=480, seed=999)   # test2: a different file of that name
    (image_root / "SOURCE_TWO" / "madeup13_1.jpg").write_bytes((folder / "madeup13_1.jpg").read_bytes())   # test2: an identical copy, which is fine

    config = config_for(tmp_path)
    builder.prepare_empty_output_folder(config["output_folder"])
    report = builder.build_input_list(config, table_csv, number_of_processes=2, git_commit="test")

    assert report["input_list_written"] is False
    assert report["rows_with_a_problem"] == 5
    outcomes = report["outcomes_by_partition"]
    assert outcomes["train"][builder.OUTCOME_BOX_PASSES_EDGE] == 1
    assert outcomes["train"][builder.OUTCOME_NOT_FOUND] == 1
    assert outcomes["train"][builder.OUTCOME_IN_THE_LIST] == 4
    assert outcomes["val"][builder.OUTCOME_UNREADABLE] == 1
    assert outcomes["test"][builder.OUTCOME_NOT_RGB] == 1
    assert outcomes["test2"][builder.OUTCOME_SEVERAL_DIFFERENT_FILES] == 1
    assert outcomes["test2"][builder.OUTCOME_IN_THE_LIST] == 2          # the identical copy counts as fine
    assert report["unreadable_by_error_type"] == {"OSError": 1}
    assert report["boxes_past_the_edge"]["boxes"] == 1
    assert report["boxes_past_the_edge"]["pixels past the edge"]["largest"] == 3.0
    assert report["boxes_past_the_edge"]["boxes past the edge by more than 2 pixels"] == 1
    assert report["times_found_on_disk"] == {"not found": 1, "found once": 12, "found several times": 2}

    output_folder = tmp_path / "output"
    assert sorted(path.name for path in output_folder.iterdir()) == [
        "input_list_report.json", "input_list_report.txt", "rows_with_problems.csv"]
    report_text = output_folder.joinpath("input_list_report.txt").read_text()
    assert "NO INPUT LIST WAS WRITTEN" in report_text
    assert no_made_up_name_appears_in(report_text)
    # The rows concerned are listed for the person who has to decide, in a file that stays on the server.
    with open(output_folder / "rows_with_problems.csv") as problems_file:
        listed = list(csv.DictReader(problems_file))
    assert sorted(row["image_name"] for row in listed) == [
        "madeup02_1.jpg", "madeup03_1.jpg", "madeup06_1.jpg", "madeup09_1.jpg", "madeup12_1.jpg"]


def test_the_output_folder_must_be_empty(tmp_path):
    (tmp_path / "output").mkdir()
    (tmp_path / "output" / "input_list.csv").write_text("an earlier list")
    with pytest.raises(RuntimeError, match="already holds 1 entries"):
        builder.prepare_empty_output_folder(str(tmp_path / "output"))


def test_config_must_have_exactly_the_expected_keys(tmp_path, repo_root):
    assert builder.read_config(repo_root / "configs" / "stage2_input_list.json")["number_of_classes"] == 3

    config = config_for(tmp_path)
    config["number_of_processes"] = 4                 # a key that does not exist
    (tmp_path / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="must have exactly these keys"):
        builder.read_config(tmp_path / "config.json")


# --------------------------------------------------------------------------- reading the list back

def made_up_list_rows():
    return [
        {"image_name": f"madeup{number}.jpg", "image_path": f"/somewhere/madeup{number}.jpg",
         "partition": "train" if number < 5 else "val", "label": number % 3,
         "x1": 1, "x2": 2, "y1": 3, "y2": 4, "woman": f"S|woman{number}"}
        for number in range(7)
    ]


def test_the_list_is_read_only_if_it_is_the_expected_file(tmp_path):
    list_csv = str(tmp_path / "input_list.csv")
    write_input_list(list_csv, made_up_list_rows())
    rows, sha256 = read_input_list(list_csv, sha256_of_file(list_csv))
    assert rows == made_up_list_rows()                 # numbers come back as numbers, not as text
    assert sha256 == sha256_of_file(list_csv)

    with pytest.raises(ValueError, match="not the expected one"):
        read_input_list(list_csv, "0" * 64)


def test_a_list_with_other_columns_is_refused(tmp_path):
    list_csv = tmp_path / "input_list.csv"
    list_csv.write_text(",".join(INPUT_LIST_COLUMNS[:-1]) + "\n")
    with pytest.raises(ValueError, match="must have exactly these columns"):
        read_input_list(str(list_csv), sha256_of_file(str(list_csv)))


def test_rows_of_a_partition_and_the_first_rows_of_each_class():
    rows = made_up_list_rows()                         # labels 0 1 2 0 1 | 2 0 ; the first five are train
    assert [row["image_name"] for row in rows_of_partition(rows, "train")] == [f"madeup{number}.jpg" for number in range(5)]
    assert [row["image_name"] for row in rows_of_partition(rows, "val")] == ["madeup5.jpg", "madeup6.jpg"]

    first_of_each_class = first_rows_of_each_class(rows, number_per_class=1, number_of_classes=3)
    assert [row["image_name"] for row in first_of_each_class] == ["madeup0.jpg", "madeup1.jpg", "madeup2.jpg"]
    two_of_each_class = first_rows_of_each_class(rows, number_per_class=2, number_of_classes=3)
    assert [row["label"] for row in two_of_each_class] == [0, 1, 2, 0, 1, 2]
