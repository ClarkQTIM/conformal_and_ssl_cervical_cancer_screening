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
        "study": "STUDY_A", "x1": 40, "x2": 440, "y1": 30, "y2": 410,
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

    report = builder.build_input_list(config, table_csv, number_of_processes=2, git_commit="test",
                                      rule_for_boxes_past_the_edge="stop")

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
    report = builder.build_input_list(config, table_csv, number_of_processes=2, git_commit="test",
                                      rule_for_boxes_past_the_edge="stop")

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
         "x1": 1, "x2": 2, "y1": 3, "y2": 4, "woman": f"S|woman{number}", "box_was_cut": 0}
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


# --------------------------------------------------------------------------- boxes that pass the image's edge

def test_a_box_is_cut_to_the_edge_exactly_as_the_2024_slice_cut_it():
    from stage2.image_steps import crop_to_box, cut_box_to_image
    # An image 640 wide and 480 high; the box ends 3 pixels past the right edge.
    assert cut_box_to_image(640, 480, 40, 643, 30, 410) == (40, 640, 30, 410)
    # Past the bottom edge, and past both.
    assert cut_box_to_image(640, 480, 40, 440, 30, 530) == (40, 440, 30, 480)
    assert cut_box_to_image(640, 480, 40, 700, 30, 500) == (40, 640, 30, 480)
    # A box that lies inside is returned as it is.
    assert cut_box_to_image(640, 480, 40, 440, 30, 410) == (40, 440, 30, 410)

    # The pixels are the ones the 2024 line gave: img[y1:y2, x1:x2] with the box as it stands in the table.
    image = Image.fromarray(np.random.default_rng(0).integers(0, 256, size=(480, 640, 3), dtype="uint8"))
    pixels = np.asarray(image)
    for x1, x2, y1, y2 in [(40, 643, 30, 410), (40, 440, 30, 530), (40, 700, 30, 500)]:
        slice_of_2024 = pixels[y1:y2, x1:x2, :]
        cut = crop_to_box(image, *cut_box_to_image(640, 480, x1, x2, y1, y2))
        assert cut.shape == slice_of_2024.shape
        assert (cut == slice_of_2024).all()


def test_the_bands_of_the_share_of_a_box_inside_its_image():
    assert builder.band_of_share_inside(0.0) == "nothing of the box"
    assert builder.band_of_share_inside(0.49) == "less than half"
    assert builder.band_of_share_inside(0.50) == "0.50 to 0.75"
    assert builder.band_of_share_inside(0.74) == "0.50 to 0.75"
    assert builder.band_of_share_inside(0.75) == "0.75 to 0.95"
    assert builder.band_of_share_inside(0.95) == "0.95 or more"
    assert builder.band_of_share_inside(0.999) == "0.95 or more"


def table_with_boxes_past_the_edge(with_a_box_that_begins_beyond_the_image):
    """The made-up table (every image is 640 wide and 480 high) with five or six boxes that pass the edge."""
    table_rows = made_up_table_rows()
    table_rows[2]["x2"] = "643"                                  # train: 3 past the right edge; 600 of 603 columns inside
    table_rows[3]["y2"] = "600"                                  # train: 120 past the bottom; 450 of 570 rows inside; fits if the image is turned
    table_rows[6]["y2"] = "530"                                  # val: 50 past the bottom; 450 of 500 rows inside; fits if the image is turned
    table_rows[9]["x2"] = "1240"                                 # test: 600 past the right edge; 600 of 1200 columns inside
    table_rows[13]["x2"], table_rows[13]["y2"] = "700", "500"    # test2: past both edges; 600 x 450 of 660 x 470 inside
    if with_a_box_that_begins_beyond_the_image:
        table_rows[12]["x1"], table_rows[12]["x2"] = "700", "900"    # test2: begins beyond the right edge; nothing inside
    return table_rows


def build_made_up_list(tmp_path, table_rows, rule):
    table_csv = write_table(tmp_path / "table.csv", table_rows)
    write_images_for(table_rows, tmp_path / "image_root")
    config = config_for(tmp_path)
    builder.prepare_empty_output_folder(config["output_folder"])
    return builder.build_input_list(config, table_csv, number_of_processes=2, git_commit="test", rule_for_boxes_past_the_edge=rule)


def test_with_stop_boxes_past_the_edge_are_described_and_no_list_is_written(tmp_path):
    report = build_made_up_list(tmp_path, table_with_boxes_past_the_edge(True), rule="stop")

    assert report["input_list_written"] is False
    assert report["rows_with_a_problem"] == 6
    assert report["rule_for_boxes_past_the_edge"] == "stop"
    summary = report["boxes_past_the_edge"]
    assert summary["boxes"] == 6
    assert summary["by partition"] == {"train": 2, "val": 1, "test": 1, "test2": 2}
    assert summary["by study"] == {"STUDY_A": 6}
    # past the edge by 3, 120, 50, 600, 60 (the larger of 60 and 20) and 260 pixels
    assert summary["pixels past the edge"] == {"smallest": 3.0, "median": 90.0, "largest": 600.0}
    assert summary["which edge"] == {"the right edge only": 3, "the bottom edge only": 2, "both": 1}
    # shares inside: 600/603 = 0.995; 450/570 = 0.789; 450/500 = 0.9; 600/1200 = 0.5; 270000/310200 = 0.870; 0
    assert summary["boxes by the share that lies inside the image"] == {
        "0.95 or more": 1, "0.75 to 0.95": 3, "0.50 to 0.75": 1, "less than half": 0, "nothing of the box": 1}
    assert summary["share of the box that lies inside the image"]["smallest"] == 0.0
    assert summary["share of the box that lies inside the image"]["largest"] == pytest.approx(600 / 603)
    assert summary["boxes that would fit if the image's width and height were swapped"] == 2
    assert summary["boxes that cannot be cut, because nothing of them lies inside the image"] == 1
    # the five boxes that can be cut are then 600, 400, 400, 600 and 600 wide and 380, 450, 450, 380 and 450 high
    assert summary["cut to the edge, box width in pixels"] == {"smallest": 400.0, "median": 600.0, "largest": 600.0}
    assert summary["cut to the edge, box height in pixels"] == {"smallest": 380.0, "median": 450.0, "largest": 450.0}
    assert summary["cut to the edge, boxes smaller than 256 pixels in width or height"] == 0
    assert summary["cut to the edge, boxes that hold one single intensity value"] == 0

    report_text = (tmp_path / "output" / "input_list_report.txt").read_text()
    assert "setting given on the command line: stop" in report_text
    assert "NO INPUT LIST WAS WRITTEN" in report_text
    assert no_made_up_name_appears_in(report_text)


def test_with_cut_a_box_that_begins_beyond_its_image_still_stops_the_list(tmp_path):
    report = build_made_up_list(tmp_path, table_with_boxes_past_the_edge(True), rule="cut-to-the-edge")

    assert report["input_list_written"] is False
    assert report["rows_with_a_problem"] == 1
    assert report["outcomes_by_partition"]["test2"][builder.OUTCOME_BOX_PASSES_EDGE] == 1
    assert report["outcomes_by_partition"]["test2"][builder.OUTCOME_IN_THE_LIST_BOX_CUT] == 1
    # The description of these boxes does not depend on the setting.
    assert report["boxes_past_the_edge"]["boxes"] == 6
    with open(tmp_path / "output" / "rows_with_problems.csv") as problems_file:
        assert [row["image_name"] for row in csv.DictReader(problems_file)] == ["madeup12_1.jpg"]


def test_with_cut_the_boxes_are_cut_marked_and_counted_and_a_run_can_read_them(tmp_path):
    from stage2.image_steps import read_image_and_crop_to_box
    table_rows = table_with_boxes_past_the_edge(False)
    report = build_made_up_list(tmp_path, table_rows, rule="cut-to-the-edge")

    assert report["input_list_written"] is True
    assert report["rows_with_a_problem"] == 0
    assert report["rows_in_the_input_list"] == 15
    assert report["rows_in_the_input_list_with_a_cut_box"] == 5
    outcomes = report["outcomes_by_partition"]
    assert outcomes["train"][builder.OUTCOME_IN_THE_LIST_BOX_CUT] == 2 and outcomes["train"][builder.OUTCOME_IN_THE_LIST] == 4
    assert outcomes["val"][builder.OUTCOME_IN_THE_LIST_BOX_CUT] == 1
    assert outcomes["test"][builder.OUTCOME_IN_THE_LIST_BOX_CUT] == 1
    assert outcomes["test2"][builder.OUTCOME_IN_THE_LIST_BOX_CUT] == 1
    assert sum(outcomes[partition][builder.OUTCOME_BOX_PASSES_EDGE] for partition in outcomes) == 0
    # Section 4 of the report still describes only the boxes that fit as they stand in the table.
    assert report["images_and_boxes"]["images"] == 10

    rows, _ = read_input_list(report["input_list_csv"], report["input_list_sha256"])
    box_of = {row["image_name"]: (row["x1"], row["x2"], row["y1"], row["y2"], row["box_was_cut"]) for row in rows}
    assert box_of["madeup02_1.jpg"] == (40, 640, 30, 410, 1)
    assert box_of["madeup03_1.jpg"] == (40, 440, 30, 480, 1)
    assert box_of["madeup06_1.jpg"] == (40, 440, 30, 480, 1)
    assert box_of["madeup09_1.jpg"] == (40, 640, 30, 410, 1)
    assert box_of["madeup13_1.jpg"] == (40, 640, 30, 480, 1)
    assert box_of["madeup00_1.jpg"] == (40, 440, 30, 410, 0)
    assert sum(row["box_was_cut"] for row in rows) == 5

    # A run reads a cut row without stopping, and gets the pixels the 2024 slice gave for the box in the table.
    for row in rows:
        if row["box_was_cut"] == 1:
            cropped = read_image_and_crop_to_box(row["image_path"], row["x1"], row["x2"], row["y1"], row["y2"])
            box_in_the_table = next(table_row for table_row in table_rows if table_row["MASKED_IMG_ID"] == row["image_name"])
            x1, x2, y1, y2 = (int(box_in_the_table[name]) for name in ["x1", "x2", "y1", "y2"])
            slice_of_2024 = np.asarray(Image.open(row["image_path"]).convert("RGB"))[y1:y2, x1:x2, :]
            assert (cropped == slice_of_2024).all()

    report_text = (tmp_path / "output" / "input_list_report.txt").read_text()
    assert "setting given on the command line: cut-to-the-edge" in report_text
    assert "of them, rows whose box was cut to the image's edge: 5" in report_text
    assert no_made_up_name_appears_in(report_text)


def test_the_setting_for_boxes_past_the_edge_must_be_one_of_the_two():
    with pytest.raises(ValueError, match="must be one of"):
        builder.apply_rule_for_boxes_past_the_edge([], "leave-out")
