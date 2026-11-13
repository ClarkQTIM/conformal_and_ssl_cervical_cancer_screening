"""
Tests of the check for copies of split images (stage1/check_for_copies_of_split_images.py).

Invented example. Each file has its own contents unless it is called a copy.

Split table:
    train_image.png   S|1  train
    val_image.png     S|3  val
    test_image.png    S|2  test
    test2_image.png   S|4  test2    (this file is NOT on disk)

Manifest:
    train_image.png             SEED     the train image itself: allowed, and not a "copy"
    val_image.png               SEED     the val image itself
    other_image.png             FOLDER_X an unrelated image
    renamed_test_image.png      FOLDER_X same contents as test_image.png   -> must be caught
    renamed_train_image.png     FOLDER_Y same contents as train_image.png  -> reported, allowed
"""

import io
import json

import numpy as np
from PIL import Image

from stage1 import check_for_copies_of_split_images as copies_check

SPLIT_CSV_HEADER = ",Unnamed: 0,MASKED_IMG_ID,STUDY,ID,CC_ST,MATCH_SET,x1,x2,y1,y2,dataset"


def png_bytes_with_value(value):
    buffer = io.BytesIO()
    Image.fromarray(np.full((8, 8, 3), value, dtype=np.uint8)).save(buffer, format="PNG")
    return buffer.getvalue()


def make_example(tmp_path, manifest_names_and_folders):
    image_root = tmp_path / "images"
    (image_root / "seed").mkdir(parents=True)
    (image_root / "elsewhere").mkdir()
    contents = {
        "seed/train_image.png": png_bytes_with_value(10),
        "seed/val_image.png": png_bytes_with_value(20),
        "seed/test_image.png": png_bytes_with_value(30),
        "elsewhere/other_image.png": png_bytes_with_value(40),
        "elsewhere/renamed_test_image.png": png_bytes_with_value(30),   # a copy of the test image
        "elsewhere/renamed_train_image.png": png_bytes_with_value(10),  # a copy of the train image
    }
    for relative_path, file_contents in contents.items():
        (image_root / relative_path).write_bytes(file_contents)

    split_csv = tmp_path / "split.csv"
    split_rows = [
        ("train_image.png", "S", "1", "train"),
        ("val_image.png", "S", "3", "val"),
        ("test_image.png", "S", "2", "test"),
        ("test2_image.png", "S", "4", "test2"),
    ]
    lines = [SPLIT_CSV_HEADER]
    for row_number, (file_name, study, woman_id, partition) in enumerate(split_rows):
        lines.append(f"{row_number},{row_number},{file_name},{study},{woman_id},1,m,0,10,0,10,{partition}")
    split_csv.write_text("\n".join(lines) + "\n")

    output_folder = tmp_path / "manifest_output"
    output_folder.mkdir()
    manifest_lines = ["image_path,source_folder"]
    for relative_path, source_folder in manifest_names_and_folders:
        manifest_lines.append(f"{image_root / relative_path},{source_folder}")
    (output_folder / "manifest.csv").write_text("\n".join(manifest_lines) + "\n")

    return {
        "pool_list_sha256": "0" * 64,
        "image_root_folder": str(image_root),
        "split_csv": str(split_csv),
        "partitions_whose_women_are_excluded": ["test", "test2"],
        "source_folders_excluded_entirely": [],
        "output_folder": str(output_folder),
        "number_of_processes_for_opening_images": 2,
    }


def test_a_renamed_copy_of_a_test_image_is_caught(tmp_path, capsys):
    config = make_example(tmp_path, [
        ("seed/train_image.png", "SEED"),
        ("seed/val_image.png", "SEED"),
        ("elsewhere/other_image.png", "FOLDER_X"),
        ("elsewhere/renamed_test_image.png", "FOLDER_X"),
        ("elsewhere/renamed_train_image.png", "FOLDER_Y"),
    ])
    report = copies_check.check_for_copies(config, git_commit="commit-for-the-test")
    printed_text = capsys.readouterr().out + copies_check.format_report(report)

    by_partition = report["by_partition"]
    # the test image has one copy in the manifest, in FOLDER_X
    assert by_partition["test"]["split images"] == 1
    assert by_partition["test"]["split images found on disk"] == 1
    assert by_partition["test"]["manifest images that are copies of one of them"] == 1
    assert by_partition["test"]["those copies by source folder"] == {"FOLDER_X": 1}
    # the test2 image is not on disk, so it cannot be compared; that is reported
    assert by_partition["test2"]["split images not found on disk"] == 1
    assert by_partition["test2"]["manifest images that are copies of one of them"] == 0
    # the train image itself is not counted; its renamed copy is
    assert by_partition["train"]["manifest images that are copies of one of them"] == 1
    assert by_partition["train"]["those copies by source folder"] == {"FOLDER_Y": 1}
    assert by_partition["val"]["manifest images that are copies of one of them"] == 0

    assert report["copies_of_excluded_partition_images"] == 1
    assert report["passed"] is False

    # counts only in what is printed
    assert "renamed_test_image" not in printed_text
    assert "test_image.png" not in printed_text

    # the report on disk agrees
    with open(tmp_path / "manifest_output" / "copies_check_report.json") as report_file:
        assert json.load(report_file)["passed"] is False


def test_a_manifest_without_copies_of_test_images_passes(tmp_path):
    config = make_example(tmp_path, [
        ("seed/train_image.png", "SEED"),
        ("seed/val_image.png", "SEED"),
        ("elsewhere/other_image.png", "FOLDER_X"),
        ("elsewhere/renamed_train_image.png", "FOLDER_Y"),
    ])
    report = copies_check.check_for_copies(config, git_commit="commit-for-the-test")
    assert report["copies_of_excluded_partition_images"] == 0
    assert report["passed"] is True
    assert report["manifest_images"] == 4
    # the copy of a train image is still reported, as a diagnostic
    assert report["by_partition"]["train"]["manifest images that are copies of one of them"] == 1
