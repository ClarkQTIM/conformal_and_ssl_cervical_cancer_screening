"""
End-to-end test of the manifest builder on a tiny invented pool.

Every file name, study and ID here is invented. The expected counts are worked out
by hand in the comments, image by image.

The invented split table (7 images, 6 women):
    P100_1.jpg  S1|100  train        P300_1.jpg  S1|300  test
    P100_2.jpg  S1|100  train        P400_1.jpg  S1|400  test2
    P200_1.jpg  S1|200  val          scan-2.jpg  S2|2    test2
    scan-1.jpg  S2|1    train

The invented 2024 pool list (14 images) and what must happen to each:
    SEED/P100_1.jpg    exact name, train woman           -> in manifest
    SEED/P100_2.jpg    exact name, train woman; on disk twice, identical copies -> in manifest
    SEED/P200_1.jpg    exact name, val woman             -> in manifest
    SEED/scan-1.jpg    exact name, train woman           -> in manifest
    SEED/scan-2.jpg    exact name, test2 woman           -> EXCLUDED (woman)
    LOWQ/P100_9.jpg    prefix P100 = train woman S1|100  -> in manifest
    LOWQ/P300_7.jpg    prefix P300 = test woman          -> EXCLUDED (woman)
    LOWQ/P400_8.jpg    prefix P400 = test2 woman         -> EXCLUDED (woman)
    LOWQ/P999_1.png    prefix P999 unknown: not linked   -> in manifest
    OTHER/img-10.jpg   no prefix: not linked             -> in manifest
    OTHER/img-11.jpg   not an image at all               -> UNREADABLE
    OTHER/img-12.jpg   a JPEG cut short                  -> UNREADABLE
    OTHER/img-13.jpg   no such file on disk              -> MISSING
    OTHER/img-14.jpg   two different files with the name -> SEVERAL DIFFERENT FILES

So: 7 in manifest, 3 excluded for their woman, 2 unreadable, 1 missing, 1 ambiguous = 14.
"""

import csv
import io
import json

import numpy as np
import pytest
from PIL import Image

from common.run_records import sha256_of_file
from stage1 import build_manifest
from stage1.check_manifest import check_manifest_file

SPLIT_CSV_HEADER = ",Unnamed: 0,MASKED_IMG_ID,STUDY,ID,CC_ST,MATCH_SET,x1,x2,y1,y2,dataset"
SPLIT_ROWS = [
    ("P100_1.jpg", "S1", "100", "train"),
    ("P100_2.jpg", "S1", "100", "train"),
    ("P200_1.jpg", "S1", "200", "val"),
    ("P300_1.jpg", "S1", "300", "test"),
    ("P400_1.jpg", "S1", "400", "test2"),
    ("scan-1.jpg", "S2", "1", "train"),
    ("scan-2.jpg", "S2", "2", "test2"),
]
POOL_LIST = [
    "SEED/P100_1.jpg", "SEED/P100_2.jpg", "SEED/P200_1.jpg", "SEED/scan-1.jpg", "SEED/scan-2.jpg",
    "LOWQ/P100_9.jpg", "LOWQ/P300_7.jpg", "LOWQ/P400_8.jpg", "LOWQ/P999_1.png",
    "OTHER/img-10.jpg", "OTHER/img-11.jpg", "OTHER/img-12.jpg", "OTHER/img-13.jpg", "OTHER/img-14.jpg",
]
EVERY_INVENTED_NAME_FRAGMENT = ["P100", "P200", "P300", "P400", "P999", "scan-", "img-1"]


def png_bytes(pixel_values):
    """Return the bytes of a PNG file (lossless, so pixel values are exactly as given)."""
    buffer = io.BytesIO()
    Image.fromarray(pixel_values).save(buffer, format="PNG")
    return buffer.getvalue()


def make_example(tmp_path):
    """Create the invented image folder, pool list and split CSV. Return (config, path of the pool list)."""
    limited_range = np.full((8, 8, 3), 10, dtype=np.uint8)  # darkest 10, brightest 240
    limited_range[0, 0, :] = 240
    full_range = np.zeros((8, 8, 3), dtype=np.uint8)  # darkest 0, brightest 255
    full_range[0, 0, :] = 255
    constant = np.full((8, 8, 3), 77, dtype=np.uint8)
    grey_gradient = np.arange(256, dtype=np.uint8).reshape(16, 16)  # a one-channel image spanning 0..255

    random_generator = np.random.default_rng(0)
    jpeg_buffer = io.BytesIO()
    Image.fromarray(random_generator.integers(0, 256, size=(64, 64, 3)).astype(np.uint8)).save(jpeg_buffer, format="JPEG")
    jpeg_cut_short = jpeg_buffer.getvalue()[: len(jpeg_buffer.getvalue()) * 6 // 10]

    image_root = tmp_path / "master_images"
    files = {
        "sub_a/P100_1.jpg": png_bytes(full_range),
        "sub_a/P100_2.jpg": png_bytes(limited_range),
        "sub_b/P100_2.jpg": png_bytes(limited_range),  # an identical second copy
        "sub_a/P200_1.jpg": png_bytes(limited_range),
        "sub_a/scan-1.jpg": png_bytes(limited_range),
        "sub_a/scan-2.jpg": png_bytes(limited_range),
        "sub_b/P100_9.jpg": png_bytes(limited_range),
        "sub_b/P300_7.jpg": png_bytes(limited_range),
        "sub_b/P400_8.jpg": png_bytes(limited_range),
        "sub_b/P999_1.png": png_bytes(grey_gradient),
        "sub_a/img-10.jpg": png_bytes(constant),
        "sub_a/img-11.jpg": b"this is not an image",
        "sub_a/img-12.jpg": jpeg_cut_short,
        "sub_a/img-14.jpg": png_bytes(limited_range),
        "sub_b/img-14.jpg": png_bytes(constant),  # same name, different picture
    }
    for relative_path, content in files.items():
        file_path = image_root / relative_path
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_bytes(content)

    pool_list_csv = tmp_path / "pool_list.csv"
    pool_lines = ["Unnamed: 0.2,Unnamed: 0.1,Unnamed: 0,image"]
    for row_number, folder_and_name in enumerate(POOL_LIST):
        pool_lines.append(f"{row_number},{row_number},{row_number},/old/machine/data/{folder_and_name}")
    pool_list_csv.write_text("\n".join(pool_lines) + "\n")

    split_csv = tmp_path / "split.csv"
    split_lines = [SPLIT_CSV_HEADER]
    for row_number, (file_name, study, woman_id, partition) in enumerate(SPLIT_ROWS):
        split_lines.append(f"{row_number},{row_number},{file_name},{study},{woman_id},1,m,0,10,0,10,{partition}")
    split_csv.write_text("\n".join(split_lines) + "\n")

    config = {
        "pool_list_sha256": sha256_of_file(pool_list_csv),
        "image_root_folder": str(image_root),
        "split_csv": str(split_csv),
        "partitions_whose_women_are_excluded": ["test", "test2"],
        "source_folders_excluded_entirely": [],
        "output_folder": str(tmp_path / "manifest_output"),
        "number_of_processes_for_opening_images": 2,
    }
    return config, str(pool_list_csv)


def test_every_image_gets_the_expected_outcome(tmp_path, capsys):
    config, pool_list_csv = make_example(tmp_path)
    report = build_manifest.build_manifest(config, pool_list_csv, git_commit="commit-for-the-test")
    printed_text = capsys.readouterr().out + build_manifest.format_report(report)

    # ---- outcomes, all folders together (see the list at the top of this file)
    all_folders = report["outcomes_by_folder"]["ALL FOLDERS"]
    assert all_folders["in 2024 list"] == 14
    assert all_folders[build_manifest.OUTCOME_IN_MANIFEST] == 7
    assert all_folders[build_manifest.OUTCOME_EXCLUDED_WOMAN] == 3
    assert all_folders[build_manifest.OUTCOME_UNREADABLE] == 2
    assert all_folders[build_manifest.OUTCOME_MISSING] == 1
    assert all_folders[build_manifest.OUTCOME_SEVERAL_DIFFERENT_FILES] == 1
    assert report["counts_add_up"] is True

    # ---- outcomes by folder
    assert report["outcomes_by_folder"]["SEED"]["in 2024 list"] == 5
    assert report["outcomes_by_folder"]["SEED"][build_manifest.OUTCOME_IN_MANIFEST] == 4
    assert report["outcomes_by_folder"]["SEED"][build_manifest.OUTCOME_EXCLUDED_WOMAN] == 1
    assert report["outcomes_by_folder"]["LOWQ"][build_manifest.OUTCOME_IN_MANIFEST] == 2
    assert report["outcomes_by_folder"]["LOWQ"][build_manifest.OUTCOME_EXCLUDED_WOMAN] == 2
    assert report["outcomes_by_folder"]["OTHER"][build_manifest.OUTCOME_IN_MANIFEST] == 1
    assert report["outcomes_by_folder"]["OTHER"][build_manifest.OUTCOME_UNREADABLE] == 2

    # ---- found on disk, over the whole list: 11 once, 1 twice-identical, 1 twice-different, 1 missing
    assert report["times_found_on_disk"] == {
        "found once": 11,
        "found several times, identical copies": 1,
        "found several times, different files": 1,
        "missing": 1,
    }

    # ---- links to SEED women by partition, over the whole list
    #   train: P100_1, P100_2, scan-1 by exact name (women S1|100 and S2|1); P100_9 by prefix (woman S1|100)
    #   val:   P200_1 by exact name
    #   test:  P300_7 by prefix
    #   test2: scan-2 by exact name (woman S2|2); P400_8 by prefix (woman S1|400)
    by_partition = report["links_in_2024_list_by_partition"]
    assert by_partition["train"] == {
        "images linked by exact file name": 3, "women linked by exact file name": 2,
        "images linked by prefix": 1, "women linked by prefix": 1,
        "distinct women": 2,
    }
    assert by_partition["val"] == {
        "images linked by exact file name": 1, "women linked by exact file name": 1,
        "images linked by prefix": 0, "women linked by prefix": 0,
        "distinct women": 1,
    }
    assert by_partition["test"] == {
        "images linked by exact file name": 0, "women linked by exact file name": 0,
        "images linked by prefix": 1, "women linked by prefix": 1,
        "distinct women": 1,
    }
    assert by_partition["test2"] == {
        "images linked by exact file name": 1, "women linked by exact file name": 1,
        "images linked by prefix": 1, "women linked by prefix": 1,
        "distinct women": 2,
    }

    # ---- links by folder, in the manifest
    in_manifest = report["links_in_manifest_by_folder"]
    assert in_manifest["SEED"]["images"] == 4
    assert in_manifest["SEED"]["linked by exact file name"] == 4
    assert in_manifest["SEED"]["distinct SEED women among linked images"] == 3  # S1|100, S1|200, S2|1
    assert in_manifest["LOWQ"]["linked by prefix"] == 1  # P100_9
    assert in_manifest["LOWQ"]["not linked, name has a prefix"] == 1  # P999_1
    assert in_manifest["LOWQ"]["distinct prefixes among images not linked"] == 1
    assert in_manifest["OTHER"]["not linked, name has no prefix"] == 1  # img-10

    # ---- the two unreadable images, by error type
    assert report["unreadable_by_error_type"] == {"UnidentifiedImageError": 1, "OSError": 1}

    # ---- properties of the 7 manifest images
    properties = report["manifest_image_properties"]
    assert properties["images"] == 7
    assert properties["colour modes in the files"] == {"RGB": 6, "L": 1}
    assert properties["intensity step"] == {
        "already span 0 to 255 (unchanged by the step)": 2,  # P100_1 and P999_1
        "constant (become black)": 1,  # img-10
        "stretched by the step": 4,  # P100_2, P200_1, scan-1, P100_9
    }
    assert properties["width in pixels"] == {"smallest": 8, "median": 8.0, "largest": 16}

    # ---- split table counts
    assert report["split_table_by_partition"]["train"] == {"images": 3, "women": 2}
    assert report["split_table_by_partition"]["test2"] == {"images": 2, "women": 2}

    # ---- nothing printed or put in the text report names an image
    for name_fragment in EVERY_INVENTED_NAME_FRAGMENT:
        assert name_fragment not in printed_text


def test_the_written_files(tmp_path):
    config, pool_list_csv = make_example(tmp_path)
    report = build_manifest.build_manifest(config, pool_list_csv, git_commit="commit-for-the-test")
    output_folder = tmp_path / "manifest_output"

    # the manifest lists the 7 images in the order of the pool list
    with open(output_folder / "manifest.csv", newline="") as manifest_file:
        manifest_rows = list(csv.DictReader(manifest_file))
    manifest_names = [row["image_path"].split("/")[-1] for row in manifest_rows]
    assert manifest_names == ["P100_1.jpg", "P100_2.jpg", "P200_1.jpg", "scan-1.jpg", "P100_9.jpg", "P999_1.png", "img-10.jpg"]
    assert [row["source_folder"] for row in manifest_rows] == ["SEED", "SEED", "SEED", "SEED", "LOWQ", "LOWQ", "OTHER"]

    # of the two identical copies, the first in sorted order is used
    assert manifest_rows[1]["image_path"].endswith("sub_a/P100_2.jpg")

    # the recorded hash is the hash of the file on disk
    assert report["manifest"]["sha256"] == sha256_of_file(output_folder / "manifest.csv")
    assert (output_folder / "manifest.sha256").read_text().strip() == report["manifest"]["sha256"]

    # the list of excluded images has the other 7, each with its reason
    with open(output_folder / "images_not_in_manifest.csv", newline="") as list_file:
        excluded_rows = list(csv.DictReader(list_file))
    outcome_of_name = {row["file_name"]: row["outcome"] for row in excluded_rows}
    assert outcome_of_name == {
        "scan-2.jpg": build_manifest.OUTCOME_EXCLUDED_WOMAN,
        "P300_7.jpg": build_manifest.OUTCOME_EXCLUDED_WOMAN,
        "P400_8.jpg": build_manifest.OUTCOME_EXCLUDED_WOMAN,
        "img-11.jpg": build_manifest.OUTCOME_UNREADABLE,
        "img-12.jpg": build_manifest.OUTCOME_UNREADABLE,
        "img-13.jpg": build_manifest.OUTCOME_MISSING,
        "img-14.jpg": build_manifest.OUTCOME_SEVERAL_DIFFERENT_FILES,
    }

    # the JSON report on disk carries the same numbers as the returned report
    with open(output_folder / "manifest_report.json") as report_file:
        report_on_disk = json.load(report_file)
    assert report_on_disk["outcomes_by_folder"]["ALL FOLDERS"] == report["outcomes_by_folder"]["ALL FOLDERS"]
    assert report_on_disk["git_commit"] == "commit-for-the-test"


def test_manifest_has_no_woman_from_test_or_test2(tmp_path):
    config, pool_list_csv = make_example(tmp_path)
    build_manifest.build_manifest(config, pool_list_csv, git_commit="commit-for-the-test")
    manifest_csv = tmp_path / "manifest_output" / "manifest.csv"

    # the independent check, starting again from the two files on disk
    check = check_manifest_file(manifest_csv, config["split_csv"], ["test", "test2"])
    assert check["images_in_manifest"] == 7
    assert check["images_of_excluded_women_by_exact_file_name"] == 0
    assert check["images_of_excluded_women_by_prefix"] == 0

    # the check does catch an image of a test woman if one is slipped in by its prefix ...
    with open(manifest_csv, "a") as manifest_file:
        manifest_file.write("/somewhere/P300_7.jpg,LOWQ\n")
    with pytest.raises(ValueError) as error:
        check_manifest_file(manifest_csv, config["split_csv"], ["test", "test2"])
    assert "1 images of women" in str(error.value)
    assert "P300" not in str(error.value)


def test_refuses_a_pool_list_with_another_hash(tmp_path):
    config, pool_list_csv = make_example(tmp_path)
    config["pool_list_sha256"] = "0" * 64
    with pytest.raises(ValueError) as error:
        build_manifest.build_manifest(config, pool_list_csv, git_commit="commit-for-the-test")
    assert "not the expected 2024 file" in str(error.value)


def test_refuses_an_output_folder_that_is_not_empty(tmp_path):
    config, pool_list_csv = make_example(tmp_path)
    build_manifest.build_manifest(config, pool_list_csv, git_commit="commit-for-the-test")
    with pytest.raises(RuntimeError) as error:
        build_manifest.build_manifest(config, pool_list_csv, git_commit="commit-for-the-test")
    assert "must be empty" in str(error.value)


def test_config_must_have_exactly_the_expected_keys(tmp_path):
    config, pool_list_csv = make_example(tmp_path)
    del config["split_csv"]
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    with pytest.raises(ValueError):
        build_manifest.read_config(config_path)


def test_a_source_folder_can_be_excluded_entirely(tmp_path):
    # Excluding the folder OTHER removes its 5 images whatever their state on disk.
    # LOWQ and SEED are as before: 6 images in the manifest, 3 excluded for their woman.
    config, pool_list_csv = make_example(tmp_path)
    config["source_folders_excluded_entirely"] = ["OTHER"]
    report = build_manifest.build_manifest(config, pool_list_csv, git_commit="commit-for-the-test")

    all_folders = report["outcomes_by_folder"]["ALL FOLDERS"]
    assert all_folders[build_manifest.OUTCOME_EXCLUDED_FOLDER] == 5
    assert all_folders[build_manifest.OUTCOME_EXCLUDED_WOMAN] == 3
    assert all_folders[build_manifest.OUTCOME_IN_MANIFEST] == 6
    assert all_folders[build_manifest.OUTCOME_UNREADABLE] == 0
    assert all_folders[build_manifest.OUTCOME_MISSING] == 0
    assert report["counts_add_up"] is True
    assert "OTHER" not in report["links_in_manifest_by_folder"]
    assert report["outcomes_by_folder"]["OTHER"][build_manifest.OUTCOME_EXCLUDED_FOLDER] == 5


def test_an_image_of_a_test_woman_keeps_that_outcome_even_in_an_excluded_folder(tmp_path):
    # LOWQ holds 2 images of test and test2 women and 2 other images. Excluding LOWQ
    # must leave the count of excluded-woman images complete (3), and mark the other 2.
    config, pool_list_csv = make_example(tmp_path)
    config["source_folders_excluded_entirely"] = ["LOWQ"]
    report = build_manifest.build_manifest(config, pool_list_csv, git_commit="commit-for-the-test")

    assert report["outcomes_by_folder"]["ALL FOLDERS"][build_manifest.OUTCOME_EXCLUDED_WOMAN] == 3
    assert report["outcomes_by_folder"]["LOWQ"][build_manifest.OUTCOME_EXCLUDED_WOMAN] == 2
    assert report["outcomes_by_folder"]["LOWQ"][build_manifest.OUTCOME_EXCLUDED_FOLDER] == 2


def test_excluding_a_folder_that_is_not_in_the_pool_list_is_an_error(tmp_path):
    config, pool_list_csv = make_example(tmp_path)
    config["source_folders_excluded_entirely"] = ["OTHRE"]  # a misspelt name
    with pytest.raises(ValueError) as error:
        build_manifest.build_manifest(config, pool_list_csv, git_commit="commit-for-the-test")
    assert "no such folder" in str(error.value)
