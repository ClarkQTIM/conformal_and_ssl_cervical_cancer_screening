"""
Tests of the image-to-woman rule (stage1/woman_id.py).

All names, studies and IDs below are invented for the tests.
"""

import pytest

from stage1.woman_id import (
    LINK_BY_EXACT_FILE_NAME,
    LINK_BY_FILE_NAME_PREFIX,
    NOT_LINKED,
    build_woman_lookup,
    file_name_prefix,
    link_file_name_to_woman,
    read_split_table,
)

# The header of the real split CSV, as printed by `head -1` on the server (2026-11-12).
SPLIT_CSV_HEADER = ",Unnamed: 0,MASKED_IMG_ID,STUDY,ID,CC_ST,MATCH_SET,x1,x2,y1,y2,dataset"


def write_split_csv(folder, rows):
    """Write an invented split CSV with the real file's columns. `rows` holds (file name, study, id, partition)."""
    lines = [SPLIT_CSV_HEADER]
    for row_number, (file_name, study, woman_id, partition) in enumerate(rows):
        lines.append(f"{row_number},{row_number},{file_name},{study},{woman_id},1,m,0,10,0,10,{partition}")
    path = folder / "split.csv"
    path.write_text("\n".join(lines) + "\n")
    return path


EXAMPLE_ROWS = [
    ("A001_1.jpg", "S1", "1", "train"),
    ("A001_2.jpg", "S1", "1", "train"),
    ("B002_x1.jpg", "S1", "2", "test"),
    ("img-7.jpg", "S2", "1", "test2"),  # same ID "1" as above, but another study: another woman
    ("C003_1.jpg", "S2", "3", "val"),
]


def test_prefix_is_the_text_before_the_last_underscore():
    assert file_name_prefix("AB12_3.jpg") == "AB12"
    assert file_name_prefix("AB12_CD3.jpg") == "AB12"
    assert file_name_prefix("A_B_1.jpg") == "A_B"
    assert file_name_prefix("X-123.jpg") is None
    assert file_name_prefix("123.jpg") is None


def test_three_images_belong_to_two_women(tmp_path):
    split_rows = read_split_table(write_split_csv(tmp_path, EXAMPLE_ROWS))
    woman_of_file_name = {row["file_name"]: row["woman"] for row in split_rows}

    # by hand: the two A001 images are one woman; the B002 image is another
    assert woman_of_file_name["A001_1.jpg"] == "S1|1"
    assert woman_of_file_name["A001_2.jpg"] == "S1|1"
    assert woman_of_file_name["B002_x1.jpg"] == "S1|2"
    assert len({woman_of_file_name["A001_1.jpg"], woman_of_file_name["A001_2.jpg"], woman_of_file_name["B002_x1.jpg"]}) == 2

    # the same ID in two studies is two women
    assert woman_of_file_name["img-7.jpg"] == "S2|1"
    assert woman_of_file_name["img-7.jpg"] != woman_of_file_name["A001_1.jpg"]


def test_the_label_column_is_not_read(tmp_path):
    split_rows = read_split_table(write_split_csv(tmp_path, EXAMPLE_ROWS))
    assert sorted(split_rows[0].keys()) == ["file_name", "partition", "prefix", "woman"]


def test_linking_pool_file_names(tmp_path):
    woman_lookup = build_woman_lookup(read_split_table(write_split_csv(tmp_path, EXAMPLE_ROWS)))

    # a pool image that is itself a split image
    assert link_file_name_to_woman("img-7.jpg", woman_lookup) == ("S2|1", LINK_BY_EXACT_FILE_NAME)
    assert link_file_name_to_woman("A001_2.jpg", woman_lookup) == ("S1|1", LINK_BY_EXACT_FILE_NAME)

    # a pool image that is NOT in the split but shares a woman's prefix
    assert link_file_name_to_woman("A001_9.jpg", woman_lookup) == ("S1|1", LINK_BY_FILE_NAME_PREFIX)
    assert link_file_name_to_woman("B002_lowquality.jpg", woman_lookup) == ("S1|2", LINK_BY_FILE_NAME_PREFIX)

    # pool images that cannot be tied to any split woman
    assert link_file_name_to_woman("img-8.jpg", woman_lookup) == (None, NOT_LINKED)
    assert link_file_name_to_woman("Z999_1.jpg", woman_lookup) == (None, NOT_LINKED)

    # the woman's partition is found through the woman
    assert woman_lookup["partition_of_woman"]["S1|2"] == "test"
    assert woman_lookup["partition_of_woman"]["S1|1"] == "train"


def test_stops_when_a_prefix_belongs_to_two_women(tmp_path):
    rows = EXAMPLE_ROWS + [("A001_3.jpg", "S1", "77", "train")]
    with pytest.raises(ValueError) as error:
        read_split_table(write_split_csv(tmp_path, rows))
    assert "1 prefixes belong to several women" in str(error.value)
    assert "A001" not in str(error.value)  # counts only, no identifiers


def test_stops_when_a_woman_has_two_prefixes(tmp_path):
    rows = EXAMPLE_ROWS + [("Q555_1.jpg", "S1", "1", "train")]
    with pytest.raises(ValueError) as error:
        read_split_table(write_split_csv(tmp_path, rows))
    assert "1 women have several prefixes" in str(error.value)


def test_stops_when_a_woman_is_in_two_partitions(tmp_path):
    rows = EXAMPLE_ROWS + [("A001_3.jpg", "S1", "1", "test")]
    with pytest.raises(ValueError) as error:
        read_split_table(write_split_csv(tmp_path, rows))
    assert "1 women have images in more than one partition" in str(error.value)


def test_stops_on_a_repeated_file_name(tmp_path):
    rows = EXAMPLE_ROWS + [("A001_1.jpg", "S1", "1", "train")]
    with pytest.raises(ValueError) as error:
        read_split_table(write_split_csv(tmp_path, rows))
    assert "more than once" in str(error.value)


def test_stops_on_an_unknown_partition(tmp_path):
    rows = EXAMPLE_ROWS + [("D004_1.jpg", "S1", "4", "holdout")]
    with pytest.raises(ValueError) as error:
        read_split_table(write_split_csv(tmp_path, rows))
    assert "partition other than" in str(error.value)


def test_stops_on_a_missing_value(tmp_path):
    rows = EXAMPLE_ROWS + [("D004_1.jpg", "S1", "", "train")]
    with pytest.raises(ValueError) as error:
        read_split_table(write_split_csv(tmp_path, rows))
    assert "missing values" in str(error.value)
