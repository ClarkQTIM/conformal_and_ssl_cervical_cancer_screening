"""
Read the table that gives, for each image: its partition, its label, its bounding box and its woman.

Why this file exists
--------------------
Fine-tuning needs labels, so it reads patient-level information. This module is
the only place that reads the table. What it returns stays inside programs that
run on the server. What it prints or puts into an error message is counts only.

It replaces the reading in the 2024 code (`gray_zone/run_model.py` lines 67-96
and `gray_zone/loader.py` lines 225-265), which printed the first rows of the
table, dropped rows labelled -1 without stopping, and wrote a copy of the table
into every run folder.

Nothing here decides anything silently: a table with an empty name or ID, a
repeated image, an unknown partition, a woman in two partitions, a label
outside the classes or a malformed bounding box stops the program, and the
message says how many rows are affected.
"""

import pandas as pd

from stage1.woman_id import KNOWN_PARTITIONS, woman_key

# The names of the columns in the table. They are the names used in 2024
# (command line of the 2024 runs: `-ic MASKED_IMG_ID -lc CC_ST`; split column `dataset`;
# bounding box columns as read in gray_zone/loader.py lines 90-92).
IMAGE_NAME_COLUMN = "MASKED_IMG_ID"
LABEL_COLUMN = "CC_ST"
PARTITION_COLUMN = "dataset"
STUDY_COLUMN = "STUDY"
WOMAN_ID_COLUMN = "ID"
BOX_COLUMNS = ["x1", "x2", "y1", "y2"]

COLUMNS_THAT_ARE_READ = [IMAGE_NAME_COLUMN, LABEL_COLUMN, PARTITION_COLUMN, STUDY_COLUMN, WOMAN_ID_COLUMN] + BOX_COLUMNS


def whole_number_or_none(text):
    """Turn the text of a table cell into a whole number. Return None if it is not one.

    "2" and "2.0" give 2. "", "nan", "2.5" and "abc" give None.
    """
    try:
        value = float(text)
    except ValueError:
        return None
    if value != value or value in (float("inf"), float("-inf")):   # not-a-number, or infinite
        return None
    if value != int(value):
        return None
    return int(value)


def read_fine_tuning_table(table_path, number_of_classes):
    """Read the table and return one dictionary per image. Stops if the table is not as expected.

    Each returned row has: image_name, partition, label (0 .. number_of_classes - 1),
    woman (study and woman number joined, as in Stage 1), study (for counts by study),
    x1, x2, y1, y2 (whole numbers).
    """
    header = pd.read_csv(table_path, nrows=0)
    missing_columns = [name for name in COLUMNS_THAT_ARE_READ if name not in header.columns]
    if len(missing_columns) > 0:
        raise ValueError(f"the table lacks these columns: {missing_columns}")

    # Every cell is read as text, and turned into a number here, so that nothing is converted behind our back.
    table = pd.read_csv(table_path, usecols=COLUMNS_THAT_ARE_READ, dtype=str, keep_default_na=False)

    # An empty name, study or ID cannot be left to pass: two women with an empty ID would count as one.
    for name in [IMAGE_NAME_COLUMN, STUDY_COLUMN, WOMAN_ID_COLUMN]:
        rows_with_an_empty_cell = int((table[name].str.strip() == "").sum())
        if rows_with_an_empty_cell > 0:
            raise ValueError(f"{rows_with_an_empty_cell} of {len(table)} rows have an empty cell in the column {name}")

    rows = []
    rows_with_a_bad_label = 0
    rows_with_a_bad_box = 0
    for record in table.to_dict(orient="records"):
        label = whole_number_or_none(record[LABEL_COLUMN])
        if label is None or not (0 <= label < number_of_classes):
            rows_with_a_bad_label += 1
            continue
        box = [whole_number_or_none(record[name]) for name in BOX_COLUMNS]
        x1, x2, y1, y2 = box
        if None in box or not (0 <= x1 < x2 and 0 <= y1 < y2):
            rows_with_a_bad_box += 1
            continue
        rows.append({
            "image_name": record[IMAGE_NAME_COLUMN],
            "partition": record[PARTITION_COLUMN],
            "label": label,
            "woman": woman_key(record[STUDY_COLUMN], record[WOMAN_ID_COLUMN]),
            "study": record[STUDY_COLUMN],
            "x1": x1, "x2": x2, "y1": y1, "y2": y2,
        })

    if rows_with_a_bad_label > 0:
        raise ValueError(
            f"{rows_with_a_bad_label} of {len(table)} rows have a label that is not a whole number "
            f"from 0 to {number_of_classes - 1}. Decide what to do with them before fine-tuning."
        )
    if rows_with_a_bad_box > 0:
        raise ValueError(
            f"{rows_with_a_bad_box} of {len(table)} rows have a bounding box that is missing, not whole numbers, "
            "negative or empty. Decide what to do with them before fine-tuning."
        )

    check_image_names_are_unique(rows)
    check_partitions_are_known(rows)
    check_each_woman_is_in_one_partition(rows)
    return rows


def check_image_names_are_unique(rows):
    names = [row["image_name"] for row in rows]
    repeated = len(names) - len(set(names))
    if repeated > 0:
        raise ValueError(f"{repeated} rows repeat an image name that an earlier row already has")


def check_partitions_are_known(rows):
    unknown = sum(1 for row in rows if row["partition"] not in KNOWN_PARTITIONS)
    if unknown > 0:
        raise ValueError(f"{unknown} rows have a partition that is not one of {KNOWN_PARTITIONS}")


def check_each_woman_is_in_one_partition(rows):
    partitions_of_woman = {}
    for row in rows:
        partitions_of_woman.setdefault(row["woman"], set()).add(row["partition"])
    women_in_several = sum(1 for partitions in partitions_of_woman.values() if len(partitions) > 1)
    if women_in_several > 0:
        raise ValueError(f"{women_in_several} women have images in more than one partition")


def count_by_partition_and_class(rows, number_of_classes):
    """Count images and women per partition, and images per class within each partition. Counts only."""
    counts = {}
    for partition in KNOWN_PARTITIONS:
        rows_of_partition = [row for row in rows if row["partition"] == partition]
        counts[partition] = {
            "images": len(rows_of_partition),
            "women": len({row["woman"] for row in rows_of_partition}),
            "images by class": {
                str(label): sum(1 for row in rows_of_partition if row["label"] == label)
                for label in range(number_of_classes)
            },
        }
    return counts
