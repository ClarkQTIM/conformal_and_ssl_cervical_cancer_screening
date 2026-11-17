"""
The input list: one line per image that fine-tuning or prediction may read.

Why this file exists
--------------------
It plays the part the manifest plays in Stage 1. `stage2/build_input_list.py`
writes the list once, after finding every image of the table on disk and
checking that it opens and that its bounding box fits inside it. Every run then
reads the list, and must be told the list's SHA-256 on the command line, so a
run cannot quietly use another list.

The list holds image names, labels and women. It is written on the server,
outside the git repo, and nothing in this file prints a line of it.
"""

import csv

from common.run_records import sha256_of_file

# `box_was_cut` is 1 for a row whose box passed its image's edge in the table and was
# cut to the edge when the list was built, and 0 otherwise. x2 and y2 are then the cut
# values. The column lets a later analysis leave those images out, by code.
INPUT_LIST_COLUMNS = ["image_name", "image_path", "partition", "label", "x1", "x2", "y1", "y2", "woman", "box_was_cut"]
COLUMNS_HOLDING_WHOLE_NUMBERS = ["label", "x1", "x2", "y1", "y2", "box_was_cut"]


def write_input_list(input_list_csv, rows):
    """Write the rows (dictionaries with the keys in INPUT_LIST_COLUMNS) as a CSV file."""
    with open(input_list_csv, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=INPUT_LIST_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row[name] for name in INPUT_LIST_COLUMNS})


def read_input_list(input_list_csv, expected_sha256):
    """Read the input list after checking that it is the expected file. Returns (rows, sha256)."""
    actual_sha256 = sha256_of_file(input_list_csv)
    if actual_sha256 != expected_sha256:
        raise ValueError(
            "the input list is not the expected one: its SHA-256 differs from the one given on the command line"
        )
    rows = []
    with open(input_list_csv, newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != INPUT_LIST_COLUMNS:
            raise ValueError(f"the input list must have exactly these columns: {INPUT_LIST_COLUMNS}")
        for row in reader:
            for name in COLUMNS_HOLDING_WHOLE_NUMBERS:
                row[name] = int(row[name])
            rows.append(row)
    return rows, actual_sha256


def rows_of_partition(rows, partition):
    return [row for row in rows if row["partition"] == partition]


def first_rows_of_each_class(rows, number_per_class, number_of_classes):
    """For smoke tests only: keep the first `number_per_class` rows of each class, in the list's order."""
    kept = []
    kept_per_class = {label: 0 for label in range(number_of_classes)}
    for row in rows:
        if kept_per_class[row["label"]] < number_per_class:
            kept.append(row)
            kept_per_class[row["label"]] += 1
    return kept
