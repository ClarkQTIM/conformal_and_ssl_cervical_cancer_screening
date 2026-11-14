"""
Compare two tables that say which image is in which partition, with which label and bounding box.

Why this file exists
--------------------
Two tables could feed fine-tuning: the table the audit and Stage 1 used, and
the table the 2024 runs read. Before one of them is chosen, they are compared
(Chris, 2026-11-13: "compare them first"). This script does that, and it is
also the survey of a table before `stage2/build_input_list.py` reads it: it
counts everything that script would stop on.

It decides nothing and changes nothing. It reads the two tables and counts.

What it reports, for each table
-------------------------------
  the column names, and which of the columns fine-tuning needs are missing;
  rows, repeated image names, empty cells;
  the values of the partition, label and study columns, with counts;
  images by partition and label; women by partition; women in several partitions;
  bounding-box cells that are whole numbers, have a fraction, or are not numbers;
  boxes that are empty or negative.

What it reports, for the pair
-----------------------------
  images in both tables, in the first only, in the second only;
  for the images in both: how many agree on partition, label, woman and box,
  as tables of counts, and the largest difference between two boxes in pixels.

What it prints and writes: counts only. Never an image name, a woman's ID, or
a row of a table. Column names and the values of the partition, label and
study columns are not patient-level and are shown, but only when a column has
at most 12 different values, so that a column of IDs could never be listed.

Run it (on the server):
    python stage2/compare_split_tables.py --first-csv <table> --second-csv <table> --output-folder <folder outside the repo>

The report is printed, and saved in the output folder as split_table_comparison.txt and .json.
The folder must be new or empty: each comparison gets a folder of its own.
"""

import argparse
import datetime
import os
import sys
from pathlib import Path

# Lets this script import the repo's own folders from any working directory.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import pandas as pd

from common.run_records import current_git_commit_of_clean_repo, sha256_of_file, write_json_file
from stage1.woman_id import woman_key
from stage2.input_table import (
    BOX_COLUMNS,
    COLUMNS_THAT_ARE_READ,
    IMAGE_NAME_COLUMN,
    LABEL_COLUMN,
    PARTITION_COLUMN,
    STUDY_COLUMN,
    WOMAN_ID_COLUMN,
    whole_number_or_none,
)

MOST_VALUES_SHOWN = 12


def read_table_as_text(table_path):
    """Read every cell as text, so that nothing is converted behind our back."""
    return pd.read_csv(table_path, dtype=str, keep_default_na=False)


def count_values(values):
    """Count how often each value occurs; refuse to list them if there are many (it could be a column of IDs)."""
    counts = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    if len(counts) > MOST_VALUES_SHOWN:
        return {f"(more than {MOST_VALUES_SHOWN} different values; not listed)": len(counts)}
    return {str(value): counts[value] for value in sorted(counts.keys())}


def count_pairs(first_values, second_values, first_name, second_name):
    """Count how often each pair of values occurs, for example (partition in the first table, in the second).

    The pairs are listed only if each of the two columns has few different values.
    """
    first_values = list(first_values)
    second_values = list(second_values)
    if len(set(first_values)) > MOST_VALUES_SHOWN or len(set(second_values)) > MOST_VALUES_SHOWN:
        return {f"(a column has more than {MOST_VALUES_SHOWN} different values; not listed)": len(first_values)}
    counts = {}
    for first, second in zip(first_values, second_values):
        pair = f"{first_name} {first} | {second_name} {second}"
        counts[pair] = counts.get(pair, 0) + 1
    return {pair: counts[pair] for pair in sorted(counts.keys())}


def number_or_none(text):
    try:
        value = float(text)
    except ValueError:
        return None
    if value != value or value in (float("inf"), float("-inf")):
        return None
    return value


def survey_box_columns(table):
    """How many bounding-box cells are whole numbers, have a fraction, or are not numbers; how many boxes are unusable."""
    survey = {}
    for name in BOX_COLUMNS:
        numbers = [number_or_none(text) for text in table[name]]
        survey[name] = {
            "whole numbers": sum(1 for number in numbers if number is not None and number == int(number)),
            "numbers with a fraction": sum(1 for number in numbers if number is not None and number != int(number)),
            "empty or not a number": sum(1 for number in numbers if number is None),
            "negative": sum(1 for number in numbers if number is not None and number < 0),
        }
    boxes = list(zip(*[[number_or_none(text) for text in table[name]] for name in BOX_COLUMNS]))
    complete_boxes = [box for box in boxes if None not in box]
    survey["boxes with all four numbers"] = len(complete_boxes)
    survey["boxes that are empty (x1 >= x2 or y1 >= y2)"] = sum(
        1 for x1, x2, y1, y2 in complete_boxes if x1 >= x2 or y1 >= y2
    )
    return survey


def survey_one_table(table_path):
    """Count what one table holds. Returns (the survey, the table), the table for the comparison of the pair."""
    table = read_table_as_text(table_path)
    columns = list(table.columns)
    survey = {
        "path": str(table_path),
        "sha256": sha256_of_file(table_path),
        "rows": len(table),
        "number_of_columns": len(columns),
        "column_names": columns,
        "columns_fine_tuning_needs_that_are_missing": [name for name in COLUMNS_THAT_ARE_READ if name not in columns],
    }
    survey["empty_cells_in_the_columns_fine_tuning_needs"] = {
        name: int((table[name] == "").sum()) for name in COLUMNS_THAT_ARE_READ if name in columns
    }

    if IMAGE_NAME_COLUMN in columns:
        survey["different_image_names"] = int(table[IMAGE_NAME_COLUMN].nunique())
        survey["rows_that_repeat_an_image_name"] = len(table) - int(table[IMAGE_NAME_COLUMN].nunique())
    if PARTITION_COLUMN in columns:
        survey["partition_values"] = count_values(table[PARTITION_COLUMN])
    if STUDY_COLUMN in columns:
        survey["study_values"] = count_values(table[STUDY_COLUMN])
    if LABEL_COLUMN in columns:
        survey["label_values"] = count_values(table[LABEL_COLUMN])
        survey["labels_that_are_not_whole_numbers"] = sum(
            1 for text in table[LABEL_COLUMN] if whole_number_or_none(text) is None
        )
    if PARTITION_COLUMN in columns and LABEL_COLUMN in columns:
        survey["images_by_partition_and_label"] = count_pairs(
            table[PARTITION_COLUMN], table[LABEL_COLUMN], "partition", "label")
    if STUDY_COLUMN in columns and WOMAN_ID_COLUMN in columns and PARTITION_COLUMN in columns:
        partitions_of_woman = {}
        for study, woman_id, partition in zip(table[STUDY_COLUMN], table[WOMAN_ID_COLUMN], table[PARTITION_COLUMN]):
            partitions_of_woman.setdefault(woman_key(study, woman_id), set()).add(partition)
        survey["women"] = len(partitions_of_woman)
        survey["women_by_partition"] = count_values(
            [partition for partitions in partitions_of_woman.values() for partition in partitions]
        )
        survey["women_in_more_than_one_partition"] = sum(1 for partitions in partitions_of_woman.values() if len(partitions) > 1)
    if all(name in columns for name in BOX_COLUMNS):
        survey["bounding_boxes"] = survey_box_columns(table)
    return survey, table


def compare_the_pair(first_table, second_table):
    """Count how the two tables agree on the images they share. Returns a dictionary of counts."""
    if IMAGE_NAME_COLUMN not in first_table.columns or IMAGE_NAME_COLUMN not in second_table.columns:
        return {"compared": False, "reason": f"a table lacks the column {IMAGE_NAME_COLUMN}"}
    if first_table[IMAGE_NAME_COLUMN].duplicated().any() or second_table[IMAGE_NAME_COLUMN].duplicated().any():
        return {"compared": False, "reason": "a table repeats an image name, so images cannot be matched one to one"}

    # The rows are matched by image name. Nothing here relies on the order of the rows.
    first_by_name = first_table.set_index(IMAGE_NAME_COLUMN)
    second_by_name = second_table.set_index(IMAGE_NAME_COLUMN)
    names_in_both = sorted(set(first_by_name.index) & set(second_by_name.index))
    only_in_first = sorted(set(first_by_name.index) - set(second_by_name.index))
    only_in_second = sorted(set(second_by_name.index) - set(first_by_name.index))
    first_shared = first_by_name.loc[names_in_both]
    second_shared = second_by_name.loc[names_in_both]

    comparison = {
        "compared": True,
        "images_in_both": len(names_in_both),
        "images_only_in_the_first": len(only_in_first),
        "images_only_in_the_second": len(only_in_second),
    }
    if PARTITION_COLUMN in first_by_name.columns:
        comparison["partition_of_images_only_in_the_first"] = count_values(first_by_name.loc[only_in_first, PARTITION_COLUMN])
    if PARTITION_COLUMN in second_by_name.columns:
        comparison["partition_of_images_only_in_the_second"] = count_values(second_by_name.loc[only_in_second, PARTITION_COLUMN])

    for name, column in [("partition", PARTITION_COLUMN), ("label", LABEL_COLUMN), ("study", STUDY_COLUMN)]:
        if column in first_shared.columns and column in second_shared.columns:
            comparison[f"{name}_in_the_two_tables"] = count_pairs(
                first_shared[column], second_shared[column], "first:", "second:")

    if LABEL_COLUMN in first_shared.columns and LABEL_COLUMN in second_shared.columns:
        # "2" and "2.0" are the same label, so labels are compared as numbers.
        comparison["images_with_the_same_label"] = sum(
            1 for first, second in zip(first_shared[LABEL_COLUMN], second_shared[LABEL_COLUMN])
            if number_or_none(first) is not None and number_or_none(first) == number_or_none(second)
        )
    if all(column in table.columns for table in (first_shared, second_shared) for column in (STUDY_COLUMN, WOMAN_ID_COLUMN)):
        comparison["images_with_the_same_woman"] = sum(
            1 for first_study, first_id, second_study, second_id in zip(
                first_shared[STUDY_COLUMN], first_shared[WOMAN_ID_COLUMN],
                second_shared[STUDY_COLUMN], second_shared[WOMAN_ID_COLUMN])
            if woman_key(first_study, first_id) == woman_key(second_study, second_id)
        )
    if all(column in table.columns for table in (first_shared, second_shared) for column in BOX_COLUMNS):
        first_boxes = list(zip(*[[number_or_none(text) for text in first_shared[column]] for column in BOX_COLUMNS]))
        second_boxes = list(zip(*[[number_or_none(text) for text in second_shared[column]] for column in BOX_COLUMNS]))
        same_box = 0
        box_not_comparable = 0
        largest_difference = 0.0
        for first_box, second_box in zip(first_boxes, second_boxes):
            if None in first_box or None in second_box:
                box_not_comparable += 1
            elif first_box == second_box:
                same_box += 1
            else:
                largest_difference = max(largest_difference, max(abs(a - b) for a, b in zip(first_box, second_box)))
        comparison["images_with_the_same_box"] = same_box
        comparison["images_with_a_different_box"] = len(names_in_both) - same_box - box_not_comparable
        comparison["images_whose_boxes_cannot_be_compared"] = box_not_comparable
        comparison["largest_difference_between_two_boxes_in_pixels"] = largest_difference
    return comparison


def format_lines(counts):
    """Turn a dictionary of counts into lines of text; a dictionary inside it is indented below its name."""
    lines = []
    for name, value in counts.items():
        if isinstance(value, dict) and len(value) == 0:
            lines.append(f"  {name}: (none)")
        elif isinstance(value, dict):
            lines.append(f"  {name}:")
            for inner_name, inner_value in value.items():
                lines.append(f"      {inner_name}: {inner_value}")
        else:
            lines.append(f"  {name}: {value}")
    return lines


def format_report(report):
    lines = [
        "COMPARISON OF TWO SPLIT TABLES (counts only)",
        f"written at (UTC): {report['written_at_utc']}   git commit: {report['git_commit']}",
        "",
    ]
    lines.append("THE FIRST TABLE")
    lines.extend(format_lines(report["first"]))
    lines.append("")
    lines.append("THE SECOND TABLE")
    lines.extend(format_lines(report["second"]))
    lines.append("")
    lines.append("THE TWO TABLES TOGETHER (rows matched by image name)")
    lines.extend(format_lines(report["pair"]))
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Compare two split tables. Counts only.")
    parser.add_argument("--first-csv", required=True)
    parser.add_argument("--second-csv", required=True)
    parser.add_argument("--output-folder", required=True, help="a folder outside the repo, for the report")
    command_line = parser.parse_args()

    git_commit = current_git_commit_of_clean_repo(REPO_ROOT)
    # One comparison per folder: an earlier report is never overwritten.
    os.makedirs(command_line.output_folder, exist_ok=True)
    if len(os.listdir(command_line.output_folder)) > 0:
        raise RuntimeError(f"the output folder {command_line.output_folder} is not empty; give each comparison a folder of its own")

    first_survey, first_table = survey_one_table(command_line.first_csv)
    second_survey, second_table = survey_one_table(command_line.second_csv)
    report = {
        "written_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit,
        "first": first_survey,
        "second": second_survey,
        "pair": compare_the_pair(first_table, second_table),
    }

    write_json_file(os.path.join(command_line.output_folder, "split_table_comparison.json"), report)
    report_text = format_report(report)
    with open(os.path.join(command_line.output_folder, "split_table_comparison.txt"), "w") as report_file:
        report_file.write(report_text)
    print(report_text)


if __name__ == "__main__":
    main()
