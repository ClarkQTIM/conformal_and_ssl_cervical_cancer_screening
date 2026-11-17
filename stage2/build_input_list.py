"""
Build the input list for fine-tuning and prediction: check every image and box once, before any run.

Why this file exists
--------------------
In 2024 the fine-tuning loader found out about a problem image in the middle
of a run, and hid it: a file that could not be read was read again with
cut-short files allowed, and a bounding box that passed the image's edge was
cut to the edge by the way arrays are sliced (`gray_zone/loader.py` lines
80-92). Nobody knows how often either happened.

Here every image of the table is found, opened in full and compared with its
bounding box before any run starts. This script is strict: if a single row has
a problem, it writes NO input list. It writes the counts (and, on the server
only, the rows concerned), and a person decides what to do. Nothing is left
out, cut or replaced by this script on its own.

Boxes that pass the image's edge
--------------------------------
The first run on the real table (2026-11-16) found 179 of 17,013 boxes that
reach past the right or bottom edge of their image; everything else passed.
What happens to such a box is therefore a setting that must be given on the
command line, with no default:

  --boxes-past-the-edge stop
      Such a row is a problem, and no list is written. The report says how
      much of each box lies inside its image, which edge it passes, and in
      which studies. This is the setting for looking before deciding.

  --boxes-past-the-edge cut-to-the-edge
      The box is cut to the image's edge, which is what the 2024 slice did
      (`cut_box_to_image` in stage2/image_steps.py). The row goes into the list
      with the cut box and with `box_was_cut` set to 1; the report counts these
      rows. A box of which nothing lies inside its image cannot be cut and
      stays a problem.

What it does
------------
  1. Reads the table (image name, partition, label, bounding box, woman) and
     checks it (`stage2/input_table.py`).
  2. Finds each image under the image folder by its file name, as Stage 1 did.
  3. Opens every image in full, with the one function every run uses, and
     checks that the image is stored as RGB and that its box lies inside it.
  4. Applies the setting for boxes that pass the image's edge.
  5. If every row passed: writes the input list and its SHA-256.

What it writes (in the output folder, which is OUTSIDE the git repo)
--------------------------------------------------------------------
  input_list.csv              one line per image       patient-level, server only
  rows_with_problems.csv      only if there are any    patient-level, server only
  input_list_report.txt/.json counts and summaries     aggregate

What it prints: counts and summaries only. Never an image name, a label next to
an image, or an ID.

Run it (on the server):
    python stage2/build_input_list.py --config configs/stage2_input_list.json \\
        --table-csv <path to the table> --processes <number> \\
        --boxes-past-the-edge <stop or cut-to-the-edge>

The table and the number of processes are given on the command line: which
table to use is decided after `stage2/compare_split_tables.py` has been run,
and the number of processes is a speed setting for the machine at hand. The
report records the table's path and SHA-256.
"""

import argparse
import csv
import datetime
import json
import os
import socket
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# Lets this script import the repo's own folders (`common`, `stage1`, `stage2`) from any working directory.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy
from PIL import Image

from common.run_records import current_git_commit_of_clean_repo, sha256_of_file, write_json_file
from stage1.image_files import index_files_by_name, open_image_as_rgb
from stage1.woman_id import KNOWN_PARTITIONS
from stage2.image_steps import box_lies_inside_image, crop_to_box, cut_box_to_image
from stage2.input_list import read_input_list, write_input_list
from stage2.input_table import COLUMNS_THAT_ARE_READ, count_by_partition_and_class, read_fine_tuning_table

CONFIG_KEYS = ["image_root_folder", "number_of_classes", "output_folder"]

OUTCOME_IN_THE_LIST = "in the input list"
OUTCOME_IN_THE_LIST_BOX_CUT = "in the input list, its box cut to the image's edge"
OUTCOME_NOT_FOUND = "image file not found"
OUTCOME_SEVERAL_DIFFERENT_FILES = "several different files have this name"
OUTCOME_UNREADABLE = "image cannot be read"
OUTCOME_NOT_RGB = "image is not stored as RGB"
OUTCOME_BOX_PASSES_EDGE = "bounding box passes the image's edge"
ALL_OUTCOMES = [
    OUTCOME_IN_THE_LIST,
    OUTCOME_IN_THE_LIST_BOX_CUT,
    OUTCOME_NOT_FOUND,
    OUTCOME_SEVERAL_DIFFERENT_FILES,
    OUTCOME_UNREADABLE,
    OUTCOME_NOT_RGB,
    OUTCOME_BOX_PASSES_EDGE,
]
OUTCOMES_THAT_ARE_IN_THE_LIST = [OUTCOME_IN_THE_LIST, OUTCOME_IN_THE_LIST_BOX_CUT]

# The two settings for a box that passes its image's edge (see the top of this file).
RULE_STOP = "stop"
RULE_CUT_TO_THE_EDGE = "cut-to-the-edge"
RULES_FOR_BOXES_PAST_THE_EDGE = [RULE_STOP, RULE_CUT_TO_THE_EDGE]


# --------------------------------------------------------------------------- reading the inputs

def read_config(config_path):
    """Read the JSON config and stop unless it has exactly the expected settings (no defaults, no extras)."""
    with open(config_path) as config_file:
        config = json.load(config_file)
    if sorted(config.keys()) != sorted(CONFIG_KEYS):
        raise ValueError(f"the config must have exactly these keys: {sorted(CONFIG_KEYS)}; it has {sorted(config.keys())}")
    return config


def prepare_empty_output_folder(output_folder):
    """Create the output folder, and stop if it already holds files, so that two lists can never mix."""
    os.makedirs(output_folder, exist_ok=True)
    existing_entries = os.listdir(output_folder)
    if len(existing_entries) > 0:
        raise RuntimeError(
            f"the output folder {output_folder} already holds {len(existing_entries)} entries. "
            "Move it away (do not delete it if runs have used its list) and run again."
        )


# --------------------------------------------------------------------------- finding and checking the images

def locate_images(rows, paths_of_file_name):
    """Find each image on disk by its file name. Rows that cannot be placed get their outcome here.

      * no file                             -> 'image file not found'
      * one file                            -> that file
      * several files with identical bytes  -> the first one in sorted order
      * several files with different bytes  -> 'several different files have this name'
    """
    for row in rows:
        candidate_paths = paths_of_file_name.get(row["image_name"], [])
        row["times_found_on_disk"] = len(candidate_paths)
        row["image_path"] = None
        row["outcome"] = None

        if len(candidate_paths) == 0:
            row["outcome"] = OUTCOME_NOT_FOUND
        elif len(candidate_paths) == 1:
            row["image_path"] = candidate_paths[0]
        else:
            hashes_of_copies = {sha256_of_file(candidate_path) for candidate_path in candidate_paths}
            if len(hashes_of_copies) == 1:
                row["image_path"] = candidate_paths[0]
            else:
                row["outcome"] = OUTCOME_SEVERAL_DIFFERENT_FILES


def describe_box_past_the_edge(image, x1, x2, y1, y2):
    """Facts about a box that passes its image's edge, for the report. Nothing is decided here.

    The table reader has already refused negative coordinates and empty boxes
    (`stage2/input_table.py`), so the right and the bottom edge are the only
    ones a box can pass.
    """
    width, height = image.size
    cut_x1, cut_x2, cut_y1, cut_y2 = cut_box_to_image(width, height, x1, x2, y1, y2)
    cut_box_lies_inside = box_lies_inside_image(width, height, cut_x1, cut_x2, cut_y1, cut_y2)
    facts = {
        "passes_the_right_edge": x2 > width,
        "passes_the_bottom_edge": y2 > height,
        "fits_if_width_and_height_are_swapped": box_lies_inside_image(height, width, x1, x2, y1, y2),
        "cut_box": [cut_x1, cut_x2, cut_y1, cut_y2],
        "cut_box_lies_inside_the_image": cut_box_lies_inside,
    }
    if cut_box_lies_inside:
        facts["share_of_the_box_inside_the_image"] = (cut_x2 - cut_x1) * (cut_y2 - cut_y1) / ((x2 - x1) * (y2 - y1))
        cut_crop = crop_to_box(image, cut_x1, cut_x2, cut_y1, cut_y2)
        facts["cut_crop_has_one_single_value"] = bool(cut_crop.min() == cut_crop.max())
    else:
        # The box begins beyond the image: nothing of it lies inside, and there is nothing to cut it to.
        facts["share_of_the_box_inside_the_image"] = 0.0
    return facts


def check_one_image_and_box(task):
    """Open one image in full and compare it with its bounding box. Runs in a worker process.

    `task` is (image_name, image_path, x1, x2, y1, y2). Returns a dictionary that
    repeats the image name, so the caller can match results to rows by name.

    No exception escapes: the purpose is to count every image that fails,
    whatever the reason, so an error is caught and returned with its type.
    Nothing is hidden; the caller counts each failure and no list is written.
    """
    image_name, image_path, x1, x2, y1, y2 = task
    try:
        image = open_image_as_rgb(image_path)
        with Image.open(image_path) as image_header:
            mode_in_file = image_header.mode
    except Exception as error:
        return {"image_name": image_name, "outcome": OUTCOME_UNREADABLE, "error_type": type(error).__name__}

    width, height = image.size
    result = {"image_name": image_name, "width": width, "height": height, "mode_in_file": mode_in_file}
    if mode_in_file != "RGB":
        result["outcome"] = OUTCOME_NOT_RGB
        return result
    if not box_lies_inside_image(width, height, x1, x2, y1, y2):
        result["outcome"] = OUTCOME_BOX_PASSES_EDGE
        result["pixels_past_the_edge"] = max(x2 - width, y2 - height)
        result.update(describe_box_past_the_edge(image, x1, x2, y1, y2))
        return result

    cropped = crop_to_box(image, x1, x2, y1, y2)
    result["outcome"] = OUTCOME_IN_THE_LIST
    result["crop_has_one_single_value"] = bool(cropped.min() == cropped.max())
    return result


def check_every_located_image(rows, number_of_processes):
    """Check every image that was found on disk, in several processes, and set each row's outcome."""
    rows_to_check = [row for row in rows if row["outcome"] is None]
    tasks = [(row["image_name"], row["image_path"], row["x1"], row["x2"], row["y1"], row["y2"]) for row in rows_to_check]

    result_of_image_name = {}
    with ProcessPoolExecutor(max_workers=number_of_processes) as executor:
        for result in executor.map(check_one_image_and_box, tasks, chunksize=16):
            result_of_image_name[result["image_name"]] = result
            if len(result_of_image_name) % 2000 == 0:
                print(f"    checked {len(result_of_image_name)} of {len(tasks)} images", flush=True)

    if set(result_of_image_name.keys()) != {row["image_name"] for row in rows_to_check}:
        raise RuntimeError("the images that were checked are not the images that were asked for")

    for row in rows_to_check:
        row["check"] = result_of_image_name[row["image_name"]]
        row["outcome"] = row["check"]["outcome"]


def apply_rule_for_boxes_past_the_edge(rows, rule):
    """Carry out the setting given on the command line. Every row gets `box_was_cut`, 0 or 1.

      'stop'             nothing changes: a box that passes the edge stays a problem
      'cut-to-the-edge'  the box is cut to the image's edge and the row goes into the list, marked;
                         a box of which nothing lies inside its image stays a problem
    """
    if rule not in RULES_FOR_BOXES_PAST_THE_EDGE:
        raise ValueError(f"the rule for boxes that pass the edge must be one of {RULES_FOR_BOXES_PAST_THE_EDGE}, not {rule!r}")
    for row in rows:
        row["box_was_cut"] = 0
        can_be_cut = row["outcome"] == OUTCOME_BOX_PASSES_EDGE and row["check"]["cut_box_lies_inside_the_image"]
        if rule == RULE_CUT_TO_THE_EDGE and can_be_cut:
            row["x1"], row["x2"], row["y1"], row["y2"] = row["check"]["cut_box"]
            row["box_was_cut"] = 1
            row["outcome"] = OUTCOME_IN_THE_LIST_BOX_CUT


# --------------------------------------------------------------------------- counting (aggregate only)

def count_outcomes_by_partition(rows):
    counts = {partition: {outcome: 0 for outcome in ALL_OUTCOMES} for partition in KNOWN_PARTITIONS}
    for row in rows:
        counts[row["partition"]][row["outcome"]] += 1
    return counts


def count_unreadable_by_error_type(rows):
    counts = {}
    for row in rows:
        if row["outcome"] == OUTCOME_UNREADABLE:
            error_type = row["check"]["error_type"]
            counts[error_type] = counts.get(error_type, 0) + 1
    return counts


def count_times_found_on_disk(rows):
    counts = {"not found": 0, "found once": 0, "found several times": 0}
    for row in rows:
        if row["times_found_on_disk"] == 0:
            counts["not found"] += 1
        elif row["times_found_on_disk"] == 1:
            counts["found once"] += 1
        else:
            counts["found several times"] += 1
    return counts


def top_folder_below(image_root_folder, image_path):
    """The first folder below the image root that a file sits in, or a fixed text if it sits in the root itself."""
    relative_parts = Path(image_path).relative_to(image_root_folder).parts
    if len(relative_parts) == 1:
        return "(the image folder itself)"
    return relative_parts[0]


def count_source_folders_by_partition(rows, image_root_folder):
    """In which folder below the image root were the images found? Folder names are not patient-level."""
    counts = {}
    for row in rows:
        if row["image_path"] is None:
            continue
        folder = top_folder_below(image_root_folder, row["image_path"])
        counts.setdefault(folder, {partition: 0 for partition in KNOWN_PARTITIONS})
        counts[folder][row["partition"]] += 1
    return counts


def smallest_median_largest(values):
    return {"smallest": float(min(values)), "median": float(numpy.median(values)), "largest": float(max(values))}


def summarise_images_and_boxes(rows):
    """Sizes of the images and of their boxes, over every row that was opened and has a box inside its image."""
    passed = [row for row in rows if row["outcome"] == OUTCOME_IN_THE_LIST]
    if len(passed) == 0:
        return {"images": 0}
    box_widths = [row["x2"] - row["x1"] for row in passed]
    box_heights = [row["y2"] - row["y1"] for row in passed]
    box_share_of_image = [
        (row["x2"] - row["x1"]) * (row["y2"] - row["y1"]) / (row["check"]["width"] * row["check"]["height"])
        for row in passed
    ]
    return {
        "images": len(passed),
        "image width in pixels": smallest_median_largest([row["check"]["width"] for row in passed]),
        "image height in pixels": smallest_median_largest([row["check"]["height"] for row in passed]),
        "box width in pixels": smallest_median_largest(box_widths),
        "box height in pixels": smallest_median_largest(box_heights),
        "box area as a share of the image area": smallest_median_largest(box_share_of_image),
        "boxes smaller than 256 pixels in width or height (enlarged by the resize)": sum(
            1 for width, height in zip(box_widths, box_heights) if width < 256 or height < 256
        ),
        "boxes that hold one single intensity value (they become black)": sum(
            1 for row in passed if row["check"]["crop_has_one_single_value"]
        ),
    }


def band_of_share_inside(share):
    """Name the band that a share (0 to 1) of a box lying inside its image falls into."""
    if share == 0:
        return "nothing of the box"
    if share < 0.50:
        return "less than half"
    if share < 0.75:
        return "0.50 to 0.75"
    if share < 0.95:
        return "0.75 to 0.95"
    return "0.95 or more"


def summarise_boxes_past_the_edge(rows):
    """Counts about the boxes that pass their image's edge in the table, whatever was then done with them."""
    checks = []
    partitions = []
    studies = []
    for row in rows:
        if "check" in row and "pixels_past_the_edge" in row["check"]:
            checks.append(row["check"])
            partitions.append(row["partition"])
            studies.append(row["study"])
    if len(checks) == 0:
        return {"boxes": 0}

    past = [check["pixels_past_the_edge"] for check in checks]
    shares = [check["share_of_the_box_inside_the_image"] for check in checks]
    by_share = {band: 0 for band in ["0.95 or more", "0.75 to 0.95", "0.50 to 0.75", "less than half", "nothing of the box"]}
    for share in shares:
        by_share[band_of_share_inside(share)] += 1
    which_edge = {"the right edge only": 0, "the bottom edge only": 0, "both": 0}
    for check in checks:
        if check["passes_the_right_edge"] and check["passes_the_bottom_edge"]:
            which_edge["both"] += 1
        elif check["passes_the_right_edge"]:
            which_edge["the right edge only"] += 1
        else:
            which_edge["the bottom edge only"] += 1
    by_study = {}
    for study in sorted(set(studies)):
        by_study[study] = sum(1 for one in studies if one == study)

    summary = {
        "boxes": len(checks),
        "by partition": {partition: sum(1 for one in partitions if one == partition) for partition in KNOWN_PARTITIONS},
        "by study": by_study,
        "pixels past the edge": smallest_median_largest(past),
        "boxes past the edge by 1 or 2 pixels": sum(1 for pixels in past if pixels <= 2),
        "boxes past the edge by more than 2 pixels": sum(1 for pixels in past if pixels > 2),
        "which edge": which_edge,
        "share of the box that lies inside the image": smallest_median_largest(shares),
        "boxes by the share that lies inside the image": by_share,
        "boxes that would fit if the image's width and height were swapped": sum(
            1 for check in checks if check["fits_if_width_and_height_are_swapped"]
        ),
        "boxes that cannot be cut, because nothing of them lies inside the image": sum(
            1 for check in checks if not check["cut_box_lies_inside_the_image"]
        ),
    }
    cut_boxes = [check["cut_box"] for check in checks if check["cut_box_lies_inside_the_image"]]
    if len(cut_boxes) > 0:
        cut_widths = [x2 - x1 for x1, x2, y1, y2 in cut_boxes]
        cut_heights = [y2 - y1 for x1, x2, y1, y2 in cut_boxes]
        summary["cut to the edge, box width in pixels"] = smallest_median_largest(cut_widths)
        summary["cut to the edge, box height in pixels"] = smallest_median_largest(cut_heights)
        summary["cut to the edge, boxes smaller than 256 pixels in width or height"] = sum(
            1 for width, height in zip(cut_widths, cut_heights) if width < 256 or height < 256
        )
        summary["cut to the edge, boxes that hold one single intensity value"] = sum(
            1 for check in checks if check["cut_box_lies_inside_the_image"] and check["cut_crop_has_one_single_value"]
        )
    return summary


# --------------------------------------------------------------------------- writing the outputs

def write_rows_with_problems(file_path, rows):
    """List the rows that did not pass, with the reason. Patient-level: it stays on the server."""
    with open(file_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["image_name", "partition", "outcome"])
        for row in rows:
            if row["outcome"] not in OUTCOMES_THAT_ARE_IN_THE_LIST:
                writer.writerow([row["image_name"], row["partition"], row["outcome"]])


def format_report(report):
    lines = []
    lines.append("INPUT LIST FOR FINE-TUNING AND PREDICTION: REPORT (counts only)")
    lines.append(f"built at (UTC): {report['built_at_utc']}   host: {report['host']}   git commit: {report['git_commit']}")
    lines.append(f"table: {report['table_csv']}")
    lines.append(f"table SHA-256: {report['table_sha256']}")
    lines.append(f"columns read from the table: {report['columns_read_from_the_table']}")
    lines.append(f"image folder: {report['image_root_folder']}")
    lines.append("")
    lines.append("1. The table, by partition (images, women, images by class)")
    for partition in KNOWN_PARTITIONS:
        counts = report["table_counts_by_partition"][partition]
        lines.append(f"   {partition:6s} images {counts['images']:6d}   women {counts['women']:6d}   by class {counts['images by class']}")
    lines.append("")
    lines.append("2. What happened to each row, by partition")
    for outcome in ALL_OUTCOMES:
        per_partition = "   ".join(
            f"{partition} {report['outcomes_by_partition'][partition][outcome]:6d}" for partition in KNOWN_PARTITIONS
        )
        lines.append(f"   {outcome:52s} {per_partition}")
    lines.append(f"   images that cannot be read, by kind of error: {report['unreadable_by_error_type']}")
    lines.append(f"   how often a file name was found below the image folder: {report['times_found_on_disk']}")
    lines.append("")
    lines.append("2b. Boxes that pass the image's edge in the table")
    lines.append(f"   setting given on the command line: {report['rule_for_boxes_past_the_edge']}")
    for name, value in report["boxes_past_the_edge"].items():
        lines.append(f"   {name}: {value}")
    lines.append("")
    lines.append("3. Where the images were found (folder below the image folder), by partition")
    for folder in sorted(report["source_folders_by_partition"].keys()):
        lines.append(f"   {folder}: {report['source_folders_by_partition'][folder]}")
    lines.append("")
    lines.append("4. Images and boxes that passed every check as they stand in the table")
    for name, value in report["images_and_boxes"].items():
        lines.append(f"   {name}: {value}")
    lines.append("")
    lines.append("5. Result")
    lines.append(f"   rows in the table: {report['rows_in_the_table']}")
    lines.append(f"   rows with a problem: {report['rows_with_a_problem']}")
    if report["input_list_written"]:
        lines.append(f"   INPUT LIST WRITTEN: {report['input_list_csv']}")
        lines.append(f"   rows in the list: {report['rows_in_the_input_list']}")
        lines.append(f"   of them, rows whose box was cut to the image's edge: {report['rows_in_the_input_list_with_a_cut_box']}")
        lines.append(f"   input list SHA-256: {report['input_list_sha256']}")
    else:
        lines.append("   NO INPUT LIST WAS WRITTEN, because at least one row has a problem.")
        lines.append("   The rows are listed, on the server only, in rows_with_problems.csv.")
    lines.append(f"   seconds taken: {report['seconds_taken']:.0f}")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- the whole job

def build_input_list(config, table_csv, number_of_processes, git_commit, rule_for_boxes_past_the_edge):
    """Do the whole job and return the report (a dictionary of counts)."""
    started_at = time.time()
    output_folder = config["output_folder"]
    image_root_folder = config["image_root_folder"]

    print("Reading and checking the table ...", flush=True)
    rows = read_fine_tuning_table(table_csv, config["number_of_classes"])

    print("Listing the files below the image folder ...", flush=True)
    paths_of_file_name = index_files_by_name(image_root_folder)
    locate_images(rows, paths_of_file_name)

    print("Opening every image and checking its box ...", flush=True)
    check_every_located_image(rows, number_of_processes)
    # The summary of these boxes is taken before the rule is applied, so it is the same under either setting.
    boxes_past_the_edge = summarise_boxes_past_the_edge(rows)
    apply_rule_for_boxes_past_the_edge(rows, rule_for_boxes_past_the_edge)

    rows_with_a_problem = sum(1 for row in rows if row["outcome"] not in OUTCOMES_THAT_ARE_IN_THE_LIST)
    report = {
        "built_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "host": socket.gethostname(),
        "git_commit": git_commit,
        "table_csv": str(table_csv),
        "table_sha256": sha256_of_file(table_csv),
        "columns_read_from_the_table": COLUMNS_THAT_ARE_READ,
        "image_root_folder": image_root_folder,
        "number_of_classes": config["number_of_classes"],
        "rows_in_the_table": len(rows),
        "table_counts_by_partition": count_by_partition_and_class(rows, config["number_of_classes"]),
        "outcomes_by_partition": count_outcomes_by_partition(rows),
        "unreadable_by_error_type": count_unreadable_by_error_type(rows),
        "rule_for_boxes_past_the_edge": rule_for_boxes_past_the_edge,
        "boxes_past_the_edge": boxes_past_the_edge,
        "times_found_on_disk": count_times_found_on_disk(rows),
        "source_folders_by_partition": count_source_folders_by_partition(rows, image_root_folder),
        "images_and_boxes": summarise_images_and_boxes(rows),
        "rows_with_a_problem": rows_with_a_problem,
        "input_list_written": rows_with_a_problem == 0,
    }

    if rows_with_a_problem == 0:
        input_list_csv = os.path.join(output_folder, "input_list.csv")
        write_input_list(input_list_csv, rows)
        input_list_sha256 = sha256_of_file(input_list_csv)
        # Read the written file back with the reader every run uses: what a run will see is what was checked.
        rows_read_back, _ = read_input_list(input_list_csv, input_list_sha256)
        if len(rows_read_back) != len(rows):
            raise RuntimeError("the input list that was written does not hold the rows that were checked")
        report["input_list_csv"] = input_list_csv
        report["input_list_sha256"] = input_list_sha256
        report["rows_in_the_input_list"] = len(rows_read_back)
        report["rows_in_the_input_list_with_a_cut_box"] = sum(row["box_was_cut"] for row in rows_read_back)
    else:
        write_rows_with_problems(os.path.join(output_folder, "rows_with_problems.csv"), rows)

    report["seconds_taken"] = time.time() - started_at
    write_json_file(os.path.join(output_folder, "input_list_report.json"), report)
    with open(os.path.join(output_folder, "input_list_report.txt"), "w") as report_file:
        report_file.write(format_report(report))
    return report


def main():
    parser = argparse.ArgumentParser(description="Check every image and box of the table and write the input list.")
    parser.add_argument("--config", required=True, help="path to configs/stage2_input_list.json")
    parser.add_argument("--table-csv", required=True, help="the table with image names, partitions, labels and boxes")
    parser.add_argument("--processes", required=True, type=int, help="number of processes that open images")
    parser.add_argument("--boxes-past-the-edge", required=True, choices=RULES_FOR_BOXES_PAST_THE_EDGE,
                        help="what to do with a box that passes its image's edge; explained at the top of this file")
    command_line = parser.parse_args()

    config = read_config(command_line.config)
    if not os.path.isfile(command_line.table_csv):
        raise FileNotFoundError(f"the table was not found: {command_line.table_csv}")
    if not os.path.isdir(config["image_root_folder"]):
        raise FileNotFoundError(f"the image folder was not found: {config['image_root_folder']}")

    git_commit = current_git_commit_of_clean_repo(REPO_ROOT)
    prepare_empty_output_folder(config["output_folder"])

    report = build_input_list(config, command_line.table_csv, command_line.processes, git_commit,
                              command_line.boxes_past_the_edge)
    print()
    print(format_report(report))
    if not report["input_list_written"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
