"""
Build the list of images for DINO pretraining (the "manifest").

Why this file exists
--------------------
The 2024 pretraining pool had three problems (audit findings T3, T6, T12):
it held images of women from the test partitions, unreadable images were replaced
by black images without a count, and the image counts in the paper were wrong.
This script builds the pool again, in the open, and its output is the single
source of every pretraining image count.

What it does (handoff section 6.1)
----------------------------------
  1. Reads the 2024 pool list (the same file the 2024 runs used; its SHA-256 is
     checked) and the SEED split table.
  2. Links each pool image to a SEED woman by its file name (see woman_id.py) and
     marks every image of every woman in an excluded partition (test, test2).
     Then marks every image of the source folders that the config excludes
     entirely (folders whose origin nobody can vouch for).
  3. Finds each image file under the image folder by its file name, and notes
     whether it was found once, several times, or not at all.
  4. Opens every remaining image once, fully. Unreadable images are excluded,
     counted and listed. Nothing is ever substituted.
  5. Writes the manifest and its SHA-256.
  6. Reads the written manifest back and checks, independently, that it holds no
     image of an excluded woman (check_manifest.py).

Every pool image ends with exactly one outcome, so the counts always add up to
the size of the 2024 list.

What it writes (all in the output folder, which is OUTSIDE the git repo)
-----------------------------------------------------------------------
  manifest.csv                  image paths            patient-level, server only
  images_not_in_manifest.csv    each excluded image    patient-level, server only
  manifest_report.txt / .json   counts and summaries   aggregate
  manifest_outcomes_by_folder.csv, manifest_links_by_folder.csv    aggregate

What it prints: counts and summaries only. Never a file name, a prefix or an ID.

Run it (on the server):
    python stage1/build_manifest.py --config configs/manifest.json --pool-list-csv <path to 100_cervix_ssl_frac.csv>

The pool list is given on the command line because only its location differs from
machine to machine. Which file it must be is fixed in the config, by its SHA-256.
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

# Lets this script import the repo's own folders (`common`, `stage1`) from any working directory.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy
import pandas
import PIL

from common.run_records import current_git_commit_of_clean_repo, sha256_of_file, write_json_file
from stage1.check_manifest import check_manifest_file
from stage1.image_files import index_files_by_name, inspect_one_image
from stage1.woman_id import (
    KNOWN_PARTITIONS,
    LINK_BY_EXACT_FILE_NAME,
    LINK_BY_FILE_NAME_PREFIX,
    NOT_LINKED,
    build_woman_lookup,
    file_name_prefix,
    link_file_name_to_woman,
    read_split_table,
)

CONFIG_KEYS = [
    "pool_list_sha256",
    "image_root_folder",
    "split_csv",
    "partitions_whose_women_are_excluded",
    "source_folders_excluded_entirely",
    "output_folder",
    "number_of_processes_for_opening_images",
]

OUTCOME_EXCLUDED_WOMAN = "woman is in an excluded partition"
OUTCOME_EXCLUDED_FOLDER = "source folder is excluded"
OUTCOME_MISSING = "missing on disk"
OUTCOME_SEVERAL_DIFFERENT_FILES = "several different files have this name"
OUTCOME_UNREADABLE = "unreadable"
OUTCOME_IN_MANIFEST = "in manifest"
ALL_OUTCOMES = [
    OUTCOME_EXCLUDED_WOMAN,
    OUTCOME_EXCLUDED_FOLDER,
    OUTCOME_MISSING,
    OUTCOME_SEVERAL_DIFFERENT_FILES,
    OUTCOME_UNREADABLE,
    OUTCOME_IN_MANIFEST,
]


# --------------------------------------------------------------------------- reading the inputs

def read_config(config_path):
    """Read the JSON config and stop unless it has exactly the expected settings.

    Why: every setting must be an explicit, named field. A missing field must not
    fall back to a default, and a misspelt field must not be ignored.
    """
    with open(config_path) as config_file:
        config = json.load(config_file)

    if sorted(config.keys()) != sorted(CONFIG_KEYS):
        raise ValueError(f"the config must have exactly these keys: {sorted(CONFIG_KEYS)}; it has {sorted(config.keys())}")

    for partition in config["partitions_whose_women_are_excluded"]:
        if partition not in KNOWN_PARTITIONS:
            raise ValueError(f"unknown partition in the config: {partition!r}")
    return config


def check_inputs_exist(config, pool_list_csv):
    """Stop with a clear message if an input file or folder is not where it is said to be."""
    if not os.path.isfile(pool_list_csv):
        raise FileNotFoundError(f"the pool list was not found: {pool_list_csv}")
    if not os.path.isfile(config["split_csv"]):
        raise FileNotFoundError(f"the split CSV was not found: {config['split_csv']}")
    if not os.path.isdir(config["image_root_folder"]):
        raise FileNotFoundError(f"the image folder was not found: {config['image_root_folder']}")


def read_pool_list(pool_list_csv, expected_sha256):
    """Read the 2024 pool list and return one dictionary per image, in file order.

    Why the hash check: the redo must start from the very list the 2024 runs used
    (`100_cervix_ssl_frac.csv` of github.com/ClarkQTIM/SSL at 1f9fca4). The
    expected SHA-256 in the config was computed from that file.

    The paths in the list point to the old machine. Only two parts are kept: the
    last folder name (the source collection) and the file name.
    """
    actual_sha256 = sha256_of_file(pool_list_csv)
    if actual_sha256 != expected_sha256:
        raise ValueError(
            "the pool list is not the expected 2024 file: "
            f"its SHA-256 is {actual_sha256}, the config expects {expected_sha256}"
        )

    table = pandas.read_csv(pool_list_csv, dtype=str, usecols=["image"])
    pool_rows = []
    for old_path in table["image"]:
        path_parts = old_path.split("/")
        pool_rows.append({
            "source_folder": path_parts[-2],
            "file_name": path_parts[-1],
            "outcome": None,
            "detail": "",
        })

    all_file_names = [row["file_name"] for row in pool_rows]
    number_of_repeats = len(all_file_names) - len(set(all_file_names))
    if number_of_repeats > 0:
        raise ValueError(f"the pool list has {number_of_repeats} repeated file names, so files cannot be found by name")
    return pool_rows


# --------------------------------------------------------------------------- the steps

def link_pool_images_to_women(pool_rows, woman_lookup):
    """Note, for every pool image, which SEED woman its file name links to (if any)."""
    for row in pool_rows:
        woman, kind_of_link = link_file_name_to_woman(row["file_name"], woman_lookup)
        row["woman"] = woman
        row["kind_of_link"] = kind_of_link
        if woman is None:
            row["partition_of_woman"] = None
        else:
            row["partition_of_woman"] = woman_lookup["partition_of_woman"][woman]


def mark_images_of_excluded_women(pool_rows, excluded_partitions):
    """Give the outcome 'excluded woman' to every image of every woman in an excluded partition.

    Why first: this exclusion depends only on file names, so it is decided before
    looking at the disk. Its count is then complete whether or not the file exists.
    """
    for row in pool_rows:
        if row["partition_of_woman"] in excluded_partitions:
            row["outcome"] = OUTCOME_EXCLUDED_WOMAN
            row["detail"] = f"{row['kind_of_link']}; partition {row['partition_of_woman']}"


def mark_images_of_excluded_folders(pool_rows, excluded_folders):
    """Give the outcome 'source folder is excluded' to every remaining image of the folders named in the config.

    Why: for some source folders nobody can say whose images they hold, so it
    cannot be claimed that they contain no test woman. Chris decided on 2026-11-13
    to leave such a folder out (`remaining_84_images_without_information`).

    Images already marked for their woman keep that outcome, so the count of
    excluded-woman images stays complete. A folder name in the config that does
    not occur in the pool list is an error, so that a misspelt name cannot pass
    as "nothing to exclude".
    """
    folders_in_the_pool_list = set()
    for row in pool_rows:
        folders_in_the_pool_list.add(row["source_folder"])
    for folder in excluded_folders:
        if folder not in folders_in_the_pool_list:
            raise ValueError(f"the config excludes the source folder {folder!r}, but the pool list has no such folder")

    for row in pool_rows:
        if row["outcome"] is None and row["source_folder"] in excluded_folders:
            row["outcome"] = OUTCOME_EXCLUDED_FOLDER
            row["detail"] = "folder excluded in the config"


def locate_pool_images(pool_rows, paths_of_file_name):
    """Find each pool image on disk by its file name.

    For every image the number of files with its name is noted (for the report).
    For images still without an outcome:
      * no file            -> outcome 'missing on disk'
      * one file           -> that file is used
      * several files with identical bytes -> the first one (in sorted order) is used
      * several files with different bytes -> outcome 'several different files';
        the script does not guess which one is meant.
    """
    for row in pool_rows:
        candidate_paths = paths_of_file_name.get(row["file_name"], [])
        row["times_found_on_disk"] = len(candidate_paths)
        row["image_path"] = None
        row["copies_are_identical"] = None

        if len(candidate_paths) > 1:
            hashes_of_copies = set()
            for candidate_path in candidate_paths:
                hashes_of_copies.add(sha256_of_file(candidate_path))
            row["copies_are_identical"] = (len(hashes_of_copies) == 1)

        if row["outcome"] is not None:
            continue

        if len(candidate_paths) == 0:
            row["outcome"] = OUTCOME_MISSING
        elif len(candidate_paths) == 1 or row["copies_are_identical"]:
            row["image_path"] = candidate_paths[0]
        else:
            row["outcome"] = OUTCOME_SEVERAL_DIFFERENT_FILES
            row["detail"] = f"{len(candidate_paths)} files"


def open_every_remaining_image(pool_rows, number_of_processes):
    """Open, once and fully, every image that has no outcome yet, and set its outcome.

    Readable   -> outcome 'in manifest', and its size, mode, darkest and brightest value are kept.
    Unreadable -> outcome 'unreadable', with the error type as detail.

    The images are opened in several processes because there are tens of thousands
    of them. Results are matched back to their rows by image path, not by position.
    """
    rows_to_open = [row for row in pool_rows if row["outcome"] is None]
    paths_to_open = [row["image_path"] for row in rows_to_open]
    if len(paths_to_open) != len(set(paths_to_open)):
        raise ValueError("two pool images point to the same file on disk")

    inspection_of_path = {}
    with ProcessPoolExecutor(max_workers=number_of_processes) as executor:
        for inspection in executor.map(inspect_one_image, paths_to_open, chunksize=16):
            inspection_of_path[inspection["image_path"]] = inspection
            if len(inspection_of_path) % 5000 == 0:
                print(f"    opened {len(inspection_of_path)} of {len(paths_to_open)} images", flush=True)

    if set(inspection_of_path.keys()) != set(paths_to_open):
        raise RuntimeError("the images that were opened are not the images that were asked for")

    for row in rows_to_open:
        inspection = inspection_of_path[row["image_path"]]
        row["inspection"] = inspection
        if inspection["readable"]:
            row["outcome"] = OUTCOME_IN_MANIFEST
        else:
            row["outcome"] = OUTCOME_UNREADABLE
            row["detail"] = inspection["error_type"]


# --------------------------------------------------------------------------- counting (aggregate only)

def count_times_found_on_disk(pool_rows):
    """Count, over the whole 2024 list, how many names were found once, several times, or not at all."""
    counts = {
        "found once": 0,
        "found several times, identical copies": 0,
        "found several times, different files": 0,
        "missing": 0,
    }
    for row in pool_rows:
        if row["times_found_on_disk"] == 0:
            counts["missing"] += 1
        elif row["times_found_on_disk"] == 1:
            counts["found once"] += 1
        elif row["copies_are_identical"]:
            counts["found several times, identical copies"] += 1
        else:
            counts["found several times, different files"] += 1
    return counts


def count_outcomes_by_folder(pool_rows):
    """Return {source folder: {outcome: count, 'in 2024 list': count}} plus a row for all folders together."""
    counts = {}
    for row in pool_rows:
        for folder in [row["source_folder"], "ALL FOLDERS"]:
            if folder not in counts:
                counts[folder] = {"in 2024 list": 0}
                for outcome in ALL_OUTCOMES:
                    counts[folder][outcome] = 0
            counts[folder]["in 2024 list"] += 1
            counts[folder][row["outcome"]] += 1
    return counts


def count_links_by_folder(rows):
    """Describe, per source folder, how the images in `rows` are linked to SEED women.

    Why: this is where a reader sees which folders the file-name rule can check and
    which it cannot. For images that are not linked to any SEED woman, the distinct
    prefixes are counted as a rough stand-in for "women", and images whose names
    have no prefix at all are counted separately.
    """
    women = {}
    prefixes_of_unlinked = {}
    counts = {}
    for row in rows:
        for folder in [row["source_folder"], "ALL FOLDERS"]:
            if folder not in counts:
                counts[folder] = {
                    "images": 0,
                    "linked by exact file name": 0,
                    "linked by prefix": 0,
                    "not linked": 0,
                    "not linked, name has a prefix": 0,
                    "not linked, name has no prefix": 0,
                }
                women[folder] = set()
                prefixes_of_unlinked[folder] = set()

            counts[folder]["images"] += 1
            if row["kind_of_link"] == LINK_BY_EXACT_FILE_NAME:
                counts[folder]["linked by exact file name"] += 1
                women[folder].add(row["woman"])
            elif row["kind_of_link"] == LINK_BY_FILE_NAME_PREFIX:
                counts[folder]["linked by prefix"] += 1
                women[folder].add(row["woman"])
            else:
                counts[folder]["not linked"] += 1
                prefix = file_name_prefix(row["file_name"])
                if prefix is None:
                    counts[folder]["not linked, name has no prefix"] += 1
                else:
                    counts[folder]["not linked, name has a prefix"] += 1
                    prefixes_of_unlinked[folder].add(prefix)

    for folder in counts:
        counts[folder]["distinct SEED women among linked images"] = len(women[folder])
        counts[folder]["distinct prefixes among images not linked"] = len(prefixes_of_unlinked[folder])
    return counts


def count_links_by_partition(pool_rows):
    """Count, over the whole 2024 list, the images linked to women of each partition.

    Why: this repeats the audit's overlap count (finding T3) from scratch, so the
    two can be compared.
    """
    counts = {}
    women_by_exact_file_name = {}
    women_by_prefix = {}
    for partition in KNOWN_PARTITIONS:
        counts[partition] = {"images linked by exact file name": 0, "images linked by prefix": 0}
        women_by_exact_file_name[partition] = set()
        women_by_prefix[partition] = set()

    for row in pool_rows:
        partition = row["partition_of_woman"]
        if partition is None:
            continue
        if row["kind_of_link"] == LINK_BY_EXACT_FILE_NAME:
            counts[partition]["images linked by exact file name"] += 1
            women_by_exact_file_name[partition].add(row["woman"])
        else:
            counts[partition]["images linked by prefix"] += 1
            women_by_prefix[partition].add(row["woman"])

    for partition in KNOWN_PARTITIONS:
        counts[partition]["women linked by exact file name"] = len(women_by_exact_file_name[partition])
        counts[partition]["women linked by prefix"] = len(women_by_prefix[partition])
        counts[partition]["distinct women"] = len(women_by_exact_file_name[partition] | women_by_prefix[partition])
    return counts


def count_split_table(split_rows):
    """Count images and women per partition in the split table, for the report."""
    images = {}
    women = {}
    for partition in KNOWN_PARTITIONS:
        images[partition] = 0
        women[partition] = set()
    for row in split_rows:
        images[row["partition"]] += 1
        women[row["partition"]].add(row["woman"])

    counts = {}
    for partition in KNOWN_PARTITIONS:
        counts[partition] = {"images": images[partition], "women": len(women[partition])}
    return counts


def count_unreadable_by_error_type(pool_rows):
    """Count the unreadable images by the type of error they raised."""
    counts = {}
    for row in pool_rows:
        if row["outcome"] == OUTCOME_UNREADABLE:
            counts[row["detail"]] = counts.get(row["detail"], 0) + 1
    return counts


def summarise_image_properties(manifest_rows):
    """Summarise the size, colour mode and intensity range of the manifest images.

    Why: sizes matter for how long loading takes, and the range tells how many
    images the intensity step changes (an image that already spans 0-255 is
    returned unchanged; a constant image becomes black).
    """
    widths = []
    heights = []
    megapixels = []
    modes = {}
    already_spanning_0_to_255 = 0
    constant = 0
    for row in manifest_rows:
        inspection = row["inspection"]
        widths.append(inspection["width"])
        heights.append(inspection["height"])
        megapixels.append(inspection["width"] * inspection["height"] / 1_000_000)
        modes[inspection["mode_in_file"]] = modes.get(inspection["mode_in_file"], 0) + 1
        if inspection["darkest_value"] == 0 and inspection["brightest_value"] == 255:
            already_spanning_0_to_255 += 1
        if inspection["darkest_value"] == inspection["brightest_value"]:
            constant += 1

    number_of_images = len(manifest_rows)
    if number_of_images == 0:
        return {"images": 0}

    return {
        "images": number_of_images,
        "colour modes in the files": modes,
        "width in pixels": {
            "smallest": int(min(widths)),
            "median": float(numpy.median(widths)),
            "largest": int(max(widths)),
        },
        "height in pixels": {
            "smallest": int(min(heights)),
            "median": float(numpy.median(heights)),
            "largest": int(max(heights)),
        },
        "megapixels": {
            "smallest": float(min(megapixels)),
            "median": float(numpy.median(megapixels)),
            "90th percentile": float(numpy.percentile(megapixels, 90)),
            "largest": float(max(megapixels)),
        },
        "intensity step": {
            "already span 0 to 255 (unchanged by the step)": already_spanning_0_to_255,
            "constant (become black)": constant,
            "stretched by the step": number_of_images - already_spanning_0_to_255 - constant,
        },
    }


# --------------------------------------------------------------------------- writing the outputs

def prepare_empty_output_folder(output_folder):
    """Create the output folder, and stop if it already holds files.

    Why: a manifest must never be half old and half new. To rebuild, delete the
    folder (or choose another one in the config) and run again.
    """
    os.makedirs(output_folder, exist_ok=True)
    existing_entries = os.listdir(output_folder)
    if len(existing_entries) > 0:
        raise RuntimeError(f"the output folder {output_folder} already holds {len(existing_entries)} entries; it must be empty")


def write_manifest(manifest_path, manifest_rows):
    """Write the manifest: one line per image, in the order of the 2024 list."""
    with open(manifest_path, "w", newline="") as manifest_file:
        writer = csv.writer(manifest_file)
        writer.writerow(["image_path", "source_folder"])
        for row in manifest_rows:
            writer.writerow([row["image_path"], row["source_folder"]])


def write_images_not_in_manifest(list_path, pool_rows):
    """Write the list of excluded images with the reason for each (patient-level, stays on the server)."""
    with open(list_path, "w", newline="") as list_file:
        writer = csv.writer(list_file)
        writer.writerow(["source_folder", "file_name", "outcome", "detail"])
        for row in pool_rows:
            if row["outcome"] != OUTCOME_IN_MANIFEST:
                writer.writerow([row["source_folder"], row["file_name"], row["outcome"], row["detail"]])


def write_counts_table(table_path, counts_by_folder, column_names):
    """Write a {folder: {column: count}} dictionary as a CSV table, largest folder first."""
    folders = sorted(counts_by_folder.keys(), key=lambda folder: -counts_by_folder[folder][column_names[0]])
    with open(table_path, "w", newline="") as table_file:
        writer = csv.writer(table_file)
        writer.writerow(["source_folder"] + column_names)
        for folder in folders:
            writer.writerow([folder] + [counts_by_folder[folder][column] for column in column_names])


def format_counts_table(counts_by_folder, column_names):
    """Return the same table as lines of text, one line per folder, for the printed report."""
    folders = sorted(counts_by_folder.keys(), key=lambda folder: -counts_by_folder[folder][column_names[0]])
    lines = []
    for folder in folders:
        parts = []
        for column in column_names:
            parts.append(f"{column} {counts_by_folder[folder][column]}")
        lines.append(f"  {folder}: " + "; ".join(parts))
    return lines


def format_report(report):
    """Turn the report dictionary into the text that is printed and saved. Aggregate numbers only."""
    lines = []
    lines.append("MANIFEST REPORT (aggregate counts only)")
    lines.append(f"written at (UTC): {report['written_at_utc']}   host: {report['host']}")
    lines.append(f"git commit: {report['git_commit']}")
    lines.append(f"elapsed: {report['elapsed_seconds']:.0f} seconds")
    lines.append("")
    lines.append("Split table (images, women) by partition:")
    for partition in KNOWN_PARTITIONS:
        partition_counts = report["split_table_by_partition"][partition]
        lines.append(f"  {partition}: {partition_counts['images']} images, {partition_counts['women']} women")
    lines.append(f"Excluded partitions: {report['config']['partitions_whose_women_are_excluded']}")
    lines.append(f"Source folders excluded entirely: {report['config']['source_folders_excluded_entirely']}")
    lines.append("")
    lines.append(f"2024 pool list: {report['images_in_2024_list']} images (SHA-256 {report['pool_list_sha256']})")
    lines.append("Found on disk by file name, over the whole list:")
    for label, count in report["times_found_on_disk"].items():
        lines.append(f"  {label}: {count}")
    lines.append("")
    lines.append("Images of the 2024 list linked to SEED women, by the woman's partition:")
    for partition in KNOWN_PARTITIONS:
        partition_counts = report["links_in_2024_list_by_partition"][partition]
        lines.append(
            f"  {partition}: by exact file name {partition_counts['images linked by exact file name']} images "
            f"of {partition_counts['women linked by exact file name']} women; "
            f"by prefix {partition_counts['images linked by prefix']} images "
            f"of {partition_counts['women linked by prefix']} women; "
            f"distinct women in all {partition_counts['distinct women']}"
        )
    lines.append("")
    lines.append("Outcome of every image of the 2024 list, by source folder:")
    lines.extend(format_counts_table(report["outcomes_by_folder"], ["in 2024 list"] + ALL_OUTCOMES))
    lines.append("")
    lines.append("How images are linked to SEED women, by source folder, in the 2024 list:")
    lines.extend(format_counts_table(report["links_in_2024_list_by_folder"], report["link_columns"]))
    lines.append("")
    lines.append("How images are linked to SEED women, by source folder, in the manifest:")
    lines.extend(format_counts_table(report["links_in_manifest_by_folder"], report["link_columns"]))
    lines.append("")
    lines.append(f"Unreadable images by error type: {report['unreadable_by_error_type']}")
    lines.append("")
    lines.append("Properties of the manifest images:")
    lines.append(json.dumps(report["manifest_image_properties"], indent=2))
    lines.append("")
    lines.append(f"Manifest: {report['manifest']['images']} images")
    lines.append(f"  file: {report['manifest']['path']}")
    lines.append(f"  SHA-256: {report['manifest']['sha256']}")
    check = report["check_after_writing"]
    lines.append(
        "Check after writing, images of women in the excluded partitions (both must be 0): "
        f"by exact file name {check['images_of_excluded_women_by_exact_file_name']}, "
        f"by prefix {check['images_of_excluded_women_by_prefix']}"
    )
    lines.append(f"Counts add up to the 2024 list: {report['counts_add_up']}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- the whole procedure

def build_manifest(config, pool_list_csv, git_commit):
    """Carry out steps 1 to 6 and return the report dictionary. See the top of this file."""
    started_at = time.time()
    excluded_partitions = config["partitions_whose_women_are_excluded"]
    check_inputs_exist(config, pool_list_csv)
    prepare_empty_output_folder(config["output_folder"])

    print("Step 1 of 6: reading the 2024 pool list and the split table", flush=True)
    pool_rows = read_pool_list(pool_list_csv, config["pool_list_sha256"])
    split_rows = read_split_table(config["split_csv"])
    woman_lookup = build_woman_lookup(split_rows)

    print("Step 2 of 6: linking pool images to SEED women by file name", flush=True)
    link_pool_images_to_women(pool_rows, woman_lookup)
    mark_images_of_excluded_women(pool_rows, excluded_partitions)
    mark_images_of_excluded_folders(pool_rows, config["source_folders_excluded_entirely"])

    print("Step 3 of 6: finding the image files on disk", flush=True)
    paths_of_file_name = index_files_by_name(config["image_root_folder"])
    locate_pool_images(pool_rows, paths_of_file_name)

    print("Step 4 of 6: opening every remaining image once", flush=True)
    open_every_remaining_image(pool_rows, config["number_of_processes_for_opening_images"])

    print("Step 5 of 6: writing the manifest and the lists", flush=True)
    manifest_rows = [row for row in pool_rows if row["outcome"] == OUTCOME_IN_MANIFEST]
    manifest_path = os.path.join(config["output_folder"], "manifest.csv")
    write_manifest(manifest_path, manifest_rows)
    write_images_not_in_manifest(os.path.join(config["output_folder"], "images_not_in_manifest.csv"), pool_rows)
    manifest_sha256 = sha256_of_file(manifest_path)

    print("Step 6 of 6: checking the written manifest against the split table", flush=True)
    check_after_writing = check_manifest_file(manifest_path, config["split_csv"], excluded_partitions)

    outcomes_by_folder = count_outcomes_by_folder(pool_rows)
    number_with_an_outcome = 0
    for outcome in ALL_OUTCOMES:
        number_with_an_outcome += outcomes_by_folder["ALL FOLDERS"][outcome]
    counts_add_up = (number_with_an_outcome == len(pool_rows)) and (check_after_writing["images_in_manifest"] == len(manifest_rows))
    if not counts_add_up:
        raise RuntimeError("the outcome counts do not add up to the size of the 2024 list")

    link_columns = [
        "images",
        "linked by exact file name",
        "linked by prefix",
        "not linked",
        "distinct SEED women among linked images",
        "not linked, name has a prefix",
        "distinct prefixes among images not linked",
        "not linked, name has no prefix",
    ]
    report = {
        "written_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "host": socket.gethostname(),
        "git_commit": git_commit,
        "elapsed_seconds": time.time() - started_at,
        "config": config,
        "pool_list_csv": str(pool_list_csv),
        "software": {
            "python": sys.version.split()[0],
            "PIL": PIL.__version__,
            "numpy": numpy.__version__,
            "pandas": pandas.__version__,
        },
        "pool_list_sha256": config["pool_list_sha256"],
        "split_csv_sha256": sha256_of_file(config["split_csv"]),
        "split_table_by_partition": count_split_table(split_rows),
        "images_in_2024_list": len(pool_rows),
        "times_found_on_disk": count_times_found_on_disk(pool_rows),
        "links_in_2024_list_by_partition": count_links_by_partition(pool_rows),
        "outcomes_by_folder": outcomes_by_folder,
        "link_columns": link_columns,
        "links_in_2024_list_by_folder": count_links_by_folder(pool_rows),
        "links_in_manifest_by_folder": count_links_by_folder(manifest_rows),
        "unreadable_by_error_type": count_unreadable_by_error_type(pool_rows),
        "manifest_image_properties": summarise_image_properties(manifest_rows),
        "manifest": {"images": len(manifest_rows), "path": manifest_path, "sha256": manifest_sha256},
        "check_after_writing": check_after_writing,
        "counts_add_up": counts_add_up,
    }

    output_folder = config["output_folder"]
    write_json_file(os.path.join(output_folder, "manifest_report.json"), report)
    write_counts_table(os.path.join(output_folder, "manifest_outcomes_by_folder.csv"), outcomes_by_folder, ["in 2024 list"] + ALL_OUTCOMES)
    write_counts_table(os.path.join(output_folder, "manifest_links_by_folder.csv"), report["links_in_manifest_by_folder"], link_columns)
    with open(os.path.join(output_folder, "manifest_report.txt"), "w") as report_file:
        report_file.write(format_report(report) + "\n")
    with open(os.path.join(output_folder, "manifest.sha256"), "w") as hash_file:
        hash_file.write(manifest_sha256 + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description="Build the DINO pretraining manifest. Prints aggregate counts only.")
    parser.add_argument("--config", required=True, help="path to the manifest config, for example configs/manifest.json")
    parser.add_argument("--pool-list-csv", required=True, help="path to the 2024 pool list, 100_cervix_ssl_frac.csv")
    arguments = parser.parse_args()

    config = read_config(arguments.config)
    git_commit = current_git_commit_of_clean_repo(REPO_ROOT)
    report = build_manifest(config, arguments.pool_list_csv, git_commit)
    print()
    print(format_report(report))


if __name__ == "__main__":
    main()
