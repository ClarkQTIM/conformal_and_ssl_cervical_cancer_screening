"""
Check that no manifest image is a copy of a test image stored under another name.

Why this file exists
--------------------
The manifest builder links images to women by file name. In most source folders a
file name is only a tag and a number, so the name says nothing about the woman.
If such a folder held a copy of a test image under another name, the name rule
would not see it. This script compares file CONTENTS instead. It computes the
SHA-256 of every SEED split image it can find on disk and of every manifest
image, and counts the manifest images whose contents equal a split image's while
sitting at a different path.

  * For the excluded partitions (test, test2) the count must be zero. If it is
    not, the script says so and ends with an error.
  * For train and val the count is a diagnostic. Those images are allowed in the
    pool, but a copy of one under another name in a non-SEED folder would show
    that the folder holds SEED images, which would call for a closer look at it.

What it can and cannot show
---------------------------
It finds exact copies of a file. It does not find a re-saved or resized version
of an image, and it does not find a different image of the same woman. For
those, the evidence is the name rule and what is known about each collection.

It prints counts only, and writes its report next to the manifest.

Run it (on the server, after the manifest is built):
    python stage1/check_for_copies_of_split_images.py --config configs/manifest.json
"""

import argparse
import csv
import datetime
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# Lets this script import the repo's own folders from any working directory.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from common.run_records import current_git_commit_of_clean_repo, sha256_of_file, write_json_file
from stage1.build_manifest import read_config
from stage1.image_files import index_files_by_name
from stage1.woman_id import KNOWN_PARTITIONS, read_split_table


def read_manifest_rows(manifest_csv):
    """Return the manifest as a list of dictionaries with the keys 'image_path' and 'source_folder'."""
    with open(manifest_csv, newline="") as manifest_file:
        return list(csv.DictReader(manifest_file))


def hash_one_file(file_path):
    """Return a file's path together with the SHA-256 of its contents (runs in a worker process)."""
    return {"path": file_path, "sha256": sha256_of_file(file_path)}


def hash_files(file_paths, number_of_processes):
    """Hash many files in several processes. Returns a dictionary: path -> SHA-256."""
    sha256_of_path = {}
    with ProcessPoolExecutor(max_workers=number_of_processes) as executor:
        for result in executor.map(hash_one_file, file_paths, chunksize=16):
            sha256_of_path[result["path"]] = result["sha256"]
            if len(sha256_of_path) % 5000 == 0:
                print(f"    read {len(sha256_of_path)} of {len(file_paths)} files", flush=True)
    return sha256_of_path


def find_copies_of_split_images(manifest_rows, split_rows, paths_of_file_name, number_of_processes):
    """Count, per partition, the manifest images whose contents equal a split image's at another path.

    Returns (counts by partition, list of the offending manifest rows).
    A manifest image that IS the split image (same path) is not a copy and is not counted.
    """
    # Where each split image is on disk. A name found several times contributes every place.
    split_paths = {}
    counts = {}
    for partition in KNOWN_PARTITIONS:
        split_paths[partition] = set()
        counts[partition] = {
            "split images": 0,
            "split images found on disk": 0,
            "split images not found on disk": 0,
            "manifest images that are copies of one of them": 0,
            "those copies by source folder": {},
        }
    for row in split_rows:
        partition = row["partition"]
        places_on_disk = paths_of_file_name.get(row["file_name"], [])
        counts[partition]["split images"] += 1
        if len(places_on_disk) == 0:
            counts[partition]["split images not found on disk"] += 1
        else:
            counts[partition]["split images found on disk"] += 1
        for place in places_on_disk:
            split_paths[partition].add(place)

    # Read every file once, whether it is a split image, a manifest image, or both.
    all_paths = set()
    for manifest_row in manifest_rows:
        all_paths.add(manifest_row["image_path"])
    for partition in KNOWN_PARTITIONS:
        all_paths.update(split_paths[partition])
    sha256_of_path = hash_files(sorted(all_paths), number_of_processes)

    # For each partition: contents -> the split-image paths that have those contents.
    paths_with_contents = {}
    for partition in KNOWN_PARTITIONS:
        paths_with_contents[partition] = {}
        for split_path in split_paths[partition]:
            paths_with_contents[partition].setdefault(sha256_of_path[split_path], set()).add(split_path)

    copies = []
    for manifest_row in manifest_rows:
        manifest_path = manifest_row["image_path"]
        contents = sha256_of_path[manifest_path]
        for partition in KNOWN_PARTITIONS:
            split_paths_with_these_contents = paths_with_contents[partition].get(contents, set())
            if len(split_paths_with_these_contents) == 0:
                continue
            if manifest_path in split_paths_with_these_contents:
                continue  # the manifest image is the split image itself
            counts[partition]["manifest images that are copies of one of them"] += 1
            by_folder = counts[partition]["those copies by source folder"]
            by_folder[manifest_row["source_folder"]] = by_folder.get(manifest_row["source_folder"], 0) + 1
            copies.append({
                "image_path": manifest_path,
                "source_folder": manifest_row["source_folder"],
                "copy_of_an_image_in_partition": partition,
            })
    return counts, copies


def format_report(report):
    """Turn the report into text. Aggregate numbers only."""
    lines = []
    lines.append("CHECK FOR COPIES OF SPLIT IMAGES IN THE MANIFEST (aggregate counts only)")
    lines.append(f"written at (UTC): {report['written_at_utc']}   git commit: {report['git_commit']}")
    lines.append(f"manifest: {report['manifest_images']} images, SHA-256 {report['manifest_sha256']}")
    for partition in KNOWN_PARTITIONS:
        partition_counts = report["by_partition"][partition]
        lines.append(
            f"  {partition}: split images {partition_counts['split images']}; "
            f"found on disk {partition_counts['split images found on disk']}; "
            f"not found on disk {partition_counts['split images not found on disk']}; "
            f"manifest images that are copies of one of them {partition_counts['manifest images that are copies of one of them']} "
            f"{partition_counts['those copies by source folder']}"
        )
    lines.append(f"Excluded partitions: {report['excluded_partitions']}")
    lines.append(f"Manifest images that are copies of an excluded-partition image (must be 0): {report['copies_of_excluded_partition_images']}")
    lines.append(f"Passed: {report['passed']}")
    return "\n".join(lines)


def check_for_copies(config, git_commit):
    """Run the whole check for the manifest named in the config and return the report."""
    manifest_csv = os.path.join(config["output_folder"], "manifest.csv")
    manifest_rows = read_manifest_rows(manifest_csv)
    split_rows = read_split_table(config["split_csv"])

    print("Step 1 of 2: finding the split images on disk", flush=True)
    paths_of_file_name = index_files_by_name(config["image_root_folder"])

    print("Step 2 of 2: reading every split image and every manifest image", flush=True)
    counts, copies = find_copies_of_split_images(
        manifest_rows, split_rows, paths_of_file_name, config["number_of_processes_for_opening_images"]
    )

    copies_of_excluded_partition_images = 0
    for partition in config["partitions_whose_women_are_excluded"]:
        copies_of_excluded_partition_images += counts[partition]["manifest images that are copies of one of them"]

    report = {
        "written_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit,
        "manifest_csv": manifest_csv,
        "manifest_sha256": sha256_of_file(manifest_csv),
        "manifest_images": len(manifest_rows),
        "by_partition": counts,
        "excluded_partitions": config["partitions_whose_women_are_excluded"],
        "copies_of_excluded_partition_images": copies_of_excluded_partition_images,
        "passed": copies_of_excluded_partition_images == 0,
    }

    write_json_file(os.path.join(config["output_folder"], "copies_check_report.json"), report)
    with open(os.path.join(config["output_folder"], "copies_check_report.txt"), "w") as report_file:
        report_file.write(format_report(report) + "\n")
    # The list of copies names image files, so it stays on the server.
    with open(os.path.join(config["output_folder"], "manifest_images_that_are_copies.csv"), "w", newline="") as list_file:
        writer = csv.DictWriter(list_file, fieldnames=["image_path", "source_folder", "copy_of_an_image_in_partition"])
        writer.writeheader()
        writer.writerows(copies)
    return report


def main():
    parser = argparse.ArgumentParser(description="Check the manifest for copies of split images. Prints counts only.")
    parser.add_argument("--config", required=True, help="the manifest config, for example configs/manifest.json")
    arguments = parser.parse_args()

    config = read_config(arguments.config)
    git_commit = current_git_commit_of_clean_repo(REPO_ROOT)
    report = check_for_copies(config, git_commit)
    print()
    print(format_report(report))
    if not report["passed"]:
        raise SystemExit("FAILED: the manifest holds copies of images from an excluded partition")


if __name__ == "__main__":
    main()
