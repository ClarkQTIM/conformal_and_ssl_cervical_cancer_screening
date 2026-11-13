"""
Check that a manifest holds no image of a woman from an excluded partition.

Why this file exists
--------------------
In 2024 the pretraining pool held images of 11 test2 women and 26 Test Set 1
women (audit finding T3). The redo excludes every image of every woman in `test`
or `test2`. This check is the proof, and it is deliberately separate from the
code that builds the manifest: it starts again from the two files on disk (the
manifest and the split CSV), so a mistake in the builder cannot hide here.

It is used in three places: at the end of `build_manifest.py`, in the tests, and
at the start of every pretraining run.
"""

import os

import pandas

from stage1.woman_id import (
    LINK_BY_EXACT_FILE_NAME,
    LINK_BY_FILE_NAME_PREFIX,
    build_woman_lookup,
    link_file_name_to_woman,
    read_split_table,
)


def count_images_of_excluded_women(file_names, woman_lookup, excluded_partitions):
    """Count the file names that are linked to a woman in one of the excluded partitions.

    Returns a dictionary with one count per kind of link (exact file name, prefix).
    Both counts must be zero for a valid manifest.
    """
    counts = {LINK_BY_EXACT_FILE_NAME: 0, LINK_BY_FILE_NAME_PREFIX: 0}
    for file_name in file_names:
        woman, kind_of_link = link_file_name_to_woman(file_name, woman_lookup)
        if woman is None:
            continue
        if woman_lookup["partition_of_woman"][woman] in excluded_partitions:
            counts[kind_of_link] += 1
    return counts


def read_manifest_image_paths(manifest_csv):
    """Return the image paths listed in a manifest file, in file order."""
    manifest = pandas.read_csv(manifest_csv, dtype=str, usecols=["image_path"])
    return list(manifest["image_path"])


def check_manifest_file(manifest_csv, split_csv, excluded_partitions):
    """Read a manifest and the split CSV from disk and stop if any excluded woman has an image in it.

    Returns a small dictionary of counts (no identifiers) for the run records.
    """
    image_paths = read_manifest_image_paths(manifest_csv)
    file_names = [os.path.basename(image_path) for image_path in image_paths]

    number_of_repeated_names = len(file_names) - len(set(file_names))
    if number_of_repeated_names > 0:
        raise ValueError(f"the manifest lists {number_of_repeated_names} file names more than once")

    woman_lookup = build_woman_lookup(read_split_table(split_csv))
    counts = count_images_of_excluded_women(file_names, woman_lookup, excluded_partitions)
    number_of_offending_images = counts[LINK_BY_EXACT_FILE_NAME] + counts[LINK_BY_FILE_NAME_PREFIX]
    if number_of_offending_images > 0:
        raise ValueError(
            f"the manifest holds {number_of_offending_images} images of women in {excluded_partitions}: "
            f"{counts[LINK_BY_EXACT_FILE_NAME]} by exact file name, {counts[LINK_BY_FILE_NAME_PREFIX]} by prefix"
        )

    return {
        "images_in_manifest": len(file_names),
        "excluded_partitions": list(excluded_partitions),
        "images_of_excluded_women_by_exact_file_name": counts[LINK_BY_EXACT_FILE_NAME],
        "images_of_excluded_women_by_prefix": counts[LINK_BY_FILE_NAME_PREFIX],
    }
