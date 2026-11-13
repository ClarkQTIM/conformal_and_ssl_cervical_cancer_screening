"""
Which woman does an image belong to?

Why this file exists
--------------------
The pretraining pool must not contain any image of a woman whose images are in a
test partition (audit finding T3). The pool is a list of image files, and most of
them come with no table that says whose image it is. The only link is the file name.

The rule here is the one the audit used and checked
(`experiments/phase8_pretrain_overlap.py` in the audit repo, RUNLOG R-023):

  * In the SEED split table, a woman is identified by STUDY together with ID.
    ID alone is not enough: two studies can use the same ID for different women.
  * Many SEED file names look like `<prefix>_<something>.jpg`. The prefix is the
    text before the LAST underscore. Within the split table, one prefix always
    belongs to one woman and one woman always has one prefix. `read_split_table`
    checks this every time and stops if it is ever not true.
  * A pool image is linked to a SEED woman when
        (1) its file name is itself in the split table, or
        (2) its prefix is the prefix of an image in the split table.
  * A pool image with neither link cannot be tied to any SEED woman by its name.

What this rule cannot see
-------------------------
A file name without an underscore has no prefix. If a pool folder held images of a
SEED woman under names that share nothing with her SEED file names, this rule would
not find them. `build_manifest.py` therefore reports, for every source folder, how
many images were linked and how many could not be linked, so that the folders the
rule cannot check are visible and can be judged by a person.

Privacy: no function here prints or raises a file name, a prefix or an ID.
Error messages give counts only.
"""

import pandas

SPLIT_COLUMNS_THAT_ARE_READ = ["MASKED_IMG_ID", "STUDY", "ID", "dataset"]
KNOWN_PARTITIONS = ["train", "val", "test", "test2"]

LINK_BY_EXACT_FILE_NAME = "exact file name"
LINK_BY_FILE_NAME_PREFIX = "file-name prefix"
NOT_LINKED = "not linked"


def file_name_prefix(file_name):
    """Return the text before the last underscore of a file name, or None if it has no underscore.

    Why: this is the audit's rule for recognising images of the same woman.
    Examples: 'AB12_3.jpg' -> 'AB12';  'AB12_CD3.jpg' -> 'AB12';  'X-123.jpg' -> None.
    """
    if "_" not in file_name:
        return None
    text_before_last_underscore = file_name.rsplit("_", 1)[0]
    return text_before_last_underscore


def woman_key(study, woman_id_within_study):
    """Combine STUDY and ID into one key for a woman, as the audit did."""
    return f"{study}|{woman_id_within_study}"


def read_split_table(split_csv_path):
    """Read the SEED split CSV and return one small dictionary per image.

    Why: every later step needs the same four facts about a split image (its file
    name, its woman, its partition and its prefix), and needs to know they are
    consistent. Reading and checking happen here, once.

    Only four columns are read: MASKED_IMG_ID, STUDY, ID and dataset. The label
    column (CC_ST) is never loaded, because pretraining must not use labels.

    Each returned dictionary has the keys 'file_name', 'woman', 'partition', 'prefix'.

    Stops with an error (counts only, no identifiers) if:
      * a value is missing in one of the four columns,
      * a file name appears twice,
      * a partition name is not one of train / val / test / test2,
      * a woman has images in more than one partition,
      * a prefix belongs to more than one woman, or a woman has more than one prefix.
    """
    table = pandas.read_csv(split_csv_path, dtype=str, usecols=SPLIT_COLUMNS_THAT_ARE_READ)

    number_of_missing_values = int(table.isna().sum().sum())
    if number_of_missing_values > 0:
        raise ValueError(f"the split table has {number_of_missing_values} missing values in the columns that are read")

    split_rows = []
    for row in table.to_dict("records"):
        split_rows.append({
            "file_name": row["MASKED_IMG_ID"],
            "woman": woman_key(row["STUDY"], row["ID"]),
            "partition": row["dataset"],
            "prefix": file_name_prefix(row["MASKED_IMG_ID"]),
        })

    check_file_names_are_unique(split_rows)
    check_partitions_are_known(split_rows)
    check_each_woman_is_in_one_partition(split_rows)
    check_prefix_identifies_exactly_one_woman(split_rows)
    return split_rows


def check_file_names_are_unique(split_rows):
    """Stop if an image is listed twice, because it could then sit in two partitions."""
    all_file_names = [row["file_name"] for row in split_rows]
    number_of_repeats = len(all_file_names) - len(set(all_file_names))
    if number_of_repeats > 0:
        raise ValueError(f"the split table lists {number_of_repeats} file names more than once")


def check_partitions_are_known(split_rows):
    """Stop on a partition name this code does not know, rather than guess what it means."""
    number_of_unknown = 0
    for row in split_rows:
        if row["partition"] not in KNOWN_PARTITIONS:
            number_of_unknown += 1
    if number_of_unknown > 0:
        raise ValueError(f"{number_of_unknown} split images have a partition other than {KNOWN_PARTITIONS}")


def check_each_woman_is_in_one_partition(split_rows):
    """Stop if a woman has images in two partitions: excluding 'test women' would then be ambiguous."""
    partitions_of_woman = {}
    for row in split_rows:
        partitions_of_woman.setdefault(row["woman"], set()).add(row["partition"])

    number_of_women_in_several_partitions = 0
    for partitions in partitions_of_woman.values():
        if len(partitions) > 1:
            number_of_women_in_several_partitions += 1
    if number_of_women_in_several_partitions > 0:
        raise ValueError(f"{number_of_women_in_several_partitions} women have images in more than one partition")


def check_prefix_identifies_exactly_one_woman(split_rows):
    """Stop unless, among split images that have a prefix, prefix and woman match one to one.

    Why: the whole linking rule rests on this. The audit confirmed it for the SEED
    split; this repeats the check on the file actually being read.
    """
    women_of_prefix = {}
    prefixes_of_woman = {}
    for row in split_rows:
        if row["prefix"] is None:
            continue
        women_of_prefix.setdefault(row["prefix"], set()).add(row["woman"])
        prefixes_of_woman.setdefault(row["woman"], set()).add(row["prefix"])

    number_of_prefixes_with_several_women = 0
    for women in women_of_prefix.values():
        if len(women) > 1:
            number_of_prefixes_with_several_women += 1

    number_of_women_with_several_prefixes = 0
    for prefixes in prefixes_of_woman.values():
        if len(prefixes) > 1:
            number_of_women_with_several_prefixes += 1

    if number_of_prefixes_with_several_women > 0 or number_of_women_with_several_prefixes > 0:
        raise ValueError(
            "the file-name prefix does not identify exactly one woman: "
            f"{number_of_prefixes_with_several_women} prefixes belong to several women, "
            f"{number_of_women_with_several_prefixes} women have several prefixes"
        )


def build_woman_lookup(split_rows):
    """Turn the split rows into three look-up dictionaries.

    Why: linking tens of thousands of pool images is a look-up per image. Building
    the dictionaries once keeps `link_file_name_to_woman` short and obvious.

    Returns a dictionary with
      'woman_of_file_name'  : split file name -> woman
      'woman_of_prefix'     : prefix          -> woman
      'partition_of_woman'  : woman           -> partition
    """
    woman_of_file_name = {}
    woman_of_prefix = {}
    partition_of_woman = {}
    for row in split_rows:
        woman_of_file_name[row["file_name"]] = row["woman"]
        partition_of_woman[row["woman"]] = row["partition"]
        if row["prefix"] is not None:
            woman_of_prefix[row["prefix"]] = row["woman"]
    return {
        "woman_of_file_name": woman_of_file_name,
        "woman_of_prefix": woman_of_prefix,
        "partition_of_woman": partition_of_woman,
    }


def link_file_name_to_woman(file_name, woman_lookup):
    """Say which SEED woman a file name belongs to, and by which kind of link.

    Returns (woman, kind_of_link). The woman is None when no link exists.
    The exact file name is tried first, then the prefix.
    """
    if file_name in woman_lookup["woman_of_file_name"]:
        return woman_lookup["woman_of_file_name"][file_name], LINK_BY_EXACT_FILE_NAME

    prefix = file_name_prefix(file_name)
    if prefix is not None and prefix in woman_lookup["woman_of_prefix"]:
        return woman_lookup["woman_of_prefix"][prefix], LINK_BY_FILE_NAME_PREFIX

    return None, NOT_LINKED
