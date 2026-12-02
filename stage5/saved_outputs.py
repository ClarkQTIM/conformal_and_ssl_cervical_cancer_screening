"""
Read the saved outputs that the tables of the paper are made from, and check that they belong together.

Why this file exists
--------------------
The tables are made from the files that stage 4 saved (and one report of stage 2), never from
predictions or images. This module reads those files for each training seed, records the hash of
every file it reads, and stops if the files are not what the tables assume: a finished analysis
of the six models of that seed, with the three later analyses (reviewer additions, by study,
sets by study) built on that same analysis.

What it reads, for each seed
----------------------------
six_experiments_folder      numbers.csv, comparisons.csv, analysis_record.json
reviewer_additions_folder   additions.csv, additions_record.json
by_study_folder             by_study.csv, counts_by_study.csv, by_study_record.json
sets_by_study_folder        sets_by_study.csv, counts_by_study.csv, sets_by_study_record.json

and once, for the table of the partitions: the report of the input list (input_list_report.json),
which holds counts only.

All of these hold aggregate numbers. No file with a row for an image or a woman is opened.
"""

import json
import os

from common.run_records import sha256_of_file
from stage4.report import read_csv_rows, rows_where, the_row_where

CONFIG_KEYS = ["input_list_report", "output_folder", "outputs_of_each_seed", "primary_seed"]
FOLDER_KEYS = ["by_study_folder", "reviewer_additions_folder", "sets_by_study_folder", "six_experiments_folder"]
# The tables name these classes, architectures and arms, in the order of the paper.
CLASS_NAMES = ["Normal", "Indeterminate", "Severe"]
ARCHITECTURES = ["densenet121", "resnet50", "efficientnet_v2_s"]
ARMS = ["supervised", "dino"]
STUDIES = ["ALTS", "Biop", "CVT", "D Biop", "NHS"]
# What must be the same in the analysis records of all seeds: the seeds differ in their models only.
RECORD_KEYS_THAT_MUST_AGREE = ["partition", "as_analysed", "split_file_sha256", "images_whose_box_was_cut_were_left_out",
                               "class_names_in_the_order_of_the_labels", "splits"]


def read_json(path):
    with open(path) as json_file:
        return json.load(json_file)


def load_tables_config(config_path):
    """Read the config and stop if anything about it is not as expected. There are no defaults."""
    config = read_json(config_path)
    if sorted(config.keys()) != sorted(CONFIG_KEYS):
        raise ValueError(f"tables config: the keys must be exactly {CONFIG_KEYS}, found {sorted(config.keys())}")
    folders_of_each_seed = config["outputs_of_each_seed"]
    for seed_text, folders in folders_of_each_seed.items():
        if not seed_text.isdigit():
            raise ValueError(f"outputs_of_each_seed: {seed_text!r} is not a seed (a whole number, 0 or more)")
        if sorted(folders.keys()) != FOLDER_KEYS:
            raise ValueError(f"outputs_of_each_seed, seed {seed_text}: the keys must be exactly {FOLDER_KEYS}, "
                             f"found {sorted(folders.keys())}")
    all_folders = [folder for folders in folders_of_each_seed.values() for folder in folders.values()]
    if len(set(all_folders)) != len(all_folders):
        raise ValueError("outputs_of_each_seed: a folder is named twice")
    if not isinstance(config["primary_seed"], int) or str(config["primary_seed"]) not in folders_of_each_seed:
        raise ValueError(f"primary_seed must be one of the seeds {sorted(folders_of_each_seed)}, as a whole number")
    return config


class FilesRead:
    """The path and SHA-256 of every file read, in the order read. It goes into the record of the tables."""

    def __init__(self):
        self.sha256_of_each_path = {}

    def note(self, path):
        self.sha256_of_each_path[path] = sha256_of_file(path)
        return path

    def csv_rows(self, path):
        return read_csv_rows(self.note(path))

    def json(self, path):
        return read_json(self.note(path))


def read_outputs_of_one_seed(folders, files_read):
    """The saved files of one seed, as lists of rows (every field is text, as in the file) and records."""
    six, additions = folders["six_experiments_folder"], folders["reviewer_additions_folder"]
    by_study, sets_by_study = folders["by_study_folder"], folders["sets_by_study_folder"]
    return {
        "folders": folders,
        "numbers": files_read.csv_rows(os.path.join(six, "numbers.csv")),
        "comparisons": files_read.csv_rows(os.path.join(six, "comparisons.csv")),
        "analysis_record": files_read.json(os.path.join(six, "analysis_record.json")),
        "additions": files_read.csv_rows(os.path.join(additions, "additions.csv")),
        "additions_record": files_read.json(os.path.join(additions, "additions_record.json")),
        "by_study": files_read.csv_rows(os.path.join(by_study, "by_study.csv")),
        "counts_by_study": files_read.csv_rows(os.path.join(by_study, "counts_by_study.csv")),
        "by_study_record": files_read.json(os.path.join(by_study, "by_study_record.json")),
        "sets_by_study": files_read.csv_rows(os.path.join(sets_by_study, "sets_by_study.csv")),
        "counts_of_sets_by_study": files_read.csv_rows(os.path.join(sets_by_study, "counts_by_study.csv")),
        "sets_by_study_record": files_read.json(os.path.join(sets_by_study, "sets_by_study_record.json")),
    }


def check_outputs_of_one_seed(seed, outputs, files_read):
    """Stop unless these are the finished analyses of the six models of this seed, built on one another."""
    where = f"seed {seed}"
    record = outputs["analysis_record"]
    if record["class_names_in_the_order_of_the_labels"] != CLASS_NAMES:
        raise ValueError(f"{where}: the classes are {record['class_names_in_the_order_of_the_labels']}; "
                         f"the tables are written for {CLASS_NAMES}")
    models = sorted((model["architecture"], model["arm"]) for model in record["models"])
    if models != sorted((architecture, arm) for architecture in ARCHITECTURES for arm in ARMS):
        raise ValueError(f"{where}: the analysis is of {models}; the tables are written for "
                         f"{ARCHITECTURES} with the arms {ARMS}")
    for model in record["models"]:
        if model["seed"] != seed:
            raise ValueError(f"{where}: {model['run_name']} is a run of seed {model['seed']}")
        if not model["whole_partition_was_predicted"]:
            raise ValueError(f"{where}: {model['run_name']} was not predicted on the whole partition")
    analysis_record_path = os.path.join(outputs["folders"]["six_experiments_folder"], "analysis_record.json")
    analysis_record_sha256 = files_read.sha256_of_each_path[analysis_record_path]
    for name in ["analysis_record", "additions_record", "by_study_record", "sets_by_study_record"]:
        later_record = outputs[name]
        if later_record["smoke_test"]:
            raise ValueError(f"{where}, {name}: this is a smoke test, not an analysis")
        if name == "analysis_record":
            continue
        # Each later analysis wrote down the hash of the analysis record it was built on.
        if later_record["six_experiments"]["analysis_record_sha256"] != analysis_record_sha256:
            raise ValueError(f"{where}, {name}: it was built on another analysis than the one in "
                             f"{outputs['folders']['six_experiments_folder']}")
    if [row["study"] for row in outputs["counts_by_study"]] != STUDIES:
        raise ValueError(f"{where}: the studies are {[row['study'] for row in outputs['counts_by_study']]}; "
                         f"the tables are written for {STUDIES}")
    # The two by-study analyses each counted the images and women of the studies; the counts must be the same.
    if len(outputs["counts_by_study"]) != len(outputs["counts_of_sets_by_study"]):
        raise ValueError(f"{where}: by_study and sets_by_study do not count the same number of studies")
    for first, second in zip(outputs["counts_by_study"], outputs["counts_of_sets_by_study"]):
        if any(first[column] != second[column] for column in first):
            raise ValueError(f"{where}: by_study and sets_by_study count the study {first['study']} differently")


def check_seeds_belong_together(outputs_of_each_seed):
    """Stop unless the analyses of the seeds differ in their models only: same images, women, splits and settings."""
    seeds = sorted(outputs_of_each_seed)
    first = outputs_of_each_seed[seeds[0]]["analysis_record"]
    for seed in seeds[1:]:
        record = outputs_of_each_seed[seed]["analysis_record"]
        for key in RECORD_KEYS_THAT_MUST_AGREE:
            if record[key] != first[key]:
                raise ValueError(f"seed {seed} and seed {seeds[0]} differ in {key!r} of their analysis records")
        if record["conformal"]["alpha"] != first["conformal"]["alpha"]:
            raise ValueError(f"seed {seed} and seed {seeds[0]} were analysed with different values of alpha")


def read_all_outputs(config, files_read):
    """Every seed's outputs, read and checked. Returns a dictionary from the seed (a whole number) to its outputs."""
    outputs_of_each_seed = {}
    for seed_text, folders in config["outputs_of_each_seed"].items():
        outputs_of_each_seed[int(seed_text)] = read_outputs_of_one_seed(folders, files_read)
    for seed, outputs in outputs_of_each_seed.items():
        check_outputs_of_one_seed(seed, outputs, files_read)
    check_seeds_belong_together(outputs_of_each_seed)
    return outputs_of_each_seed


# --------------------------------------------------------------------------- looking up

def one_row(rows, **wanted):
    """The one row with these values. A column that is not named may hold anything, so name every column
    that tells two rows apart: the function stops if more than one row is found, or none."""
    return the_row_where(rows, **wanted)


def rows_of(rows, **wanted):
    return rows_where(rows, **wanted)
