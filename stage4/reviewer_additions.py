"""
The reviewers' additions to a finished analysis of the six experiments
(analysis plan, section 9.10 and amendment 3).

Usage, from the repo root, with the dr_ssl_sl environment active:

    python stage4/reviewer_additions.py --config configs/stage4_reviewer_additions_seed0.json

It needs no GPU, and hides the GPUs from itself so that it cannot touch one.

THE GATE. Like the analysis it adds to, this script reads predictions of `test2` only for what
the analysis plan holds and Chris has approved. He approved the five additions on 2026-11-19,
after the seed 0 results of the six experiments had been seen and before any number of the
additions had been computed (plan, amendment 3, which also lists what was added to his five
points while this code was written).

Why this file exists
--------------------
The reviewers ask for five things the paper's six experiments do not give:

    item 3   coverage, overall and for each true class, against the nominal 0.90
    item 4   how often each of the eight possible prediction sets occurs
    item 5   what the class between the two others (Indeterminate) does to set length
    item 6   a review rule: a set of exactly one class is accepted, everything else goes to review
    item 7   sensitivity, specificity and predictive values of each class

The plan says the six experiments are reported first and the additions after them. This script
therefore repeats nothing of the six experiments and changes nothing of them. It is pointed at
the folder of a FINISHED analysis of the six experiments (`stage4/six_experiments.py`), takes
every setting from that analysis, and adds to it. The additions are descriptive: every number has
an interval, nothing is tested, and the two arms are not compared (Chris, 2026-11-19).

What the script does, in order
------------------------------
1. Reads the finished analysis: its settings, its record and its report.
2. Reads the prediction files that analysis read, with the same functions, and stops unless each
   file has the SHA-256 the analysis recorded and the same images are analysed.
3. Draws the splits with the same function from the same seed, writes them, and stops unless the
   file is, byte for byte, the split file the analysis wrote.
4. For each model and each conformal version counts one table per split: the evaluation images
   by predicted class, true class and SET (`stage4/set_table.py`). Items 3 to 6 are read off that
   table and averaged over the splits. Item 7 is read off the table of predicted by true class
   of ALL images; it needs no split and no prediction set.
5. Resamples the women with the same random numbers as the analysis and repeats step 4 for
   every draw. The 2.5th and 97.5th percentiles of the draws are each number's interval.
6. Writes, into the output folder named in the config:
     additions.csv              every number of every model with its interval, all digits
     additions_report.txt       the same as tables, for reading
     report_of_everything.txt   the report of the six experiments, byte for byte, and after it additions_report.txt
     additions_record.json      what was read (with hashes), what was checked, settings, timings
     effective_config.json, environment.json, pip_freeze.txt, run_start.json
     splits.csv                 which woman calibrates in which split. IT NAMES WOMEN AND STAYS ON THE SERVER.

Everything except splits.csv holds counts, means and shares only. The script prints counts and
timings; it prints no number of the report.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from common.environment_record import collect_environment, pip_freeze_text  # noqa: E402
from common.run_records import current_git_commit_of_clean_repo, sha256_of_file, write_json_file  # noqa: E402
from stage2.finetune import claim_empty_run_folder, utc_now_text  # noqa: E402
from stage4.conformal import KNOWN_VERSIONS, scores_of_every_class  # noqa: E402
from stage4.count_table import average_over_splits  # noqa: E402
from stage4.report import (  # noqa: E402
    MARGINAL_FIRST,
    NOT_THERE,
    WHAT_A_VERSION_IS,
    heading,
    lay_out,
    read_csv_rows,
    rounded,
    with_interval,
)
from stage4.resampling import draw_weights_of_women, percentile_interval  # noqa: E402
from stage4.set_table import (  # noqa: E402
    AXES_OF_EACH_CONFUSION_STATISTIC,
    AXES_OF_EACH_SET_STATISTIC,
    confusion_table,
    name_of_the_set,
    names_of_the_numbers,
    numbers_in_one_row,
    set_tables_of_every_split,
    statistics_of_confusion_tables,
    statistics_of_set_tables,
)
from stage4.six_experiments import (  # noqa: E402
    WITHOUT_CONFORMAL,
    check_models_belong_together,
    configured_runs,
    count_images_and_women,
    keep_images,
    lay_models_side_by_side,
    position_of_the_woman_of_each_image,
    predicted_classes,
    prepare_splits,
    print_progress,
    read_json,
    read_predictions_of_one_model,
    text_of,
    write_csv_file,
)
from stage4.splits import PURPOSE_RESAMPLING_OF_WOMEN, random_numbers_for, write_splits  # noqa: E402

CONFIG_KEYS = [
    "six_experiments_folder",
    "class_between_the_two_others", "class_not_to_miss", "class_that_needs_no_review",
    "output_folder",
]
# The three settings that name a class. What each is for is said in stage4/set_table.py.
SETTINGS_THAT_NAME_A_CLASS = ["class_between_the_two_others", "class_not_to_miss", "class_that_needs_no_review"]
FILES_OF_A_FINISHED_ANALYSIS = ["analysis_record.json", "effective_config.json", "report.txt"]

ADDITIONS_FILE_COLUMNS = [
    "conformal_version", "architecture", "arm", "run_name", "statistic", "predicted_class", "true_class", "set",
    "value", "interval_low", "interval_high", "splits_in_which_it_existed", "draws_in_which_it_existed",
]
LINE_BETWEEN_THE_TWO_REPORTS = "=" * 100


# --------------------------------------------------------------------------- the settings and the finished analysis

def load_additions_config(config_path):
    """Read an additions config file and stop if anything about it is not as expected. There are no defaults."""
    with open(config_path) as config_file:
        config = json.load(config_file)
    missing_keys = sorted(set(CONFIG_KEYS) - set(config.keys()))
    extra_keys = sorted(set(config.keys()) - set(CONFIG_KEYS))
    if len(missing_keys) > 0 or len(extra_keys) > 0:
        raise ValueError(f"additions config: missing keys {missing_keys}, unexpected keys {extra_keys}")
    named_classes = [config[setting] for setting in SETTINGS_THAT_NAME_A_CLASS]
    if len(set(named_classes)) != len(named_classes):
        raise ValueError(f"{SETTINGS_THAT_NAME_A_CLASS} must name three different classes, found {named_classes}")
    return config


def read_finished_analysis(folder):
    """The settings, the record and the report of a finished analysis of the six experiments.

    The report is returned as the bytes of its file, because it is copied into
    report_of_everything.txt unchanged.
    """
    missing = [name for name in FILES_OF_A_FINISHED_ANALYSIS if not os.path.isfile(os.path.join(folder, name))]
    if len(missing) > 0:
        raise FileNotFoundError(
            f"{folder} is not the folder of a finished analysis of the six experiments: it has no {', '.join(missing)}")
    with open(os.path.join(folder, "report.txt"), "rb") as report_file:
        report_bytes = report_file.read()
    analysis_config = read_json(os.path.join(folder, "effective_config.json"))["config"]
    analysis_record = read_json(os.path.join(folder, "analysis_record.json"))
    return analysis_config, analysis_record, report_bytes


def label_of_the_named_class(config, setting, class_names):
    """The label (0, 1, ...) of the class that one setting of the additions config names."""
    if config[setting] not in class_names:
        raise ValueError(f"{setting}: {config[setting]!r} is not one of the classes of the analysis, {class_names}")
    return class_names.index(config[setting])


def check_the_prediction_files_are_those_of_the_analysis(about_each_model, analysis_record):
    """Stop unless the models read are the models of the analysis, each from the very file the analysis read."""
    recorded = {model["run_name"]: model["prediction_file_sha256"] for model in analysis_record["models"]}
    read_now = {about["run_name"]: about["prediction_file_sha256"] for about in about_each_model}
    if sorted(read_now.keys()) != sorted(recorded.keys()):
        raise ValueError(f"the analysis of the six experiments has the models {sorted(recorded.keys())}, "
                         f"and the models read now are {sorted(read_now.keys())}")
    for run_name, file_sha256 in read_now.items():
        if file_sha256 != recorded[run_name]:
            raise ValueError(f"the prediction file of {run_name} is not the one the six experiments were made from: "
                             "its SHA-256 differs from the one in the analysis record")


# --------------------------------------------------------------------------- every number, for one set of weights

def names_of_the_additions(version, number_of_classes):
    """The names of the numbers computed for one model and one conformal version, in the order they are stored.

    A name is (statistic, predicted class, true class, code of the set). Item 7 uses no prediction
    sets; its numbers carry "none" in the place of a conformal version, as E1 does.
    """
    if version == WITHOUT_CONFORMAL:
        return names_of_the_numbers(AXES_OF_EACH_CONFUSION_STATISTIC, number_of_classes)
    return names_of_the_numbers(AXES_OF_EACH_SET_STATISTIC, number_of_classes)


def additions_with_these_weights(prepared_models, labels, calibration_images_of_each_split, evaluation_images_of_each_split,
                                 image_weights, alpha, number_of_classes, labels_of_the_named_classes):
    """Every number of the additions, with each image counting as many times as `image_weights` says.

    With all weights 1 these are the reported values. With the weights of a resampling of the
    women they are one draw.

    labels_of_the_named_classes: the labels of the three classes the config names, by the name of the setting.

    Returns two dictionaries with the key (run name, conformal version):
        numbers   one row of numbers, in the order of `names_of_the_additions`
        existed   for the conformal versions: in how many splits each number existed
    """
    numbers, existed = {}, {}
    for run_name, model in prepared_models.items():
        # item 7: predicted by true class of all images; no split, no prediction set
        table = confusion_table(model["predicted"], labels, image_weights, number_of_classes)
        numbers[(run_name, WITHOUT_CONFORMAL)] = numbers_in_one_row(
            AXES_OF_EACH_CONFUSION_STATISTIC, statistics_of_confusion_tables(table))
        # items 3 to 6: one table by set per split, the statistics read off it, averaged over the splits
        for version in KNOWN_VERSIONS:
            tables, _thresholds = set_tables_of_every_split(
                model["scores"], labels, model["predicted"], calibration_images_of_each_split,
                evaluation_images_of_each_split, image_weights, alpha, version, number_of_classes)
            statistics_of_every_split = statistics_of_set_tables(
                tables,
                middle_class=labels_of_the_named_classes["class_between_the_two_others"],
                class_not_to_miss=labels_of_the_named_classes["class_not_to_miss"],
                class_that_needs_no_review=labels_of_the_named_classes["class_that_needs_no_review"])
            averages, splits_in_which_it_existed = average_over_splits(statistics_of_every_split)
            numbers[(run_name, version)] = numbers_in_one_row(AXES_OF_EACH_SET_STATISTIC, averages)
            existed[(run_name, version)] = numbers_in_one_row(AXES_OF_EACH_SET_STATISTIC, splits_in_which_it_existed)
    return numbers, existed


def additions_of_every_draw(prepared_models, labels, women, calibration_images_of_each_split, evaluation_images_of_each_split,
                            analysis_config, labels_of_the_named_classes, report_progress):
    """Resample the women and compute every number again, as many times as the analysis did.

    Draw number d takes its random numbers from the analysis seed and d alone, with the same two
    lines as `stage4/six_experiments.py`. So draw d here holds the same women as draw d of the
    six experiments, and an interval here stands on the same resamplings as an interval there.

    Returns a dictionary with the key (run name, conformal version): an array draws x numbers.
    """
    number_of_draws = analysis_config["number_of_resamplings_of_women"]
    number_of_classes = len(analysis_config["class_names"])
    number_of_women, woman_of_each_image = position_of_the_woman_of_each_image(women)
    draws = None
    started_at = time.time()
    for draw_number in range(number_of_draws):
        random_generator = random_numbers_for(analysis_config["analysis_seed"], PURPOSE_RESAMPLING_OF_WOMEN, draw_number)
        weights_of_women = draw_weights_of_women(number_of_women, random_generator)
        image_weights = weights_of_women[woman_of_each_image]          # every image of a woman counts as often as she was drawn
        numbers, _existed = additions_with_these_weights(
            prepared_models, labels, calibration_images_of_each_split, evaluation_images_of_each_split,
            image_weights, analysis_config["alpha"], number_of_classes, labels_of_the_named_classes)
        if draws is None:
            draws = {key: np.full((number_of_draws, len(row)), np.nan) for key, row in numbers.items()}
        for key, row in numbers.items():
            draws[key][draw_number] = row
        report_progress(draw_number + 1, number_of_draws, time.time() - started_at)
    return draws


# --------------------------------------------------------------------------- writing the numbers

def rows_of_the_additions_file(runs, values, existed, draws, class_names):
    """One row for every number of every model: its value, its interval, and in how many splits and draws it existed."""
    rows = []
    for run in runs:
        for version in [WITHOUT_CONFORMAL] + KNOWN_VERSIONS:
            key = (run["run_name"], version)
            for position, (statistic, predicted, true, set_code) in enumerate(names_of_the_additions(version, len(class_names))):
                values_of_the_draws = draws[key][:, position]
                interval_low, interval_high = percentile_interval(values_of_the_draws)
                rows.append({
                    "conformal_version": version,
                    "architecture": run["architecture"],
                    "arm": run["arm"],
                    "run_name": run["run_name"],
                    "statistic": statistic,
                    "predicted_class": "" if predicted is None else class_names[predicted],
                    "true_class": "" if true is None else class_names[true],
                    "set": "" if set_code is None else name_of_the_set(set_code, class_names),
                    "value": text_of(values[key][position]),
                    "interval_low": text_of(interval_low),
                    "interval_high": text_of(interval_high),
                    "splits_in_which_it_existed": "" if version == WITHOUT_CONFORMAL else int(existed[key][position]),
                    "draws_in_which_it_existed": int((~np.isnan(values_of_the_draws)).sum()),
                })
    return rows


# --------------------------------------------------------------------------- the report of the additions
#
# Like stage4/report.py, this part computes nothing: it looks numbers up in additions.csv and rounds
# them. The one thing it works out is on which side of the nominal coverage an interval lies.

def numbers_by_name(numbers):
    """The rows of additions.csv, each under what it is: (run, version, statistic, predicted class, true class, set)."""
    by_name = {}
    for row in numbers:
        name = (row["run_name"], row["conformal_version"], row["statistic"], row["predicted_class"], row["true_class"], row["set"])
        if name in by_name:
            raise ValueError(f"additions.csv has two rows for {name}")
        by_name[name] = row
    return by_name


def coverage_cell(row, nominal_coverage):
    """A coverage with its interval, and "below" or "above" if the whole interval lies on one side of the nominal coverage."""
    cell = with_interval(row, "value", 3)
    if cell == NOT_THERE:
        return cell
    if float(row["interval_high"]) < nominal_coverage:
        return cell + " below"
    if float(row["interval_low"]) > nominal_coverage:
        return cell + " above"
    return cell


def models_of(record):
    """(architecture, arm, run name) of every model, in the order of the analysis."""
    return [(model["architecture"], model["arm"], model["run_name"]) for model in record["models"]]


def lines_of_the_top_of_the_additions(record):
    analysed = record["as_analysed"]
    of_the_six = record["six_experiments"]
    lines = ["THE REVIEWERS' ADDITIONS (analysis plan, section 9.10 and amendment 3)",
             "======================================================================"]
    if record["smoke_test"]:
        lines += ["", "*** SMOKE TEST. This run only shows that the code runs. ITS NUMBERS MEAN NOTHING. ***"]
    lines += [
        "",
        f"Code at git commit {record['git_commit']}. Finished {record['finished_at_utc']}.",
        "These numbers are added to the analysis of the six experiments in",
        f"    {of_the_six['folder']}",
        f"    (code at git commit {of_the_six['git_commit']}, finished {of_the_six['finished_at_utc']}).",
        "Checked before anything was computed: the prediction files are the ones that analysis read, the same",
        "images are analysed, and the splits are the ones that analysis drew (the split file is the same, byte for byte).",
        f"Partition {record['partition']}: {analysed['images']} images of {analysed['women']} women. "
        f"Splits: {record['number_of_splits']}. Resamplings of the women: {record['resampling']['draws']}.",
        "",
        "How to read the tables:",
        "    0.812 [0.790, 0.833]    a value and its 95 % interval (resampling of the women)",
        "    images                  the number of evaluation images, averaged over the splits",
        "    -                       does not exist: there was no such image in any split",
        "Items 3 to 6 are averages over the splits; item 7 is computed once, from all images.",
        "NOTHING HERE IS TESTED, and the two arms are not compared: the additions are descriptive.",
        "\"Correctly\" and \"wrongly\" predicted refer to the predicted class, the class with the largest probability.",
    ]
    return lines


def lines_of_item_3(record, number, version):
    nominal_coverage = 1 - record["alpha"]
    class_names = record["class_names_in_the_order_of_the_labels"]
    lines = heading(f"Item 3. Coverage: the share of images whose set holds the true class. Nominal: {nominal_coverage:.2f}")
    lines += [f"\"below\" or \"above\" marks an interval that lies wholly below or above {nominal_coverage:.2f}."]
    rows = []
    for architecture, arm, run_name in models_of(record):
        rows.append([architecture, arm, coverage_cell(number[(run_name, version, "coverage", "", "", "")], nominal_coverage)]
                    + [coverage_cell(number[(run_name, version, "coverage_by_true", "", name, "")], nominal_coverage)
                       for name in class_names])
    lines += lay_out(["architecture", "arm", "all images [95% interval]"] + [f"truly {name} [95% interval]" for name in class_names], rows)
    return lines


def lines_of_item_4(record, number, version):
    class_names = record["class_names_in_the_order_of_the_labels"]
    set_names = [name_of_the_set(code, class_names) for code in range(2 ** len(class_names))]
    lines = heading("Item 4. Every possible set: how many images get it")
    rows = []
    for architecture, arm, run_name in models_of(record):
        for set_name in set_names:
            rows.append(
                [architecture, arm, set_name,
                 rounded(number[(run_name, version, "count_by_set", "", "", set_name)]["value"], 1),
                 with_interval(number[(run_name, version, "share_by_set", "", "", set_name)], "value", 3)]
                + [rounded(number[(run_name, version, "share_of_set_within_true", "", name, set_name)]["value"], 3)
                   for name in class_names])
    lines += lay_out(["architecture", "arm", "set", "images", "share of all images [95% interval]"]
                     + [f"share of the truly {name}" for name in class_names], rows)
    lines += ["The intervals of the shares within a true class, and the counts by true class, are in additions.csv."]
    return lines


def lines_of_item_5(record, number, version):
    class_names = record["class_names_in_the_order_of_the_labels"]
    middle = record["class_between_the_two_others"]
    without_the_middle = "{" + ", ".join(name for name in class_names if name != middle) + "}"
    lines = heading(f"Item 5. The class between the two others ({middle}) and set length")
    rows = []
    for architecture, arm, run_name in models_of(record):
        rows.append([
            architecture, arm,
            with_interval(number[(run_name, version, "share_of_sets_of_two_or_three_with_the_middle_class", "", "", "")], "value", 3),
            with_interval(number[(run_name, version, "share_of_sets_with_every_class_but_the_middle_one", "", "", "")], "value", 3)])
    lines += lay_out(["architecture", "arm", f"of the sets of two or three classes: share with {middle} [95% interval]",
                      f"share of all images whose set is {without_the_middle} [95% interval]"], rows)
    lines += ["", "Mean set length by TRUE class, over the images whose set is not empty [95% interval]:"]
    rows = []
    for architecture, arm, run_name in models_of(record):
        rows.append([architecture, arm] + [
            with_interval(number[(run_name, version, "mean_length_of_nonempty_sets_by_true", "", name, "")], "value", 3)
            for name in class_names])
    lines += lay_out(["architecture", "arm"] + [f"truly {name}" for name in class_names], rows)
    return lines


def lines_of_item_6(record, number, version):
    class_names = record["class_names_in_the_order_of_the_labels"]
    not_to_miss, no_review = record["class_not_to_miss"], record["class_that_needs_no_review"]

    def table_of(statistics, headers):
        rows = [[architecture, arm] + [with_interval(number[(run_name, version, statistic, "", "", "")], "value", 3)
                                       for statistic in statistics]
                for architecture, arm, run_name in models_of(record)]
        return lay_out(["architecture", "arm"] + headers, rows)

    lines = heading("Item 6. A review rule by set length")
    lines += ["The rule: an image whose set has exactly one class is ACCEPTED, with the predicted class as its answer;",
              "every other image is SENT TO REVIEW. All cells: value [95% interval].", ""]
    lines += table_of(["share_sent_to_review", "accuracy_without_the_rule", "accuracy_among_accepted"],
                      ["sent to review (share of all images)", "accuracy without the rule", "accuracy among the accepted"])
    lines += ["", "Of the images sent to review:"]
    lines += table_of(["share_of_reviewed_that_are_misclassified", "share_of_reviewed_that_warranted_review"],
                      ["share predicted wrongly", f"share predicted wrongly or truly not {no_review}"])
    lines += ["", "Of the images sent to review, the share of each true class:"]
    rows = [[architecture, arm] + [with_interval(number[(run_name, version, "share_of_reviewed_by_true", "", name, "")], "value", 3)
                                   for name in class_names]
            for architecture, arm, run_name in models_of(record)]
    lines += lay_out(["architecture", "arm"] + [f"truly {name}" for name in class_names], rows)
    lines += ["", "What the rule catches and what it costs:"]
    lines += table_of(["share_of_misclassified_sent_to_review", "share_of_correct_accepted"],
                      ["of all wrongly predicted images: sent to review", "of all correctly predicted images: accepted"])
    lines += ["", f"What happens to the images that are truly {not_to_miss} (the three shares add up to 1):"]
    lines += table_of(["of_the_class_not_to_miss_accepted_as_it", "of_the_class_not_to_miss_sent_to_review",
                       "of_the_class_not_to_miss_accepted_as_another"],
                      [f"accepted as {not_to_miss}", "sent to review", "accepted as another class"])
    lines += ["", "Of the sets with exactly one class, the share whose class is not the predicted class",
              "(with one q_hat for all classes this cannot happen; with one q_hat per class it can):"]
    lines += table_of(["share_of_sets_of_one_without_the_predicted_class"], ["share [95% interval]"])
    return lines


def lines_of_item_7(record, number):
    class_names = record["class_names_in_the_order_of_the_labels"]
    lines = heading("Item 7. Each class against the two others, from the predicted class of ALL images (no prediction set)")
    lines += ["Images by predicted class and true class:"]
    rows = []
    for architecture, arm, run_name in models_of(record):
        for predicted in class_names:
            rows.append([architecture, arm, predicted] + [
                rounded(number[(run_name, WITHOUT_CONFORMAL, "count_by_predicted_and_true", predicted, true, "")]["value"], 0)
                for true in class_names])
    lines += lay_out(["architecture", "arm", "predicted"] + [f"truly {name}" for name in class_names], rows)
    lines += ["", "All cells: value [95% interval]. The two predictive values depend on how common each class is in this partition."]
    rows = []
    for architecture, arm, run_name in models_of(record):
        for name in class_names:
            rows.append([architecture, arm, name] + [
                with_interval(number[(run_name, WITHOUT_CONFORMAL, statistic, "", name, "")], "value", 3)
                for statistic in ["sensitivity", "specificity", "positive_predictive_value", "negative_predictive_value"]])
    lines += lay_out(["architecture", "arm", "class", "sensitivity", "specificity", "positive predictive value",
                      "negative predictive value"], rows)
    lines += ["", "Share of all images predicted correctly:"]
    rows = [[architecture, arm, with_interval(number[(run_name, WITHOUT_CONFORMAL, "accuracy", "", "", "")], "value", 3)]
            for architecture, arm, run_name in models_of(record)]
    lines += lay_out(["architecture", "arm", "accuracy [95% interval]"], rows)
    lines += ["(From all images at once. The \"accuracy without the rule\" of item 6 is the same share among the evaluation",
              "images of each split, averaged over the splits, so the two can differ in the third decimal.)"]
    return lines


def additions_report_lines(record, numbers):
    """The whole report of the additions. `numbers` are the rows of additions.csv."""
    number = numbers_by_name(numbers)
    lines = lines_of_the_top_of_the_additions(record)
    for version in MARGINAL_FIRST:
        banner = f"CONFORMAL VERSION: {version}: {WHAT_A_VERSION_IS[version]}"
        lines += ["", "", "#" * len(banner), banner, "#" * len(banner)]
        lines += lines_of_item_3(record, number, version)
        lines += lines_of_item_4(record, number, version)
        lines += lines_of_item_5(record, number, version)
        lines += lines_of_item_6(record, number, version)
    banner = "WITHOUT PREDICTION SETS"
    lines += ["", "", "#" * len(banner), banner, "#" * len(banner)]
    lines += lines_of_item_7(record, number)
    return lines


def write_additions_report(output_folder):
    """Read the saved files of the additions and write additions_report.txt next to them. Returns its text."""
    record = read_json(os.path.join(output_folder, "additions_record.json"))
    numbers = read_csv_rows(os.path.join(output_folder, "additions.csv"))
    text = "\n".join(additions_report_lines(record, numbers)) + "\n"
    with open(os.path.join(output_folder, "additions_report.txt"), "w") as report_file:
        report_file.write(text)
    return text


def write_report_of_everything(output_folder, report_of_the_six_experiments, report_of_the_additions):
    """One file to read from top to bottom: the six experiments as they were reported, then the additions."""
    with open(os.path.join(output_folder, "report_of_everything.txt"), "wb") as report_file:
        report_file.write(report_of_the_six_experiments)
        report_file.write(f"\n\n{LINE_BETWEEN_THE_TWO_REPORTS}\n{LINE_BETWEEN_THE_TWO_REPORTS}\n\n\n".encode())
        report_file.write(report_of_the_additions.encode())


# --------------------------------------------------------------------------- the whole run

def run_additions(config, git_commit, report_progress=print_progress):
    """Do everything the module's docstring lists, and write the output folder. Returns the additions record."""
    started_at = time.time()
    six_experiments_folder = config["six_experiments_folder"]
    analysis_config, analysis_record, report_of_the_six_experiments = read_finished_analysis(six_experiments_folder)
    class_names = analysis_config["class_names"]
    number_of_classes = len(class_names)
    labels_of_the_named_classes = {
        setting: label_of_the_named_class(config, setting, class_names) for setting in SETTINGS_THAT_NAME_A_CLASS}
    runs = configured_runs(analysis_config)

    # 1 and 2: read what the analysis read, by its own functions. Everything that can be wrong with the
    # inputs is found before anything is written.
    rows_of_each_model, about_each_model = {}, []
    for run in runs:
        prediction_folder = os.path.join(analysis_config["predictions_folder"], run["run_name"])
        rows_of_each_model[run["run_name"]], about_the_model = read_predictions_of_one_model(
            prediction_folder, run, analysis_config["partition"], number_of_classes, analysis_config["monte_carlo_passes"],
            analysis_config["smoke_test"])
        about_each_model.append(about_the_model)
    check_models_belong_together(analysis_config, about_each_model)
    check_the_prediction_files_are_those_of_the_analysis(about_each_model, analysis_record)
    images = lay_models_side_by_side(rows_of_each_model)
    if analysis_config["leave_out_images_whose_box_was_cut"]:
        images = keep_images(images, images["box_was_cut"] == 0)
    counts_as_analysed = count_images_and_women(images, class_names)
    if counts_as_analysed != analysis_record["as_analysed"]:
        raise ValueError("the images analysed here are not those of the six experiments: the numbers of images, "
                         "of women or of images of a class differ from the analysis record")
    labels, women = images["labels"], images["women"]

    output_folder = config["output_folder"]
    claim_empty_run_folder(output_folder, git_commit)
    print(f"Read the predictions of {len(runs)} models: partition {analysis_config['partition']}, {counts_as_analysed['images']} images "
          f"of {counts_as_analysed['women']} women are analysed.", flush=True)

    # 3: the splits, drawn and written by the functions the analysis used, and compared with its file by hash
    stratum_of_woman, splits, calibration_images_of_each_split, evaluation_images_of_each_split = prepare_splits(
        women, labels, analysis_config)
    split_csv = os.path.join(output_folder, "splits.csv")
    write_splits(split_csv, stratum_of_woman, splits)
    split_file_sha256 = sha256_of_file(split_csv)
    if split_file_sha256 != analysis_record["split_file_sha256"]:
        raise ValueError("the splits drawn here are not those of the six experiments: the SHA-256 of the split file differs "
                         "from the one in the analysis record. Nothing was computed.")
    print("The prediction files, the images and the splits are those of the six experiments.", flush=True)

    # 4 and 5: every number, once with every woman counted once, and once for each resampling of the women
    prepared_models = {}
    for run in runs:
        probabilities = images["probabilities"][run["run_name"]]
        predicted, _images_with_a_tie = predicted_classes(probabilities)
        prepared_models[run["run_name"]] = {"scores": scores_of_every_class(probabilities), "predicted": predicted}
    every_image_once = np.ones(len(labels), dtype=np.int64)
    values, existed = additions_with_these_weights(
        prepared_models, labels, calibration_images_of_each_split, evaluation_images_of_each_split,
        every_image_once, analysis_config["alpha"], number_of_classes, labels_of_the_named_classes)
    resampling_started_at = time.time()
    draws = additions_of_every_draw(
        prepared_models, labels, women, calibration_images_of_each_split, evaluation_images_of_each_split,
        analysis_config, labels_of_the_named_classes, report_progress)
    resampling_seconds = time.time() - resampling_started_at

    # 6: write
    rows = rows_of_the_additions_file(runs, values, existed, draws, class_names)
    write_csv_file(os.path.join(output_folder, "additions.csv"), ADDITIONS_FILE_COLUMNS, rows)
    write_json_file(os.path.join(output_folder, "effective_config.json"),
                    {"config": config, "settings_taken_from_the_six_experiments": analysis_config})
    write_json_file(os.path.join(output_folder, "environment.json"), collect_environment())
    with open(os.path.join(output_folder, "pip_freeze.txt"), "w") as freeze_file:
        freeze_file.write(pip_freeze_text())

    record = {
        "finished_at_utc": utc_now_text(),
        "git_commit": git_commit,
        "smoke_test": analysis_config["smoke_test"],
        "six_experiments": {
            "folder": os.path.abspath(six_experiments_folder),
            "git_commit": analysis_record["git_commit"],
            "finished_at_utc": analysis_record["finished_at_utc"],
            "analysis_record_sha256": sha256_of_file(os.path.join(six_experiments_folder, "analysis_record.json")),
            "report_sha256": hashlib.sha256(report_of_the_six_experiments).hexdigest(),
        },
        "checked_against_the_six_experiments": [
            "the models are the same, and every prediction file has the SHA-256 in the analysis record",
            "the numbers of images, of women and of images of each class analysed are those in the analysis record",
            "the split file written here has the SHA-256 of the split file in the analysis record",
        ],
        "partition": analysis_config["partition"],
        "class_names_in_the_order_of_the_labels": class_names,
        "class_between_the_two_others": config["class_between_the_two_others"],
        "class_not_to_miss": config["class_not_to_miss"],
        "class_that_needs_no_review": config["class_that_needs_no_review"],
        "models": about_each_model,
        "images_whose_box_was_cut_were_left_out": analysis_config["leave_out_images_whose_box_was_cut"],
        "as_analysed": counts_as_analysed,
        "number_of_splits": analysis_config["number_of_splits"],
        "split_file": "splits.csv",
        "split_file_sha256": split_file_sha256,
        "alpha": analysis_config["alpha"],
        "review_rule": "an image whose prediction set has exactly one class is accepted, with the predicted class as its "
                       "answer; every other image, one with an empty set included, is sent to review",
        "resampling": {
            "draws": analysis_config["number_of_resamplings_of_women"],
            "unit": "the woman, with the random numbers of the six experiments: draw d holds the same women in both",
            "interval": "2.5th and 97.5th percentiles of the draws",
            "analysis_seed": analysis_config["analysis_seed"],
        },
        "tests": "none: the additions are descriptive, and the two arms are not compared",
        "numbers_written": len(rows),
        "resampling_seconds": resampling_seconds,
        "total_seconds": time.time() - started_at,
    }
    write_json_file(os.path.join(output_folder, "additions_record.json"), record)
    report_of_the_additions = write_additions_report(output_folder)
    write_report_of_everything(output_folder, report_of_the_six_experiments, report_of_the_additions)
    print(f"Wrote {len(rows)} numbers to {output_folder}. The six experiments and the additions are in report_of_everything.txt.")
    print(f"Additions finished in {record['total_seconds']:.0f} s.")
    return record


def main():
    parser = argparse.ArgumentParser(description="The reviewers' additions to a finished analysis of the six experiments.")
    parser.add_argument("--config", required=True, help="path to an additions config, for example "
                                                       "configs/stage4_reviewer_additions_seed0.json")
    command_line = parser.parse_args()

    # No GPU is needed and none must be touched; see the same line in stage4/six_experiments.py.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    config = load_additions_config(command_line.config)
    git_commit = current_git_commit_of_clean_repo(REPO_ROOT)
    run_additions(config, git_commit)


if __name__ == "__main__":
    main()
