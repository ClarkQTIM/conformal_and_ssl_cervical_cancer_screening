"""
The classification measures of reviewer item 7, within each study (analysis plan, amendment 7).

Usage, from the repo root, with the dr_ssl_sl environment active:

    python stage4/by_study.py --config configs/stage4_by_study_seed0.json

It needs no GPU, and hides the GPUs from itself so that it cannot touch one.

THE GATE. This script sets predictions of `test2` next to the study each image comes from. Chris
approved that on 2026-11-27 (plan, amendment 7), after the overall results and the number of
`test2` images and women in each study had been seen, and before any result by study existed.

Why this file exists
--------------------
Reviewer item 7 asks for sensitivity, specificity and predictive values with uncertainty
estimates, "particularly for the Severe class and smaller subgroups". `stage4/reviewer_additions.py`
gives them for each class on all images. The reviewers do not say which subgroups they mean. The
study an image comes from (the column STUDY of the table) is a grouping that was fixed before any
model existed, and the only one among the columns this repo reads from the table. That is the
reading taken here.

The numbers are descriptive: each has an interval, nothing is tested, and neither the two arms
nor the studies are compared with each other.

What the script does, in order
------------------------------
1. Reads a FINISHED analysis of the six experiments (its settings and its record), and the
   prediction files that analysis read, with the same functions. It stops unless each file has
   the SHA-256 the analysis recorded and the same images are analysed.
2. Reads the table (the one `stage2/build_input_list.py` read), after checking its SHA-256, and
   finds each analysed image in it BY IMAGE NAME. The prediction files hold no study, which is why
   the table is needed. It stops unless the analysed images are exactly the table's images of the
   analysed partition, each with the same label and the same woman as in the prediction files.
3. Counts the images and the women of each study by class.
4. For each study and each model: counts the study's images by predicted and true class, and
   reads sensitivity, specificity and the two predictive values of each class off that table,
   with the function item 7 uses for all images (`stage4/set_table.py`). There is no split and no
   prediction set in this. Next to each share it counts, image by image, what the share rests on:
   its numerator, its denominator, and the number of women the images of the denominator are of.
   It stops if a share is not its numerator divided by its denominator.
5. Gives every share two intervals (see "The two intervals" below).
6. Writes, into the output folder named in the config:
     by_study.csv            every number of every model in every study, all digits
     counts_by_study.csv     images and women of each study, by class
     by_study_report.txt     the same as tables, for reading
     by_study_record.json    what was read (with hashes), what was checked, settings, timings
     effective_config.json, environment.json, pip_freeze.txt, run_start.json

Every file holds counts and shares only: no image, no woman. The script prints counts and
timings; it prints no number of the report.

The two intervals
-----------------
* WILSON'S SCORE INTERVAL at the 95 % level, with the number of WOMEN who have an image in the
  share's denominator as the sample size. This is the interval the plan reports for the numbers
  by study (amendment 7).
* THE INTERVAL OF THE REST OF THE ANALYSIS: the women OF THE STUDY are resampled (as many as the
  study has, with replacement), step 4 is repeated for every draw, and the 2.5th and 97.5th
  percentiles of the draws are taken. It is in the file so that the two can be compared.

Why not the resampling interval alone, as everywhere else in Stage 4: a study can have a dozen
women with an image of a class. For a share that rests on so few women the resampling interval
is too narrow, and where the share is exactly 0 or 1 it has no width at all, because every draw
gives the same value (a simulation on made-up groups is described in the plan, amendment 7).
Wilson's interval does not have that fault. Taking the women and not the images as its sample
size makes it about right where the images of a woman fare alike, and wider than needed where
they fare independently of each other. Where every woman has one image it is Wilson's interval
as it is usually computed.

How to read the numbers
-----------------------
* A predictive value depends on how common each class is among the images counted, and the class
  mix differs widely between the studies. A predictive value in one study is therefore not
  comparable with the one in another study, nor with the one on all images.
* Some studies have few images of a class. No number is left out for that reason: each is shown
  with its numerator, its denominator and the number of women behind it.
* The resampling here is not the resampling of the six experiments. There, all women are drawn
  together, so the number of women of a study would change from draw to draw. Here each study is
  resampled on its own and keeps its size.
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from statistics import NormalDist

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from common.environment_record import collect_environment, pip_freeze_text  # noqa: E402
from common.run_records import current_git_commit_of_clean_repo, sha256_of_file, write_json_file  # noqa: E402
from stage2.finetune import claim_empty_run_folder, utc_now_text  # noqa: E402
from stage2.input_table import read_fine_tuning_table  # noqa: E402
from stage4.report import NOT_THERE, heading, lay_out, read_csv_rows, rounded  # noqa: E402
from stage4.resampling import draw_weights_of_women, percentile_interval  # noqa: E402
from stage4.reviewer_additions import (  # noqa: E402
    check_the_prediction_files_are_those_of_the_analysis,
    read_finished_analysis,
)
from stage4.set_table import (  # noqa: E402
    AXES_OF_EACH_CONFUSION_STATISTIC,
    confusion_table,
    names_of_the_numbers,
    numbers_in_one_row,
    statistics_of_confusion_tables,
)
from stage4.six_experiments import (  # noqa: E402
    check_models_belong_together,
    configured_runs,
    count_images_and_women,
    lay_models_side_by_side,
    position_of_the_woman_of_each_image,
    predicted_classes,
    read_predictions_of_one_model,
    text_of,
    write_csv_file,
)
from stage4.splits import stratum_of_each_woman  # noqa: E402

CONFIG_KEYS = ["six_experiments_folder", "table_csv", "table_sha256", "output_folder"]

# The random numbers of this script are kept apart from those of the splits (purpose 1) and of the
# resampling of all women (purpose 2) in stage4/splits.py.
PURPOSE_RESAMPLING_WITHIN_A_STUDY = 3

# The level of Wilson's interval. The resampling interval is the 2.5th to the 97.5th percentile
# (`stage4/resampling.py`), which is the same level.
LEVEL_OF_THE_INTERVALS = 0.95

# The one number of item 7 that is a count and not a share. It has no numerator, no denominator
# and no Wilson interval.
THE_COUNT = "count_by_predicted_and_true"

BY_STUDY_FILE_COLUMNS = [
    "study", "images_of_the_study", "women_of_the_study", "architecture", "arm", "run_name",
    "statistic", "predicted_class", "true_class",
    "value", "images_in_the_numerator", "images_in_the_denominator", "women_in_the_denominator",
    "wilson_interval_low", "wilson_interval_high",
    "resampling_interval_low", "resampling_interval_high", "draws_in_which_it_existed",
]
# The four measures the report shows for a class, with the heading of each column.
MEASURES_IN_THE_REPORT = [
    ("sensitivity", "sensitivity"),
    ("specificity", "specificity"),
    ("positive_predictive_value", "positive predictive value"),
    ("negative_predictive_value", "negative predictive value"),
]


# --------------------------------------------------------------------------- the settings

def load_by_study_config(config_path):
    """Read a by-study config file and stop if anything about it is not as expected. There are no defaults."""
    with open(config_path) as config_file:
        config = json.load(config_file)
    missing_keys = sorted(set(CONFIG_KEYS) - set(config.keys()))
    extra_keys = sorted(set(config.keys()) - set(CONFIG_KEYS))
    if len(missing_keys) > 0 or len(extra_keys) > 0:
        raise ValueError(f"by-study config: missing keys {missing_keys}, unexpected keys {extra_keys}")
    return config


# --------------------------------------------------------------------------- the study of each image

def image_names_in_the_order_of_the_analysis(rows_of_each_model, images):
    """The names of the analysed images, in the order in which `lay_models_side_by_side` laid them out.

    That function puts the images in the order of their sorted names and does not return the
    names. They are formed here again and checked against what it returned: an image's label and
    woman must be the ones at its position.
    """
    rows_of_the_first_model = next(iter(rows_of_each_model.values()))
    image_names = sorted(rows_of_the_first_model.keys())
    if len(image_names) != len(images["labels"]):
        raise ValueError("the image names and the images laid side by side differ in number")
    for position, image_name in enumerate(image_names):
        row = rows_of_the_first_model[image_name]
        if row["label"] != images["labels"][position] or row["woman"] != images["women"][position]:
            raise ValueError("the image names are not in the order of the images laid side by side")
    return image_names


def study_of_each_image(image_names, labels, women, table_rows, partition):
    """The study of every analysed image, looked up in the table by image name. Stops unless the two agree.

    table_rows: what `read_fine_tuning_table` returns (it has already checked that no image name
    is there twice). The analysed images must be exactly the table's images of the partition, each
    with the same label and the same woman. The messages give counts only.
    """
    table_row_of = {row["image_name"]: row for row in table_rows if row["partition"] == partition}
    not_in_the_table = sum(1 for image_name in image_names if image_name not in table_row_of)
    if not_in_the_table > 0:
        raise ValueError(f"{not_in_the_table} of the {len(image_names)} analysed images are not in the table "
                         f"as images of the partition {partition}")
    if len(table_row_of) != len(image_names):
        raise ValueError(f"the table has {len(table_row_of)} images of the partition {partition}, and "
                         f"{len(image_names)} were analysed: not every image of the partition was analysed")
    another_label = sum(1 for image_name, label in zip(image_names, labels) if table_row_of[image_name]["label"] != label)
    another_woman = sum(1 for image_name, woman in zip(image_names, women) if table_row_of[image_name]["woman"] != woman)
    if another_label > 0 or another_woman > 0:
        raise ValueError(f"the table and the prediction files disagree: {another_label} images have another label "
                         f"and {another_woman} another woman")
    studies = [table_row_of[image_name]["study"] for image_name in image_names]
    studies_of_woman = {}
    for woman, study in zip(women, studies):
        studies_of_woman.setdefault(woman, set()).add(study)
    women_in_two_studies = sum(1 for studies_of_one in studies_of_woman.values() if len(studies_of_one) > 1)
    if women_in_two_studies > 0:
        raise ValueError(f"{women_in_two_studies} women have images in more than one study")
    return studies


def counts_of_each_study(studies, labels, women, class_names):
    """For each study, in alphabetical order: its images and its women, in all and by class.

    A woman is counted under the most severe label among her images, as the splits do
    (`stage4/splits.py`). Returns a list of rows for counts_by_study.csv.
    """
    rows = []
    for study in sorted(set(studies)):
        in_study = np.array([one == study for one in studies], dtype=bool)
        labels_of_study = labels[in_study]
        women_of_study = [woman for woman, kept in zip(women, in_study) if kept]
        most_severe_label = stratum_of_each_woman(women_of_study, labels_of_study)
        row = {"study": study, "images": int(in_study.sum()), "women": len(most_severe_label)}
        for label, class_name in enumerate(class_names):
            row[f"images_truly_{class_name}"] = int((labels_of_study == label).sum())
        for label, class_name in enumerate(class_names):
            row[f"women_whose_most_severe_label_is_{class_name}"] = sum(
                1 for stratum in most_severe_label.values() if stratum == label)
        rows.append(row)
    return rows


def columns_of_the_counts_file(class_names):
    return (["study", "images", "women"]
            + [f"images_truly_{class_name}" for class_name in class_names]
            + [f"women_whose_most_severe_label_is_{class_name}" for class_name in class_names])


# --------------------------------------------------------------------------- the shares of one study

def numbers_of_one_study(predicted, labels, image_weights, number_of_classes):
    """Every number of item 7 for the images given, each image counting as often as `image_weights` says. One row."""
    table = confusion_table(predicted, labels, image_weights, number_of_classes)
    return numbers_in_one_row(AXES_OF_EACH_CONFUSION_STATISTIC, statistics_of_confusion_tables(table))


def what_each_share_rests_on(predicted, labels, women, number_of_classes):
    """For every share of item 7, counted image by image: its numerator, its denominator, and the women behind it.

    With c a class told from the two others together:

                                     the denominator                 the numerator: of those,
      sensitivity[c]                 the images truly c              the ones predicted c
      specificity[c]                 the images truly not c          the ones not predicted c
      positive_predictive_value[c]   the images predicted c          the ones truly c
      negative_predictive_value[c]   the images not predicted c      the ones truly not c
      accuracy                       all images                      the ones predicted correctly

    This is written apart from `statistics_of_confusion_tables`, which gives the shares themselves,
    so that one can be held against the other (`check_a_share_is_its_counts`).

    Returns a dictionary with the key (statistic, label of the class; None for the accuracy). Each
    entry holds images_in_the_numerator, images_in_the_denominator and women_in_the_denominator:
    the number of women with at least one image in the denominator.
    """
    predicted, labels = np.asarray(predicted), np.asarray(labels)
    every_image = np.ones(len(labels), dtype=bool)
    denominator_and_numerator = {("accuracy", None): (every_image, predicted == labels)}
    for class_label in range(number_of_classes):
        truly, predicted_as = labels == class_label, predicted == class_label
        denominator_and_numerator[("sensitivity", class_label)] = (truly, predicted_as)
        denominator_and_numerator[("specificity", class_label)] = (~truly, ~predicted_as)
        denominator_and_numerator[("positive_predictive_value", class_label)] = (predicted_as, truly)
        denominator_and_numerator[("negative_predictive_value", class_label)] = (~predicted_as, ~truly)
    counts = {}
    for name, (in_the_denominator, counts_if_in_it) in denominator_and_numerator.items():
        counts[name] = {
            "images_in_the_numerator": int((in_the_denominator & counts_if_in_it).sum()),
            "images_in_the_denominator": int(in_the_denominator.sum()),
            "women_in_the_denominator": len({woman for woman, is_in in zip(women, in_the_denominator) if is_in}),
        }
    return counts


def check_a_share_is_its_counts(share, counts, what):
    """Stop unless a share read off the table of predicted by true class is its numerator over its denominator."""
    if counts["images_in_the_denominator"] == 0:
        they_agree = math.isnan(share)
    else:
        they_agree = abs(share - counts["images_in_the_numerator"] / counts["images_in_the_denominator"]) < 1e-12
    if not they_agree:
        raise ValueError(f"{what}: the share read off the table and the share of the images counted one by one differ")


def wilson_interval(share, sample_size, level):
    """Wilson's score interval for a share that rests on `sample_size` independent units. Returns (low, high).

    It holds every true share p from which the observed share is no further than z standard
    errors, with the standard error that p itself would give:

        |share - p|  <=  z * sqrt(p * (1 - p) / sample_size)          z = 1.96 for the 95 % level

    Its two ends are the two p for which this holds with equality. Unlike the percentile interval
    of a resampling it has a width where the share is 0 or 1: a share of 1 on 13 units gets the
    interval 0.77 to 1, where every resampling would give 1.

    `sample_size` need not be the number of images the share was counted on: this script passes
    the number of WOMEN those images are of (see "The two intervals" in the module's docstring).
    A share that does not exist has no interval: (nan, nan).
    """
    if math.isnan(share):
        return float("nan"), float("nan")
    if sample_size <= 0:
        raise ValueError("a share that exists rests on at least one unit")
    z = NormalDist().inv_cdf(1 - (1 - level) / 2)
    shrink = 1 + z * z / sample_size
    centre = (share + z * z / (2 * sample_size)) / shrink
    half_width = z * math.sqrt(share * (1 - share) / sample_size + z * z / (4 * sample_size * sample_size)) / shrink
    # For a share of 0 the lower end is 0, and for a share of 1 the upper end is 1. Said outright, so
    # that a rounding error in the last digit cannot put an end outside 0 to 1.
    low = 0.0 if share == 0 else centre - half_width
    high = 1.0 if share == 1 else centre + half_width
    return low, high


# --------------------------------------------------------------------------- the resampling of one study's women

def random_numbers_for_a_study(analysis_seed, study):
    """A stream of random numbers of its own for the resampling of one study's women.

    It is made from the analysis seed, the purpose and the letters of the study's name, so a
    study's draws do not depend on which other studies there are.
    """
    return np.random.default_rng([analysis_seed, PURPOSE_RESAMPLING_WITHIN_A_STUDY] + list(study.encode("utf-8")))


def numbers_and_draws_of_one_study(predicted_of_each_model, labels, women, random_generator, number_of_draws, number_of_classes):
    """The reported numbers of one study and the same numbers for every resampling of its women.

    predicted_of_each_model: for each run name, the predicted class of each image OF THE STUDY.
    labels, women: of the same images.

    In a draw, as many women as the study has are drawn with replacement, and every image of a
    woman counts as often as she was drawn. Every model sees the same draws.

    Returns two dictionaries with the run name as key: `values` (one row of numbers, in the order
    of `names_of_the_numbers(AXES_OF_EACH_CONFUSION_STATISTIC, ...)`) and `draws` (draws x numbers).
    """
    every_image_once = np.ones(len(labels), dtype=np.int64)
    values = {run_name: numbers_of_one_study(predicted, labels, every_image_once, number_of_classes)
              for run_name, predicted in predicted_of_each_model.items()}
    draws = {run_name: np.full((number_of_draws, len(row)), np.nan) for run_name, row in values.items()}
    number_of_women, woman_of_each_image = position_of_the_woman_of_each_image(women)
    for draw_number in range(number_of_draws):
        weights_of_women = draw_weights_of_women(number_of_women, random_generator)
        image_weights = weights_of_women[woman_of_each_image]          # every image of a woman counts as often as she was drawn
        for run_name, predicted in predicted_of_each_model.items():
            draws[run_name][draw_number] = numbers_of_one_study(predicted, labels, image_weights, number_of_classes)
    return values, draws


# --------------------------------------------------------------------------- writing the numbers

def rows_of_the_by_study_file(study, counts_of_the_study, runs, values, draws, what_the_shares_rest_on, class_names):
    """One row for every number of every model in one study.

    values, draws: what `numbers_and_draws_of_one_study` returns.
    what_the_shares_rest_on: for each run name, what `what_each_share_rests_on` returns.

    A share gets its numerator, its denominator, the women of its denominator and both intervals.
    The count of images by predicted and true class gets its resampling interval only.
    """
    rows = []
    names = names_of_the_numbers(AXES_OF_EACH_CONFUSION_STATISTIC, len(class_names))
    for run in runs:
        run_name = run["run_name"]
        for position, (statistic, predicted, true, _set_code) in enumerate(names):
            value = float(values[run_name][position])
            values_of_the_draws = draws[run_name][:, position]
            resampling_low, resampling_high = percentile_interval(values_of_the_draws)
            row = {
                "study": study,
                "images_of_the_study": counts_of_the_study["images"],
                "women_of_the_study": counts_of_the_study["women"],
                "architecture": run["architecture"],
                "arm": run["arm"],
                "run_name": run_name,
                "statistic": statistic,
                "predicted_class": "" if predicted is None else class_names[predicted],
                "true_class": "" if true is None else class_names[true],
                "value": text_of(value),
                "resampling_interval_low": text_of(resampling_low),
                "resampling_interval_high": text_of(resampling_high),
                "draws_in_which_it_existed": int((~np.isnan(values_of_the_draws)).sum()),
            }
            if statistic == THE_COUNT:
                for column in ["images_in_the_numerator", "images_in_the_denominator", "women_in_the_denominator",
                               "wilson_interval_low", "wilson_interval_high"]:
                    row[column] = ""
            else:
                counts = what_the_shares_rest_on[run_name][(statistic, true)]
                check_a_share_is_its_counts(value, counts, f"{study}, {run_name}, {statistic}, {row['true_class']}")
                wilson_low, wilson_high = wilson_interval(value, counts["women_in_the_denominator"], LEVEL_OF_THE_INTERVALS)
                row.update(counts)
                row["wilson_interval_low"] = text_of(wilson_low)
                row["wilson_interval_high"] = text_of(wilson_high)
            rows.append(row)
    return rows


# --------------------------------------------------------------------------- the report
#
# This part computes nothing: it looks numbers up in the two files just written and rounds them.

def cell_of_a_share(row, with_its_counts):
    """For example "12/14 = 0.857 [0.601, 0.960]": numerator/denominator, the share, Wilson's interval. "-" if there is no share."""
    share = rounded(row["value"], 3)
    if share == NOT_THERE:
        return NOT_THERE
    interval = f"[{rounded(row['wilson_interval_low'], 3)}, {rounded(row['wilson_interval_high'], 3)}]"
    if with_its_counts:
        return f"{row['images_in_the_numerator']}/{row['images_in_the_denominator']} = {share} {interval}"
    return f"{share} {interval}"


def write_by_study_report(output_folder):
    """Write by_study_report.txt from by_study.csv, counts_by_study.csv and the record. Returns its text."""
    with open(os.path.join(output_folder, "by_study_record.json")) as record_file:
        record = json.load(record_file)
    class_names = record["class_names_in_the_order_of_the_labels"]
    counts = read_csv_rows(os.path.join(output_folder, "counts_by_study.csv"))
    numbers = read_csv_rows(os.path.join(output_folder, "by_study.csv"))
    share_named = {(row["run_name"], row["study"], row["statistic"], row["true_class"]): row
                   for row in numbers if row["statistic"] != THE_COUNT}

    lines = [
        "THE CLASSIFICATION MEASURES OF REVIEWER ITEM 7, WITHIN EACH STUDY (analysis plan, amendment 7)",
        "",
        f"Code at commit {record['git_commit']}, finished {record['finished_at_utc']}.",
        f"Added to the analysis of the six experiments in {record['six_experiments']['folder']}",
        f"(code at commit {record['six_experiments']['git_commit']}).",
        f"Partition {record['partition']}: {record['as_analysed']['images']} images of {record['as_analysed']['women']} women.",
        "",
        "Each class is told from the two others together, from the predicted class (the largest mean probability).",
        "No split and no prediction set is involved. Nothing is tested and nothing is compared.",
        "",
        "A share is shown as  numerator/denominator = share [interval].  The numerator and the denominator are images.",
        "The interval is Wilson's score interval at the 95 % level, with the number of women who have an image in the",
        "denominator as its sample size. by_study.csv has that number of women and, for comparison, the interval from",
        f"{record['resampling']['draws']} resamplings of the study's women. That interval is too narrow where a share rests on few women,",
        "and has no width where the share is 0 or 1 (stage4/by_study.py, \"The two intervals\").",
        "A predictive value depends on the class mix of the study, which differs widely between the studies.",
        f'"{NOT_THERE}": the number does not exist (no image of the class, or none predicted as it).',
    ]
    lines += heading("The images and the women of each study")
    headers = (["study", "images", "women"] + [f"images truly {name}" for name in class_names]
               + [f"women, most severe label {name}" for name in class_names])
    lines += lay_out(headers, [[row[column] for column in columns_of_the_counts_file(class_names)] for row in counts])

    for class_name in class_names:
        lines += heading(f"{class_name} against the two other classes")
        for model in record["models"]:
            lines += ["", f"  {model['architecture']}, {model['arm']} ({model['run_name']})"]
            table = []
            for row_of_counts in counts:
                study = row_of_counts["study"]
                table.append([study] + [cell_of_a_share(share_named[(model["run_name"], study, statistic, class_name)], True)
                                        for statistic, _heading in MEASURES_IN_THE_REPORT])
            lines += lay_out(["study"] + [name for _statistic, name in MEASURES_IN_THE_REPORT], table)

    lines += heading("Accuracy over the three classes (the denominator is every image of the study)")
    table = []
    for model in record["models"]:
        table.append([f"{model['architecture']}, {model['arm']}"]
                     + [cell_of_a_share(share_named[(model["run_name"], row["study"], "accuracy", "")], False) for row in counts])
    lines += lay_out(["model"] + [row["study"] for row in counts], table)

    text = "\n".join(lines) + "\n"
    with open(os.path.join(output_folder, "by_study_report.txt"), "w") as report_file:
        report_file.write(text)
    return text


# --------------------------------------------------------------------------- the whole run

def run_by_study(config, git_commit):
    """Do everything the module's docstring lists, and write the output folder. Returns the record."""
    started_at = time.time()
    six_experiments_folder = config["six_experiments_folder"]
    analysis_config, analysis_record, _report = read_finished_analysis(six_experiments_folder)
    if analysis_config["leave_out_images_whose_box_was_cut"]:
        raise ValueError("this script is written for an analysis of all images; the analysis it was pointed at "
                         "leaves out the images whose box was cut")
    class_names = analysis_config["class_names"]
    number_of_classes = len(class_names)
    partition = analysis_config["partition"]
    runs = configured_runs(analysis_config)

    # 1: read what the analysis read, by its own functions, and check that it is the same
    rows_of_each_model, about_each_model = {}, []
    for run in runs:
        prediction_folder = os.path.join(analysis_config["predictions_folder"], run["run_name"])
        rows_of_each_model[run["run_name"]], about_the_model = read_predictions_of_one_model(
            prediction_folder, run, partition, number_of_classes, analysis_config["monte_carlo_passes"],
            analysis_config["smoke_test"])
        about_each_model.append(about_the_model)
    check_models_belong_together(analysis_config, about_each_model)
    check_the_prediction_files_are_those_of_the_analysis(about_each_model, analysis_record)
    images = lay_models_side_by_side(rows_of_each_model)
    counts_as_analysed = count_images_and_women(images, class_names)
    if counts_as_analysed != analysis_record["as_analysed"]:
        raise ValueError("the images analysed here are not those of the six experiments: the numbers of images, "
                         "of women or of images of a class differ from the analysis record")
    labels, women = images["labels"], images["women"]
    image_names = image_names_in_the_order_of_the_analysis(rows_of_each_model, images)

    # 2: the study of each image, from the table, by image name
    table_sha256 = sha256_of_file(config["table_csv"])
    if table_sha256 != config["table_sha256"]:
        raise ValueError(f"{config['table_csv']} is not the expected table: its SHA-256 is not the one in the config")
    table_rows = read_fine_tuning_table(config["table_csv"], number_of_classes)
    studies = study_of_each_image(image_names, labels, women, table_rows, partition)

    output_folder = config["output_folder"]
    claim_empty_run_folder(output_folder, git_commit)
    print(f"Read the predictions of {len(runs)} models: partition {partition}, {counts_as_analysed['images']} images "
          f"of {counts_as_analysed['women']} women, in {len(set(studies))} studies.", flush=True)
    print("The prediction files and the images are those of the six experiments, and the images are those of the table, "
          "each with the same label and the same woman.", flush=True)

    # 3: the counts
    counts = counts_of_each_study(studies, labels, women, class_names)
    if sum(row["images"] for row in counts) != counts_as_analysed["images"] or \
            sum(row["women"] for row in counts) != counts_as_analysed["women"]:
        raise ValueError("the images or the women of the studies do not add up to those analysed")
    write_csv_file(os.path.join(output_folder, "counts_by_study.csv"), columns_of_the_counts_file(class_names), counts)

    # 4 and 5: every number of every model in every study, what each share rests on, and the two intervals
    predicted_of_each_model = {}
    images_with_a_tie = {}
    for run in runs:
        predicted_of_each_model[run["run_name"]], images_with_a_tie[run["run_name"]] = predicted_classes(
            images["probabilities"][run["run_name"]])
    number_of_draws = analysis_config["number_of_resamplings_of_women"]
    rows = []
    resampling_started_at = time.time()
    for study_number, counts_of_the_study in enumerate(counts, start=1):       # one row of counts for each study
        study = counts_of_the_study["study"]
        in_study = np.array([one == study for one in studies], dtype=bool)
        labels_of_study = labels[in_study]
        women_of_study = [woman for woman, kept in zip(women, in_study) if kept]
        predicted_in_study = {run_name: predicted[in_study] for run_name, predicted in predicted_of_each_model.items()}
        values, draws = numbers_and_draws_of_one_study(
            predicted_in_study, labels_of_study, women_of_study,
            random_numbers_for_a_study(analysis_config["analysis_seed"], study), number_of_draws, number_of_classes)
        what_the_shares_rest_on = {
            run_name: what_each_share_rests_on(predicted, labels_of_study, women_of_study, number_of_classes)
            for run_name, predicted in predicted_in_study.items()}
        rows += rows_of_the_by_study_file(study, counts_of_the_study, runs, values, draws, what_the_shares_rest_on, class_names)
        print(f"  study {study_number} of {len(counts)} done after {time.time() - resampling_started_at:.0f} s", flush=True)
    resampling_seconds = time.time() - resampling_started_at

    # 6: write
    write_csv_file(os.path.join(output_folder, "by_study.csv"), BY_STUDY_FILE_COLUMNS, rows)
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
        },
        "table": {"file": os.path.abspath(config["table_csv"]), "sha256": table_sha256},
        "checked": [
            "the models are those of the six experiments, and every prediction file has the SHA-256 in the analysis record",
            "the numbers of images, of women and of images of each class analysed are those in the analysis record",
            "the table has the SHA-256 in the config",
            "the analysed images are exactly the table's images of the analysed partition, found by name, "
            "each with the label and the woman of the prediction files",
            "no woman has images in more than one study",
            "the images and the women of the studies add up to those analysed",
            "every share is its numerator over its denominator, the images counted one by one",
        ],
        "partition": partition,
        "class_names_in_the_order_of_the_labels": class_names,
        "studies": [row["study"] for row in counts],
        "models": about_each_model,
        "images_with_two_equally_probable_classes": images_with_a_tie,
        "as_analysed": counts_as_analysed,
        "wilson_interval": {
            "level": LEVEL_OF_THE_INTERVALS,
            "sample_size": "the number of women with at least one image in the share's denominator",
        },
        "resampling": {
            "draws": number_of_draws,
            "unit": "the woman, within her study: each study's women are drawn on their own, as many as the study has",
            "random_numbers": "one stream for each study, from the analysis seed, the purpose "
                              f"{PURPOSE_RESAMPLING_WITHIN_A_STUDY} and the letters of the study's name",
            "interval": "2.5th and 97.5th percentiles of the draws",
            "analysis_seed": analysis_config["analysis_seed"],
        },
        "tests": "none: the numbers are descriptive; neither the two arms nor the studies are compared",
        "numbers_written": len(rows),
        "resampling_seconds": resampling_seconds,
        "total_seconds": time.time() - started_at,
    }
    write_json_file(os.path.join(output_folder, "by_study_record.json"), record)
    write_by_study_report(output_folder)
    print(f"Wrote {len(rows)} numbers to {output_folder}. They are laid out for reading in by_study_report.txt.")
    print(f"By study finished in {record['total_seconds']:.0f} s.")
    return record


def main():
    parser = argparse.ArgumentParser(description="The classification measures of reviewer item 7, within each study.")
    parser.add_argument("--config", required=True, help="path to a by-study config, for example configs/stage4_by_study_seed0.json")
    command_line = parser.parse_args()

    # No GPU is needed and none must be touched; see the same line in stage4/six_experiments.py.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    config = load_by_study_config(command_line.config)
    git_commit = current_git_commit_of_clean_repo(REPO_ROOT)
    run_by_study(config, git_commit)


if __name__ == "__main__":
    main()
