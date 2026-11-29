"""
Coverage and mean set length within each study (analysis plan, amendment 8).

Usage, from the repo root, with the dr_ssl_sl environment active:

    python stage4/sets_by_study.py --config configs/stage4_sets_by_study_seed0.json

It needs no GPU, and hides the GPUs from itself so that it cannot touch one.

THE GATE. This script sets the prediction sets of `test2` next to the study each image comes
from. Chris approved that on 2026-11-29 (plan, amendment 8), after the classification measures by
study had been seen (amendment 7) and before any coverage or set length by study existed.

Why this file exists
--------------------
`stage4/by_study.py` showed that the images a model predicts as Normal are almost all of one
study. The paper's statements about set length are made by predicted class, and the 0.90 that
conformal prediction promises holds over all of `test2`, not within a study. So the question is a
fair one: how often are the images of each study covered, and how long are their sets?

A study's coverage is an average of the coverages of its classes, weighted by the study's class
mix, and the mix differs widely between the studies. A study of mostly Normal images is covered
about as often as Normal images are. To see what a study adds beyond its mix, each of the two
numbers is set next to the number the mix alone would give ("Expected from the class mix" below).

The numbers are descriptive: each has an interval, nothing is tested, and neither the two arms
nor the studies are compared with each other. Only the paper's conformal version (one q_hat for
all classes) is computed, and nothing is computed by true class within a study, because one study
has 7 women whose most severe label is Normal (amendment 8, point 3).

What the script does, in order
------------------------------
1. Reads a FINISHED analysis of the six experiments (its settings and its record), and the
   prediction files that analysis read, with the same functions. It stops unless each file has
   the SHA-256 the analysis recorded and the same images are analysed.
2. Reads the table (the one `stage2/build_input_list.py` read), after checking its SHA-256, and
   finds the study of each analysed image in it BY IMAGE NAME, with the functions of
   `stage4/by_study.py`. It stops unless the analysed images are exactly the table's images of
   the analysed partition, each with the same label and the same woman as in the prediction files.
3. Draws the splits with the same function from the same seed as the analysis, writes them, and
   stops unless the file is, byte for byte, the split file the analysis wrote.
4. For each model and each split: calibrates on the calibration images of ALL studies and builds
   the prediction set of every evaluation image, with the functions the six experiments and the
   reviewers' additions use (`stage4/conformal.py`). So q_hat and the sets are theirs. Then it
   counts the evaluation images by STUDY, true class and set. Every number is read off that table
   within the split and averaged over the splits in which it exists.
5. Resamples the women with the random numbers of the six experiments and repeats step 4 for
   every draw, q_hat included. The 2.5th and 97.5th percentiles of the draws are each number's
   interval. For the coverage of a study it also gives Wilson's interval ("The intervals" below).
6. Writes, into the output folder named in the config:
     sets_by_study.csv            every number of every model in every study, all digits
     counts_by_study.csv          images and women of each study, and how many of them evaluate in a split
     sets_by_study_report.txt     the same as tables, for reading
     sets_by_study_record.json    what was read (with hashes), what was checked, settings, timings
     effective_config.json, environment.json, pip_freeze.txt, run_start.json
     splits.csv                   which woman calibrates in which split. IT NAMES WOMEN AND STAYS ON THE SERVER.

Everything except splits.csv holds counts, means and shares only: no image, no woman. The script
prints counts and timings; it prints no number of the report.

Expected from the class mix
---------------------------
Within a split, for one study:

    expected coverage      the sum, over the three true classes, of
                               the share of the study's evaluation images that are of the class
                             x the coverage of that class over ALL evaluation images of the split

    expected set length    the same sum with the mean set length of each true class over all
                           evaluation images whose set is not empty, and with the shares taken
                           among the study's images whose set is not empty

The observed number minus the expected one is taken within the split and then averaged over the
splits. A difference near zero says that the study's number is what its class mix gives.

Two things to know when reading a difference:
* "All evaluation images" include the study's own. One study holds most of the truly Normal
  images, so for that study the difference is pulled towards zero.
* In every split the differences of the studies, each multiplied by the study's number of
  images, add up to exactly zero (the script checks this). A difference says how a study stands
  to the others of this test set, not to a standard from outside it.

The intervals
-------------
* THE RESAMPLING INTERVAL of the rest of Stage 4 (plan, section 9.5), for every number: all women
  are drawn with replacement, step 4 is repeated, and the 2.5th and 97.5th percentiles of the
  draws are taken. Draw d holds the same women as draw d of the six experiments. In a draw the
  number of women of a study is not fixed, as it would not be in a new sample.
* WILSON'S SCORE INTERVAL at the 95 % level, for the coverage of a study only, with the number of
  the study's women as its sample size (the women who are in the evaluation part of at least one
  split). It takes the prediction sets as given: it knows nothing of the uncertainty of q_hat.

Both have a known weakness here. The resampling interval is too narrow where a share near 1 rests
on few women (plan, amendment 7), and a resampled coverage lies slightly low (amendment 5).
Wilson's interval leaves q_hat out. Which of the two a table of the paper shows is decided in the
plan (amendment 8, point 6); this file gives both.
"""

import argparse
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
from stage2.input_table import read_fine_tuning_table  # noqa: E402
from stage4.by_study import (  # noqa: E402
    LEVEL_OF_THE_INTERVALS,
    columns_of_the_counts_file,
    counts_of_each_study,
    image_names_in_the_order_of_the_analysis,
    study_of_each_image,
    wilson_interval,
)
from stage4.conformal import (  # noqa: E402
    MARGINAL,
    prediction_sets,
    scores_of_every_class,
    scores_of_the_true_class,
    thresholds_of_every_class,
)
from stage4.count_table import average_over_splits, divide_where_possible  # noqa: E402
from stage4.report import NOT_THERE, heading, lay_out, read_csv_rows, rounded  # noqa: E402
from stage4.resampling import draw_weights_of_women, percentile_interval  # noqa: E402
from stage4.reviewer_additions import (  # noqa: E402
    check_the_prediction_files_are_those_of_the_analysis,
    read_finished_analysis,
)
from stage4.set_table import code_of_each_set, length_of_every_set, which_sets_hold_which_class  # noqa: E402
from stage4.six_experiments import (  # noqa: E402
    check_models_belong_together,
    configured_runs,
    count_images_and_women,
    lay_models_side_by_side,
    position_of_the_woman_of_each_image,
    prepare_splits,
    print_progress,
    read_predictions_of_one_model,
    text_of,
    write_csv_file,
)
from stage4.splits import PURPOSE_RESAMPLING_OF_WOMEN, random_numbers_for, write_splits  # noqa: E402

CONFIG_KEYS = ["six_experiments_folder", "table_csv", "table_sha256", "output_folder"]

# The paper's conformal version, one q_hat for all classes, and no other (plan, amendment 8, point 3).
THE_VERSION = MARGINAL

# What the rows for all studies together carry in the place of a study's name.
ALL_STUDIES = "(all studies)"

# The numbers of one study, in the order they are stored. Each is defined in `statistics_of_tables_by_study`.
STATISTICS_OF_A_STUDY = [
    "evaluation_images",
    "evaluation_images_with_an_empty_set",
    "coverage",
    "coverage_expected_from_the_class_mix",
    "coverage_minus_expected",
    "mean_length_of_nonempty_sets",
    "mean_length_expected_from_the_class_mix",
    "mean_length_minus_expected",
]
# The numbers of all studies together: one number each, and one number for each true class.
STATISTICS_OF_ALL_STUDIES = [
    "evaluation_images",
    "evaluation_images_with_an_empty_set",
    "coverage",
    "mean_length_of_nonempty_sets",
]
STATISTICS_OF_ALL_STUDIES_BY_TRUE_CLASS = ["coverage_by_true", "mean_length_of_nonempty_sets_by_true"]

SETS_BY_STUDY_FILE_COLUMNS = [
    "study", "images_of_the_study", "women_of_the_study", "architecture", "arm", "run_name",
    "statistic", "true_class",
    "value", "resampling_interval_low", "resampling_interval_high",
    "women_behind_the_wilson_interval", "wilson_interval_low", "wilson_interval_high",
    "splits_in_which_it_existed", "draws_in_which_it_existed",
]
COLUMNS_ABOUT_THE_EVALUATION_PART = [
    "women_in_the_evaluation_part_of_some_split",
    "evaluation_images_in_a_split_mean", "evaluation_images_in_a_split_smallest", "evaluation_images_in_a_split_largest",
    "evaluation_women_in_a_split_mean", "evaluation_women_in_a_split_smallest", "evaluation_women_in_a_split_largest",
]


# --------------------------------------------------------------------------- the settings

def load_sets_by_study_config(config_path):
    """Read a config file of this script and stop if anything about it is not as expected. There are no defaults."""
    with open(config_path) as config_file:
        config = json.load(config_file)
    missing_keys = sorted(set(CONFIG_KEYS) - set(config.keys()))
    extra_keys = sorted(set(config.keys()) - set(CONFIG_KEYS))
    if len(missing_keys) > 0 or len(extra_keys) > 0:
        raise ValueError(f"sets-by-study config: missing keys {missing_keys}, unexpected keys {extra_keys}")
    return config


# --------------------------------------------------------------------------- the table of one split, by study

def table_by_study(study_numbers, labels, set_codes, weights, number_of_studies, number_of_classes):
    """Count images by study, true class and set.

    study_numbers: for each image, the number of its study (0, 1, ... in the alphabetical order of the studies).
    set_codes: for each image, the code of its prediction set (`stage4/set_table.py` says how a set is coded).

    Returns an array of shape studies x classes x (2 to the power classes):
    table[s, t, c] is the (weighted) number of images of study s that are truly class t and whose set has code c.
    """
    number_of_sets = 2 ** number_of_classes
    cell_of_each_image = (np.asarray(study_numbers) * number_of_classes + np.asarray(labels)) * number_of_sets + np.asarray(set_codes)
    counts = np.bincount(cell_of_each_image, weights=weights, minlength=number_of_studies * number_of_classes * number_of_sets)
    return counts.reshape(number_of_studies, number_of_classes, number_of_sets).astype(np.float64)


def tables_by_study_of_every_split(scores, labels, study_numbers, calibration_images_of_each_split, evaluation_images_of_each_split,
                                   image_weights, alpha, number_of_studies, number_of_classes):
    """For one model: calibrate and build the prediction sets in every split, and count each split's table by study.

    The calibration and the sets are those of `set_table.set_tables_of_every_split` for the paper's
    version: the same functions with the same arguments. The calibration images are those of all
    studies. Only what is counted differs: here the evaluation images are counted by study.

    Returns an array of shape splits x studies x classes x (2 to the power classes).
    """
    true_class_scores = scores_of_the_true_class(scores, labels)
    number_of_splits = len(calibration_images_of_each_split)
    tables = np.zeros((number_of_splits, number_of_studies, number_of_classes, 2 ** number_of_classes))
    for split_number in range(number_of_splits):
        calibration = calibration_images_of_each_split[split_number]
        evaluation = evaluation_images_of_each_split[split_number]
        thresholds = thresholds_of_every_class(
            true_class_scores[calibration], labels[calibration], alpha, THE_VERSION, number_of_classes,
            weights=image_weights[calibration])
        set_codes = code_of_each_set(prediction_sets(scores[evaluation], thresholds))
        tables[split_number] = table_by_study(
            study_numbers[evaluation], labels[evaluation], set_codes, image_weights[evaluation], number_of_studies, number_of_classes)
    return tables


# --------------------------------------------------------------------------- what is read off a table by study

def expected_from_the_class_mix(images_of_each_class, number_of_each_class):
    """The number a study would show if each of its classes showed the number that class shows in all studies together.

    images_of_each_class: shape ... x studies x classes: the images of each study by true class.
    number_of_each_class: shape ... x classes: a number of each true class (its coverage, for example).

    Returns shape ... x studies: for each study, the sum over the classes of
        (the share of the study's images that are of the class) x (the number of the class).
    A class the study has no image of adds nothing, whether or not that class's number exists.
    A study without any image has no expected number ("not a number").

    Example: a study with 3 Normal and 1 Severe image, where Normal is covered at 0.9 and Severe at
    0.5 in all studies together: 0.75 x 0.9 + 0.25 x 0.5 = 0.8.
    """
    images_of_each_class = np.asarray(images_of_each_class, dtype=np.float64)
    images = images_of_each_class.sum(axis=-1)
    mix = divide_where_possible(images_of_each_class, images[..., np.newaxis])
    number_for_each_study_and_class = np.broadcast_to(np.asarray(number_of_each_class)[..., np.newaxis, :], mix.shape)
    terms = np.zeros(mix.shape)
    np.multiply(mix, number_for_each_study_and_class, out=terms, where=images_of_each_class > 0)
    expected = terms.sum(axis=-1)
    expected[images == 0] = np.nan
    return expected


def statistics_of_tables_by_study(tables):
    """Everything amendment 8 reports, for each table by study. `tables` may have any number of leading axes.

    Returns two dictionaries. In the first every entry has one value for each study:

      evaluation_images                         the study's images
      evaluation_images_with_an_empty_set       of those, the ones whose set is empty
      coverage                                  of the study's images, the share whose set holds the true class
      coverage_expected_from_the_class_mix      what the study's class mix alone would give (module docstring)
      coverage_minus_expected                   the first minus the second
      mean_length_of_nonempty_sets              the mean set length of the study's images whose set is not empty
      mean_length_expected_from_the_class_mix   what the class mix of those images alone would give
      mean_length_minus_expected                the first minus the second

    In the second every entry is of all studies together, and the two "by_true" entries have one
    value for each true class:

      evaluation_images, evaluation_images_with_an_empty_set, coverage, mean_length_of_nonempty_sets
      coverage_by_true[t]                        of the images that are truly t, the share whose set holds t
      mean_length_of_nonempty_sets_by_true[t]    the mean set length of the images truly t whose set is not empty

    The two "by_true" entries are the classes' numbers that the expected values are made from. They
    are the numbers `set_table.statistics_of_set_tables` gives under the same names.

    A number whose denominator is zero is "not a number".
    """
    tables = np.asarray(tables, dtype=np.float64)                 # ... x studies x classes x sets
    number_of_classes = tables.shape[-2]
    length = length_of_every_set(number_of_classes)               # for each set: how many classes it has
    holds = which_sets_hold_which_class(number_of_classes)        # class x set: is the class in the set?
    not_empty = length >= 1

    # each study
    images_by_true = tables.sum(axis=-1)                          # ... x studies x classes
    images = images_by_true.sum(axis=-1)                          # ... x studies
    covered = (tables * holds).sum(axis=(-2, -1))                 # the set holds the true class
    with_a_set_by_true = tables[..., not_empty].sum(axis=-1)
    with_a_set = with_a_set_by_true.sum(axis=-1)
    summed_lengths = (tables * length).sum(axis=(-2, -1))         # an empty set adds 0

    # all studies together, by true class
    of_all_studies = tables.sum(axis=-3)                          # ... x classes x sets
    all_images_by_true = of_all_studies.sum(axis=-1)
    all_covered_by_true = (of_all_studies * holds).sum(axis=-1)
    all_with_a_set_by_true = of_all_studies[..., not_empty].sum(axis=-1)
    all_summed_lengths_by_true = (of_all_studies * length).sum(axis=-1)
    coverage_of_each_class = divide_where_possible(all_covered_by_true, all_images_by_true)
    mean_length_of_each_class = divide_where_possible(all_summed_lengths_by_true, all_with_a_set_by_true)

    coverage = divide_where_possible(covered, images)
    mean_length = divide_where_possible(summed_lengths, with_a_set)
    expected_coverage = expected_from_the_class_mix(images_by_true, coverage_of_each_class)
    expected_mean_length = expected_from_the_class_mix(with_a_set_by_true, mean_length_of_each_class)

    of_each_study = {
        "evaluation_images": images,
        "evaluation_images_with_an_empty_set": images - with_a_set,
        "coverage": coverage,
        "coverage_expected_from_the_class_mix": expected_coverage,
        "coverage_minus_expected": coverage - expected_coverage,
        "mean_length_of_nonempty_sets": mean_length,
        "mean_length_expected_from_the_class_mix": expected_mean_length,
        "mean_length_minus_expected": mean_length - expected_mean_length,
    }
    all_images = all_images_by_true.sum(axis=-1)
    all_with_a_set = all_with_a_set_by_true.sum(axis=-1)
    of_all_studies_together = {
        "evaluation_images": all_images,
        "evaluation_images_with_an_empty_set": all_images - all_with_a_set,
        "coverage": divide_where_possible(all_covered_by_true.sum(axis=-1), all_images),
        "mean_length_of_nonempty_sets": divide_where_possible(all_summed_lengths_by_true.sum(axis=-1), all_with_a_set),
        "coverage_by_true": coverage_of_each_class,
        "mean_length_of_nonempty_sets_by_true": mean_length_of_each_class,
    }
    return of_each_study, of_all_studies_together


def check_the_differences_cancel(tables, what):
    """Stop unless, in every table, the studies' differences from the expected numbers add up to zero.

    For the coverage each study's difference is multiplied by the study's number of images, for the
    set length by its number of images whose set is not empty. That these sums are zero follows
    from how the expected numbers are defined (module docstring), so a sum that is not zero means
    the code does not compute what the definition says.
    """
    of_each_study, _of_all_studies = statistics_of_tables_by_study(tables)
    images = of_each_study["evaluation_images"]
    with_a_set = images - of_each_study["evaluation_images_with_an_empty_set"]
    for difference, weight in [("coverage_minus_expected", images), ("mean_length_minus_expected", with_a_set)]:
        # a study without an image in a split has no difference there and adds nothing to the sum
        summed = np.nansum(of_each_study[difference] * weight, axis=-1)
        if np.abs(summed).max() > 1e-8:
            raise ValueError(f"{what}: {difference}, multiplied by each study's images and added up over the studies, is not zero")


# --------------------------------------------------------------------------- the numbers as one row

def names_of_the_numbers(number_of_studies, number_of_classes):
    """The name of every number of one model, in the order they are stored.

    A name is (statistic, number of the study, true class). For a number of all studies together
    the study is ALL_STUDIES. The true class is None except for the two statistics by true class.
    With five studies and three classes there are 8 x 5 + 4 + 2 x 3 = 50 numbers.
    """
    names = []
    for statistic in STATISTICS_OF_A_STUDY:
        for study_number in range(number_of_studies):
            names.append((statistic, study_number, None))
    for statistic in STATISTICS_OF_ALL_STUDIES:
        names.append((statistic, ALL_STUDIES, None))
    for statistic in STATISTICS_OF_ALL_STUDIES_BY_TRUE_CLASS:
        for true_class in range(number_of_classes):
            names.append((statistic, ALL_STUDIES, true_class))
    return names


def numbers_in_one_row(of_each_study, of_all_studies, names):
    """Lay the two dictionaries of `statistics_of_tables_by_study` out as one row, each number looked up by its name."""
    row = np.zeros(len(names))
    for position, (statistic, study, true_class) in enumerate(names):
        if study != ALL_STUDIES:
            row[position] = of_each_study[statistic][study]
        elif true_class is None:
            row[position] = of_all_studies[statistic]
        else:
            row[position] = of_all_studies[statistic][true_class]
    return row


def numbers_with_these_weights(scores_of_each_model, labels, study_numbers, calibration_images_of_each_split,
                               evaluation_images_of_each_split, image_weights, alpha, number_of_studies, number_of_classes):
    """Every number of this script, with each image counting as many times as `image_weights` says.

    With all weights 1 these are the reported values. With the weights of a resampling of the
    women they are one draw.

    scores_of_each_model: for each run name, the LAC scores of every image (images x classes).

    Returns two dictionaries with the run name as key:
        numbers   one row of numbers, in the order of `names_of_the_numbers`
        existed   in how many splits each number existed
    """
    names = names_of_the_numbers(number_of_studies, number_of_classes)
    numbers, existed = {}, {}
    for run_name, scores in scores_of_each_model.items():
        tables = tables_by_study_of_every_split(
            scores, labels, study_numbers, calibration_images_of_each_split, evaluation_images_of_each_split,
            image_weights, alpha, number_of_studies, number_of_classes)
        of_each_study, of_all_studies = statistics_of_tables_by_study(tables)       # first axis: the splits
        averages_of_each_study, splits_of_each_study = average_over_splits(of_each_study)
        averages_of_all_studies, splits_of_all_studies = average_over_splits(of_all_studies)
        numbers[run_name] = numbers_in_one_row(averages_of_each_study, averages_of_all_studies, names)
        existed[run_name] = numbers_in_one_row(splits_of_each_study, splits_of_all_studies, names)
    return numbers, existed


def numbers_of_every_draw(scores_of_each_model, labels, women, study_numbers, calibration_images_of_each_split,
                          evaluation_images_of_each_split, analysis_config, number_of_studies, report_progress):
    """Resample the women and compute every number again, as many times as the analysis did.

    Draw number d takes its random numbers from the analysis seed and d alone, with the same two
    lines as `stage4/six_experiments.py`. So draw d here holds the same women as draw d of the
    six experiments. All women are drawn together: a study has as many women in a draw as the
    draw happens to give it.

    Returns a dictionary with the run name as key: an array draws x numbers.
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
        numbers, _existed = numbers_with_these_weights(
            scores_of_each_model, labels, study_numbers, calibration_images_of_each_split, evaluation_images_of_each_split,
            image_weights, analysis_config["alpha"], number_of_studies, number_of_classes)
        if draws is None:
            draws = {run_name: np.full((number_of_draws, len(row)), np.nan) for run_name, row in numbers.items()}
        for run_name, row in numbers.items():
            draws[run_name][draw_number] = row
        report_progress(draw_number + 1, number_of_draws, time.time() - started_at)
    return draws


# --------------------------------------------------------------------------- how much of each study evaluates

def evaluation_part_of_each_study(studies_in_order, study_numbers, women, evaluation_images_of_each_split):
    """For each study: how many of its images and of its women are in the evaluation part of a split.

    It does not depend on a model: the splits are the same for all models. Returns a dictionary
    with the study's name as key; each entry has the columns COLUMNS_ABOUT_THE_EVALUATION_PART.
    The women "in the evaluation part of some split" are the women Wilson's interval takes as its
    sample size: the women whose images enter the study's coverage.
    """
    about_each_study = {}
    for study_number, study in enumerate(studies_in_order):
        images_per_split, women_per_split, women_of_some_split = [], [], set()
        for evaluation in evaluation_images_of_each_split:
            of_the_study = [position for position in evaluation if study_numbers[position] == study_number]
            women_of_this_split = {women[position] for position in of_the_study}
            images_per_split.append(len(of_the_study))
            women_per_split.append(len(women_of_this_split))
            women_of_some_split.update(women_of_this_split)
        about_each_study[study] = {
            "women_in_the_evaluation_part_of_some_split": len(women_of_some_split),
            "evaluation_images_in_a_split_mean": text_of(np.mean(images_per_split)),
            "evaluation_images_in_a_split_smallest": int(min(images_per_split)),
            "evaluation_images_in_a_split_largest": int(max(images_per_split)),
            "evaluation_women_in_a_split_mean": text_of(np.mean(women_per_split)),
            "evaluation_women_in_a_split_smallest": int(min(women_per_split)),
            "evaluation_women_in_a_split_largest": int(max(women_per_split)),
        }
    return about_each_study


# --------------------------------------------------------------------------- writing the numbers

def rows_of_the_file(counts, counts_as_analysed, runs, values, existed, draws, class_names):
    """One row for every number of every model.

    counts: the rows of counts_by_study.csv, one for each study in the order of the study numbers.
    values, existed: what `numbers_with_these_weights` returns for weights of 1.
    draws: what `numbers_of_every_draw` returns.

    Every number gets its resampling interval. The coverage of a study also gets Wilson's interval,
    with the study's women who are in the evaluation part of some split as the sample size.
    """
    names = names_of_the_numbers(len(counts), len(class_names))
    rows = []
    for run in runs:
        run_name = run["run_name"]
        for position, (statistic, study, true_class) in enumerate(names):
            value = float(values[run_name][position])
            values_of_the_draws = draws[run_name][:, position]
            resampling_low, resampling_high = percentile_interval(values_of_the_draws)
            if study == ALL_STUDIES:
                study_name, images, women = ALL_STUDIES, counts_as_analysed["images"], counts_as_analysed["women"]
            else:
                study_name, images, women = counts[study]["study"], counts[study]["images"], counts[study]["women"]
            row = {
                "study": study_name,
                "images_of_the_study": images,
                "women_of_the_study": women,
                "architecture": run["architecture"],
                "arm": run["arm"],
                "run_name": run_name,
                "statistic": statistic,
                "true_class": "" if true_class is None else class_names[true_class],
                "value": text_of(value),
                "resampling_interval_low": text_of(resampling_low),
                "resampling_interval_high": text_of(resampling_high),
                "women_behind_the_wilson_interval": "",
                "wilson_interval_low": "",
                "wilson_interval_high": "",
                "splits_in_which_it_existed": int(existed[run_name][position]),
                "draws_in_which_it_existed": int((~np.isnan(values_of_the_draws)).sum()),
            }
            if statistic == "coverage" and study != ALL_STUDIES:
                women_behind_it = counts[study]["women_in_the_evaluation_part_of_some_split"]
                wilson_low, wilson_high = wilson_interval(value, women_behind_it, LEVEL_OF_THE_INTERVALS)
                row["women_behind_the_wilson_interval"] = women_behind_it
                row["wilson_interval_low"] = text_of(wilson_low)
                row["wilson_interval_high"] = text_of(wilson_high)
            rows.append(row)
    return rows


# --------------------------------------------------------------------------- the report
#
# This part computes nothing: it looks numbers up in the two files just written and rounds them.

def with_resampling_interval(row, decimals):
    """For example "0.912 [0.850, 0.955]": a value and its resampling interval. "-" if the value does not exist."""
    value = rounded(row["value"], decimals)
    if value == NOT_THERE:
        return NOT_THERE
    return f"{value} [{rounded(row['resampling_interval_low'], decimals)}, {rounded(row['resampling_interval_high'], decimals)}]"


def wilson_cell(row):
    """For example "[0.812, 0.972]": Wilson's interval of a study's coverage. "-" if there is none."""
    if rounded(row["wilson_interval_low"], 3) == NOT_THERE:
        return NOT_THERE
    return f"[{rounded(row['wilson_interval_low'], 3)}, {rounded(row['wilson_interval_high'], 3)}]"


def write_sets_by_study_report(output_folder):
    """Write sets_by_study_report.txt from sets_by_study.csv, counts_by_study.csv and the record. Returns its text."""
    with open(os.path.join(output_folder, "sets_by_study_record.json")) as record_file:
        record = json.load(record_file)
    class_names = record["class_names_in_the_order_of_the_labels"]
    counts = read_csv_rows(os.path.join(output_folder, "counts_by_study.csv"))
    numbers = read_csv_rows(os.path.join(output_folder, "sets_by_study.csv"))
    number_named = {}
    for row in numbers:
        name = (row["run_name"], row["study"], row["statistic"], row["true_class"])
        if name in number_named:
            raise ValueError(f"sets_by_study.csv has two rows for {name}")
        number_named[name] = row

    lines = [
        "COVERAGE AND MEAN SET LENGTH WITHIN EACH STUDY (analysis plan, amendment 8)",
        "",
        f"Code at commit {record['git_commit']}, finished {record['finished_at_utc']}.",
        f"Added to the analysis of the six experiments in {record['six_experiments']['folder']}",
        f"(code at commit {record['six_experiments']['git_commit']}).",
        f"Partition {record['partition']}: {record['as_analysed']['images']} images of {record['as_analysed']['women']} women. "
        f"Splits: {record['number_of_splits']}. Resamplings of the women: {record['resampling']['draws']}.",
        "",
        f"The prediction sets are those of the paper's conformal version (one q_hat for all classes, alpha {record['alpha']}),",
        "calibrated in each split on the calibration images of ALL studies. Only the evaluation images are grouped by study.",
        "Every number is computed within a split and averaged over the splits. Nothing is tested and nothing is compared.",
        "",
        "How to read the tables:",
        "    0.912 [0.850, 0.955]    a value and its 95 % interval from resampling all women (q_hat is computed again in every draw)",
        "    Wilson                  Wilson's score interval of a study's coverage, with the study's women as the sample size;",
        "                            it takes the sets as given and knows nothing of the uncertainty of q_hat",
        "    expected                what the study's class mix alone would give: each class's share among the study's images",
        "                            times that class's number over the images of all studies",
        "    minus expected          observed minus expected, taken within each split. Near zero: the study's number is what its",
        "                            class mix gives. \"All studies\" include the study itself, so the difference of a large study is",
        "                            pulled towards zero; and the differences, weighted by the studies' images, add up to zero.",
        f'    "{NOT_THERE}"                     the number does not exist',
        f"The nominal coverage of {1 - record['alpha']:.2f} holds over all images of the partition, not within a study.",
        "The resampling interval is too narrow where a share near 1 rests on few women, and a resampled coverage lies",
        "slightly low (plan, amendments 5 and 7).",
    ]
    lines += heading("The images and the women of each study")
    headers = (["study", "images", "women"] + [f"images truly {name}" for name in class_names]
               + [f"women, most severe label {name}" for name in class_names])
    lines += lay_out(headers, [[row[column] for column in columns_of_the_counts_file(class_names)] for row in counts])
    lines += ["", "In the evaluation part of a split (mean over the splits, smallest to largest):"]
    lines += lay_out(
        ["study", "images", "women", "women who evaluate in at least one split"],
        [[row["study"],
          f"{rounded(row['evaluation_images_in_a_split_mean'], 1)} ({row['evaluation_images_in_a_split_smallest']} to "
          f"{row['evaluation_images_in_a_split_largest']})",
          f"{rounded(row['evaluation_women_in_a_split_mean'], 1)} ({row['evaluation_women_in_a_split_smallest']} to "
          f"{row['evaluation_women_in_a_split_largest']})",
          row["women_in_the_evaluation_part_of_some_split"]] for row in counts])

    for model in record["models"]:
        run_name = model["run_name"]
        lines += heading(f"{model['architecture']}, {model['arm']} ({run_name})")

        def number(study, statistic, true_class=""):
            return number_named[(run_name, study, statistic, true_class)]

        lines += ["Coverage: of the study's evaluation images, the share whose set holds the true class"]
        table = []
        for row_of_counts in counts:
            study = row_of_counts["study"]
            table.append([study, with_resampling_interval(number(study, "coverage"), 3), wilson_cell(number(study, "coverage")),
                          rounded(number(study, "coverage_expected_from_the_class_mix")["value"], 3),
                          with_resampling_interval(number(study, "coverage_minus_expected"), 3)])
        table.append([ALL_STUDIES, with_resampling_interval(number(ALL_STUDIES, "coverage"), 3), NOT_THERE, NOT_THERE, NOT_THERE])
        lines += lay_out(["study", "coverage [95% interval]", "Wilson", "expected", "minus expected [95% interval]"], table)

        lines += ["", "Mean set length of the study's evaluation images whose set is not empty"]
        table = []
        for row_of_counts in counts:
            study = row_of_counts["study"]
            table.append([study, with_resampling_interval(number(study, "mean_length_of_nonempty_sets"), 3),
                          rounded(number(study, "mean_length_expected_from_the_class_mix")["value"], 3),
                          with_resampling_interval(number(study, "mean_length_minus_expected"), 3),
                          rounded(number(study, "evaluation_images_with_an_empty_set")["value"], 1)])
        table.append([ALL_STUDIES, with_resampling_interval(number(ALL_STUDIES, "mean_length_of_nonempty_sets"), 3), NOT_THERE, NOT_THERE,
                      rounded(number(ALL_STUDIES, "evaluation_images_with_an_empty_set")["value"], 1)])
        lines += lay_out(["study", "mean set length [95% interval]", "expected", "minus expected [95% interval]",
                          "images with an empty set"], table)

        lines += ["", "The classes' numbers over all studies together, which the expected values are made from:"]
        lines += lay_out(
            ["true class", "coverage [95% interval]", "mean set length [95% interval]"],
            [[name, with_resampling_interval(number(ALL_STUDIES, "coverage_by_true", name), 3),
              with_resampling_interval(number(ALL_STUDIES, "mean_length_of_nonempty_sets_by_true", name), 3)] for name in class_names])

    text = "\n".join(lines) + "\n"
    with open(os.path.join(output_folder, "sets_by_study_report.txt"), "w") as report_file:
        report_file.write(text)
    return text


# --------------------------------------------------------------------------- the whole run

def run_sets_by_study(config, git_commit, report_progress=print_progress):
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
    counts = counts_of_each_study(studies, labels, women, class_names)             # one row for each study, in alphabetical order
    if sum(row["images"] for row in counts) != counts_as_analysed["images"] or \
            sum(row["women"] for row in counts) != counts_as_analysed["women"]:
        raise ValueError("the images or the women of the studies do not add up to those analysed")
    studies_in_order = [row["study"] for row in counts]
    number_of_studies = len(studies_in_order)
    number_of_each_study = {study: study_number for study_number, study in enumerate(studies_in_order)}
    study_numbers = np.array([number_of_each_study[study] for study in studies], dtype=np.int64)

    output_folder = config["output_folder"]
    claim_empty_run_folder(output_folder, git_commit)
    print(f"Read the predictions of {len(runs)} models: partition {partition}, {counts_as_analysed['images']} images "
          f"of {counts_as_analysed['women']} women, in {number_of_studies} studies.", flush=True)

    # 3: the splits, drawn and written by the functions the analysis used, and compared with its file by hash
    stratum_of_woman, splits, calibration_images_of_each_split, evaluation_images_of_each_split = prepare_splits(
        women, labels, analysis_config)
    split_csv = os.path.join(output_folder, "splits.csv")
    write_splits(split_csv, stratum_of_woman, splits)
    split_file_sha256 = sha256_of_file(split_csv)
    if split_file_sha256 != analysis_record["split_file_sha256"]:
        raise ValueError("the splits drawn here are not those of the six experiments: the SHA-256 of the split file differs "
                         "from the one in the analysis record. Nothing was computed.")
    print("The prediction files, the images and the splits are those of the six experiments, and the images are those "
          "of the table, each with the same label and the same woman.", flush=True)

    about_the_evaluation_part = evaluation_part_of_each_study(studies_in_order, study_numbers, women, evaluation_images_of_each_split)
    for row in counts:
        row.update(about_the_evaluation_part[row["study"]])
    write_csv_file(os.path.join(output_folder, "counts_by_study.csv"),
                   columns_of_the_counts_file(class_names) + COLUMNS_ABOUT_THE_EVALUATION_PART, counts)

    # 4 and 5: every number, once with every woman counted once, and once for each resampling of the women
    alpha = analysis_config["alpha"]
    scores_of_each_model = {run["run_name"]: scores_of_every_class(images["probabilities"][run["run_name"]]) for run in runs}
    every_image_once = np.ones(len(labels), dtype=np.int64)
    for run_name, scores in scores_of_each_model.items():
        check_the_differences_cancel(
            tables_by_study_of_every_split(scores, labels, study_numbers, calibration_images_of_each_split,
                                           evaluation_images_of_each_split, every_image_once, alpha, number_of_studies, number_of_classes),
            run_name)
    values, existed = numbers_with_these_weights(
        scores_of_each_model, labels, study_numbers, calibration_images_of_each_split, evaluation_images_of_each_split,
        every_image_once, alpha, number_of_studies, number_of_classes)
    resampling_started_at = time.time()
    draws = numbers_of_every_draw(
        scores_of_each_model, labels, women, study_numbers, calibration_images_of_each_split, evaluation_images_of_each_split,
        analysis_config, number_of_studies, report_progress)
    resampling_seconds = time.time() - resampling_started_at

    # 6: write
    rows = rows_of_the_file(counts, counts_as_analysed, runs, values, existed, draws, class_names)
    write_csv_file(os.path.join(output_folder, "sets_by_study.csv"), SETS_BY_STUDY_FILE_COLUMNS, rows)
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
            "the split file written here has the SHA-256 of the split file in the analysis record",
            "in every split and for every model, the studies' differences from the expected numbers, each multiplied "
            "by the study's images, add up to zero",
        ],
        "partition": partition,
        "class_names_in_the_order_of_the_labels": class_names,
        "studies": studies_in_order,
        "models": about_each_model,
        "as_analysed": counts_as_analysed,
        "number_of_splits": analysis_config["number_of_splits"],
        "split_file": "splits.csv",
        "split_file_sha256": split_file_sha256,
        "alpha": alpha,
        "conformal_version": f"{THE_VERSION}: one q_hat for all classes, from the calibration images of all studies (the paper's)",
        "empty_sets": "counted, and left out of every mean set length",
        "expected_from_the_class_mix": "within a split: the sum over the true classes of (the share of the study's evaluation "
                                       "images that are of the class) x (that class's number over all evaluation images of "
                                       "the split, the study's own included); for the set length, among the images whose "
                                       "set is not empty",
        "resampling": {
            "draws": analysis_config["number_of_resamplings_of_women"],
            "unit": "the woman, with the random numbers of the six experiments: draw d holds the same women in both; "
                    "all women are drawn together, so a study's number of women differs from draw to draw",
            "interval": "2.5th and 97.5th percentiles of the draws",
            "analysis_seed": analysis_config["analysis_seed"],
        },
        "wilson_interval": {
            "level": LEVEL_OF_THE_INTERVALS,
            "of": "the coverage of each study",
            "sample_size": "the number of the study's women who are in the evaluation part of at least one split",
        },
        "tests": "none: the numbers are descriptive; neither the two arms nor the studies are compared",
        "numbers_written": len(rows),
        "resampling_seconds": resampling_seconds,
        "total_seconds": time.time() - started_at,
    }
    write_json_file(os.path.join(output_folder, "sets_by_study_record.json"), record)
    write_sets_by_study_report(output_folder)
    print(f"Wrote {len(rows)} numbers to {output_folder}. They are laid out for reading in sets_by_study_report.txt.")
    print(f"Sets by study finished in {record['total_seconds']:.0f} s.")
    return record


def main():
    parser = argparse.ArgumentParser(description="Coverage and mean set length within each study.")
    parser.add_argument("--config", required=True, help="path to a config of this script, for example "
                                                       "configs/stage4_sets_by_study_seed0.json")
    command_line = parser.parse_args()

    # No GPU is needed and none must be touched; see the same line in stage4/six_experiments.py.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    config = load_sets_by_study_config(command_line.config)
    git_commit = current_git_commit_of_clean_repo(REPO_ROOT)
    run_sets_by_study(config, git_commit)


if __name__ == "__main__":
    main()
