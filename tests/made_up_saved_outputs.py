"""
Made-up saved outputs for the tests of stage 5: the files that stage 4 writes, with invented numbers.

Nothing here comes from a patient or from a real analysis. The numbers are chosen so that a test
can say by hand what a table must show:

- a number that belongs to one model carries the model's place in the paper's order in its
  second decimal: model 0 (DenseNet121, supervised) has 0.50, model 1 (DenseNet121, DINO) 0.51,
  and so on to model 5 (EfficientNetV2-S, DINO) with 0.55;
- a difference between the arms, and between an incorrect and the correct group, is always 0.05 with
  the interval 0.01 to 0.09; the differences between predicted classes are listed in
  BETWEEN_PREDICTED_CLASSES.

`made_up_outputs(seed)` gives the outputs of one seed as `stage5.saved_outputs.read_outputs_of_one_seed`
returns them; `write_outputs` writes them as files in the layout of the server.

Test files import this module by its bare name (`from made_up_saved_outputs import ...`), as they do
`made_up_pretraining_run`: pytest puts the tests folder on Python's search path. Importing it as
`tests.made_up_saved_outputs` fails wherever some installed library brings a package of its own
named `tests`; at commit d59acaf the three test files that did so could not be loaded on the server.
"""

import csv
import json
import os

from common.run_records import sha256_of_file
from stage5.saved_outputs import ARCHITECTURES, ARMS, CLASS_NAMES, STUDIES

MODELS = [(architecture, arm) for architecture in ARCHITECTURES for arm in ARMS]
SETS = ["{}", "{Normal}", "{Indeterminate}", "{Severe}", "{Normal, Indeterminate}", "{Indeterminate, Severe}",
        "{Normal, Severe}", "{Normal, Indeterminate, Severe}"]
NUMBERS_COLUMNS = ["conformal_version", "architecture", "arm", "run_name", "statistic", "predicted_class", "true_class",
                   "set_length", "value", "interval_low", "interval_high", "splits_in_which_it_existed",
                   "draws_in_which_it_existed"]
ADDITIONS_COLUMNS = [column if column != "set_length" else "set" for column in NUMBERS_COLUMNS]
COMPARISONS_COLUMNS = ["family", "tested", "conformal_version", "architecture", "statistic", "first_arm",
                       "first_predicted_class", "first_true_class", "second_arm", "second_predicted_class",
                       "second_true_class", "first_value", "second_value", "difference", "interval_low", "interval_high",
                       "draws_in_which_it_existed", "p_value", "p_value_holm", "comparisons_in_family"]
BY_STUDY_COLUMNS = ["study", "images_of_the_study", "women_of_the_study", "architecture", "arm", "run_name", "statistic",
                    "predicted_class", "true_class", "value", "images_in_the_numerator", "images_in_the_denominator",
                    "women_in_the_denominator", "wilson_interval_low", "wilson_interval_high", "resampling_interval_low",
                    "resampling_interval_high", "draws_in_which_it_existed"]
SETS_BY_STUDY_COLUMNS = ["study", "images_of_the_study", "women_of_the_study", "architecture", "arm", "run_name", "statistic",
                         "true_class", "value", "resampling_interval_low", "resampling_interval_high",
                         "women_behind_the_wilson_interval", "wilson_interval_low", "wilson_interval_high",
                         "splits_in_which_it_existed", "draws_in_which_it_existed"]
COUNTS_COLUMNS = ["study", "images", "women"] + [f"images_truly_{name}" for name in CLASS_NAMES] + \
                 [f"women_whose_most_severe_label_is_{name}" for name in CLASS_NAMES]
# Every study has 20 images of 10 women: 10 Normal, 6 Indeterminate, 4 Severe images of 5, 3 and 2 women.
IMAGES_OF_A_STUDY = {"Normal": 10, "Indeterminate": 6, "Severe": 4}
WOMEN_OF_A_STUDY = {"Normal": 5, "Indeterminate": 3, "Severe": 2}
INPUT_LIST_SHA256 = "made-up-hash-of-the-input-list"
# Mean CPSL of the images predicted as each class, the same for every model: Normal 1.5, Indeterminate 2.5,
# Severe 2.0. The comparisons between two predicted classes, as (class B, class A, mean of B, mean of A,
# B minus A, lower end, upper end):
BETWEEN_PREDICTED_CLASSES = [("Indeterminate", "Normal", "2.5", "1.5", "1.0", "0.9", "1.1"),
                             ("Severe", "Normal", "2.0", "1.5", "0.5", "0.4", "0.6"),
                             ("Severe", "Indeterminate", "2.0", "2.5", "-0.5", "-0.6", "-0.4")]


def filled(columns, **values):
    """A row with every column, empty where no value is given; every value is text, as in a file that was read."""
    unknown = set(values) - set(columns)
    assert len(unknown) == 0, unknown
    return {column: str(values.get(column, "")) for column in columns}


def of_model(place):
    """ "0.50" for model 0 to "0.55" for model 5."""
    return f"0.5{place}"


def made_up_numbers():
    rows = []
    for place, (architecture, arm) in enumerate(MODELS):
        model = {"conformal_version": "marginal", "architecture": architecture, "arm": arm}
        for mean, predicted in [("1.5", "Normal"), ("2.5", "Indeterminate"), ("2.0", "Severe")]:
            rows.append(filled(NUMBERS_COLUMNS, statistic="mean_length_of_nonempty_sets_by_predicted",
                               predicted_class=predicted, value=mean, **model))
            for statistic in ["count_by_predicted", "nonempty_sets_by_predicted"]:
                rows.append(filled(NUMBERS_COLUMNS, statistic=statistic, predicted_class=predicted, value=f"10{place}.4",
                                   **model))
            for true in CLASS_NAMES:
                for statistic in ["count_by_predicted_and_true", "nonempty_sets_by_predicted_and_true"]:
                    rows.append(filled(NUMBERS_COLUMNS, statistic=statistic, predicted_class=predicted, true_class=true,
                                       value=f"3{place}.5", **model))
                # mean CPSL of a cell: 1.x for a correct prediction, 2.x for an incorrect one, x the model's place
                rows.append(filled(NUMBERS_COLUMNS, statistic="mean_length_of_nonempty_sets_by_predicted_and_true",
                                   predicted_class=predicted, true_class=true,
                                   value=f"1.{place}" if predicted == true else f"2.{place}", **model))
            for set_length in ["0", "1", "2", "3"]:
                rows.append(filled(NUMBERS_COLUMNS, statistic="accuracy_by_predicted_and_length", predicted_class=predicted,
                                   set_length=set_length, value=of_model(place), interval_low="0.40", interval_high="0.60",
                                   **model))
                rows.append(filled(NUMBERS_COLUMNS, statistic="count_by_predicted_and_length", predicted_class=predicted,
                                   set_length=set_length, value="7", **model))
    return rows


def comparison(family, version, architecture, statistic, **more):
    values = {"family": family, "tested": "yes", "conformal_version": version, "architecture": architecture,
              "statistic": statistic, "first_value": "0.85", "second_value": "0.80", "difference": "0.05",
              "interval_low": "0.01", "interval_high": "0.09", "p_value": "0.02", "p_value_holm": "0.12"}
    values.update(more)
    return filled(COMPARISONS_COLUMNS, **values)


def made_up_comparisons():
    rows = []
    between_the_arms = {"first_arm": "dino", "second_arm": "supervised"}
    for architecture in ARCHITECTURES:
        for true in ["Normal", "Severe"]:
            rows.append(comparison("E1", "none", architecture, "auc_against_the_rest", first_true_class=true,
                                   second_true_class=true, **between_the_arms))
        for predicted in CLASS_NAMES:
            rows.append(comparison("E6", "marginal", architecture, "mean_length_of_nonempty_sets_by_predicted",
                                   first_predicted_class=predicted, second_predicted_class=predicted, **between_the_arms))
        rows.append(comparison("claim", "marginal", architecture, "error_detection_by_length_of_nonempty_sets",
                               **between_the_arms))
        for arm in ARMS:
            within = {"first_arm": arm, "second_arm": arm}
            for class_b, class_a, mean_b, mean_a, difference, low, high in BETWEEN_PREDICTED_CLASSES:
                rows.append(comparison("E2", "marginal", architecture, "mean_length_of_nonempty_sets_by_predicted",
                                       first_predicted_class=class_b, second_predicted_class=class_a, first_value=mean_b,
                                       second_value=mean_a, difference=difference, interval_low=low, interval_high=high,
                                       **within))
            for predicted, wrong_classes in [("Normal", ["Indeterminate", "Severe"]), ("Severe", ["Normal", "Indeterminate"])]:
                for true in wrong_classes:
                    rows.append(comparison("E4", "marginal", architecture, "mean_length_of_nonempty_sets_by_predicted_and_true",
                                           first_predicted_class=predicted, first_true_class=true,
                                           second_predicted_class=predicted, second_true_class=predicted, **within))
    return rows


def made_up_additions():
    rows = []
    for place, (architecture, arm) in enumerate(MODELS):
        value = {"value": of_model(place), "interval_low": "0.40", "interval_high": "0.60"}
        without_sets = {"conformal_version": "none", "architecture": architecture, "arm": arm}
        for statistic in ["sensitivity", "specificity", "positive_predictive_value", "negative_predictive_value"]:
            for true in CLASS_NAMES:
                rows.append(filled(ADDITIONS_COLUMNS, statistic=statistic, true_class=true, **value, **without_sets))
        for version in ["marginal", "class_conditional"]:
            model = {"conformal_version": version, "architecture": architecture, "arm": arm}
            for statistic in ["coverage", "share_of_sets_of_two_or_three_with_the_middle_class", "share_sent_to_review",
                              "accuracy_without_the_rule", "accuracy_among_accepted", "share_of_misclassified_sent_to_review",
                              "share_of_reviewed_that_warranted_review", "of_the_class_not_to_miss_accepted_as_another"]:
                rows.append(filled(ADDITIONS_COLUMNS, statistic=statistic, **value, **model))
            for true in CLASS_NAMES:
                rows.append(filled(ADDITIONS_COLUMNS, statistic="coverage_by_true", true_class=true, value="0.92",
                                   interval_low="0.88", interval_high="0.95", **model))
                for set_name in SETS:
                    rows.append(filled(ADDITIONS_COLUMNS, statistic="share_of_set_within_true", true_class=true, set=set_name,
                                       value="0.25", interval_low="0.20", interval_high="0.30", **model))
            for set_name in SETS:
                share = "0.0" if set_name == "{}" else "0.125"
                rows.append(filled(ADDITIONS_COLUMNS, statistic="share_by_set", set=set_name, value=share,
                                   interval_low="0.0", interval_high="0.2", **model))
                rows.append(filled(ADDITIONS_COLUMNS, statistic="count_by_set", set=set_name, value="12.5",
                                   interval_low="10.2", interval_high="14.8", **model))
    return rows


def made_up_by_study():
    rows = []
    for study in STUDIES:
        for place, (architecture, arm) in enumerate(MODELS):
            for true in CLASS_NAMES:
                positive_images, positive_women = IMAGES_OF_A_STUDY[true], WOMEN_OF_A_STUDY[true]
                for statistic in ["sensitivity", "specificity", "positive_predictive_value", "negative_predictive_value"]:
                    of_the_class = statistic in ["sensitivity", "positive_predictive_value"]
                    rows.append(filled(
                        BY_STUDY_COLUMNS, study=study, images_of_the_study=20, women_of_the_study=10,
                        architecture=architecture, arm=arm, statistic=statistic, true_class=true, value=of_model(place),
                        images_in_the_denominator=positive_images if of_the_class else 20 - positive_images,
                        women_in_the_denominator=positive_women if of_the_class else 10 - positive_women,
                        wilson_interval_low="0.30", wilson_interval_high="0.70"))
    return rows


def made_up_sets_by_study():
    rows = []
    for study in STUDIES:
        for place, (architecture, arm) in enumerate(MODELS):
            for statistic, value in [("coverage", of_model(place)), ("coverage_expected_from_the_class_mix", "0.90"),
                                     ("coverage_minus_expected", f"-0.3{place}"), ("mean_length_of_nonempty_sets", f"2.{place}"),
                                     ("mean_length_minus_expected", f"0.1{place}")]:
                rows.append(filled(SETS_BY_STUDY_COLUMNS, study=study, images_of_the_study=20, women_of_the_study=10,
                                   architecture=architecture, arm=arm, statistic=statistic, value=value,
                                   resampling_interval_low="-0.5", resampling_interval_high="3.0",
                                   wilson_interval_low="0.30", wilson_interval_high="0.70"))
    return rows


def made_up_counts_by_study():
    rows = []
    for study in STUDIES:
        values = {"study": study, "images": 20, "women": 10}
        for name in CLASS_NAMES:
            values[f"images_truly_{name}"] = IMAGES_OF_A_STUDY[name]
            values[f"women_whose_most_severe_label_is_{name}"] = WOMEN_OF_A_STUDY[name]
        rows.append(filled(COUNTS_COLUMNS, **values))
    return rows


def made_up_analysis_record(seed):
    """The parts of an analysis record that stage 5 reads. All studies together: 100 images of 50 women."""
    studies = len(STUDIES)
    return {
        "smoke_test": False, "partition": "test2", "class_names_in_the_order_of_the_labels": CLASS_NAMES,
        "as_analysed": {"images": 20 * studies, "women": 10 * studies,
                        "images_by_class": {name: IMAGES_OF_A_STUDY[name] * studies for name in CLASS_NAMES}},
        "split_file_sha256": "made-up-hash-of-the-splits", "images_whose_box_was_cut_were_left_out": False,
        "conformal": {"alpha": 0.1},
        "splits": {"women_in_each_stratum": {str(label): WOMEN_OF_A_STUDY[name] * studies
                                             for label, name in enumerate(CLASS_NAMES)},
                   "calibration_images_of_each_class_in_a_split": {
                       "0": {"mean": 20.5, "smallest": 18, "largest": 23}, "1": {"mean": 10.25, "smallest": 8, "largest": 12},
                       "2": {"mean": 4.0, "smallest": 3, "largest": 5}},
                   "calibration_images_in_a_split": {"mean": 34.75, "smallest": 31, "largest": 38}},
        "git_commit": "made-up-commit",
        "models": [{"architecture": architecture, "arm": arm, "seed": seed, "run_name": f"{architecture}_{arm}_seed{seed}",
                    "whole_partition_was_predicted": True, "input_list_sha256": INPUT_LIST_SHA256}
                   for architecture, arm in MODELS],
    }


def made_up_input_list_report():
    """Four partitions; test2 has the counts of the made-up analysis record, the others are invented."""
    def partition(women, normal, indeterminate, severe):
        return {"women": women, "images": normal + indeterminate + severe,
                "images by class": {"0": normal, "1": indeterminate, "2": severe}}
    counts = {"train": partition(3300, 2000, 1500, 500), "val": partition(30, 20, 15, 5),
              "test": partition(60, 70, 20, 10), "test2": partition(50, 50, 30, 20)}
    rows = sum(of_partition["images"] for of_partition in counts.values())
    return {"table_counts_by_partition": counts, "rows_in_the_table": rows, "rows_in_the_input_list": rows,
            "rows_with_a_problem": 0, "input_list_sha256": INPUT_LIST_SHA256}


def made_up_outputs(seed):
    """The outputs of one seed, as read. The three later records point to the analysis record by a made-up
    hash; `write_outputs` puts the real hash of the written file in its place."""
    later_record = {"smoke_test": False, "git_commit": "made-up-commit", "alpha": 0.1,
                    "six_experiments": {"analysis_record_sha256": "set by write_outputs"}}
    counts = made_up_counts_by_study()
    return {
        "numbers": made_up_numbers(), "comparisons": made_up_comparisons(), "analysis_record": made_up_analysis_record(seed),
        "additions": made_up_additions(), "additions_record": dict(later_record),
        "by_study": made_up_by_study(), "counts_by_study": counts, "by_study_record": dict(later_record),
        "sets_by_study": made_up_sets_by_study(), "counts_of_sets_by_study": [dict(row) for row in counts],
        "sets_by_study_record": dict(later_record),
    }


def write_csv(path, columns, rows):
    with open(path, "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, content):
    with open(path, "w") as json_file:
        json.dump(content, json_file)


def write_outputs(top_folder, seed, outputs):
    """Write one seed's outputs as files, in four folders as on the server. Returns the four folders by their config keys."""
    folders = {key: os.path.join(top_folder, f"{key[:-len('_folder')]}_seed{seed}")
               for key in ["six_experiments_folder", "reviewer_additions_folder", "by_study_folder", "sets_by_study_folder"]}
    for folder in folders.values():
        os.makedirs(folder)
    six, additions = folders["six_experiments_folder"], folders["reviewer_additions_folder"]
    by_study, sets_by_study = folders["by_study_folder"], folders["sets_by_study_folder"]
    write_csv(os.path.join(six, "numbers.csv"), NUMBERS_COLUMNS, outputs["numbers"])
    write_csv(os.path.join(six, "comparisons.csv"), COMPARISONS_COLUMNS, outputs["comparisons"])
    write_json(os.path.join(six, "analysis_record.json"), outputs["analysis_record"])
    hash_of_the_analysis_record = sha256_of_file(os.path.join(six, "analysis_record.json"))
    for name in ["additions_record", "by_study_record", "sets_by_study_record"]:
        outputs[name] = dict(outputs[name], six_experiments={"analysis_record_sha256": hash_of_the_analysis_record})
    write_csv(os.path.join(additions, "additions.csv"), ADDITIONS_COLUMNS, outputs["additions"])
    write_json(os.path.join(additions, "additions_record.json"), outputs["additions_record"])
    write_csv(os.path.join(by_study, "by_study.csv"), BY_STUDY_COLUMNS, outputs["by_study"])
    write_csv(os.path.join(by_study, "counts_by_study.csv"), COUNTS_COLUMNS, outputs["counts_by_study"])
    write_json(os.path.join(by_study, "by_study_record.json"), outputs["by_study_record"])
    write_csv(os.path.join(sets_by_study, "sets_by_study.csv"), SETS_BY_STUDY_COLUMNS, outputs["sets_by_study"])
    write_csv(os.path.join(sets_by_study, "counts_by_study.csv"), COUNTS_COLUMNS, outputs["counts_of_sets_by_study"])
    write_json(os.path.join(sets_by_study, "sets_by_study_record.json"), outputs["sets_by_study_record"])
    return folders
