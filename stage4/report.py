"""
report.txt: the tables of the six experiments as text, for reading.

Why this file exists
--------------------
Every number that goes into the paper or the response letter has to come from saved outputs by
code. The saved outputs are `numbers.csv` and `comparisons.csv`. This module reads those two
files and the analysis record and lays their contents out as tables. It computes nothing: it
looks numbers up and rounds them. If a table here and a file disagree, the file is right.

The report holds counts, means and shares only, so it may leave the server.

How to read the tables
----------------------
    0.812 [0.790, 0.833]    a value and its 95 % interval (resampling of the women)
    images                  the number of evaluation images, averaged over the splits
    -                       does not exist: there was no such image in any split
    non-empty set           a prediction set with one, two or three classes. Empty sets are
                            counted (E5, set length 0) and left out of every mean set length
    p, p (Holm)             the two-sided p-value of a difference, before and after Holm's
                            correction within the family named above the table
"""

import csv
import json
import math
import os

NOT_THERE = "-"
MARGINAL_FIRST = ["marginal", "class_conditional"]
WHAT_A_VERSION_IS = {
    "marginal": "one q_hat from all calibration images (the paper's)",
    "class_conditional": "one q_hat for each true class",
}


# --------------------------------------------------------------------------- reading and looking up

def read_csv_rows(path):
    with open(path, newline="") as file:
        return list(csv.DictReader(file))


def rows_where(rows, **wanted):
    """The rows in which every named column has the wanted value."""
    return [row for row in rows if all(row[column] == value for column, value in wanted.items())]


def the_row_where(rows, **wanted):
    """The one row in which every named column has the wanted value. Stops if there is none or more than one."""
    found = rows_where(rows, **wanted)
    if len(found) != 1:
        raise ValueError(f"expected exactly one row with {wanted}, found {len(found)}")
    return found[0]


# --------------------------------------------------------------------------- rounding and layout

def rounded(text, decimals):
    """A number from one of the files, as text with that many decimals; "-" if it does not exist."""
    if text == "":
        return NOT_THERE
    value = float(text)
    if math.isnan(value):
        return NOT_THERE
    if math.isinf(value):
        return "infinite"
    return f"{value:.{decimals}f}"


def with_interval(row, value_column, decimals):
    """For example "0.812 [0.790, 0.833]"."""
    value = rounded(row[value_column], decimals)
    if value == NOT_THERE:
        return NOT_THERE
    return f"{value} [{rounded(row['interval_low'], decimals)}, {rounded(row['interval_high'], decimals)}]"


def lay_out(headers, rows):
    """The lines of a table whose columns are padded to the same width."""
    if len(rows) == 0:
        return ["    (no rows)"]
    widths = [max(len(str(cell)) for cell in column) for column in zip(headers, *rows)]
    lines = []
    for line in [headers] + rows:
        lines.append("    " + "   ".join(str(cell).ljust(width) for cell, width in zip(line, widths)).rstrip())
    return lines


def heading(text):
    return ["", text, "-" * len(text)]


def comparison_cells(comparison):
    """The cells every comparison table ends with: the two values, the difference with its interval, and the p-values."""
    return [
        rounded(comparison["second_value"], 3),
        rounded(comparison["first_value"], 3),
        with_interval(comparison, "difference", 3),
        rounded(comparison["p_value"], 4),
        rounded(comparison["p_value_holm"], 4),
    ]


# --------------------------------------------------------------------------- the parts of the report

def lines_of_the_top(record, config):
    lines = ["THE PAPER'S SIX EXPERIMENTS, REDONE (analysis plan, section 9)",
             "==============================================================="]
    if record["smoke_test"]:
        lines += ["", "*** SMOKE TEST. This run only shows that the code runs. ITS NUMBERS MEAN NOTHING. ***"]
    one_arm_only = record["architectures_with_one_arm_only"]
    if len(one_arm_only) > 0:
        lines += ["",
                  f"*** PARTIAL RUN. One arm only: {', '.join(one_arm_only)}. For these no comparison between the arms is made",
                  "    (E1, E6, the central claim), and Holm's correction is taken within fewer comparisons than the",
                  "    plan's families (see the last table). The corrected p-values are not the final ones. ***"]

    analysed = record["as_analysed"]
    by_class = ", ".join(f"{name} {analysed['images_by_class'][name]}" for name in record["class_names_in_the_order_of_the_labels"])
    labels = ", ".join(f"{label} = {name}" for label, name in enumerate(record["class_names_in_the_order_of_the_labels"]))
    splits = record["splits"]
    calibration_images = splits["calibration_images_in_a_split"]
    women_by_stratum = ", ".join(f"stratum {stratum}: {number}" for stratum, number in splits["women_in_each_stratum"].items())
    lines += [
        "",
        f"Code at git commit {record['git_commit']}. Finished {record['finished_at_utc']}.",
        f"Partition {record['partition']}: {analysed['images']} images of {analysed['women']} women ({by_class}).",
    ]
    if record["images_whose_box_was_cut_were_left_out"]:
        lines.append(f"Images whose box was cut were LEFT OUT: {record['as_read']['images_whose_box_was_cut']} of "
                     f"{record['as_read']['images']} images read.")
    else:
        lines.append(f"Images whose box was cut are included: {analysed['images_whose_box_was_cut']}.")
    lines += [
        f"Labels: {labels}.",
        "Probabilities: the mean of the Monte Carlo passes. The predicted class is the one with the largest.",
        f"Splits: {splits['number_of_splits']}, by woman, {config['calibration_share']} of the women of each stratum calibrate "
        f"(a woman's stratum is her most severe label).",
        f"    women by stratum: {women_by_stratum}; women with images of more than one label: "
        f"{splits['women_with_images_of_more_than_one_label']}",
        f"    calibration images in a split: {calibration_images['smallest']} to {calibration_images['largest']}, "
        f"mean {calibration_images['mean']:.1f}",
        f"Conformal: LAC, alpha = {record['conformal']['alpha']}; q_hat is {record['conformal']['q_hat']}.",
        "    EMPTY SETS ARE SET ASIDE: they are counted (E5, set length 0; and the share of empty sets under the central claim)",
        "    and left out of every mean set length and of the tested number of the central claim.",
        f"Intervals and p-values: {record['resampling']['draws']} resamplings of the women (analysis seed "
        f"{record['resampling']['analysis_seed']}).",
        "How to read the tables: see the top of stage4/report.py.",
    ]

    lines += heading("Models")
    rows = [[model["architecture"], model["arm"], model["run_name"], model["seed"], model["best_metric_epoch"],
             model["epochs_completed"], record["images_with_a_tie_for_the_largest_probability"][model["run_name"]]]
            for model in record["models"]]
    lines += lay_out(["architecture", "arm", "run", "seed", "kept epoch", "epochs run", "images with a tie for the largest probability"], rows)
    return lines


def lines_of_experiment_1(record, config, numbers, comparisons):
    lines = heading("E1 (the paper's Table 1). AUC of a class against the rest: all images, no prediction sets")
    rows = []
    for model in record["models"]:
        for class_name in config["classes_of_experiment_1"]:
            number = the_row_where(numbers, conformal_version="none", run_name=model["run_name"], true_class=class_name)
            rows.append([model["architecture"], model["arm"], class_name, with_interval(number, "value", 3)])
    lines += lay_out(["architecture", "arm", "class", "AUC [95% interval]"], rows)

    lines += ["", "    dino minus supervised (family E1):"]
    rows = [[comparison["architecture"], comparison["first_true_class"]] + comparison_cells(comparison)
            for comparison in rows_where(comparisons, family="E1")]
    lines += lay_out(["architecture", "class", "supervised", "dino", "difference [95% interval]", "p", "p (Holm)"], rows)
    return lines


def lines_of_the_thresholds(record, config, version):
    lines = heading("q_hat over the splits")
    rows = []
    for model in record["models"]:
        for class_name in config["class_names"]:
            q_hat = record["conformal"]["q_hat_over_the_splits"][f"{model['run_name']}, {version}, {class_name}"]
            rows.append([
                model["architecture"], model["arm"], class_name,
                NOT_THERE if q_hat["smallest"] is None else f"{q_hat['smallest']:.3f}",
                NOT_THERE if q_hat["mean_of_the_finite_ones"] is None else f"{q_hat['mean_of_the_finite_ones']:.3f}",
                NOT_THERE if q_hat["largest_finite"] is None else f"{q_hat['largest_finite']:.3f}",
                q_hat["splits_in_which_it_was_infinite"],
            ])
    lines += lay_out(["architecture", "arm", "class", "smallest", "mean", "largest", "splits in which it was infinite"], rows)
    if version == "marginal":
        lines.append("    (In this version every class is held to the same q_hat, so the three rows of a model are alike.)")
    return lines


def lines_of_experiment_2(record, config, numbers, comparisons, version):
    lines = heading("E2 (Table 2). Mean set length by predicted class, over the sets that are not empty")
    rows = []
    for model in record["models"]:
        for class_name in config["class_names"]:
            wanted = {"conformal_version": version, "run_name": model["run_name"], "predicted_class": class_name}
            images = the_row_where(numbers, statistic="count_by_predicted", **wanted)
            with_a_set = the_row_where(numbers, statistic="nonempty_sets_by_predicted", **wanted)
            mean_length = the_row_where(numbers, statistic="mean_length_of_nonempty_sets_by_predicted", **wanted)
            rows.append([model["architecture"], model["arm"], class_name, rounded(images["value"], 1),
                         rounded(with_a_set["value"], 1), with_interval(mean_length, "value", 3)])
    lines += lay_out(["architecture", "arm", "predicted", "images", "of them with a non-empty set",
                      "mean set length of those [95% interval]"], rows)

    lines += ["", "    one predicted class minus another (family E2):"]
    rows = [[comparison["architecture"], comparison["first_arm"], comparison["first_predicted_class"],
             comparison["second_predicted_class"]] + comparison_cells(comparison)[2:]
            for comparison in rows_where(comparisons, family="E2", conformal_version=version)]
    lines += lay_out(["architecture", "arm", "predicted", "minus predicted", "difference [95% interval]", "p", "p (Holm)"], rows)
    return lines


def lines_of_experiment_3(record, config, numbers, version):
    lines = heading("E3 (Figure 1). Mean set length by predicted class and true class, over the sets that are not empty")
    rows = []
    for model in record["models"]:
        for predicted in config["class_names"]:
            for true in config["class_names"]:
                wanted = {"conformal_version": version, "run_name": model["run_name"], "predicted_class": predicted, "true_class": true}
                images = the_row_where(numbers, statistic="count_by_predicted_and_true", **wanted)
                with_a_set = the_row_where(numbers, statistic="nonempty_sets_by_predicted_and_true", **wanted)
                mean_length = the_row_where(numbers, statistic="mean_length_of_nonempty_sets_by_predicted_and_true", **wanted)
                rows.append([model["architecture"], model["arm"], predicted, true, rounded(images["value"], 1),
                             rounded(with_a_set["value"], 1), with_interval(mean_length, "value", 3),
                             mean_length["splits_in_which_it_existed"]])
    lines += lay_out(["architecture", "arm", "predicted", "truly", "images", "of them with a non-empty set",
                      "mean set length of those [95% interval]", "splits in which it existed"], rows)
    return lines


def lines_of_experiment_4(config, comparisons, version):
    lines = heading("E4 (Table 3). Within a predicted class: mean set length of a wrong true class minus the correct one, "
                    "over the sets that are not empty (family E4)")
    rows = [[comparison["architecture"], comparison["first_arm"], comparison["first_predicted_class"], comparison["first_true_class"],
             rounded(comparison["first_value"], 3), rounded(comparison["second_value"], 3),
             with_interval(comparison, "difference", 3), rounded(comparison["p_value"], 4), rounded(comparison["p_value_holm"], 4),
             comparison["draws_in_which_it_existed"]]
            for comparison in rows_where(comparisons, family="E4", conformal_version=version)]
    lines += lay_out(["architecture", "arm", "predicted", "truly", "mean set length", "of the correct ones",
                      "difference [95% interval]", "p", "p (Holm)", "draws in which it existed"], rows)
    return lines


def lines_of_experiment_5(record, config, numbers, version):
    lines = heading("E5 (Figure 2). Within a predicted class, by set length: images, their true classes, and accuracy "
                    "(set length 0: the empty sets)")
    rows = []
    for model in record["models"]:
        for predicted in config["class_names"]:
            for length in range(len(config["class_names"]) + 1):
                wanted = {"conformal_version": version, "run_name": model["run_name"], "predicted_class": predicted,
                          "set_length": str(length)}
                images = the_row_where(numbers, statistic="count_by_predicted_and_length", **wanted)
                shares = [rounded(the_row_where(numbers, statistic="share_of_true_by_predicted_and_length", true_class=true,
                                                **wanted)["value"], 3)
                          for true in config["class_names"]]
                accuracy = the_row_where(numbers, statistic="accuracy_by_predicted_and_length", **wanted)
                rows.append([model["architecture"], model["arm"], predicted, length, with_interval(images, "value", 1)]
                            + shares + [with_interval(accuracy, "value", 3)])
    lines += lay_out(["architecture", "arm", "predicted", "set length", "images [95% interval]"]
                     + [f"share truly {name}" for name in config["class_names"]] + ["accuracy [95% interval]"], rows)
    return lines


def lines_of_experiment_6(comparisons, version):
    lines = heading("E6 (Table 4). Mean set length by predicted class, over the sets that are not empty: "
                    "dino minus supervised (family E6)")
    rows = [[comparison["architecture"], comparison["first_predicted_class"]] + comparison_cells(comparison)
            for comparison in rows_where(comparisons, family="E6", conformal_version=version)]
    lines += lay_out(["architecture", "predicted", "supervised", "dino", "difference [95% interval]", "p", "p (Holm)"], rows)
    return lines


def lines_of_the_central_claim(record, numbers, comparisons, version):
    tested = record["central_claim"]["tested_statistic"]
    lines = heading("The central claim (plan, section 9.7). Does the prediction set tell wrong predictions from right ones?")
    lines += [
        "    error detection by the length of non-empty sets: among the images whose set is not empty, the chance that a",
        "        wrong prediction has a longer set than a right one, ties counting half.",
        "    error detection by sets of one: every image. A set of exactly one class is read as a decisive answer, every",
        "        other set (empty, two or three classes) as not decisive. The number is the mean of two shares: of the wrong",
        "        predictions, the share that is not decisive; of the right predictions, the share that is decisive.",
        "    For both, 0.5 means the sets say nothing about whether a prediction is right, and 1 that they say everything.",
        f"    TESTED between the arms: {tested}. Everything else is reported without a test.",
        "",
    ]

    def table_of(statistics, headers):
        rows = []
        for model in record["models"]:
            wanted = {"conformal_version": version, "run_name": model["run_name"]}
            rows.append([model["architecture"], model["arm"]] + [
                with_interval(the_row_where(numbers, statistic=statistic, **wanted), "value", 3) for statistic in statistics])
        return lay_out(["architecture", "arm"] + headers, rows)

    lines += table_of(["error_detection_by_length_of_nonempty_sets", "error_detection_by_sets_of_one"],
                      ["error detection by the length of non-empty sets [95% interval]", "error detection by sets of one [95% interval]"])
    lines.append("")
    lines += table_of(["share_of_empty_sets", "share_of_sets_of_one", "accuracy_among_sets_of_one"],
                      ["share of empty sets [95% interval]", "share of sets of one [95% interval]",
                       "accuracy among sets of one [95% interval]"])
    lines.append("")
    lines += table_of(["share_of_wrong_without_a_set_of_one", "share_of_right_with_a_set_of_one"],
                      ["of the wrong: share without a set of one [95% interval]", "of the right: share with a set of one [95% interval]"])

    lines += ["", "    dino minus supervised (family claim: the tested statistic only):"]
    rows = [[comparison["architecture"], comparison["statistic"], "yes" if comparison["family"] == "claim" else "no"]
            + comparison_cells(comparison)
            for comparison in rows_where(comparisons, conformal_version=version)
            if comparison["family"] in ["claim", "claim_reported_without_a_test"]]
    lines += lay_out(["architecture", "statistic", "tested", "supervised", "dino", "difference [95% interval]", "p", "p (Holm)"], rows)
    return lines


def lines_of_the_families(record):
    lines = heading("Families for Holm's correction")
    rows = [[family, sizes["comparisons_in_this_run"], sizes["comparisons_in_the_plan"]]
            for family, sizes in record["families_for_holms_correction"].items()]
    lines += lay_out(["family, conformal version", "comparisons in this run", "comparisons in the plan"], rows)
    return lines


# --------------------------------------------------------------------------- the whole report

def report_lines(record, config, numbers, comparisons):
    lines = lines_of_the_top(record, config)
    lines += lines_of_experiment_1(record, config, numbers, comparisons)
    for version in MARGINAL_FIRST:
        banner = f"CONFORMAL VERSION: {version}: {WHAT_A_VERSION_IS[version]}"
        lines += ["", "", "#" * len(banner), banner, "#" * len(banner)]
        lines += lines_of_the_thresholds(record, config, version)
        lines += lines_of_experiment_2(record, config, numbers, comparisons, version)
        lines += lines_of_experiment_3(record, config, numbers, version)
        lines += lines_of_experiment_4(config, comparisons, version)
        lines += lines_of_experiment_5(record, config, numbers, version)
        lines += lines_of_experiment_6(comparisons, version)
        lines += lines_of_the_central_claim(record, numbers, comparisons, version)
    lines += ["", ""]
    lines += lines_of_the_families(record)
    return lines


def write_report(output_folder):
    """Read the saved files of an analysis and write report.txt next to them."""
    with open(os.path.join(output_folder, "analysis_record.json")) as record_file:
        record = json.load(record_file)
    with open(os.path.join(output_folder, "effective_config.json")) as config_file:
        config = json.load(config_file)["config"]
    numbers = read_csv_rows(os.path.join(output_folder, "numbers.csv"))
    comparisons = read_csv_rows(os.path.join(output_folder, "comparisons.csv"))
    lines = report_lines(record, config, numbers, comparisons)
    with open(os.path.join(output_folder, "report.txt"), "w") as report_file:
        report_file.write("\n".join(lines) + "\n")
