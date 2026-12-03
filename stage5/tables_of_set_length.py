"""
The tables in which the length of the prediction set (CPSL) is used as a signal: by predicted
class, by correctness, as a review rule, and compared between the two arms.
"""

from stage5.formatting import fixed, p_value, plain, signed, whole
from stage5.names import (BOTTOMRULE, MIDRULE, MODELS, NAME_OF_ARCHITECTURE, TOPRULE, bold, difference_cell,
                          model_name, p_value_in_tex, tabular, with_interval)
from stage5.saved_outputs import ARCHITECTURES, ARMS, CLASS_NAMES, one_row
from stage5.table_files import GeneratedTable, tex_row
from stage5.tables_of_classification import check_ssl_minus_supervised

# The three pairs of predicted classes, as (class A, class B); the tables give B minus A.
PAIRS_OF_PREDICTED_CLASSES = [("Normal", "Indeterminate"), ("Normal", "Severe"), ("Indeterminate", "Severe")]
# The two predicted classes whose correct and incorrect predictions are set side by side, and for each
# the true classes of its incorrect predictions in the order of the tables.
INCORRECT_TRUE_CLASSES = {"Normal": ["Indeterminate", "Severe"], "Severe": ["Normal", "Indeterminate"]}
SET_LENGTHS = ["1", "2", "3"]
MEASURES_OF_THE_REVIEW_RULE = [
    ("share_sent_to_review", ["Sent for", "review"]),
    ("accuracy_without_the_rule", ["Accuracy,", "all"]),
    ("accuracy_among_accepted", ["Accuracy,", "accepted"]),
    ("share_of_misclassified_sent_to_review", ["Errors sent", "for review"]),
    ("share_of_reviewed_that_warranted_review", ["Review", "warranted"]),
    ("of_the_class_not_to_miss_accepted_as_another", ["Severe accepted", "as other"]),
]
MEASURES_OF_THE_REVIEW_RULE_IN_THE_MAIN_TEXT = ["share_sent_to_review", "accuracy_among_accepted",
                                                "share_of_misclassified_sent_to_review",
                                                "of_the_class_not_to_miss_accepted_as_another"]


def images_predicted_as(numbers, architecture, arm, predicted_class):
    """The number of evaluation images predicted as a class, averaged over the splits (single threshold).
    The mean set length beside it is over the sets that are not empty; the function stops if a set was
    empty, because the two numbers would then not be about the same images."""
    of_class = {"conformal_version": "marginal", "architecture": architecture, "arm": arm, "predicted_class": predicted_class,
                "true_class": "", "set_length": ""}
    images = one_row(numbers, statistic="count_by_predicted", **of_class)["value"]
    not_empty = one_row(numbers, statistic="nonempty_sets_by_predicted", **of_class)["value"]
    if images != not_empty:
        raise ValueError(f"{model_name(architecture, arm)}, predicted {predicted_class}: {images} images but {not_empty} "
                         "sets that are not empty")
    return whole(images)


def images_predicted_and_truly(numbers, architecture, arm, predicted_class, true_class):
    """As `images_predicted_as`, for the images predicted as one class whose true class is another (or the same)."""
    of_group = {"conformal_version": "marginal", "architecture": architecture, "arm": arm,
                "predicted_class": predicted_class, "true_class": true_class, "set_length": ""}
    images = one_row(numbers, statistic="count_by_predicted_and_true", **of_group)["value"]
    not_empty = one_row(numbers, statistic="nonempty_sets_by_predicted_and_true", **of_group)["value"]
    if images != not_empty:
        raise ValueError(f"{model_name(architecture, arm)}, predicted {predicted_class}, truly {true_class}: {images} "
                         f"images but {not_empty} sets that are not empty")
    return whole(images)


def predicted_class_setlengths(numbers, comparisons, architectures, table_name, document):
    """Mean CPSL of the images predicted as each class, compared between the classes within a model: the 18
    comparisons of family E2, single threshold (main text, label predicted_class_setlengths, for the
    DenseNet121; supplement, label predicted_class_setlengths_appendix, for the two other architectures)."""
    columns = ["model", "class_a", "mean_a", "images_a", "class_b", "mean_b", "images_b", "difference", "interval_low",
               "interval_high", "adjusted_p"]
    rows, lines = [], [TOPRULE, tex_row([bold("Model"), bold("Pred Class A, Mean (N)"), bold("Pred Class B, Mean (N)"),
                                         bold(r"Difference B $-$ A [95\% CI]"), bold("Adj. $p$")])]
    for architecture in architectures:
        for arm in ARMS:
            lines.append(MIDRULE)
            for number, (class_a, class_b) in enumerate(PAIRS_OF_PREDICTED_CLASSES):
                # In comparisons.csv the difference is the first side minus the second, so B is the first side.
                saved = one_row(comparisons, family="E2", conformal_version="marginal", architecture=architecture,
                                first_arm=arm, second_arm=arm, first_predicted_class=class_b, second_predicted_class=class_a)
                row = {"model": model_name(architecture, arm),
                       "class_a": class_a, "mean_a": fixed(saved["second_value"], 2),
                       "images_a": images_predicted_as(numbers, architecture, arm, class_a),
                       "class_b": class_b, "mean_b": fixed(saved["first_value"], 2),
                       "images_b": images_predicted_as(numbers, architecture, arm, class_b),
                       "difference": signed(saved["difference"], 2), "interval_low": plain(saved["interval_low"], 2),
                       "interval_high": plain(saved["interval_high"], 2), "adjusted_p": p_value(saved["p_value_holm"])}
                rows.append(row)
                lines.append(tex_row([
                    row["model"] if number == 0 else "",
                    f"{class_a}, {row['mean_a']} ({row['images_a']})", f"{class_b}, {row['mean_b']} ({row['images_b']})",
                    difference_cell(row),
                    p_value_in_tex(row["adjusted_p"])]))
    lines.append(BOTTOMRULE)
    return GeneratedTable(table_name, document, columns, rows, tabular("lcccc", lines))


def model_confidence_by_pred_class(numbers, comparisons, architectures, table_name, document):
    """Mean CPSL of the images predicted as Normal and as Severe, by their true class; the incorrect groups
    are compared with the correct one: the 24 comparisons of family E4, single threshold (main text,
    label model_confidence_by_pred_class; supplement, label model_confidence_by_pred_class_appendix)."""
    columns = ["model", "predicted", "ground_truth", "mean", "images", "difference", "interval_low", "interval_high",
               "adjusted_p"]
    rows, lines = [], [TOPRULE, tex_row([bold("Model"), bold("Predicted"), bold("Ground Truth"), bold("Mean (N)"),
                                         bold(r"Difference [95\% CI]"), bold("Adj. $p$")])]
    for architecture in architectures:
        for arm in ARMS:
            lines.append(MIDRULE)
            first_of_its_model = True
            for predicted_class, incorrect_true_classes in INCORRECT_TRUE_CLASSES.items():
                reference_mean = None
                for true_class in incorrect_true_classes:
                    saved = one_row(comparisons, family="E4", conformal_version="marginal", architecture=architecture,
                                    first_arm=arm, first_predicted_class=predicted_class, first_true_class=true_class)
                    if (saved["second_arm"], saved["second_predicted_class"], saved["second_true_class"]) != \
                            (arm, predicted_class, predicted_class):
                        raise ValueError(f"{model_name(architecture, arm)}: the comparison of predicted {predicted_class}, "
                                         f"truly {true_class} is not against the correctly predicted images")
                    if reference_mean is None:
                        reference_mean = saved["second_value"]
                        row = {"model": model_name(architecture, arm), "predicted": predicted_class,
                               "ground_truth": predicted_class, "mean": fixed(reference_mean, 2),
                               "images": images_predicted_and_truly(numbers, architecture, arm, predicted_class, predicted_class),
                               "difference": "", "interval_low": "", "interval_high": "", "adjusted_p": ""}
                        rows.append(row)
                        lines.append(tex_row([row["model"] if first_of_its_model else "", predicted_class, predicted_class,
                                              f"{row['mean']} ({row['images']})", "Ref", ""]))
                        first_of_its_model = False
                    elif saved["second_value"] != reference_mean:
                        raise ValueError(f"{model_name(architecture, arm)}, predicted {predicted_class}: the two comparisons "
                                         "do not have the same reference group")
                    row = {"model": model_name(architecture, arm), "predicted": predicted_class, "ground_truth": true_class,
                           "mean": fixed(saved["first_value"], 2),
                           "images": images_predicted_and_truly(numbers, architecture, arm, predicted_class, true_class),
                           "difference": signed(saved["difference"], 2), "interval_low": plain(saved["interval_low"], 2),
                           "interval_high": plain(saved["interval_high"], 2), "adjusted_p": p_value(saved["p_value_holm"])}
                    rows.append(row)
                    lines.append(tex_row(["", predicted_class, true_class, f"{row['mean']} ({row['images']})",
                                          difference_cell(row), p_value_in_tex(row["adjusted_p"])]))
    lines.append(BOTTOMRULE)
    return GeneratedTable(table_name, document, columns, rows, tabular("lllccc", lines))


def accuracy_by_setlength(numbers, architectures, table_name, document):
    """Accuracy of the images predicted as Normal and as Severe, by the length of their prediction set, with
    the number of images, single threshold (main text, label accuracy_by_setlength; supplement, label
    accuracy_by_setlength_appendix)."""
    columns = ["model", "predicted", "set_length", "accuracy", "interval_low", "interval_high", "images"]
    rows, lines = [], [TOPRULE, tex_row([bold("Model"), bold("Predicted")]
                                        + [bold(f"CPSL = {length}") for length in SET_LENGTHS])]
    for architecture in architectures:
        for arm in ARMS:
            lines.append(MIDRULE)
            for number, predicted_class in enumerate(INCORRECT_TRUE_CLASSES):
                cells = [model_name(architecture, arm) if number == 0 else "", predicted_class]
                for set_length in SET_LENGTHS:
                    of_group = {"conformal_version": "marginal", "architecture": architecture, "arm": arm,
                                "predicted_class": predicted_class, "true_class": "", "set_length": set_length}
                    accuracy = one_row(numbers, statistic="accuracy_by_predicted_and_length", **of_group)
                    images = whole(one_row(numbers, statistic="count_by_predicted_and_length", **of_group)["value"])
                    rows.append({"model": model_name(architecture, arm), "predicted": predicted_class, "set_length": set_length,
                                 "accuracy": fixed(accuracy["value"], 2), "interval_low": fixed(accuracy["interval_low"], 2),
                                 "interval_high": fixed(accuracy["interval_high"], 2), "images": images})
                    cells.append(with_interval(accuracy["value"], accuracy["interval_low"], accuracy["interval_high"], 2)
                                 + f" ({images})")
                lines.append(tex_row(cells))
    lines.append(BOTTOMRULE)
    return GeneratedTable(table_name, document, columns, rows, tabular("llccc", lines))


def cpsl_by_predicted_and_true(numbers):
    """Mean CPSL of the images of each predicted class and each true class, with the number of images, for
    all six models, single threshold (supplement, label cpsl_by_predicted_and_true). These are the nine
    cells of the figure of the main text, for every model."""
    columns = ["model", "predicted"]
    for true_class in CLASS_NAMES:
        columns += [f"mean_truly_{true_class}", f"images_truly_{true_class}"]
    rows, lines = [], [TOPRULE, tex_row([bold("Model"), bold("Predicted")] + [bold(f"Truly {name}") for name in CLASS_NAMES])]
    for architecture, arm in MODELS:
        lines.append(MIDRULE)
        for number, predicted_class in enumerate(CLASS_NAMES):
            row = {"model": model_name(architecture, arm), "predicted": predicted_class}
            cells = [row["model"] if number == 0 else "", predicted_class]
            for true_class in CLASS_NAMES:
                mean = one_row(numbers, conformal_version="marginal", architecture=architecture, arm=arm,
                               statistic="mean_length_of_nonempty_sets_by_predicted_and_true",
                               predicted_class=predicted_class, true_class=true_class)["value"]
                row[f"mean_truly_{true_class}"] = fixed(mean, 2)
                row[f"images_truly_{true_class}"] = images_predicted_and_truly(numbers, architecture, arm, predicted_class,
                                                                             true_class)
                cells.append(f"{row[f'mean_truly_{true_class}']} ({row[f'images_truly_{true_class}']})")
            rows.append(row)
            lines.append(tex_row(cells))
    lines.append(BOTTOMRULE)
    return GeneratedTable("cpsl_by_predicted_and_true", "supplement", columns, rows, tabular("llccc", lines))


# --------------------------------------------------------------------------- the review rule

def review_rule_rows(additions, version, statistics):
    """For each model, the saved rows of the named measures of the review rule, and the CSV rows made from them."""
    saved_rows_of_each_model, rows = [], []
    for architecture, arm in MODELS:
        saved_rows = [one_row(additions, conformal_version=version, architecture=architecture, arm=arm, statistic=statistic)
                      for statistic in statistics]
        row = {"model": model_name(architecture, arm)}
        for statistic, saved in zip(statistics, saved_rows):
            row[statistic] = fixed(saved["value"], 3)
            row[statistic + "_low"], row[statistic + "_high"] = fixed(saved["interval_low"], 3), fixed(saved["interval_high"], 3)
        saved_rows_of_each_model.append(saved_rows)
        rows.append(row)
    columns = ["model"] + [statistic + ending for statistic in statistics for ending in ["", "_low", "_high"]]
    return columns, rows, saved_rows_of_each_model


def heading_lines_of_the_review_rule(statistics):
    """The two heading lines: each measure's heading is written on two lines."""
    words = dict(MEASURES_OF_THE_REVIEW_RULE)
    return [tex_row([""] + [bold(words[statistic][0]) for statistic in statistics]),
            tex_row([bold("Model")] + [bold(words[statistic][1]) for statistic in statistics])]


def review_rule(additions):
    """The review rule (a set of exactly one class is accepted, every other image is sent for review), single
    threshold: four measures with their intervals (main text, label review_rule)."""
    statistics = MEASURES_OF_THE_REVIEW_RULE_IN_THE_MAIN_TEXT
    columns, rows, saved_rows_of_each_model = review_rule_rows(additions, "marginal", statistics)
    lines = [TOPRULE] + heading_lines_of_the_review_rule(statistics) + [MIDRULE]
    for row, saved_rows in zip(rows, saved_rows_of_each_model):
        lines.append(tex_row([row["model"]] + [with_interval(saved["value"], saved["interval_low"], saved["interval_high"], 3)
                                               for saved in saved_rows]))
    lines.append(BOTTOMRULE)
    return GeneratedTable("review_rule", "main", columns, rows, tabular("lcccc", lines))


def review_rule_full(additions, version, table_name):
    """The review rule, all six measures, for one conformal version, with the intervals on a second line
    (supplement, labels review_rule_single_full and review_rule_per_class)."""
    statistics = [statistic for statistic, _ in MEASURES_OF_THE_REVIEW_RULE]
    columns, rows, _ = review_rule_rows(additions, version, statistics)
    lines = [TOPRULE] + heading_lines_of_the_review_rule(statistics) + [MIDRULE]
    for row in rows:
        lines.append(tex_row([row["model"]] + [row[statistic] for statistic in statistics]))
        lines.append(tex_row([""] + [r"{\scriptsize [" + f"{row[statistic + '_low']}, {row[statistic + '_high']}" + "]}"
                                     for statistic in statistics], end=r"\\[2pt]"))
    lines.append(BOTTOMRULE)
    return GeneratedTable(table_name, "supplement", columns, rows, tabular("lcccccc", lines))


# --------------------------------------------------------------------------- the two arms compared

def ssl_sl_pred_set_lengths(numbers, comparisons):
    """Mean CPSL by predicted class, the self-supervised model against the supervised one: the nine
    comparisons of family E6, single threshold (main text, label ssl_sl_pred_set_lengths)."""
    columns = ["model", "predicted", "sl_mean", "sl_images", "ssl_mean", "ssl_images", "difference", "interval_low",
               "interval_high", "p", "adjusted_p"]
    rows, lines = [], [TOPRULE, tex_row([bold("Model"), bold("Predicted"), bold("SL (N)"), bold("SSL (N)"),
                                         bold(r"Difference [95\% CI]"), bold("$p$"), bold("Adj. $p$")])]
    for architecture in ARCHITECTURES:
        lines.append(MIDRULE)
        for number, predicted_class in enumerate(CLASS_NAMES):
            saved = one_row(comparisons, family="E6", conformal_version="marginal", architecture=architecture,
                            first_predicted_class=predicted_class)
            check_ssl_minus_supervised(saved)
            row = {"model": NAME_OF_ARCHITECTURE[architecture], "predicted": predicted_class,
                   "sl_mean": fixed(saved["second_value"], 2),
                   "sl_images": images_predicted_as(numbers, architecture, "supervised", predicted_class),
                   "ssl_mean": fixed(saved["first_value"], 2),
                   "ssl_images": images_predicted_as(numbers, architecture, "dino", predicted_class),
                   "difference": signed(saved["difference"], 2), "interval_low": plain(saved["interval_low"], 2),
                   "interval_high": plain(saved["interval_high"], 2),
                   "p": p_value(saved["p_value"]), "adjusted_p": p_value(saved["p_value_holm"])}
            rows.append(row)
            lines.append(tex_row([row["model"] if number == 0 else "", predicted_class,
                                  f"{row['sl_mean']} ({row['sl_images']})", f"{row['ssl_mean']} ({row['ssl_images']})",
                                  difference_cell(row),
                                  p_value_in_tex(row["p"]), p_value_in_tex(row["adjusted_p"])]))
    lines.append(BOTTOMRULE)
    return GeneratedTable("ssl_sl_pred_set_lengths", "main", columns, rows, tabular("llccccc", lines))


def ssl_sl_error_detection(comparisons):
    """How well CPSL tells incorrect from correct predictions, the self-supervised model against the supervised
    one: the three tested comparisons of the central claim, single threshold (main text, label
    ssl_sl_error_detection)."""
    columns = ["model", "sl", "ssl", "difference", "interval_low", "interval_high", "p", "adjusted_p"]
    rows, lines = [], [TOPRULE, tex_row([bold("Model"), bold("SL"), bold("SSL"), bold(r"Difference [95\% CI]"), bold("$p$"),
                                         bold("Adj. $p$")]), MIDRULE]
    for architecture in ARCHITECTURES:
        saved = one_row(comparisons, family="claim", conformal_version="marginal", architecture=architecture,
                        statistic="error_detection_by_length_of_nonempty_sets")
        check_ssl_minus_supervised(saved)
        row = {"model": NAME_OF_ARCHITECTURE[architecture], "sl": fixed(saved["second_value"], 2),
               "ssl": fixed(saved["first_value"], 2), "difference": signed(saved["difference"], 2),
               "interval_low": plain(saved["interval_low"], 2), "interval_high": plain(saved["interval_high"], 2),
               "p": p_value(saved["p_value"]), "adjusted_p": p_value(saved["p_value_holm"])}
        rows.append(row)
        lines.append(tex_row([row["model"], row["sl"], row["ssl"],
                              difference_cell(row),
                              p_value_in_tex(row["p"]), p_value_in_tex(row["adjusted_p"])]))
    lines.append(BOTTOMRULE)
    return GeneratedTable("ssl_sl_error_detection", "main", columns, rows, tabular("lccccc", lines))
