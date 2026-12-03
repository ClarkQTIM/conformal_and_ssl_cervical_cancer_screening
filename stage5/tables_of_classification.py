"""
The tables of classification performance: AUC of the two arms, performance by class, and
performance within each study.
"""

import decimal

from stage5.formatting import fixed, lowest_and_highest, p_value, plain, signed, whole
from stage5.names import (BOTTOMRULE, MIDRULE, MODELS, NAME_OF_ARCHITECTURE, TOPRULE, bold, difference_cell,
                          group_heading, model_name, p_value_in_tex, tabular, with_interval)
from stage5.saved_outputs import ARCHITECTURES, STUDIES, one_row
from stage5.table_files import GeneratedTable, tex_row

# The two classes that are each set against the two others.
CLASSES_AGAINST_THE_REST = ["Normal", "Severe"]
MEASURES = [("sensitivity", "Sensitivity"), ("specificity", "Specificity"),
            ("positive_predictive_value", "PPV"), ("negative_predictive_value", "NPV")]
NOT_DEFINED = "--"


def check_ssl_minus_supervised(comparison):
    """Stop unless the saved difference is the self-supervised arm minus the supervised arm."""
    if comparison["first_arm"] != "dino" or comparison["second_arm"] != "supervised":
        raise ValueError(f"expected a comparison of dino (first) against supervised (second), found "
                         f"{comparison['first_arm']} against {comparison['second_arm']}")


def ssl_sl_performance(comparisons):
    """AUC of the supervised and the self-supervised model and their difference (main text, label ssl_sl_performance).

    One row for each architecture and class: the comparisons of family E1 in comparisons.csv.
    """
    columns = ["model", "class", "sl", "ssl", "difference", "interval_low", "interval_high", "p", "adjusted_p"]
    rows, lines = [], [TOPRULE, tex_row([bold("Model"), bold("Class"), bold("SL"), bold("SSL"),
                                         bold(r"Difference [95\% CI]"), bold("$p$"), bold("Adj. $p$")])]
    for architecture in ARCHITECTURES:
        lines.append(MIDRULE)
        for number, class_name in enumerate(CLASSES_AGAINST_THE_REST):
            saved = one_row(comparisons, family="E1", statistic="auc_against_the_rest", architecture=architecture,
                            first_true_class=class_name)
            check_ssl_minus_supervised(saved)
            row = {"model": NAME_OF_ARCHITECTURE[architecture], "class": class_name,
                   "sl": fixed(saved["second_value"], 3), "ssl": fixed(saved["first_value"], 3),
                   "difference": signed(saved["difference"], 3), "interval_low": plain(saved["interval_low"], 3),
                   "interval_high": plain(saved["interval_high"], 3),
                   "p": p_value(saved["p_value"]), "adjusted_p": p_value(saved["p_value_holm"])}
            rows.append(row)
            lines.append(tex_row([row["model"] if number == 0 else "", class_name, row["sl"], row["ssl"],
                                  difference_cell(row),
                                  p_value_in_tex(row["p"]), p_value_in_tex(row["adjusted_p"])]))
    lines.append(BOTTOMRULE)
    return GeneratedTable("ssl_sl_performance", "main", columns, rows, tabular("llccccc", lines))


def classwise_performance(additions):
    """Sensitivity, specificity and predictive values of each model, for Normal and for Severe against the
    two other classes, with resampling intervals (main text, label classwise_performance)."""
    columns = ["model", "class"]
    for statistic, _ in MEASURES:
        columns += [statistic, statistic + "_low", statistic + "_high"]
    rows = []
    for architecture, arm in MODELS:
        for class_name in CLASSES_AGAINST_THE_REST:
            row = {"model": model_name(architecture, arm), "class": class_name}
            for statistic, _ in MEASURES:
                saved = one_row(additions, conformal_version="none", architecture=architecture, arm=arm,
                                statistic=statistic, true_class=class_name)
                row[statistic] = fixed(saved["value"], 2)
                row[statistic + "_low"] = fixed(saved["interval_low"], 2)
                row[statistic + "_high"] = fixed(saved["interval_high"], 2)
            rows.append(row)
    lines = [TOPRULE, tex_row([bold("Model"), bold("Class")] + [bold(heading) for _, heading in MEASURES]), MIDRULE]
    for number, row in enumerate(rows):
        first_of_its_model = number % len(CLASSES_AGAINST_THE_REST) == 0
        first_of_its_architecture = number % (2 * len(CLASSES_AGAINST_THE_REST)) == 0
        if first_of_its_architecture and number > 0:
            lines.append(MIDRULE)
        cells = [row["model"] if first_of_its_model else "", row["class"]]
        cells += [f"{row[statistic]} [{row[statistic + '_low']}, {row[statistic + '_high']}]" for statistic, _ in MEASURES]
        lines.append(tex_row(cells))
    lines.append(BOTTOMRULE)
    return GeneratedTable("classwise_performance", "main", columns, rows, tabular("llcccc", lines))


def denominator_of(by_study, study, statistic, class_name):
    """The images and women behind a share within a study. They do not depend on the model for sensitivity
    and specificity, whose denominators are the truly positive and the truly negative images; the function
    stops if the six models do not agree."""
    found = set()
    for architecture, arm in MODELS:
        saved = one_row(by_study, study=study, architecture=architecture, arm=arm, statistic=statistic,
                        true_class=class_name)
        found.add((saved["images_in_the_denominator"], saved["women_in_the_denominator"]))
    if len(found) != 1:
        raise ValueError(f"{study}, {statistic} of {class_name}: the models have different denominators, {sorted(found)}")
    images, women = found.pop()
    return whole(images), whole(women)


def range_over_models(texts, decimals):
    """ "0.059--0.278": the lowest and the highest of the six models; one number if all are printed the same."""
    lowest, highest = lowest_and_highest(texts, lambda text: fixed(text, decimals))
    return lowest if lowest == highest else f"{lowest}--{highest}"


def performance_by_study(by_study):
    """Within each study: the range over the six models of sensitivity and specificity, for Normal and for
    Severe (main text, label performance_by_study). "Truly" is the number of images of the class in the
    study, with the number of women they belong to."""
    columns = ["study"]
    for class_name in CLASSES_AGAINST_THE_REST:
        columns += [f"{class_name}_images", f"{class_name}_women"]
        for statistic in ["sensitivity", "specificity"]:
            columns += [f"{class_name}_{statistic}_lowest", f"{class_name}_{statistic}_highest"]
    rows, lines = [], []
    for study in STUDIES:
        row, cells = {"study": study}, [study]
        for class_name in CLASSES_AGAINST_THE_REST:
            images, women = denominator_of(by_study, study, "sensitivity", class_name)
            row[f"{class_name}_images"], row[f"{class_name}_women"] = images, women
            cells.append(f"{images} ({women})")
            for statistic in ["sensitivity", "specificity"]:
                values = [one_row(by_study, study=study, architecture=architecture, arm=arm, statistic=statistic,
                                  true_class=class_name)["value"] for architecture, arm in MODELS]
                lowest, highest = lowest_and_highest(values, lambda text: fixed(text, 3))
                row[f"{class_name}_{statistic}_lowest"], row[f"{class_name}_{statistic}_highest"] = lowest, highest
                cells.append(range_over_models(values, 3))
        rows.append(row)
        lines.append(tex_row(cells))
    head = [TOPRULE,
            r" & \multicolumn{3}{c}{\textbf{Normal}} & \multicolumn{3}{c}{\textbf{Severe}} \\",
            r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
            tex_row([bold("Study")] + [bold("Truly"), bold("Sensitivity"), bold("Specificity")] * 2),
            MIDRULE]
    return GeneratedTable("performance_by_study", "main", columns, rows, tabular("lcccccc", head + lines + [BOTTOMRULE]))


def by_study_full(by_study, class_name, table_name):
    """Within each study and for each model: sensitivity, specificity and predictive values of one class
    against the two others, with Wilson intervals (supplement, labels by_study_normal_full and
    by_study_severe_full).

    A predictive value has no value when no image of the study was predicted as (or as other than) the
    class; the saved file then says "nan" with a denominator of 0 images, and the table prints "--".
    """
    columns = ["study", "model"]
    for statistic, _ in MEASURES:
        columns += [statistic, statistic + "_low", statistic + "_high"]
    rows, lines = [], [TOPRULE, tex_row([bold("Model")] + [bold(heading) for _, heading in MEASURES])]
    for study in STUDIES:
        positive_images, positive_women = denominator_of(by_study, study, "sensitivity", class_name)
        negative_images, negative_women = denominator_of(by_study, study, "specificity", class_name)
        lines.append(MIDRULE)
        lines.append(group_heading(5, f"{study}: {positive_images} truly ``{class_name}'' images of {positive_women} women; "
                                      f"{negative_images} other images of {negative_women} women"))
        for architecture, arm in MODELS:
            row, cells = {"study": study, "model": model_name(architecture, arm)}, [model_name(architecture, arm)]
            for statistic, _ in MEASURES:
                saved = one_row(by_study, study=study, architecture=architecture, arm=arm, statistic=statistic,
                                true_class=class_name)
                if saved["value"] == "nan" and saved["images_in_the_denominator"] == "0":
                    row[statistic] = row[statistic + "_low"] = row[statistic + "_high"] = ""
                    cells.append(NOT_DEFINED)
                    continue
                row[statistic] = fixed(saved["value"], 3)
                row[statistic + "_low"] = fixed(saved["wilson_interval_low"], 3)
                row[statistic + "_high"] = fixed(saved["wilson_interval_high"], 3)
                cells.append(with_interval(saved["value"], saved["wilson_interval_low"], saved["wilson_interval_high"], 3))
            rows.append(row)
            lines.append(tex_row(cells))
    lines.append(BOTTOMRULE)
    return GeneratedTable(table_name, "supplement", columns, rows, tabular("lcccc", lines))


def predicted_normal_by_study(by_study):
    """For each model: how many images of each study it predicted as Normal, how many in all, and the share
    of them that came from NHS (supplement, label predicted_normal_by_study).

    The number of images of a study predicted as Normal is saved as the denominator of the positive
    predictive value of Normal in that study. The total and the share are worked out here from those
    saved counts: the total is their sum over the five studies, the share is the count of NHS divided
    by the total. These are the only numbers of stage 5 that are a sum or a quotient of saved numbers.
    """
    study_of_the_share = "NHS"
    columns = ["model"] + [f"predicted_Normal_{study}" for study in STUDIES] + ["predicted_Normal_all", "share_from_NHS"]
    rows = []
    for architecture, arm in MODELS:
        counts = {study: one_row(by_study, study=study, architecture=architecture, arm=arm,
                                 statistic="positive_predictive_value", true_class="Normal")["images_in_the_denominator"]
                  for study in STUDIES}
        total = sum(int(count) for count in counts.values())
        if total == 0:
            raise ValueError(f"{model_name(architecture, arm)}: no image was predicted as Normal, so there is no share")
        row = {"model": model_name(architecture, arm)}
        for study in STUDIES:
            row[f"predicted_Normal_{study}"] = whole(counts[study])
        row["predicted_Normal_all"] = whole(str(total))
        row["share_from_NHS"] = fixed(str(decimal.Decimal(counts[study_of_the_share]) / decimal.Decimal(total)), 3)
        rows.append(row)
    lines = [TOPRULE, tex_row([bold("Model")] + [bold(study) for study in STUDIES] + [bold("All"), bold("From NHS")]), MIDRULE]
    lines += [tex_row([row[column] for column in columns]) for row in rows]
    lines.append(BOTTOMRULE)
    return GeneratedTable("predicted_normal_by_study", "supplement", columns, rows, tabular("lccccccc", lines))
