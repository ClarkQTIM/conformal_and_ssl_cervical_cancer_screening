"""
The table that sets the main results of the five training seeds side by side.

Each seed's six models were analysed separately, in the same way. For each seed the table gives
counts of comparisons (how many were significant, and in which direction) and the lowest and
highest value over the six models of a few results. A count is a count of rows of that seed's
comparisons.csv; nothing is tested across the seeds.
"""

from stage5.formatting import as_decimal, fixed, lowest_and_highest
from stage5.names import BOTTOMRULE, MIDRULE, MODELS, TOPRULE, bold, group_heading, tabular
from stage5.saved_outputs import one_row, rows_of
from stage5.table_files import GeneratedTable, tex_row

SIGNIFICANCE_LEVEL = "0.05"
# How many comparisons each family has; the row headings of the table say these numbers.
COMPARISONS_IN_A_FAMILY = {"E1": 6, "E2": 18, "E4": 24, "E6": 9, "claim": 3}


def family(outputs, name):
    """The tested comparisons of one family of a seed; for the families about prediction sets, those with a
    single threshold. Stops unless the family has the number of comparisons the table's headings say."""
    version = "none" if name == "E1" else "marginal"
    found = rows_of(outputs["comparisons"], family=name, conformal_version=version, tested="yes")
    if len(found) != COMPARISONS_IN_A_FAMILY[name]:
        raise ValueError(f"family {name}: {len(found)} comparisons, expected {COMPARISONS_IN_A_FAMILY[name]}")
    return found


def is_significant(comparison):
    return as_decimal(comparison["p_value_holm"]) < as_decimal(SIGNIFICANCE_LEVEL)


def count(comparisons, direction, significant_only):
    """How many comparisons have a difference above zero (direction "+") or below zero ("-"), among all of
    them or among the significant ones."""
    chosen = [comparison for comparison in comparisons if not significant_only or is_significant(comparison)]
    if direction == "+":
        return sum(1 for comparison in chosen if as_decimal(comparison["difference"]) > 0)
    return sum(1 for comparison in chosen if as_decimal(comparison["difference"]) < 0)


def two_counts(comparisons, first_direction):
    """ "1 / 0": the significant comparisons in one direction, then in the other."""
    other = "-" if first_direction == "+" else "+"
    return f"{count(comparisons, first_direction, True)} / {count(comparisons, other, True)}"


def range_over_models(saved_rows):
    """ "0.903--0.905": the lowest and highest value of the six models, three decimals."""
    if len(saved_rows) != len(MODELS):
        raise ValueError(f"expected one row for each of the {len(MODELS)} models, found {len(saved_rows)}")
    lowest, highest = lowest_and_highest([saved["value"] for saved in saved_rows], lambda text: fixed(text, 3))
    return lowest if lowest == highest else f"{lowest}--{highest}"


def models_with_severe_coverage_below(outputs, nominal_coverage):
    covered = rows_of(outputs["additions"], conformal_version="marginal", statistic="coverage_by_true", true_class="Severe")
    if len(covered) != len(MODELS):
        raise ValueError(f"expected one coverage of Severe for each of the {len(MODELS)} models, found {len(covered)}")
    return sum(1 for saved in covered if as_decimal(saved["value"]) < nominal_coverage)


def models_ordered_normal_severe_indeterminate(outputs):
    """How many models have a mean CPSL that is lowest for the images predicted Normal, then Severe, then Indeterminate."""
    ordered = 0
    for architecture, arm in MODELS:
        mean = {predicted_class: as_decimal(one_row(
            outputs["numbers"], conformal_version="marginal", architecture=architecture, arm=arm,
            statistic="mean_length_of_nonempty_sets_by_predicted", predicted_class=predicted_class)["value"])
            for predicted_class in ["Normal", "Severe", "Indeterminate"]}
        if mean["Normal"] < mean["Severe"] < mean["Indeterminate"]:
            ordered += 1
    return ordered


def results_of_one_seed(outputs, nominal_coverage):
    """The cell of each row of the table for one seed, by the row's heading."""
    additions, numbers = outputs["additions"], outputs["numbers"]

    def of_additions(statistic, **more):
        return rows_of(additions, conformal_version="marginal", statistic=statistic, **more)

    incorrect_groups = family(outputs, "E4")
    return {
        "AUC sig., SSL higher / lower (of 6)": two_counts(family(outputs, "E1"), "+"),
        "Coverage, all images": range_over_models(of_additions("coverage")),
        "Coverage, Severe images": range_over_models(of_additions("coverage_by_true", true_class="Severe")),
        "Severe coverage below 0.90 (of 6 models)": str(models_with_severe_coverage_below(outputs, nominal_coverage)),
        "Models with CPSL ordered N $<$ S $<$ I (of 6)": str(models_ordered_normal_severe_indeterminate(outputs)),
        "Predicted-class differences sig. (of 18)": str(sum(1 for comparison in family(outputs, "E2")
                                                            if is_significant(comparison))),
        "Incorrect groups with higher CPSL (of 24)": str(count(incorrect_groups, "+", False)),
        r"\quad of which sig.": str(count(incorrect_groups, "+", True)),
        "Accuracy at CPSL $=1$, predicted Normal": range_over_models(rows_of(
            numbers, conformal_version="marginal", statistic="accuracy_by_predicted_and_length", predicted_class="Normal",
            set_length="1")),
        "Review rule: sent for review": range_over_models(of_additions("share_sent_to_review")),
        "Review rule: accuracy, accepted": range_over_models(of_additions("accuracy_among_accepted")),
        "CPSL sig., SSL shorter / longer (of 9)": two_counts(family(outputs, "E6"), "-"),
        "Error detection sig., SSL better / worse (of 3)": two_counts(family(outputs, "claim"), "+"),
    }


# The rows of the table under their group headings; each group names the section of the main text it belongs to.
GROUPS = [
    (r"Classification performance (Section~\ref{sec:ssl_ls_performance})", ["AUC sig., SSL higher / lower (of 6)"]),
    (r"Validity of the prediction sets (Section~\ref{sec:validity_composition})",
     ["Coverage, all images", "Coverage, Severe images", "Severe coverage below 0.90 (of 6 models)"]),
    (r"Set length as a signal (Section~\ref{sec:set_length_signal})",
     ["Models with CPSL ordered N $<$ S $<$ I (of 6)", "Predicted-class differences sig. (of 18)",
      "Incorrect groups with higher CPSL (of 24)", r"\quad of which sig.", "Accuracy at CPSL $=1$, predicted Normal",
      "Review rule: sent for review", "Review rule: accuracy, accepted"]),
    (r"Effect of SSL on the prediction sets (Section~\ref{sec:ssl_conformal})",
     ["CPSL sig., SSL shorter / longer (of 9)", "Error detection sig., SSL better / worse (of 3)"]),
]


def reproducibility(outputs_of_each_seed, nominal_coverage):
    """The main results of each seed side by side, single threshold (main text, label reproducibility)."""
    if fixed(str(nominal_coverage), 2) != "0.90":
        raise ValueError(f"the nominal coverage is {nominal_coverage}; a row heading of the table says 0.90")
    seeds = sorted(outputs_of_each_seed)
    results = {seed: results_of_one_seed(outputs_of_each_seed[seed], nominal_coverage) for seed in seeds}
    columns = ["result"] + [f"seed_{seed}" for seed in seeds]
    rows, lines = [], [TOPRULE, tex_row([bold("Result")] + [bold(f"Seed {seed}") for seed in seeds])]
    for heading, results_of_the_group in GROUPS:
        lines += [MIDRULE, group_heading(len(columns), heading)]
        for result in results_of_the_group:
            row = {"result": result}
            for seed in seeds:
                row[f"seed_{seed}"] = results[seed][result]
            rows.append(row)
            lines.append(tex_row([row[column] for column in columns]))
    if len(rows) != len(results[seeds[0]]):
        raise ValueError("a result of the seeds is not in the table")
    lines.append(BOTTOMRULE)
    return GeneratedTable("reproducibility", "main", columns, rows, tabular("l" + "c" * len(seeds), lines))
