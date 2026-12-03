"""
The supplementary tables that give, for all training seeds, what the tables of the primary seed give
for one: every model of every seed on its own row.

Each table here is put together from the rows that the table of one seed is made of: the function
of that table is called once for each seed, with that seed's saved outputs, and its rows are laid
out under one another. No number is looked up or formatted a second time, so a row of the primary
seed in these tables cannot differ from the same row in the primary seed's own table.

Where a table of one seed gives a difference with its interval and p-value on a row of its own,
some tables here give the difference with its adjusted p-value only, in brackets, to keep 30
models on one page; the captions say so.
"""

from stage5 import tables_of_classification, tables_of_set_length, tables_of_the_sets
from stage5.names import (BOTTOMRULE, MIDRULE, MODELS, NAME_OF_ARCHITECTURE, NAME_OF_ARM, TOPRULE, bold, difference_cell,
                          model_name, p_value_in_tex, tabular)
from stage5.saved_outputs import ARCHITECTURES, CLASS_NAMES, STUDIES
from stage5.table_files import GeneratedTable, tex_row
from stage5.tables_of_set_length import INCORRECT_TRUE_CLASSES, MEASURES_OF_THE_REVIEW_RULE_IN_THE_MAIN_TEXT, \
    PAIRS_OF_PREDICTED_CLASSES

DOCUMENT = "supplement"
SINGLE_THRESHOLD = "Single threshold"


def with_seed(seed, row):
    """A CSV row with the seed as its first column."""
    return dict([("seed", str(seed))] + list(row.items()))


def lines_of_seeds(cells_of_each_seed):
    """The body of a table: the rows of each seed under one another, a rule between two seeds, and the seed
    written on the first row of its block. `cells_of_each_seed` maps a seed to its rows, each a list of cells."""
    lines = []
    for seed in sorted(cells_of_each_seed):
        lines.append(MIDRULE)
        for number, cells in enumerate(cells_of_each_seed[seed]):
            lines.append(tex_row([str(seed) if number == 0 else ""] + cells))
    return lines


def only_at_the_start_of_a_run(texts):
    """The texts with every repeat of the one before it blanked: a model's name is printed on its first row only."""
    return [text if number == 0 or text != texts[number - 1] else "" for number, text in enumerate(texts)]


def difference_with_adjusted_p(row):
    """For example "$+0.69$ (0.004)": a difference with its sign and, in brackets, its adjusted p-value."""
    return f"${row['difference']}$ ({p_value_in_tex(row['adjusted_p'])})"


def all_seeds_auc(outputs_of_each_seed):
    """AUC of the supervised and the self-supervised model and their difference, for every seed
    (label all_seeds_auc). The rows of a seed are those of the main text's table ssl_sl_performance."""
    rows, cells_of_each_seed = [], {}
    for seed in sorted(outputs_of_each_seed):
        outputs = outputs_of_each_seed[seed]
        of_seed = tables_of_classification.ssl_sl_performance(outputs["comparisons"]).rows
        rows += [with_seed(seed, row) for row in of_seed]
        models = only_at_the_start_of_a_run([row["model"] for row in of_seed])
        cells_of_each_seed[seed] = [
            [model, row["class"], row["sl"], row["ssl"], difference_cell(row), p_value_in_tex(row["p"]),
             p_value_in_tex(row["adjusted_p"])] for model, row in zip(models, of_seed)]
    head = [TOPRULE, tex_row([bold("Seed"), bold("Model"), bold("Class"), bold("SL"), bold("SSL"),
                              bold(r"Difference [95\% CI]"), bold("$p$"), bold("Adj. $p$")])]
    lines = head + lines_of_seeds(cells_of_each_seed) + [BOTTOMRULE]
    return GeneratedTable("all_seeds_auc", DOCUMENT, list(rows[0].keys()), rows, tabular("cllccccc", lines))


def all_seeds_coverage(outputs_of_each_seed, nominal_coverage):
    """Coverage over all images and within each true class with a single threshold, for every model of every
    seed (label all_seeds_coverage). The rows of a seed are the single-threshold rows of the main text's
    table coverage, with the same marks."""
    marks = {"below": " " + tables_of_the_sets.BELOW, "above": " " + tables_of_the_sets.ABOVE, "": ""}
    rows, cells_of_each_seed = [], {}
    for seed in sorted(outputs_of_each_seed):
        outputs = outputs_of_each_seed[seed]
        of_seed = [row for row in tables_of_the_sets.coverage(outputs["additions"], nominal_coverage).rows
                   if row["thresholds"] == SINGLE_THRESHOLD]
        if len(of_seed) != len(MODELS):
            raise ValueError(f"seed {seed}: expected the coverage of {len(MODELS)} models, found {len(of_seed)}")
        cells_of_each_seed[seed] = []
        for row in of_seed:
            row = {column: text for column, text in row.items() if column != "thresholds"}
            rows.append(with_seed(seed, row))
            cells = [row["model"], row["all_images"]]
            for class_name in CLASS_NAMES:
                name = f"truly_{class_name}"
                cells.append(f"{row[name]} [{row[name + '_low']}, {row[name + '_high']}]" + marks[row[name + "_side"]])
            cells_of_each_seed[seed].append(cells)
    head = [TOPRULE, tex_row([bold("Seed"), bold("Model"), bold("All images")] + [bold(f"Truly {name}") for name in CLASS_NAMES])]
    lines = head + lines_of_seeds(cells_of_each_seed) + [BOTTOMRULE]
    return GeneratedTable("all_seeds_coverage", DOCUMENT, list(rows[0].keys()), rows, tabular("clcccc", lines))


def all_seeds_coverage_by_study(outputs_of_each_seed):
    """Coverage within each study with a single threshold, for every model of every seed (label
    all_seeds_coverage_by_study). The numbers of a seed are the coverages of the table sets_by_study_full;
    their intervals are left out here."""
    columns = ["seed", "model"] + [f"coverage_{study}" for study in STUDIES]
    rows, cells_of_each_seed = [], {}
    for seed in sorted(outputs_of_each_seed):
        outputs = outputs_of_each_seed[seed]
        of_seed = tables_of_the_sets.sets_by_study_full(outputs["sets_by_study"]).rows
        cells_of_each_seed[seed] = []
        for architecture, arm in MODELS:
            coverage_in = {row["study"]: row["coverage"] for row in of_seed
                           if (row["model"], row["arm"]) == (NAME_OF_ARCHITECTURE[architecture], NAME_OF_ARM[arm])}
            if sorted(coverage_in) != sorted(STUDIES):
                raise ValueError(f"seed {seed}, {model_name(architecture, arm)}: coverage found for {sorted(coverage_in)}")
            row = {"seed": str(seed), "model": model_name(architecture, arm)}
            for study in STUDIES:
                row[f"coverage_{study}"] = coverage_in[study]
            rows.append(row)
            cells_of_each_seed[seed].append([row["model"]] + [coverage_in[study] for study in STUDIES])
    head = [TOPRULE, tex_row([bold("Seed"), bold("Model")] + [bold(study) for study in STUDIES])]
    lines = head + lines_of_seeds(cells_of_each_seed) + [BOTTOMRULE]
    return GeneratedTable("all_seeds_coverage_by_study", DOCUMENT, columns, rows, tabular("cl" + "c" * len(STUDIES), lines))


def all_seeds_cpsl_by_predicted_class(outputs_of_each_seed):
    """Mean CPSL of the images predicted as each class, and the three differences between the classes with
    their adjusted p-values, for every model of every seed (label all_seeds_cpsl_by_predicted_class). The
    numbers of a seed are those of the tables predicted_class_setlengths of that seed, for all three
    architectures."""
    columns = ["seed", "model"] + [f"mean_{name}" for name in CLASS_NAMES]
    for class_a, class_b in PAIRS_OF_PREDICTED_CLASSES:
        columns += [f"{class_b}_minus_{class_a}", f"{class_b}_minus_{class_a}_adjusted_p"]
    rows, cells_of_each_seed = [], {}
    for seed in sorted(outputs_of_each_seed):
        outputs = outputs_of_each_seed[seed]
        of_seed = tables_of_set_length.predicted_class_setlengths(outputs["numbers"], outputs["comparisons"], ARCHITECTURES,
                                                                  "of one seed", DOCUMENT).rows
        cells_of_each_seed[seed] = []
        for architecture, arm in MODELS:
            pairs = {(row["class_a"], row["class_b"]): row for row in of_seed if row["model"] == model_name(architecture, arm)}
            if sorted(pairs) != sorted(PAIRS_OF_PREDICTED_CLASSES):
                raise ValueError(f"seed {seed}, {model_name(architecture, arm)}: comparisons found for {sorted(pairs)}")
            # Each class is on one side of two comparisons; both must give the same mean.
            mean = {}
            for (class_a, class_b), pair in pairs.items():
                for class_name, text in [(class_a, pair["mean_a"]), (class_b, pair["mean_b"])]:
                    if mean.setdefault(class_name, text) != text:
                        raise ValueError(f"seed {seed}, {model_name(architecture, arm)}: two means for predicted {class_name}")
            row = {"seed": str(seed), "model": model_name(architecture, arm)}
            for class_name in CLASS_NAMES:
                row[f"mean_{class_name}"] = mean[class_name]
            cells = [row["model"]] + [mean[class_name] for class_name in CLASS_NAMES]
            for class_a, class_b in PAIRS_OF_PREDICTED_CLASSES:
                pair = pairs[(class_a, class_b)]
                row[f"{class_b}_minus_{class_a}"] = pair["difference"]
                row[f"{class_b}_minus_{class_a}_adjusted_p"] = pair["adjusted_p"]
                cells.append(difference_with_adjusted_p(pair))
            rows.append(row)
            cells_of_each_seed[seed].append(cells)
    head = [TOPRULE,
            r" & & \multicolumn{3}{c}{\textbf{Mean CPSL, predicted}} & \multicolumn{3}{c}{\textbf{Difference (adj. $p$)}} \\",
            r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
            tex_row([bold("Seed"), bold("Model"), bold("N"), bold("I"), bold("S"), bold("I $-$ N"), bold("S $-$ N"),
                     bold("S $-$ I")])]
    lines = head + lines_of_seeds(cells_of_each_seed) + [BOTTOMRULE]
    return GeneratedTable("all_seeds_cpsl_by_predicted_class", DOCUMENT, columns, rows, tabular("clcccccc", lines))


def all_seeds_cpsl_of_incorrect_groups(outputs_of_each_seed):
    """For the images predicted Normal and predicted Severe: mean CPSL of each incorrectly predicted group
    minus that of the correctly predicted group, with the adjusted p-value, for every model of every seed
    (label all_seeds_cpsl_of_incorrect_groups). The numbers of a seed are those of the tables
    model_confidence_by_pred_class of that seed, for all three architectures."""
    groups = [(predicted, true) for predicted, true_classes in INCORRECT_TRUE_CLASSES.items() for true in true_classes]
    columns = ["seed", "model"]
    for predicted, true in groups:
        columns += [f"predicted_{predicted}_truly_{true}", f"predicted_{predicted}_truly_{true}_adjusted_p"]
    rows, cells_of_each_seed = [], {}
    for seed in sorted(outputs_of_each_seed):
        outputs = outputs_of_each_seed[seed]
        of_seed = tables_of_set_length.model_confidence_by_pred_class(
            outputs["numbers"], outputs["comparisons"], ARCHITECTURES, "of one seed", DOCUMENT).rows
        cells_of_each_seed[seed] = []
        for architecture, arm in MODELS:
            compared = {(row["predicted"], row["ground_truth"]): row for row in of_seed
                        if row["model"] == model_name(architecture, arm) and row["difference"] != ""}
            if sorted(compared) != sorted(groups):
                raise ValueError(f"seed {seed}, {model_name(architecture, arm)}: comparisons found for {sorted(compared)}")
            row, cells = {"seed": str(seed), "model": model_name(architecture, arm)}, [model_name(architecture, arm)]
            for predicted, true in groups:
                row[f"predicted_{predicted}_truly_{true}"] = compared[(predicted, true)]["difference"]
                row[f"predicted_{predicted}_truly_{true}_adjusted_p"] = compared[(predicted, true)]["adjusted_p"]
                cells.append(difference_with_adjusted_p(compared[(predicted, true)]))
            rows.append(row)
            cells_of_each_seed[seed].append(cells)
    head = [TOPRULE,
            r" & & \multicolumn{2}{c}{\textbf{Predicted Normal, truly}} & "
            r"\multicolumn{2}{c}{\textbf{Predicted Severe, truly}} \\",
            r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
            tex_row([bold("Seed"), bold("Model")] + [bold(true) for _, true in groups])]
    lines = head + lines_of_seeds(cells_of_each_seed) + [BOTTOMRULE]
    return GeneratedTable("all_seeds_cpsl_of_incorrect_groups", DOCUMENT, columns, rows, tabular("clcccc", lines))


def all_seeds_review_rule(outputs_of_each_seed):
    """The review rule with a single threshold, four measures with their intervals, for every model of every
    seed (label all_seeds_review_rule). The rows of a seed are those of the main text's table review_rule."""
    statistics = MEASURES_OF_THE_REVIEW_RULE_IN_THE_MAIN_TEXT
    rows, cells_of_each_seed = [], {}
    for seed in sorted(outputs_of_each_seed):
        outputs = outputs_of_each_seed[seed]
        _, of_seed, _ = tables_of_set_length.review_rule_rows(outputs["additions"], "marginal", statistics)
        rows += [with_seed(seed, row) for row in of_seed]
        cells_of_each_seed[seed] = [
            [row["model"]] + [f"{row[statistic]} [{row[statistic + '_low']}, {row[statistic + '_high']}]"
                              for statistic in statistics] for row in of_seed]
    first_line, second_line = tables_of_set_length.heading_lines_of_the_review_rule(statistics)
    head = [TOPRULE, " & " + first_line, bold("Seed") + " & " + second_line]
    lines = head + lines_of_seeds(cells_of_each_seed) + [BOTTOMRULE]
    return GeneratedTable("all_seeds_review_rule", DOCUMENT, list(rows[0].keys()), rows, tabular("clcccc", lines))


def all_seeds_ssl_sl_set_lengths(outputs_of_each_seed):
    """Mean CPSL by predicted class, the self-supervised model against the supervised one, for every seed
    (label all_seeds_ssl_sl_set_lengths). The rows of a seed are those of the main text's table
    ssl_sl_pred_set_lengths."""
    rows, cells_of_each_seed = [], {}
    for seed in sorted(outputs_of_each_seed):
        outputs = outputs_of_each_seed[seed]
        of_seed = tables_of_set_length.ssl_sl_pred_set_lengths(outputs["numbers"], outputs["comparisons"]).rows
        rows += [with_seed(seed, row) for row in of_seed]
        models = only_at_the_start_of_a_run([row["model"] for row in of_seed])
        cells_of_each_seed[seed] = [
            [model, row["predicted"], f"{row['sl_mean']} ({row['sl_images']})", f"{row['ssl_mean']} ({row['ssl_images']})",
             difference_cell(row), p_value_in_tex(row["p"]), p_value_in_tex(row["adjusted_p"])]
            for model, row in zip(models, of_seed)]
    head = [TOPRULE, tex_row([bold("Seed"), bold("Model"), bold("Predicted"), bold("SL (N)"), bold("SSL (N)"),
                              bold(r"Difference [95\% CI]"), bold("$p$"), bold("Adj. $p$")])]
    lines = head + lines_of_seeds(cells_of_each_seed) + [BOTTOMRULE]
    return GeneratedTable("all_seeds_ssl_sl_set_lengths", DOCUMENT, list(rows[0].keys()), rows, tabular("cllccccc", lines))


def all_seeds_ssl_sl_error_detection(outputs_of_each_seed):
    """How well CPSL tells incorrect from correct predictions, the self-supervised model against the supervised
    one, for every seed (label all_seeds_ssl_sl_error_detection). The rows of a seed are those of the main
    text's table ssl_sl_error_detection."""
    rows, cells_of_each_seed = [], {}
    for seed in sorted(outputs_of_each_seed):
        outputs = outputs_of_each_seed[seed]
        of_seed = tables_of_set_length.ssl_sl_error_detection(outputs["comparisons"]).rows
        rows += [with_seed(seed, row) for row in of_seed]
        cells_of_each_seed[seed] = [[row["model"], row["sl"], row["ssl"], difference_cell(row), p_value_in_tex(row["p"]),
                                     p_value_in_tex(row["adjusted_p"])] for row in of_seed]
    head = [TOPRULE, tex_row([bold("Seed"), bold("Model"), bold("SL"), bold("SSL"), bold(r"Difference [95\% CI]"),
                              bold("$p$"), bold("Adj. $p$")])]
    lines = head + lines_of_seeds(cells_of_each_seed) + [BOTTOMRULE]
    return GeneratedTable("all_seeds_ssl_sl_error_detection", DOCUMENT, list(rows[0].keys()), rows, tabular("clccccc", lines))
