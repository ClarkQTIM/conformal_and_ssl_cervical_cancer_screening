"""
The tables about the prediction sets themselves: coverage, which sets occur, and the sets within
each study and each true class.
"""

import decimal

from stage5.formatting import as_decimal, complement, fixed, lowest_and_highest, signed, whole
from stage5.names import (BOTTOMRULE, LETTER_OF_CLASS, MIDRULE, MODELS, NAME_OF_ARCHITECTURE, NAME_OF_ARM, TOPRULE, bold,
                          group_heading, model_name, set_in_tex, set_in_the_files, signed_in_text, tabular, with_interval)
from stage5.saved_outputs import ARCHITECTURES, ARMS, CLASS_NAMES, STUDIES, one_row
from stage5.table_files import GeneratedTable, tex_row

VERSIONS = [("marginal", "Single threshold"), ("class_conditional", "One threshold per class")]
EMPTY_SET = []
# Every set that can occur, in the order of the tables.
SETS_OF_ONE_TO_THREE = [["Normal"], ["Indeterminate"], ["Severe"], ["Normal", "Indeterminate"], ["Indeterminate", "Severe"],
                        ["Normal", "Severe"], ["Normal", "Indeterminate", "Severe"]]
# For each true class: the four sets that contain it, in the order of the supplementary tables.
SETS_THAT_CONTAIN = {
    "Normal": [["Normal"], ["Normal", "Indeterminate"], ["Normal", "Severe"], ["Normal", "Indeterminate", "Severe"]],
    "Indeterminate": [["Indeterminate"], ["Normal", "Indeterminate"], ["Indeterminate", "Severe"],
                      ["Normal", "Indeterminate", "Severe"]],
    "Severe": [["Severe"], ["Indeterminate", "Severe"], ["Normal", "Severe"], ["Normal", "Indeterminate", "Severe"]],
}
BELOW, ABOVE = r"$\downarrow$", r"$\uparrow$"


def nominal_coverage_of(additions_record):
    """One minus alpha, the level the prediction sets are calibrated for (0.90 for alpha = 0.10)."""
    return 1 - decimal.Decimal(str(additions_record["alpha"]))


def side_of_the_nominal_level(interval_low, interval_high, nominal_coverage):
    """ "below" if the whole interval lies below the nominal level, "above" if the whole interval lies above
    it, otherwise "". Decided on the saved numbers, before rounding."""
    if as_decimal(interval_high) < nominal_coverage:
        return "below"
    if as_decimal(interval_low) > nominal_coverage:
        return "above"
    return ""


def coverage(additions, nominal_coverage):
    """Coverage over all images and within each true class, for both conformal versions (main text, label coverage).

    With a single threshold, the coverage within a true class is given with its resampling interval and
    marked when the interval lies wholly below or above the nominal level. The coverage over all images,
    and every coverage with one threshold per class, is held near the nominal level by construction and
    is given without an interval (supplement, "Resampling").
    """
    columns = ["thresholds", "model", "all_images"]
    for class_name in CLASS_NAMES:
        columns += [f"truly_{class_name}", f"truly_{class_name}_low", f"truly_{class_name}_high", f"truly_{class_name}_side"]
    rows, lines = [], [TOPRULE, tex_row([bold("Model"), bold("All images")] + [bold(f"Truly {name}") for name in CLASS_NAMES])]
    for version, heading in VERSIONS:
        lines += [MIDRULE, group_heading(5, heading)]
        for architecture, arm in MODELS:
            of_model = {"conformal_version": version, "architecture": architecture, "arm": arm}
            row = {"thresholds": heading, "model": model_name(architecture, arm),
                   "all_images": fixed(one_row(additions, statistic="coverage", **of_model)["value"], 3)}
            cells = [row["model"], row["all_images"]]
            for class_name in CLASS_NAMES:
                saved = one_row(additions, statistic="coverage_by_true", true_class=class_name, **of_model)
                row[f"truly_{class_name}"] = fixed(saved["value"], 3)
                if version != "marginal":
                    row[f"truly_{class_name}_low"] = row[f"truly_{class_name}_high"] = row[f"truly_{class_name}_side"] = ""
                    cells.append(row[f"truly_{class_name}"])
                    continue
                side = side_of_the_nominal_level(saved["interval_low"], saved["interval_high"], nominal_coverage)
                row[f"truly_{class_name}_low"] = fixed(saved["interval_low"], 3)
                row[f"truly_{class_name}_high"] = fixed(saved["interval_high"], 3)
                row[f"truly_{class_name}_side"] = side
                cell = with_interval(saved["value"], saved["interval_low"], saved["interval_high"], 3)
                cells.append(cell + {"below": " " + BELOW, "above": " " + ABOVE, "": ""}[side])
            rows.append(row)
            lines.append(tex_row(cells))
    lines.append(BOTTOMRULE)
    return GeneratedTable("coverage", "main", columns, rows, tabular("lcccc", lines))


# --------------------------------------------------------------------------- within each study

STATISTICS_BY_STUDY = ["coverage", "coverage_minus_expected", "mean_length_of_nonempty_sets", "mean_length_minus_expected"]


def of_study(sets_by_study, study, architecture, arm, statistic):
    return one_row(sets_by_study, study=study, architecture=architecture, arm=arm, statistic=statistic, true_class="")


def sets_by_study(sets_by_study_rows):
    """Coverage and mean set length within each study: the lowest and the highest of the six models, and the
    same for the difference from the value expected from the study's class mix (main text, label sets_by_study)."""
    formats = {"coverage": lambda text: fixed(text, 3), "coverage_minus_expected": lambda text: signed(text, 3),
               "mean_length_of_nonempty_sets": lambda text: fixed(text, 2),
               "mean_length_minus_expected": lambda text: signed(text, 2)}
    columns = ["study", "women", "images"]
    for statistic in STATISTICS_BY_STUDY:
        columns += [statistic + "_lowest", statistic + "_highest"]
    rows, lines = [], []
    for study in STUDIES:
        saved_rows = {statistic: [of_study(sets_by_study_rows, study, architecture, arm, statistic)
                                  for architecture, arm in MODELS] for statistic in STATISTICS_BY_STUDY}
        sizes = {(saved["women_of_the_study"], saved["images_of_the_study"]) for saved in saved_rows["coverage"]}
        if len(sizes) != 1:
            raise ValueError(f"{study}: the models were analysed on different numbers of women or images, {sorted(sizes)}")
        women, images = sizes.pop()
        row = {"study": study, "women": whole(women), "images": whole(images)}
        cells = [study, row["women"], row["images"]]
        for statistic in STATISTICS_BY_STUDY:
            lowest, highest = lowest_and_highest([saved["value"] for saved in saved_rows[statistic]], formats[statistic])
            row[statistic + "_lowest"], row[statistic + "_highest"] = lowest, highest
            in_tex = [text if text[0] not in "+-" else f"${text[0]}${text[1:]}" for text in (lowest, highest)]
            cells.append(in_tex[0] if lowest == highest else f"{in_tex[0]} to {in_tex[1]}")
        rows.append(row)
        lines.append(tex_row(cells))
    head = [TOPRULE, tex_row(["Study", "Women", "Images", "Coverage", "Coverage minus expected", "Mean set length",
                              "Length minus expected"]), MIDRULE]
    return GeneratedTable("sets_by_study", "main", columns, rows, tabular("lrrcccc", head + lines + [BOTTOMRULE]))


def signed_with_interval_in_text(saved, decimals):
    """For example "$-$0.108 [$-$0.145, $-$0.074]", with the resampling interval."""
    return (f"{signed_in_text(saved['value'], decimals)} [{signed_in_text(saved['resampling_interval_low'], decimals)}, "
            f"{signed_in_text(saved['resampling_interval_high'], decimals)}]")


def sets_by_study_full(sets_by_study_rows):
    """Coverage and mean set length within each study, for each model (supplement, label sets_by_study_full).

    Coverage has its Wilson interval; the mean set length and the two differences from the value
    expected from the class mix have the resampling interval (supplement, "Wilson intervals").
    """
    columns = ["model", "arm", "study", "coverage", "coverage_wilson_low", "coverage_wilson_high", "coverage_expected",
               "coverage_minus_expected", "coverage_minus_expected_low", "coverage_minus_expected_high",
               "mean_set_length", "mean_set_length_low", "mean_set_length_high",
               "length_minus_expected", "length_minus_expected_low", "length_minus_expected_high"]
    rows, lines = [], []
    for architecture, arm in MODELS:
        if len(lines) > 0:
            lines.append(r"\addlinespace")
        for study in STUDIES:
            covered = of_study(sets_by_study_rows, study, architecture, arm, "coverage")
            expected = of_study(sets_by_study_rows, study, architecture, arm, "coverage_expected_from_the_class_mix")
            covered_minus = of_study(sets_by_study_rows, study, architecture, arm, "coverage_minus_expected")
            length = of_study(sets_by_study_rows, study, architecture, arm, "mean_length_of_nonempty_sets")
            length_minus = of_study(sets_by_study_rows, study, architecture, arm, "mean_length_minus_expected")
            rows.append({
                "model": NAME_OF_ARCHITECTURE[architecture], "arm": NAME_OF_ARM[arm], "study": study,
                "coverage": fixed(covered["value"], 3),
                "coverage_wilson_low": fixed(covered["wilson_interval_low"], 3),
                "coverage_wilson_high": fixed(covered["wilson_interval_high"], 3),
                "coverage_expected": fixed(expected["value"], 3),
                "coverage_minus_expected": signed(covered_minus["value"], 3),
                "coverage_minus_expected_low": signed(covered_minus["resampling_interval_low"], 3),
                "coverage_minus_expected_high": signed(covered_minus["resampling_interval_high"], 3),
                "mean_set_length": fixed(length["value"], 2),
                "mean_set_length_low": fixed(length["resampling_interval_low"], 2),
                "mean_set_length_high": fixed(length["resampling_interval_high"], 2),
                "length_minus_expected": signed(length_minus["value"], 2),
                "length_minus_expected_low": signed(length_minus["resampling_interval_low"], 2),
                "length_minus_expected_high": signed(length_minus["resampling_interval_high"], 2),
            })
            lines.append(tex_row([
                NAME_OF_ARCHITECTURE[architecture], NAME_OF_ARM[arm], study,
                with_interval(covered["value"], covered["wilson_interval_low"], covered["wilson_interval_high"], 3),
                fixed(expected["value"], 3),
                signed_with_interval_in_text(covered_minus, 3),
                with_interval(length["value"], length["resampling_interval_low"], length["resampling_interval_high"], 2),
                signed_with_interval_in_text(length_minus, 2),
            ]))
    head = [TOPRULE, tex_row(["Model", "Arm", "Study", "Coverage", "Expected", "Coverage minus expected", "Mean set length",
                              "Length minus expected"]), MIDRULE]
    return GeneratedTable("sets_by_study_full", "supplement", columns, rows, tabular("lllccccc", head + lines + [BOTTOMRULE]))


# --------------------------------------------------------------------------- which sets occur

def set_composition(additions):
    """The share of evaluation images that receive each prediction set, single threshold (main text, label
    set_composition). The table has no column for the empty set, so the function stops if one occurred."""
    columns = ["model"] + [set_in_the_files(names) for names in SETS_OF_ONE_TO_THREE]
    rows = []
    for architecture, arm in MODELS:
        of_model = {"conformal_version": "marginal", "architecture": architecture, "arm": arm, "statistic": "share_by_set"}
        share_of_the_empty_set = one_row(additions, set=set_in_the_files(EMPTY_SET), **of_model)["value"]
        if as_decimal(share_of_the_empty_set) != 0:
            raise ValueError(f"{model_name(architecture, arm)}: the empty set occurred (share {share_of_the_empty_set}), "
                             "and the table has no column for it")
        row = {"model": model_name(architecture, arm)}
        for names in SETS_OF_ONE_TO_THREE:
            row[set_in_the_files(names)] = fixed(one_row(additions, set=set_in_the_files(names), **of_model)["value"], 3)
        rows.append(row)
    lines = [TOPRULE, tex_row([bold("Model")] + [bold(set_in_tex(names)) for names in SETS_OF_ONE_TO_THREE]), MIDRULE]
    lines += [tex_row([row[column] for column in columns]) for row in rows]
    lines.append(BOTTOMRULE)
    return GeneratedTable("set_composition", "main", columns, rows, tabular("lccccccc", lines))


def prediction_sets(additions, version, table_name):
    """Every possible prediction set: the number of evaluation images that receive it and its share, with
    resampling intervals, for one conformal version (supplement, labels prediction_sets_single and
    prediction_sets_per_class). The last row of a model is the share of the sets of two or three classes
    that contain the Indeterminate class."""
    columns = ["model", "set"]
    for arm in ARMS:
        name = NAME_OF_ARM[arm].lower()
        columns += [f"{name}_images", f"{name}_images_low", f"{name}_images_high",
                    f"{name}_proportion", f"{name}_proportion_low", f"{name}_proportion_high"]
    rows, lines = [], [TOPRULE, r" & & \multicolumn{2}{c}{\textbf{SL}} & \multicolumn{2}{c}{\textbf{SSL}} \\",
                       tex_row([bold("Model"), bold("Set")] + [bold("Images"), bold("Proportion")] * len(ARMS))]
    for architecture in ARCHITECTURES:
        lines.append(MIDRULE)
        for number, names in enumerate([EMPTY_SET] + SETS_OF_ONE_TO_THREE):
            row = {"model": NAME_OF_ARCHITECTURE[architecture], "set": set_in_the_files(names)}
            cells = [row["model"] if number == 0 else "", set_in_tex(names)]
            for arm in ARMS:
                name = NAME_OF_ARM[arm].lower()
                of_set = {"conformal_version": version, "architecture": architecture, "arm": arm, "set": set_in_the_files(names)}
                images = one_row(additions, statistic="count_by_set", **of_set)
                share = one_row(additions, statistic="share_by_set", **of_set)
                row[f"{name}_images"], row[f"{name}_images_low"] = whole(images["value"]), whole(images["interval_low"])
                row[f"{name}_images_high"] = whole(images["interval_high"])
                row[f"{name}_proportion"] = fixed(share["value"], 3)
                row[f"{name}_proportion_low"] = fixed(share["interval_low"], 3)
                row[f"{name}_proportion_high"] = fixed(share["interval_high"], 3)
                cells.append(f"{row[f'{name}_images']} [{row[f'{name}_images_low']}, {row[f'{name}_images_high']}]")
                cells.append(with_interval(share["value"], share["interval_low"], share["interval_high"], 3))
            rows.append(row)
            lines.append(tex_row(cells))
        row = {"model": NAME_OF_ARCHITECTURE[architecture], "set": "with Indeterminate, of the sets of two or three classes"}
        cells = ["", "with I"]
        for arm in ARMS:
            name = NAME_OF_ARM[arm].lower()
            share = one_row(additions, conformal_version=version, architecture=architecture, arm=arm,
                            statistic="share_of_sets_of_two_or_three_with_the_middle_class")
            row[f"{name}_images"] = row[f"{name}_images_low"] = row[f"{name}_images_high"] = ""
            row[f"{name}_proportion"], row[f"{name}_proportion_low"] = fixed(share["value"], 3), fixed(share["interval_low"], 3)
            row[f"{name}_proportion_high"] = fixed(share["interval_high"], 3)
            cells += ["", with_interval(share["value"], share["interval_low"], share["interval_high"], 3)]
        rows.append(row)
        lines.append(tex_row(cells))
    lines.append(BOTTOMRULE)
    return GeneratedTable(table_name, "supplement", columns, rows, tabular("llcccc", lines))


# --------------------------------------------------------------------------- by true class

def share_of_set_within_true(additions, version, architecture, arm, true_class, names):
    return one_row(additions, conformal_version=version, architecture=architecture, arm=arm,
                   statistic="share_of_set_within_true", true_class=true_class, set=set_in_the_files(names))


def share_without_the_true_class(additions, version, architecture, arm, true_class):
    """The share of the images of a true class whose set does not contain that class, with its interval:
    one minus the coverage of the class. The lower end of its interval is one minus the upper end of the
    coverage's interval, and the other way round. Returns (value, low, high) as texts with all digits."""
    saved = one_row(additions, conformal_version=version, architecture=architecture, arm=arm,
                    statistic="coverage_by_true", true_class=true_class)
    return complement(saved["value"]), complement(saved["interval_high"]), complement(saved["interval_low"])


def sets_by_true_class(additions):
    """For the truly Normal and the truly Severe images, single threshold: the share whose set is the true
    class alone, the true class with Indeterminate, all three classes, or a set without the true class
    (main text, label sets_by_true_class)."""
    headings = ["alone", "with_Indeterminate", "all_three", "not_in_the_set"]
    columns = ["true_class", "model"]
    for heading in headings:
        columns += [heading, heading + "_low", heading + "_high"]
    lines = [TOPRULE,
             tex_row(["", bold("True class"), bold("True class and"), bold("All three"), bold("True class")]),
             tex_row([bold("Model"), bold("alone"), bold("Indeterminate"), bold("classes"), bold("not in the set")])]
    rows = []
    for true_class in ["Normal", "Severe"]:
        sets = [[true_class], sorted([true_class, "Indeterminate"], key=CLASS_NAMES.index), CLASS_NAMES]
        lines += [MIDRULE, group_heading(5, f"Truly {true_class} images")]
        for architecture, arm in MODELS:
            triples = []
            for names in sets:
                saved = share_of_set_within_true(additions, "marginal", architecture, arm, true_class, names)
                triples.append((saved["value"], saved["interval_low"], saved["interval_high"]))
            triples.append(share_without_the_true_class(additions, "marginal", architecture, arm, true_class))
            row = {"true_class": true_class, "model": model_name(architecture, arm)}
            for heading, (value, low, high) in zip(headings, triples):
                row[heading], row[heading + "_low"], row[heading + "_high"] = fixed(value, 3), fixed(low, 3), fixed(high, 3)
            rows.append(row)
            lines.append(tex_row([row["model"]] + [with_interval(value, low, high, 3) for value, low, high in triples]))
    lines.append(BOTTOMRULE)
    return GeneratedTable("sets_by_true_class", "main", columns, rows, tabular("lcccc", lines))


def sets_by_true_class_full(additions, version, table_name):
    """For the images of each true class: the share that received each of the four sets that contain the
    class, with intervals on a second line (supplement, labels sets_by_true_class_single_full and
    sets_by_true_class_per_class). With a single threshold there is a fifth column, the share whose set
    does not contain the class; with one threshold per class that share is held near alpha by
    construction and is not shown."""
    with_the_rest = version == "marginal"
    number_of_columns = 6 if with_the_rest else 5
    columns = ["true_class", "model", "set", "share", "share_low", "share_high"]
    rows, lines = [], [TOPRULE]
    for true_class in CLASS_NAMES:
        if len(lines) > 1:
            lines.append(MIDRULE)
        lines.append(group_heading(number_of_columns, f"Truly ``{true_class}'' images"))
        lines.append(tex_row([bold("Model")] + [bold(set_in_tex(names)) for names in SETS_THAT_CONTAIN[true_class]]
                             + ([bold(f"Without {LETTER_OF_CLASS[true_class]}")] if with_the_rest else [])))
        lines.append(MIDRULE)
        for architecture, arm in MODELS:
            triples = []
            for names in SETS_THAT_CONTAIN[true_class]:
                saved = share_of_set_within_true(additions, version, architecture, arm, true_class, names)
                triples.append((set_in_the_files(names), saved["value"], saved["interval_low"], saved["interval_high"]))
            if with_the_rest:
                triples.append(("without the true class",) + share_without_the_true_class(additions, version, architecture, arm,
                                                                                          true_class))
            for set_name, value, low, high in triples:
                rows.append({"true_class": true_class, "model": model_name(architecture, arm), "set": set_name,
                             "share": fixed(value, 3), "share_low": fixed(low, 3), "share_high": fixed(high, 3)})
            lines.append(tex_row([model_name(architecture, arm)] + [fixed(value, 3) for _, value, _, _ in triples]))
            lines.append(tex_row([""] + [r"{\scriptsize [" + f"{fixed(low, 3)}, {fixed(high, 3)}" + "]}"
                                         for _, _, low, high in triples], end=r"\\[2pt]"))
    lines.append(BOTTOMRULE)
    return GeneratedTable(table_name, "supplement", columns, rows, tabular("l" + "c" * (number_of_columns - 1), lines))
