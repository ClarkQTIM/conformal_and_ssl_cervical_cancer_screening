"""
One table over the training seeds (analysis plan, section 9.8).

Why this file exists
--------------------
The paper's six experiments are done on the seed 0 models (stage4/six_experiments.py). One
fine-tuning run per arm cannot say whether a difference between the two arms belongs to the
arms or to those two runs. The plan therefore repeats the whole analysis for the runs of seeds
1 to 4 and puts the comparisons between the arms side by side, with their mean and standard
deviation over the seeds. This module does that last step, the putting side by side. It is
descriptive: it runs no test and gives no interval over the seeds.

What it reads
-------------
For each seed, the folder of one finished analysis: `comparisons.csv`, `analysis_record.json`
and `effective_config.json`. Nothing else, and no prediction.

Which comparisons are in the table
----------------------------------
Every comparison in which the SSL arm is set against the supervised arm of the same
architecture: the differences of E1 (AUC), of E6 (mean set length by predicted class) and of
the central claim (the tested number, and the numbers reported with it without a test). A
difference is always SSL minus supervised, taken within a seed. The comparisons of E2 and E4
are made within one model and are not in the table.

What it checks before it writes anything
----------------------------------------
- every analysis is finished, is not a smoke test, and has both arms of every architecture;
- the runs in the analysis listed under seed k are runs of seed k;
- the analyses differ in nothing but their models: the same settings, the same partition, the
  same numbers of images and women, and the same splits (the hash of `splits.csv`);
- every analysis has the same comparisons.

What it writes, into a new folder
---------------------------------
table_over_seeds.csv    one row for each comparison, with all digits
table_over_seeds.txt    the same laid out for reading; it holds means and shares only
table_record.json       what was read (with hashes), from which commits, and when

Usage
-----
    python stage4/table_over_seeds.py --config configs/stage4_table_over_seeds.json
"""

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from common.run_records import current_git_commit_of_clean_repo, sha256_of_file, write_json_file  # noqa: E402
from stage2.finetune import claim_empty_run_folder, utc_now_text  # noqa: E402
from stage4.report import MARGINAL_FIRST, WHAT_A_VERSION_IS, heading, lay_out, read_csv_rows, rounded  # noqa: E402

SSL_ARM = "dino"
SUPERVISED_ARM = "supervised"
CONFIG_KEYS = ["analysis_folder_of_each_seed", "output_folder"]
FILES_OF_AN_ANALYSIS = ["comparisons.csv", "analysis_record.json", "effective_config.json"]
# What may differ between the analysis configs of two seeds: which runs, and where the output goes.
CONFIG_KEYS_THAT_DIFFER_BETWEEN_SEEDS = ["models", "output_folder"]
# What must be the same in the analysis records of all seeds.
RECORD_KEYS_THAT_MUST_AGREE = ["partition", "as_analysed", "split_file_sha256", "images_whose_box_was_cut_were_left_out",
                               "class_names_in_the_order_of_the_labels"]
# The columns that say which comparison a row of comparisons.csv is. For a comparison between the
# arms the two sides have the same classes, so the classes of the first side are enough.
COLUMNS_THAT_NAME_A_COMPARISON = ["family", "tested", "conformal_version", "architecture", "statistic",
                                  "first_predicted_class", "first_true_class"]
SIGNIFICANCE_LEVEL = 0.05


# --------------------------------------------------------------------------- reading

def load_table_config(config_path):
    """Read the config and stop if anything about it is not as expected. There are no defaults."""
    with open(config_path) as config_file:
        config = json.load(config_file)
    if sorted(config.keys()) != sorted(CONFIG_KEYS):
        raise ValueError(f"table config: the keys must be exactly {CONFIG_KEYS}, found {sorted(config.keys())}")
    folders = config["analysis_folder_of_each_seed"]
    if len(folders) < 2:
        raise ValueError("analysis_folder_of_each_seed must name at least two seeds")
    for seed_text in folders:
        if not seed_text.isdigit():
            raise ValueError(f"analysis_folder_of_each_seed: {seed_text!r} is not a seed (a whole number, 0 or more)")
    if len(set(folders.values())) != len(folders):
        raise ValueError("analysis_folder_of_each_seed: a folder is named for two seeds")
    return config


def read_json(path):
    with open(path) as json_file:
        return json.load(json_file)


def read_one_analysis(folder):
    """The saved files of one finished analysis, with the hashes of the two that the table is made from."""
    missing = [name for name in FILES_OF_AN_ANALYSIS if not os.path.isfile(os.path.join(folder, name))]
    if len(missing) > 0:
        raise FileNotFoundError(f"{folder} is not the folder of a finished analysis: it has no {missing}")
    return {
        "folder": folder,
        "record": read_json(os.path.join(folder, "analysis_record.json")),
        "config": read_json(os.path.join(folder, "effective_config.json"))["config"],
        "comparisons": read_csv_rows(os.path.join(folder, "comparisons.csv")),
        "comparisons_sha256": sha256_of_file(os.path.join(folder, "comparisons.csv")),
        "analysis_record_sha256": sha256_of_file(os.path.join(folder, "analysis_record.json")),
    }


# --------------------------------------------------------------------------- checking

def check_one_analysis(seed, analysis):
    """Stop unless this is a whole analysis of the runs of this seed."""
    record = analysis["record"]
    where = f"seed {seed} ({analysis['folder']})"
    if record["smoke_test"]:
        raise ValueError(f"{where}: this is a smoke test, not an analysis")
    if len(record["architectures_with_one_arm_only"]) > 0:
        raise ValueError(f"{where}: {record['architectures_with_one_arm_only']} have one arm only, so there is nothing to compare")
    for model in record["models"]:
        if model["seed"] != seed:
            raise ValueError(f"{where}: {model['run_name']} is a run of seed {model['seed']}")
        if not model["whole_partition_was_predicted"]:
            raise ValueError(f"{where}: {model['run_name']} was not predicted on the whole partition")


def without_keys(dictionary, keys):
    return {key: value for key, value in dictionary.items() if key not in keys}


def check_analyses_belong_together(analysis_of_each_seed):
    """Stop unless the analyses differ in nothing but their models."""
    seeds = sorted(analysis_of_each_seed)
    first = analysis_of_each_seed[seeds[0]]
    for seed in seeds[1:]:
        other = analysis_of_each_seed[seed]
        settings_first = without_keys(first["config"], CONFIG_KEYS_THAT_DIFFER_BETWEEN_SEEDS)
        settings_other = without_keys(other["config"], CONFIG_KEYS_THAT_DIFFER_BETWEEN_SEEDS)
        if settings_first != settings_other:
            differing = sorted(key for key in settings_first if settings_first[key] != settings_other.get(key))
            raise ValueError(f"the analyses of seeds {seeds[0]} and {seed} were run with different settings: {differing}")
        for key in RECORD_KEYS_THAT_MUST_AGREE:
            if first["record"][key] != other["record"][key]:
                raise ValueError(f"the analyses of seeds {seeds[0]} and {seed} differ in {key}: "
                                 f"{first['record'][key]} and {other['record'][key]}")
        architectures_first = sorted(model["architecture"] for model in first["record"]["models"])
        architectures_other = sorted(model["architecture"] for model in other["record"]["models"])
        if architectures_first != architectures_other:
            raise ValueError(f"the analyses of seeds {seeds[0]} and {seed} do not have the same architectures and arms")


# --------------------------------------------------------------------------- the comparisons between the arms

def name_of_the_comparison(row):
    return tuple(row[column] for column in COLUMNS_THAT_NAME_A_COMPARISON)


def comparisons_between_the_arms(comparisons):
    """The rows of comparisons.csv that set the SSL arm against the supervised arm, by the comparison's name."""
    between_the_arms = {}
    for row in comparisons:
        if row["first_arm"] == SSL_ARM and row["second_arm"] == SUPERVISED_ARM:
            name = name_of_the_comparison(row)
            if name in between_the_arms:
                raise ValueError(f"comparisons.csv has the comparison {name} twice")
            between_the_arms[name] = row
    if len(between_the_arms) == 0:
        raise ValueError("comparisons.csv has no comparison between the two arms")
    return between_the_arms


def number_or_nan(text):
    """A cell of comparisons.csv as a number. An empty cell (a p-value where nothing was tested) is not a number."""
    return float("nan") if text == "" else float(text)


def mean_of(values):
    return sum(values) / len(values) if len(values) > 0 else float("nan")


def standard_deviation_of(values):
    """The standard deviation of a handful of seeds, dividing by their number less one. Not a number for fewer than two."""
    if len(values) < 2:
        return float("nan")
    mean = mean_of(values)
    return math.sqrt(sum((value - mean) ** 2 for value in values) / (len(values) - 1))


def summary_over_seeds(row_of_each_seed):
    """Mean, spread and signs of one comparison over the seeds.

    A seed in which the difference does not exist (the statistic had no image in any split) is
    left out of every number here and shows in `seeds_in_which_it_existed`.
    """
    existing = [row for row in row_of_each_seed.values() if not math.isnan(number_or_nan(row["difference"]))]
    differences = [float(row["difference"]) for row in existing]
    holm_p_values = [number_or_nan(row["p_value_holm"]) for row in existing]
    return {
        "seeds_in_which_it_existed": len(existing),
        "mean_supervised": mean_of([float(row["second_value"]) for row in existing]),
        "mean_dino": mean_of([float(row["first_value"]) for row in existing]),
        "mean_difference": mean_of(differences),
        "standard_deviation_of_the_difference": standard_deviation_of(differences),
        "smallest_difference": min(differences) if len(differences) > 0 else float("nan"),
        "largest_difference": max(differences) if len(differences) > 0 else float("nan"),
        "seeds_with_a_positive_difference": sum(1 for difference in differences if difference > 0),
        "seeds_with_a_negative_difference": sum(1 for difference in differences if difference < 0),
        f"seeds_with_p_value_holm_below_{SIGNIFICANCE_LEVEL}": sum(1 for p in holm_p_values if p < SIGNIFICANCE_LEVEL),
    }


def rows_of_the_table(analysis_of_each_seed):
    """One row for each comparison between the arms: what it is, its numbers at each seed, and the summary."""
    seeds = sorted(analysis_of_each_seed)
    between_the_arms = {seed: comparisons_between_the_arms(analysis_of_each_seed[seed]["comparisons"]) for seed in seeds}
    names = list(between_the_arms[seeds[0]].keys())            # in the order of the first seed's file
    for seed in seeds[1:]:
        if set(between_the_arms[seed].keys()) != set(names):
            only_here = sorted(set(between_the_arms[seed].keys()) ^ set(names))
            raise ValueError(f"the analyses of seeds {seeds[0]} and {seed} do not have the same comparisons; "
                             f"in one of them only: {only_here}")
    rows = []
    for name in names:
        row = dict(zip(COLUMNS_THAT_NAME_A_COMPARISON, name))
        row["predicted_class"] = row.pop("first_predicted_class")
        row["true_class"] = row.pop("first_true_class")
        row_of_each_seed = {seed: between_the_arms[seed][name] for seed in seeds}
        for seed in seeds:
            of_this_seed = row_of_each_seed[seed]
            row[f"supervised_seed{seed}"] = of_this_seed["second_value"]
            row[f"dino_seed{seed}"] = of_this_seed["first_value"]
            row[f"difference_seed{seed}"] = of_this_seed["difference"]
            row[f"interval_low_seed{seed}"] = of_this_seed["interval_low"]
            row[f"interval_high_seed{seed}"] = of_this_seed["interval_high"]
            row[f"p_value_seed{seed}"] = of_this_seed["p_value"]
            row[f"p_value_holm_seed{seed}"] = of_this_seed["p_value_holm"]
        row.update(summary_over_seeds(row_of_each_seed))
        rows.append(row)
    return rows


# --------------------------------------------------------------------------- writing

def write_table_csv(path, rows):
    with open(path, "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: repr(value) if isinstance(value, float) else value for column, value in row.items()})


def cells_of_one_row(row, seeds, with_the_tests):
    cells = [rounded(row[f"difference_seed{seed}"], 3) for seed in seeds]
    cells += [rounded(repr(row["mean_difference"]), 3), rounded(repr(row["standard_deviation_of_the_difference"]), 3),
              f"{row['seeds_with_a_positive_difference']} of {row['seeds_in_which_it_existed']}"]
    if with_the_tests:
        cells.append(f"{row[f'seeds_with_p_value_holm_below_{SIGNIFICANCE_LEVEL}']} of {row['seeds_in_which_it_existed']}")
    return cells


def lines_of_one_family(title, rows, seeds, first_columns, with_the_tests):
    """One table of the text file: the difference at each seed, its mean and spread, and in how many seeds it is positive."""
    lines = heading(title)
    headers = [header for header, _ in first_columns] + [f"seed {seed}" for seed in seeds] + ["mean", "SD", "positive in"]
    if with_the_tests:
        headers.append(f"p (Holm) < {SIGNIFICANCE_LEVEL} in")
    table = [[row[column] for _, column in first_columns] + cells_of_one_row(row, seeds, with_the_tests) for row in rows]
    return lines + lay_out(headers, table)


def text_lines(analysis_of_each_seed, rows):
    seeds = sorted(analysis_of_each_seed)
    first = analysis_of_each_seed[seeds[0]]
    counted = first["record"]["as_analysed"]
    lines = [
        "SSL MINUS SUPERVISED, AT EACH TRAINING SEED (analysis plan, section 9.8)",
        "=========================================================================",
        "",
        f"Seeds: {', '.join(str(seed) for seed in seeds)}. For each seed the whole analysis of the six experiments was run on the",
        "six models of that seed; this table puts their comparisons between the two arms side by side.",
        f"Partition {first['record']['partition']}: {counted['images']} images of {counted['women']} women, the same in every analysis,"
        " with the same splits.",
        "Every number is a difference, SSL minus supervised, within one architecture and one seed.",
        "mean, SD: over the seeds; the SD divides by the number of seeds less one. This is a description: no test, no interval.",
        "positive in: in how many seeds the difference is above zero.",
        f"p (Holm) < {SIGNIFICANCE_LEVEL} in: in how many seeds that seed's own test, corrected within its family, is below {SIGNIFICANCE_LEVEL}.",
        "The numbers of each arm at each seed, the intervals and the p-values are in table_over_seeds.csv.",
        "",
        "Analyses read",
        "-------------",
    ]
    lines += lay_out(["seed", "finished", "code at commit", "folder"],
                     [[seed, analysis_of_each_seed[seed]["record"]["finished_at_utc"],
                       analysis_of_each_seed[seed]["record"]["git_commit"][:7], analysis_of_each_seed[seed]["folder"]]
                      for seed in seeds])

    def of_family(family, version):
        return [row for row in rows if row["family"] == family and row["conformal_version"] == version]

    lines += lines_of_one_family("E1 (the paper's Table 1). AUC of a class against the rest", of_family("E1", "none"), seeds,
                                 [("architecture", "architecture"), ("class", "true_class")], with_the_tests=True)
    for version in MARGINAL_FIRST:
        banner = f"CONFORMAL VERSION: {version}: {WHAT_A_VERSION_IS[version]}"
        lines += ["", "", "#" * len(banner), banner, "#" * len(banner)]
        lines += lines_of_one_family("E6 (Table 4). Mean set length by predicted class, over the sets that are not empty",
                                     of_family("E6", version), seeds,
                                     [("architecture", "architecture"), ("predicted", "predicted_class")], with_the_tests=True)
        lines += lines_of_one_family("The central claim: the tested number", of_family("claim", version), seeds,
                                     [("architecture", "architecture"), ("statistic", "statistic")], with_the_tests=True)
        lines += lines_of_one_family("The central claim: reported without a test",
                                     of_family("claim_reported_without_a_test", version), seeds,
                                     [("architecture", "architecture"), ("statistic", "statistic")], with_the_tests=False)
    shown = (len(of_family("E1", "none")) + sum(len(of_family(family, version)) for version in MARGINAL_FIRST
                                                 for family in ["E6", "claim", "claim_reported_without_a_test"]))
    if shown != len(rows):
        raise ValueError(f"the text shows {shown} of the {len(rows)} comparisons between the arms; "
                         "a family or a conformal version is not laid out")
    return lines


def make_table(config, git_commit):
    """Read the analyses, check them, and write the three files. Returns the output folder."""
    analysis_of_each_seed = {}
    for seed_text, folder in config["analysis_folder_of_each_seed"].items():
        analysis_of_each_seed[int(seed_text)] = read_one_analysis(folder)
    for seed, analysis in analysis_of_each_seed.items():
        check_one_analysis(seed, analysis)
    check_analyses_belong_together(analysis_of_each_seed)
    rows = rows_of_the_table(analysis_of_each_seed)
    lines = text_lines(analysis_of_each_seed, rows)

    output_folder = config["output_folder"]
    claim_empty_run_folder(output_folder, git_commit)
    write_table_csv(os.path.join(output_folder, "table_over_seeds.csv"), rows)
    with open(os.path.join(output_folder, "table_over_seeds.txt"), "w") as text_file:
        text_file.write("\n".join(lines) + "\n")
    seeds = sorted(analysis_of_each_seed)
    write_json_file(os.path.join(output_folder, "table_record.json"), {
        "finished_at_utc": utc_now_text(),
        "git_commit": git_commit,
        "config": config,
        "seeds": seeds,
        "comparisons_between_the_arms": len(rows),
        "standard_deviation": "over the seeds, dividing by the number of seeds less one",
        "significance_level_of_the_count": SIGNIFICANCE_LEVEL,
        "analyses_read": {
            str(seed): {
                "folder": analysis_of_each_seed[seed]["folder"],
                "comparisons_sha256": analysis_of_each_seed[seed]["comparisons_sha256"],
                "analysis_record_sha256": analysis_of_each_seed[seed]["analysis_record_sha256"],
                "git_commit_of_the_analysis": analysis_of_each_seed[seed]["record"]["git_commit"],
                "finished_at_utc": analysis_of_each_seed[seed]["record"]["finished_at_utc"],
                "runs": sorted(model["run_name"] for model in analysis_of_each_seed[seed]["record"]["models"]),
            } for seed in seeds
        },
        "table_csv_sha256": sha256_of_file(os.path.join(output_folder, "table_over_seeds.csv")),
    })
    print(f"Read the analyses of seeds {', '.join(str(seed) for seed in seeds)}: {len(rows)} comparisons between the arms.")
    print(f"Wrote table_over_seeds.csv and table_over_seeds.txt to {output_folder}.")
    return output_folder


def main():
    parser = argparse.ArgumentParser(description="One table of the comparisons between the arms over the training seeds.")
    parser.add_argument("--config", required=True, help="path to a table config, for example configs/stage4_table_over_seeds.json")
    command_line = parser.parse_args()
    config = load_table_config(command_line.config)
    git_commit = current_git_commit_of_clean_repo(REPO_ROOT)
    make_table(config, git_commit)


if __name__ == "__main__":
    main()
