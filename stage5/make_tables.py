"""
Make every table of the paper and of its supplement from the saved outputs.

Why this file exists
--------------------
The analyses of stage 4 save their numbers with all digits. Until now those numbers reached the
manuscript by copying. This script replaces the copying: it reads the saved files and writes
each table as a .tex file that the manuscript reads with \\input, together with a .csv file of
the same cells. A number in a table can then be traced to the saved file it came from, and to
the commit of this code, through the record written next to the tables.

What it does to the numbers
---------------------------
It selects them, rounds them (stage5/formatting.py), and lays them out. It also takes the lowest
and the highest of the six models where a table gives a range, counts comparisons where a table
gives a count, takes one minus the coverage where a table gives the share of images whose set
does not contain the true class, and, in one table (predicted_normal_by_study), adds saved counts
of images over the studies and divides one count by that sum. It computes no statistic, interval
or p-value: every one of those is in the saved files. It opens no prediction and no file with a
row for an image or a woman.

What it writes, into a new folder
---------------------------------
main/<label>.tex and .csv          one pair for each table of the main text
supplement/<label>.tex and .csv    one pair for each table of the supplement
numbers.tex and numbers.csv        the numbers quoted in the running text, each defined from table cells
                                   (stage5/numbers_in_the_text.py)
tables_record.json                 the commit, every file read and every file written, with hashes

Usage
-----
    python stage5/make_tables.py --config configs/stage5_tables.json
"""

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from common.run_records import current_git_commit_of_clean_repo, sha256_of_file, write_json_file  # noqa: E402
from stage2.finetune import claim_empty_run_folder, utc_now_text  # noqa: E402
from stage5 import (numbers_in_the_text, tables_of_all_seeds, tables_of_classification,  # noqa: E402
                    tables_of_set_length, tables_of_the_data, tables_of_the_sets, tables_over_the_seeds)
from stage5.saved_outputs import FilesRead, load_tables_config, read_all_outputs  # noqa: E402
from stage5.table_files import write_table  # noqa: E402

ARCHITECTURE_IN_THE_MAIN_TEXT = ["densenet121"]
ARCHITECTURES_IN_THE_SUPPLEMENT = ["resnet50", "efficientnet_v2_s"]


def all_tables(outputs_of_each_seed, primary_seed, input_list_report):
    """Every table, in the order of the manuscript: the main text first, then the supplement."""
    primary = outputs_of_each_seed[primary_seed]
    numbers, comparisons, additions = primary["numbers"], primary["comparisons"], primary["additions"]
    by_study, sets_by_study = primary["by_study"], primary["sets_by_study"]
    nominal_coverage = tables_of_the_sets.nominal_coverage_of(primary["additions_record"])
    return [
        # ---- main text
        tables_of_the_data.dataset_partitions(input_list_report, primary["analysis_record"]),
        tables_of_the_data.test2_by_study(primary["counts_by_study"], primary["analysis_record"]),
        tables_of_classification.ssl_sl_performance(comparisons),
        tables_of_classification.classwise_performance(additions),
        tables_of_classification.performance_by_study(by_study),
        tables_of_the_sets.coverage(additions, nominal_coverage),
        tables_of_the_sets.sets_by_study(sets_by_study),
        tables_of_the_sets.set_composition(additions),
        tables_of_the_sets.sets_by_true_class(additions),
        tables_of_set_length.predicted_class_setlengths(
            numbers, comparisons, ARCHITECTURE_IN_THE_MAIN_TEXT, "predicted_class_setlengths", "main"),
        tables_of_set_length.model_confidence_by_pred_class(
            numbers, comparisons, ARCHITECTURE_IN_THE_MAIN_TEXT, "model_confidence_by_pred_class", "main"),
        tables_of_set_length.accuracy_by_setlength(numbers, ARCHITECTURE_IN_THE_MAIN_TEXT, "accuracy_by_setlength", "main"),
        tables_of_set_length.review_rule(additions),
        tables_of_set_length.ssl_sl_pred_set_lengths(numbers, comparisons),
        tables_of_set_length.ssl_sl_error_detection(comparisons),
        tables_over_the_seeds.reproducibility(outputs_of_each_seed, nominal_coverage),
        # ---- supplement
        tables_of_classification.by_study_full(by_study, "Normal", "by_study_normal_full"),
        tables_of_classification.by_study_full(by_study, "Severe", "by_study_severe_full"),
        tables_of_the_sets.sets_by_study_full(sets_by_study),
        tables_of_the_sets.prediction_sets(additions, "marginal", "prediction_sets_single"),
        tables_of_the_sets.prediction_sets(additions, "class_conditional", "prediction_sets_per_class"),
        tables_of_the_sets.sets_by_true_class_full(additions, "marginal", "sets_by_true_class_single_full"),
        tables_of_the_sets.sets_by_true_class_full(additions, "class_conditional", "sets_by_true_class_per_class"),
        tables_of_set_length.predicted_class_setlengths(
            numbers, comparisons, ARCHITECTURES_IN_THE_SUPPLEMENT, "predicted_class_setlengths_appendix", "supplement"),
        tables_of_set_length.model_confidence_by_pred_class(
            numbers, comparisons, ARCHITECTURES_IN_THE_SUPPLEMENT, "model_confidence_by_pred_class_appendix", "supplement"),
        tables_of_set_length.accuracy_by_setlength(
            numbers, ARCHITECTURES_IN_THE_SUPPLEMENT, "accuracy_by_setlength_appendix", "supplement"),
        tables_of_set_length.review_rule_full(additions, "marginal", "review_rule_single_full"),
        tables_of_set_length.review_rule_full(additions, "class_conditional", "review_rule_per_class"),
        # ---- supplement, tables added for claims of the text that had no table
        tables_of_the_data.calibration_images(primary["analysis_record"]),
        tables_of_classification.predicted_normal_by_study(by_study),
        tables_of_set_length.cpsl_by_predicted_and_true(numbers),
        # ---- supplement, every model of every seed
        tables_of_all_seeds.all_seeds_auc(outputs_of_each_seed),
        tables_of_all_seeds.all_seeds_coverage(outputs_of_each_seed, nominal_coverage),
        tables_of_all_seeds.all_seeds_coverage_by_study(outputs_of_each_seed),
        tables_of_all_seeds.all_seeds_cpsl_by_predicted_class(outputs_of_each_seed),
        tables_of_all_seeds.all_seeds_cpsl_of_incorrect_groups(outputs_of_each_seed),
        tables_of_all_seeds.all_seeds_review_rule(outputs_of_each_seed),
        tables_of_all_seeds.all_seeds_ssl_sl_set_lengths(outputs_of_each_seed),
        tables_of_all_seeds.all_seeds_ssl_sl_error_detection(outputs_of_each_seed),
    ]


def make_tables(config, git_commit):
    """Read and check the saved outputs, write every table and the record. Returns the output folder."""
    files_read = FilesRead()
    outputs_of_each_seed = read_all_outputs(config, files_read)
    input_list_report = files_read.json(config["input_list_report"])
    tables = all_tables(outputs_of_each_seed, config["primary_seed"], input_list_report)
    names = [(table.document, table.name) for table in tables]
    if len(set(names)) != len(names):
        raise ValueError("two tables have the same name")

    output_folder = config["output_folder"]
    claim_empty_run_folder(output_folder, git_commit)
    sha256_of_each_file_written = {}
    for table in tables:
        for path in write_table(output_folder, table):
            sha256_of_each_file_written[os.path.relpath(path, output_folder)] = sha256_of_file(path)
    # the numbers of the running text, each taken from cells of the tables just made
    numbers = numbers_in_the_text.numbers_in_the_text({f"{table.document}/{table.name}": table.rows for table in tables})
    for path in numbers_in_the_text.write_numbers(output_folder, numbers):
        sha256_of_each_file_written[os.path.relpath(path, output_folder)] = sha256_of_file(path)
    seeds = sorted(outputs_of_each_seed)
    write_json_file(os.path.join(output_folder, "tables_record.json"), {
        "finished_at_utc": utc_now_text(),
        "git_commit": git_commit,
        "config": config,
        "seeds": seeds,
        "primary_seed": config["primary_seed"],
        "rounding": "from the digits in the saved files, half away from zero",
        "git_commit_of_each_analysis": {
            str(seed): {name: outputs_of_each_seed[seed][name]["git_commit"]
                        for name in ["analysis_record", "additions_record", "by_study_record", "sets_by_study_record"]}
            for seed in seeds
        },
        "files_read_sha256": files_read.sha256_of_each_path,
        "tables_written": [f"{document}/{name}" for document, name in names],
        "numbers_of_the_text_written": len(numbers),
        "files_written_sha256": sha256_of_each_file_written,
    })
    print(f"Read the saved outputs of seeds {', '.join(str(seed) for seed in seeds)} "
          f"({len(files_read.sha256_of_each_path)} files).")
    print(f"Wrote {len(tables)} tables, each as .tex and .csv, {len(numbers)} numbers of the text (numbers.tex, "
          f"numbers.csv), and tables_record.json to {output_folder}.")
    return output_folder


def main():
    parser = argparse.ArgumentParser(description="Make every table of the paper and its supplement from the saved outputs.")
    parser.add_argument("--config", required=True, help="path to a tables config, for example configs/stage5_tables.json")
    command_line = parser.parse_args()
    config = load_tables_config(command_line.config)
    git_commit = current_git_commit_of_clean_repo(REPO_ROOT)
    make_tables(config, git_commit)


if __name__ == "__main__":
    main()
