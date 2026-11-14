"""
Compare two fine-tuning runs that should be identical: same config, same seed, same input list.

Why this file exists
--------------------
The analysis plan says that repeatability is tested, not assumed: before the
real runs, one seed is run twice and the two runs must give the same weights.
This script reads the records of two finished runs and says whether they did.

What must be the same, epoch by epoch: the learning rate, the training loss,
the validation loss, the selection metric, the accuracy, which epoch is the
best so far, and the SHA-256 of the network's weights after the epoch. The
seconds an epoch took are not compared.

It reads only the runs' record files (numbers and hashes), and prints numbers
and hashes only.

Run it:
    python stage2/compare_two_runs.py <folder of the first run> <folder of the second run>

It ends with status 0 if the runs are identical and 1 if they are not.
"""

import argparse
import json
import os
import sys

FIELDS_THAT_MUST_BE_THE_SAME_IN_EVERY_EPOCH = [
    "epoch",
    "lr",
    "lr_after_this_epoch",
    "train_loss",
    "val_loss",
    "val_metric",
    "val_accuracy",
    "is_best_so_far",
    "best_metric",
    "best_metric_epoch",
    "weights_sha256",
]

FIELDS_THAT_MUST_BE_THE_SAME_AT_THE_END = [
    "epochs_completed",
    "why_training_stopped",
    "best_metric",
    "best_metric_epoch",
    "learning_rate_cuts",
    "best_metric_model_weights_sha256",
]


def read_json(file_path):
    with open(file_path) as file:
        return json.load(file)


def read_epoch_log(run_folder):
    """Read log.txt: one dictionary per epoch."""
    with open(os.path.join(run_folder, "log.txt")) as log_file:
        return [json.loads(line) for line in log_file if line.strip() != ""]


def compare_the_set_up(first_folder, second_folder):
    """The two runs can only be compared if they were asked to do the same thing. Returns a list of differences.

    The number of data-loading workers may differ: it must not change the result, and a
    comparison of two runs with different numbers of workers shows exactly that.
    """
    differences = []
    first = read_json(os.path.join(first_folder, "effective_config.json"))
    second = read_json(os.path.join(second_folder, "effective_config.json"))
    if first["config"] != second["config"]:
        differences.append("the config files differ")
    for name in ["seed", "input_list_sha256", "device"]:
        if first["command_line"][name] != second["command_line"][name]:
            differences.append(f"the command lines differ in {name}")

    first_weights = read_json(os.path.join(first_folder, "starting_weights.json"))
    second_weights = read_json(os.path.join(second_folder, "starting_weights.json"))
    if first_weights["sha256_of_all_tensors"] != second_weights["sha256_of_all_tensors"]:
        differences.append("the networks did not start from the same weights (backbone or head)")
    return differences


def compare_two_runs(first_folder, second_folder):
    """Return a dictionary that says whether the runs are identical, and where they first differ if not."""
    set_up_differences = compare_the_set_up(first_folder, second_folder)
    first_log = read_epoch_log(first_folder)
    second_log = read_epoch_log(second_folder)

    first_epoch_that_differs = None
    fields_that_differ_there = {}
    for first_line, second_line in zip(first_log, second_log):
        for name in FIELDS_THAT_MUST_BE_THE_SAME_IN_EVERY_EPOCH:
            if first_line[name] != second_line[name]:
                fields_that_differ_there[name] = [first_line[name], second_line[name]]
        if len(fields_that_differ_there) > 0:
            first_epoch_that_differs = first_line["epoch"]
            break

    first_end = read_json(os.path.join(first_folder, "run_finished.json"))
    second_end = read_json(os.path.join(second_folder, "run_finished.json"))
    end_differences = [
        name for name in FIELDS_THAT_MUST_BE_THE_SAME_AT_THE_END if first_end[name] != second_end[name]
    ]

    identical = (
        len(set_up_differences) == 0
        and len(first_log) == len(second_log)
        and first_epoch_that_differs is None
        and len(end_differences) == 0
    )
    return {
        "identical": identical,
        "differences_in_what_the_runs_were_asked_to_do": set_up_differences,
        "epochs_in_the_first_run": len(first_log),
        "epochs_in_the_second_run": len(second_log),
        "first_epoch_that_differs": first_epoch_that_differs,
        "fields_that_differ_in_that_epoch": fields_that_differ_there,
        "differences_at_the_end": end_differences,
        "weights_sha256_of_the_kept_model": [
            first_end["best_metric_model_weights_sha256"], second_end["best_metric_model_weights_sha256"],
        ],
        # The file's own hash is shown for information. Only the weights inside it have to be the same.
        "file_sha256_of_the_kept_model": [
            first_end["best_metric_model_file_sha256"], second_end["best_metric_model_file_sha256"],
        ],
        "workers_of_the_two_runs": [
            read_json(os.path.join(folder, "effective_config.json"))["command_line"]["num_workers"]
            for folder in (first_folder, second_folder)
        ],
        "gpus_of_the_two_runs": [
            read_json(os.path.join(folder, "environment.json"))["gpus_visible_to_this_run"]
            for folder in (first_folder, second_folder)
        ],
    }


def main():
    parser = argparse.ArgumentParser(description="Say whether two fine-tuning runs are identical.")
    parser.add_argument("first_run_folder")
    parser.add_argument("second_run_folder")
    command_line = parser.parse_args()

    result = compare_two_runs(command_line.first_run_folder, command_line.second_run_folder)
    print("COMPARISON OF TWO FINE-TUNING RUNS")
    for name, value in result.items():
        print(f"  {name}: {value}")
    if result["identical"]:
        print("RESULT: the two runs are identical, epoch by epoch.")
    else:
        print("RESULT: THE TWO RUNS DIFFER.")
        sys.exit(1)


if __name__ == "__main__":
    main()
