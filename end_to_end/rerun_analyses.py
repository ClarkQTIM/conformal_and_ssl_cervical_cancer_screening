"""
Run the four analyses of one training seed again, from this clone, and compare what they write with what is saved.

Usage, from the repo root, with the dr_ssl_sl environment active:

    python end_to_end/rerun_analyses.py --seed 0 --output-folder <an absolute path outside the repo that does not exist yet>

It needs no GPU. For seed 0 it takes about three and a half hours on one core, nearly all of it
the six experiments, so it is meant to be started in the background.

Why this file exists
--------------------
Every number in the paper comes from four analyses of saved prediction files: the six experiments,
the reviewers' additions, classification within each study, and prediction sets within each
study. Whenever the code changes (it was tidied on 2026-12-02), the question is whether this clone
still gives those numbers. The analyses are seeded and read saved files that are checked by their
SHA-256, so the answer can be exact: run them again and the files they write must be the saved
files, byte for byte.

THE GATE. The analyses read predictions of `test2`. This script computes nothing that the analysis
plan does not hold: it repeats approved analyses with their own configs, to see the same numbers
again. Chris approved the rerun of seed 0 on 2026-12-02.

The steps
---------
    six experiments     stage4/six_experiments.py     about 3 hours for seed 0
    reviewer additions  stage4/reviewer_additions.py  about 20 minutes
    by study            stage4/by_study.py            under a minute
    sets by study       stage4/sets_by_study.py       about 10 minutes
    comparison          every CSV file of the four new folders against the same file of the saved folder

Why the six experiments take hours: 10,000 resamplings of the women, each of which repeats the
calibration in all 100 splits for six models and two conformal versions. That is 12 million
calibrations, under a millisecond each, in one process.

The settings
------------
No setting is chosen here. Each analysis uses its own config of the seed (`source_config_names`),
copied into `<output folder>/configs/` with the fields of `CHANGED_FIELDS` changed and no others:
each analysis writes into the output folder, and the three later analyses are pointed at the new
six-experiments folder instead of the saved one. So the chain is repeated too: each later analysis
checks the prediction files and the split file against the analysis it is pointed at.

What "the same" means
---------------------
A CSV file is the same if it is equal to the saved file byte for byte. For a file that is not,
the script counts: its rows, the cells that differ, the largest difference between two numbers,
and the cells that differ other than as numbers. It prints no row, because a split file has one
row for each image. It judges nothing: any difference is shown and the script ends with an error.

The reports and records are not compared: they hold the commit, the time and the folder of their
run, which differ by design. Every number in a report is read from a CSV file.

Also shown, and not judged: the packages whose version in `pip_freeze.txt` differs between the
saved run and the new one. If numbers differ in their last digits, that is the first place to look.

What it writes
--------------
Only into the output folder: the configs, one folder per analysis, `logs/<step>.log`,
`comparison.txt` (what is printed at the end) and `rerun_record.json`. Nothing is written into the
repo or into a saved output folder.
"""

import argparse
import copy
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from common.run_records import current_git_commit_of_clean_repo, sha256_of_file, write_json_file  # noqa: E402
from end_to_end.smoke_test import check_output_folder, last_lines, run_step, write_or_check_configs  # noqa: E402

# The four analyses, in the order they run. The three later ones read the folder of the first.
ANALYSES = ["six_experiments", "reviewer_additions", "by_study", "sets_by_study"]
STEP_NAME_OF = {"six_experiments": "six experiments", "reviewer_additions": "reviewer additions",
                "by_study": "by study", "sets_by_study": "sets by study"}
THE_COMPARISON = "comparison"
STEP_NAMES = [STEP_NAME_OF[analysis] for analysis in ANALYSES] + [THE_COMPARISON]

# The only fields in which a copy differs from its source, as (analysis, path to the field).
CHANGED_FIELDS = [
    ("six_experiments", ("output_folder",)),
    ("reviewer_additions", ("six_experiments_folder",)),
    ("reviewer_additions", ("output_folder",)),
    ("by_study", ("six_experiments_folder",)),
    ("by_study", ("output_folder",)),
    ("sets_by_study", ("six_experiments_folder",)),
    ("sets_by_study", ("output_folder",)),
]


def source_config_names(seed):
    """The config of each analysis for one training seed, as it is named in configs/."""
    return {analysis: f"stage4_{analysis}_seed{seed}.json" for analysis in ANALYSES}


def read_source_configs(configs_folder, seed):
    source_configs = {}
    for analysis, file_name in source_config_names(seed).items():
        with open(os.path.join(configs_folder, file_name)) as config_file:
            source_configs[analysis] = json.load(config_file)
    return source_configs


def configs_of_the_rerun(source_configs, output_folder):
    """Return (the configs of the rerun, the saved folder of each analysis, the new folder of each analysis).

    A new folder has the name of the saved one and lies in the output folder. The source configs
    must form the chain that is repeated: each later analysis pointed at the folder the six
    experiments wrote. If they do not, the saved outputs are not one chain and the script stops.
    """
    saved_folders = {analysis: source_configs[analysis]["output_folder"] for analysis in ANALYSES}
    for analysis in ANALYSES[1:]:
        if source_configs[analysis]["six_experiments_folder"] != saved_folders["six_experiments"]:
            raise ValueError(f"the config of {analysis} is pointed at {source_configs[analysis]['six_experiments_folder']}, "
                             f"not at the folder the six experiments wrote, {saved_folders['six_experiments']}")
    names = [os.path.basename(os.path.normpath(folder)) for folder in saved_folders.values()]
    if len(set(names)) != len(names):
        raise ValueError(f"two saved folders have the same name: {sorted(names)}")
    new_folders = {analysis: os.path.join(output_folder, os.path.basename(os.path.normpath(saved_folders[analysis])))
                   for analysis in ANALYSES}

    configs = copy.deepcopy(source_configs)
    for analysis in ANALYSES:
        configs[analysis]["output_folder"] = new_folders[analysis]
    for analysis in ANALYSES[1:]:
        configs[analysis]["six_experiments_folder"] = new_folders["six_experiments"]
    return configs, saved_folders, new_folders


def steps_of_the_rerun(python, configs_folder):
    """The four analyses as steps, each `python stage4/<analysis>.py --config <its copy>`, as in stage4/README.md."""
    return [{"name": STEP_NAME_OF[analysis],
             "command": [python, f"stage4/{analysis}.py", "--config", os.path.join(configs_folder, analysis + ".json")]}
            for analysis in ANALYSES]


def is_a_finite_number(text):
    try:
        return math.isfinite(float(text))
    except ValueError:
        return False


def compare_csv_files(saved_path, new_path):
    """Compare a saved CSV file with the new one. `identical` is true only if they are equal byte for byte.

    For files that are not equal the result counts what differs, so that a difference in the last
    digit of some numbers can be told from a different table. No row is returned: a split file has
    one row for each image.
    """
    result = {"identical": sha256_of_file(saved_path) == sha256_of_file(new_path)}
    if result["identical"]:
        return result
    with open(saved_path, newline="") as saved_file, open(new_path, newline="") as new_file:
        saved_rows, new_rows = list(csv.reader(saved_file)), list(csv.reader(new_file))
    result["rows_saved"], result["rows_new"] = len(saved_rows), len(new_rows)
    result["same_shape"] = (len(saved_rows) == len(new_rows)
                            and all(len(saved) == len(new) for saved, new in zip(saved_rows, new_rows)))
    if not result["same_shape"]:
        return result
    cells_that_differ, cells_that_differ_otherwise, largest_difference = 0, 0, 0.0
    for saved_row, new_row in zip(saved_rows, new_rows):
        for saved_cell, new_cell in zip(saved_row, new_row):
            if saved_cell == new_cell:
                continue
            cells_that_differ += 1
            if is_a_finite_number(saved_cell) and is_a_finite_number(new_cell):
                largest_difference = max(largest_difference, abs(float(saved_cell) - float(new_cell)))
            else:
                cells_that_differ_otherwise += 1
    result["cells_that_differ"] = cells_that_differ
    result["cells_that_differ_other_than_as_numbers"] = cells_that_differ_otherwise
    result["largest_difference_between_two_numbers"] = largest_difference
    return result


def compare_folders(saved_folder, new_folder):
    """Compare every CSV file of a saved analysis folder with the file of the same name in the new folder.

    Returns {file name: result}. A file that only one of the two folders has is a result of its own.
    """
    def csv_files_of(folder):
        return sorted(name for name in os.listdir(folder) if name.endswith(".csv"))

    saved_names, new_names = csv_files_of(saved_folder), csv_files_of(new_folder)
    results = {}
    for name in sorted(set(saved_names) | set(new_names)):
        if name not in new_names:
            results[name] = {"identical": False, "missing": "the new folder has no such file"}
        elif name not in saved_names:
            results[name] = {"identical": False, "missing": "the saved folder has no such file"}
        else:
            results[name] = compare_csv_files(os.path.join(saved_folder, name), os.path.join(new_folder, name))
    return results


def describe(result):
    """One comparison result in words."""
    if result["identical"]:
        return "identical"
    if "missing" in result:
        return "DIFFERENT: " + result["missing"]
    if not result["same_shape"]:
        return f"DIFFERENT: {result['rows_saved']:,} rows saved, {result['rows_new']:,} rows new, or rows of another length"
    otherwise = result["cells_that_differ_other_than_as_numbers"]
    return (f"DIFFERENT: {result['rows_saved']:,} rows; {result['cells_that_differ']:,} cells differ, "
            f"{otherwise:,} of them other than as numbers; largest difference between two numbers "
            f"{result['largest_difference_between_two_numbers']:.3g}")


def packages_of(pip_freeze_path):
    """Return {package: version} from a pip_freeze.txt; a package installed from a path or a URL has that as its version."""
    packages = {}
    with open(pip_freeze_path) as freeze_file:
        for line in freeze_file:
            line = line.strip()
            if line == "" or line.startswith("#"):
                continue
            for separator in ["==", " @ "]:
                if separator in line:
                    name, version = line.split(separator, 1)
                    packages[name.strip()] = version.strip()
                    break
            else:
                packages[line] = ""
    return packages


def packages_that_differ(saved_folder, new_folder):
    """Return the packages whose version differs between the two runs, as lines of text, or None if a pip_freeze.txt is missing.

    Why: a different version of numpy or scipy is the first explanation to check if numbers differ.
    For a package installed from a path only the name is given, not the path.
    """
    paths = [os.path.join(folder, "pip_freeze.txt") for folder in [saved_folder, new_folder]]
    if not all(os.path.isfile(path) for path in paths):
        return None
    saved, new = packages_of(paths[0]), packages_of(paths[1])
    def shown(version):
        if version is None:
            return "absent"
        return "from a path" if "/" in version else version

    lines = []
    for name in sorted(set(saved) | set(new)):
        if saved.get(name) != new.get(name):
            lines.append(f"{name}: {shown(saved.get(name))} when saved, {shown(new.get(name))} now")
    return lines


def lines_of_the_comparison(saved_folders, new_folders):
    """Compare the four pairs of folders. Returns (the lines to print, the results, the number of files, the number identical)."""
    lines, results, files, identical = [], {}, 0, 0
    for analysis in ANALYSES:
        results[analysis] = compare_folders(saved_folders[analysis], new_folders[analysis])
        folder_name = os.path.basename(new_folders[analysis])
        for file_name, result in results[analysis].items():
            files += 1
            if result["identical"]:
                identical += 1
            lines.append(f"  {folder_name + '/' + file_name:<52} {describe(result)}")
    differing_packages = packages_that_differ(saved_folders["six_experiments"], new_folders["six_experiments"])
    if differing_packages is None:
        lines.append("Packages: a pip_freeze.txt is missing, so the two environments were not compared.")
    elif len(differing_packages) == 0:
        lines.append("Packages: every package has the version it had when the saved six experiments ran.")
    else:
        lines.append(f"Packages whose version differs from the saved run of the six experiments ({len(differing_packages)}):")
        lines.extend("    " + line for line in differing_packages)
    return lines, results, files, identical


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--seed", required=True, type=int, help="the training seed whose four analyses are repeated (0 to 4)")
    parser.add_argument("--output-folder", required=True,
                        help="an absolute path outside the repo; it must not exist (unless --start-at names a later step)")
    parser.add_argument("--start-at", default=STEP_NAMES[0], choices=STEP_NAMES,
                        help="continue an earlier rerun of this output folder from this step; the default is the first step")
    parser.add_argument("--configs-folder", default=str(REPO_ROOT / "configs"),
                        help="where the four source configs are read; anything but the repo's configs folder is for rehearsals")
    arguments = parser.parse_args()

    git_commit = current_git_commit_of_clean_repo(REPO_ROOT)
    starts_at_the_first_step = arguments.start_at == STEP_NAMES[0]
    check_output_folder(arguments.output_folder, REPO_ROOT, starts_at_the_first_step)

    source_configs = read_source_configs(arguments.configs_folder, arguments.seed)
    configs, saved_folders, new_folders = configs_of_the_rerun(source_configs, arguments.output_folder)
    for analysis in ANALYSES:
        if not os.path.isdir(saved_folders[analysis]):
            raise FileNotFoundError(f"the saved folder of {analysis} does not exist: {saved_folders[analysis]}")
    configs_folder = os.path.join(arguments.output_folder, "configs")
    logs_folder = os.path.join(arguments.output_folder, "logs")
    write_or_check_configs(configs, configs_folder, starts_at_the_first_step)
    os.makedirs(logs_folder, exist_ok=True)

    def utc_now():
        return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    print(f"Rerun of the seed {arguments.seed} analyses at commit {git_commit[:7]}, into {arguments.output_folder}", flush=True)
    record = {"git_commit": git_commit, "seed": arguments.seed, "started_at_step": arguments.start_at,
              "started_at_utc": utc_now(), "saved_folders": saved_folders, "new_folders": new_folders, "steps": []}
    record_name = "rerun_record.json" if starts_at_the_first_step else f"rerun_record_from_{arguments.start_at.replace(' ', '_')}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json"
    record_path = os.path.join(arguments.output_folder, record_name)

    steps = steps_of_the_rerun(sys.executable, configs_folder)
    for step in steps[STEP_NAMES.index(arguments.start_at):]:
        print(f"  {step['name']}: started {utc_now()} ...", flush=True)
        seconds, log_path, exit_code = run_step(step, logs_folder, dict(os.environ))
        record["steps"].append({"name": step["name"], "command": step["command"], "seconds": round(seconds, 1),
                                "log": log_path, "exit_code": exit_code})
        if exit_code != 0:
            record["failed_at_step"] = step["name"]
            write_json_file(record_path, record)
            print(f"FAILED: {step['name']} after {seconds:.0f} s (exit code {exit_code}). The end of {log_path}:")
            for line in last_lines(log_path, 40):
                print("    " + line)
            raise SystemExit(f"RESULT: the step {step['name']!r} failed; no later step was run and nothing was compared.")
        print(f"  {step['name']}: finished in {seconds / 60:.1f} minutes.", flush=True)

    lines, results, files, identical = lines_of_the_comparison(saved_folders, new_folders)
    if files == identical:
        verdict = f"RESULT: all {files} CSV files are identical, byte for byte, to the saved ones."
    else:
        verdict = f"RESULT: {files - identical} of {files} CSV files DIFFER from the saved ones."
    lines = [f"Comparison with the saved outputs of seed {arguments.seed} (code at commit {git_commit[:7]}, compared {utc_now()}):"] + lines + [verdict]
    with open(os.path.join(arguments.output_folder, "comparison.txt"), "a") as comparison_file:
        comparison_file.write("\n".join(lines) + "\n\n")
    record["comparison"] = results
    record["csv_files_compared"], record["csv_files_identical"] = files, identical
    write_json_file(record_path, record)
    print("\n".join(lines[:-1]))
    if files != identical:
        raise SystemExit(verdict)
    print(verdict)


if __name__ == "__main__":
    main()
