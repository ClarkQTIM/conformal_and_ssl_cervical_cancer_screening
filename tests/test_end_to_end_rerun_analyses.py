"""
Check the rerun of the analyses (`end_to_end/rerun_analyses.py`) without running an analysis.

What is checked: the configs of the rerun differ from the configs of the seed in the listed fields
only, write into the output folder and point the three later analyses at the new six-experiments
folder; each passes the check of its analysis; and the comparison of two CSV files says "identical"
only for files that are equal byte for byte, and counts by hand what differs otherwise.

The rerun itself reads the saved predictions and takes hours, so it is done on the server.
"""

import copy
import os

import pytest

from end_to_end.rerun_analyses import (
    ANALYSES,
    CHANGED_FIELDS,
    STEP_NAMES,
    compare_csv_files,
    compare_folders,
    configs_of_the_rerun,
    describe,
    packages_that_differ,
    read_source_configs,
    source_config_names,
    steps_of_the_rerun,
)
from end_to_end.smoke_test import write_or_check_configs

OUTPUT_FOLDER = "/made/up/folder/of_the_rerun"


@pytest.fixture
def source_configs(repo_root):
    return read_source_configs(repo_root / "configs", seed=0)


def test_the_source_configs_are_those_of_the_seed():
    assert source_config_names(3) == {
        "six_experiments": "stage4_six_experiments_seed3.json",
        "reviewer_additions": "stage4_reviewer_additions_seed3.json",
        "by_study": "stage4_by_study_seed3.json",
        "sets_by_study": "stage4_sets_by_study_seed3.json",
    }


def test_copies_differ_from_the_configs_of_the_seed_in_the_listed_fields_only(source_configs):
    before = copy.deepcopy(source_configs)
    configs, saved_folders, new_folders = configs_of_the_rerun(source_configs, OUTPUT_FOLDER)
    assert source_configs == before                                   # the sources are not changed

    for analysis in ANALYSES:
        changed = {path[0] for name, path in CHANGED_FIELDS if name == analysis}
        for key in source_configs[analysis]:
            if key in changed:
                assert configs[analysis][key] != source_configs[analysis][key], (analysis, key)
            else:
                assert configs[analysis][key] == source_configs[analysis][key], (analysis, key)
        assert sorted(configs[analysis]) == sorted(source_configs[analysis])
    # in particular the numbers of splits and resamplings, the seed and the models are the saved run's
    for key in ["number_of_splits", "number_of_resamplings_of_women", "analysis_seed", "models", "predictions_folder", "alpha"]:
        assert configs["six_experiments"][key] == source_configs["six_experiments"][key]
    assert configs["six_experiments"]["number_of_resamplings_of_women"] == 10000


def test_the_rerun_writes_into_the_output_folder_and_repeats_the_chain(source_configs):
    configs, saved_folders, new_folders = configs_of_the_rerun(source_configs, OUTPUT_FOLDER)

    assert new_folders == {
        "six_experiments": OUTPUT_FOLDER + "/six_experiments_seed0",
        "reviewer_additions": OUTPUT_FOLDER + "/reviewer_additions_seed0",
        "by_study": OUTPUT_FOLDER + "/by_study_seed0",
        "sets_by_study": OUTPUT_FOLDER + "/sets_by_study_seed0",
    }
    for analysis in ANALYSES:
        assert configs[analysis]["output_folder"] == new_folders[analysis]
        assert saved_folders[analysis] == source_configs[analysis]["output_folder"]
        assert not saved_folders[analysis].startswith(OUTPUT_FOLDER)
    for analysis in ANALYSES[1:]:
        assert configs[analysis]["six_experiments_folder"] == new_folders["six_experiments"]


def test_saved_outputs_that_are_not_one_chain_are_refused(source_configs):
    source_configs["by_study"]["six_experiments_folder"] = "/another/analysis"
    with pytest.raises(ValueError, match="by_study is pointed at /another/analysis"):
        configs_of_the_rerun(source_configs, OUTPUT_FOLDER)


def test_each_config_of_the_rerun_passes_the_check_of_its_analysis(source_configs, tmp_path):
    from stage4.by_study import load_by_study_config
    from stage4.reviewer_additions import load_additions_config
    from stage4.sets_by_study import load_sets_by_study_config
    from stage4.six_experiments import load_analysis_config

    configs, _, _ = configs_of_the_rerun(source_configs, OUTPUT_FOLDER)
    configs_folder = str(tmp_path / "configs")
    write_or_check_configs(configs, configs_folder, starts_at_the_first_step=True)
    load_analysis_config(os.path.join(configs_folder, "six_experiments.json"))
    load_additions_config(os.path.join(configs_folder, "reviewer_additions.json"))
    load_by_study_config(os.path.join(configs_folder, "by_study.json"))
    load_sets_by_study_config(os.path.join(configs_folder, "sets_by_study.json"))


def test_the_steps_are_the_four_analyses_in_their_order():
    steps = steps_of_the_rerun("python", "/somewhere/configs")
    assert [step["name"] for step in steps] + ["comparison"] == STEP_NAMES
    assert steps[0]["command"] == ["python", "stage4/six_experiments.py", "--config", "/somewhere/configs/six_experiments.json"]
    assert steps[3]["command"] == ["python", "stage4/sets_by_study.py", "--config", "/somewhere/configs/sets_by_study.json"]
    for step in steps:
        assert os.path.exists(step["command"][1]), "the script exists in the repo"


# --------------------------------------------------------------------------- the comparison of two files

def write(path, text):
    with open(path, "w", newline="") as file:
        file.write(text)
    return str(path)


def test_equal_files_are_identical_and_nothing_else_is(tmp_path):
    saved = write(tmp_path / "saved.csv", "name,value\na,0.5\nb,1.25\n")
    assert compare_csv_files(saved, write(tmp_path / "same.csv", "name,value\na,0.5\nb,1.25\n")) == {"identical": True}
    # the same numbers written another way are not the same file
    other = compare_csv_files(saved, write(tmp_path / "other.csv", "name,value\na,0.50\nb,1.25\n"))
    assert other["identical"] is False
    assert other["cells_that_differ"] == 1 and other["largest_difference_between_two_numbers"] == 0.0


def test_what_differs_is_counted_by_hand(tmp_path):
    saved = write(tmp_path / "saved.csv", "name,value,interval\na,0.5,0.25\nb,1.25,\nc,2.0,nan\n")
    # four cells differ: 0.5 -> 0.75 and 1.25 -> 1.0 (each by 0.25), the name c -> C, and nan -> 3.0
    new = write(tmp_path / "new.csv", "name,value,interval\na,0.75,0.25\nb,1.0,\nC,2.0,3.0\n")
    result = compare_csv_files(saved, new)
    assert result["identical"] is False and result["same_shape"] is True
    assert result["rows_saved"] == 4 and result["rows_new"] == 4          # the header and three rows
    assert result["cells_that_differ"] == 4
    assert result["cells_that_differ_other_than_as_numbers"] == 2          # the name, and nan against a number
    assert result["largest_difference_between_two_numbers"] == 0.25
    assert describe(result) == ("DIFFERENT: 4 rows; 4 cells differ, 2 of them other than as numbers; "
                                "largest difference between two numbers 0.25")


def test_a_file_with_other_rows_is_not_compared_cell_by_cell(tmp_path):
    saved = write(tmp_path / "saved.csv", "name,value\na,0.5\nb,1.25\n")
    result = compare_csv_files(saved, write(tmp_path / "shorter.csv", "name,value\na,0.5\n"))
    assert result == {"identical": False, "rows_saved": 3, "rows_new": 2, "same_shape": False}
    assert describe(result).startswith("DIFFERENT: 3 rows saved, 2 rows new")


def test_folders_are_compared_file_by_file_and_a_missing_file_is_a_difference(tmp_path):
    saved_folder, new_folder = tmp_path / "saved", tmp_path / "new"
    saved_folder.mkdir()
    new_folder.mkdir()
    for folder in [saved_folder, new_folder]:
        write(folder / "numbers.csv", "a,b\n1,2\n")
        write(folder / "report.txt", f"written into {folder}\n")        # not a CSV file: not compared
    write(saved_folder / "splits.csv", "split,image\n0,x\n")
    write(new_folder / "extra.csv", "a\n1\n")

    results = compare_folders(str(saved_folder), str(new_folder))
    assert sorted(results) == ["extra.csv", "numbers.csv", "splits.csv"]
    assert results["numbers.csv"] == {"identical": True}
    assert results["splits.csv"] == {"identical": False, "missing": "the new folder has no such file"}
    assert results["extra.csv"] == {"identical": False, "missing": "the saved folder has no such file"}
    assert describe(results["numbers.csv"]) == "identical"


def test_packages_whose_version_changed_are_named_without_any_path(tmp_path):
    saved_folder, new_folder = tmp_path / "saved", tmp_path / "new"
    saved_folder.mkdir()
    new_folder.mkdir()
    assert packages_that_differ(str(saved_folder), str(new_folder)) is None      # no pip_freeze.txt to compare
    write(saved_folder / "pip_freeze.txt", "numpy==1.26.4\nscipy==1.13.0\nmine @ file:///home/someone/mine\ngone==1.0\n")
    write(new_folder / "pip_freeze.txt", "numpy==2.0.0\nscipy==1.13.0\nmine @ file:///home/someone_else/mine\n")
    assert packages_that_differ(str(saved_folder), str(new_folder)) == [
        "gone: 1.0 when saved, absent now",
        "mine: from a path when saved, from a path now",
        "numpy: 1.26.4 when saved, 2.0.0 now",
    ]
