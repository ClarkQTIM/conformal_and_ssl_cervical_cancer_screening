"""
Check that stage 5 reads the saved outputs it is given, records their hashes, and stops when the
files do not belong together (stage5/saved_outputs.py). The outputs are made up (tests/made_up_saved_outputs.py).
"""

import hashlib
import json

import pytest

from stage5.saved_outputs import (FilesRead, check_outputs_of_one_seed, check_seeds_belong_together, load_tables_config,
                                  read_all_outputs)
from tests.made_up_saved_outputs import made_up_outputs, write_outputs


def written_config(tmp_path, seeds=(0, 1)):
    """Write made-up outputs for the seeds and return a config that names them."""
    config = {"primary_seed": seeds[0], "outputs_of_each_seed": {}, "input_list_report": str(tmp_path / "report.json"),
              "output_folder": str(tmp_path / "tables")}
    for seed in seeds:
        config["outputs_of_each_seed"][str(seed)] = write_outputs(str(tmp_path / "outputs"), seed, made_up_outputs(seed))
    return config


def read_one_seed(tmp_path, seed=0):
    config = written_config(tmp_path, seeds=(seed,))
    files_read = FilesRead()
    return read_all_outputs(config, files_read)[seed], files_read


def test_every_file_read_is_recorded_with_its_hash(tmp_path):
    config = written_config(tmp_path)
    files_read = FilesRead()
    outputs_of_each_seed = read_all_outputs(config, files_read)
    assert sorted(outputs_of_each_seed) == [0, 1]
    # 11 files for each seed: 3 of the six experiments, 2 of the additions, 3 by study, 3 of the sets by study
    assert len(files_read.sha256_of_each_path) == 22
    numbers_path = config["outputs_of_each_seed"]["0"]["six_experiments_folder"] + "/numbers.csv"
    with open(numbers_path, "rb") as numbers_file:
        assert files_read.sha256_of_each_path[numbers_path] == hashlib.sha256(numbers_file.read()).hexdigest()


def test_fields_are_kept_as_the_text_in_the_file(tmp_path):
    outputs, _ = read_one_seed(tmp_path)
    assert {type(value) for row in outputs["numbers"] for value in row.values()} == {str}


def test_a_run_of_another_seed_stops_the_reading(tmp_path):
    outputs, files_read = read_one_seed(tmp_path, seed=0)
    with pytest.raises(ValueError, match="is a run of seed 0"):
        check_outputs_of_one_seed(3, outputs, files_read)


def test_a_later_analysis_built_on_another_analysis_stops_the_reading(tmp_path):
    outputs, files_read = read_one_seed(tmp_path)
    outputs["by_study_record"]["six_experiments"]["analysis_record_sha256"] = "the hash of another analysis"
    with pytest.raises(ValueError, match="by_study_record: it was built on another analysis"):
        check_outputs_of_one_seed(0, outputs, files_read)


def test_a_smoke_test_is_not_accepted(tmp_path):
    outputs, files_read = read_one_seed(tmp_path)
    outputs["additions_record"]["smoke_test"] = True
    with pytest.raises(ValueError, match="smoke test"):
        check_outputs_of_one_seed(0, outputs, files_read)


def test_a_missing_model_stops_the_reading(tmp_path):
    outputs, files_read = read_one_seed(tmp_path)
    del outputs["analysis_record"]["models"][0]
    with pytest.raises(ValueError, match="the tables are written for"):
        check_outputs_of_one_seed(0, outputs, files_read)


def test_studies_counted_differently_by_the_two_by_study_analyses_stop_the_reading(tmp_path):
    outputs, files_read = read_one_seed(tmp_path)
    outputs["counts_of_sets_by_study"][2]["women"] = "11"
    with pytest.raises(ValueError, match="count the study CVT differently"):
        check_outputs_of_one_seed(0, outputs, files_read)


def test_seeds_analysed_on_different_images_do_not_belong_together():
    outputs_of_each_seed = {0: made_up_outputs(0), 1: made_up_outputs(1)}
    check_seeds_belong_together(outputs_of_each_seed)
    outputs_of_each_seed[1]["analysis_record"]["as_analysed"]["images"] = 99
    with pytest.raises(ValueError, match="differ in 'as_analysed'"):
        check_seeds_belong_together(outputs_of_each_seed)


def test_seeds_analysed_with_different_alpha_do_not_belong_together():
    outputs_of_each_seed = {0: made_up_outputs(0), 1: made_up_outputs(1)}
    outputs_of_each_seed[1]["analysis_record"]["conformal"]["alpha"] = 0.05
    with pytest.raises(ValueError, match="different values of alpha"):
        check_seeds_belong_together(outputs_of_each_seed)


def write_config_file(tmp_path, config):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    return str(path)


def test_the_config_has_no_defaults_and_no_unknown_keys(tmp_path):
    config = written_config(tmp_path)
    assert load_tables_config(write_config_file(tmp_path, config)) == config
    without_a_key = {key: value for key, value in config.items() if key != "input_list_report"}
    with pytest.raises(ValueError, match="the keys must be exactly"):
        load_tables_config(write_config_file(tmp_path, without_a_key))
    with pytest.raises(ValueError, match="the keys must be exactly"):
        load_tables_config(write_config_file(tmp_path, dict(config, one_more="x")))


def test_the_primary_seed_must_be_one_of_the_seeds(tmp_path):
    config = written_config(tmp_path)
    with pytest.raises(ValueError, match="primary_seed must be one of the seeds"):
        load_tables_config(write_config_file(tmp_path, dict(config, primary_seed=7)))


def test_a_folder_named_twice_is_refused(tmp_path):
    config = written_config(tmp_path)
    config["outputs_of_each_seed"]["1"]["by_study_folder"] = config["outputs_of_each_seed"]["0"]["by_study_folder"]
    with pytest.raises(ValueError, match="a folder is named twice"):
        load_tables_config(write_config_file(tmp_path, config))
