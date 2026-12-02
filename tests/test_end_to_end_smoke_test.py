"""
Check the end-to-end smoke test (`end_to_end/smoke_test.py`) without running any stage.

What is checked: the configs it writes differ from the smoke-test configs of the repo in the listed
fields only; everything it writes lies in its output folder; each written config passes the check
of the stage that will read it; the stages are chained to each other; and the commands are the
ones of the stage READMEs, on the GPU that was asked for.

Running the stages themselves needs a GPU and the images, so that is done on the server.
"""

import copy
import json
import os

import pytest

from end_to_end.smoke_test import (
    CHANGED_FIELDS,
    SEED,
    SOURCE_CONFIGS,
    STEP_NAMES,
    check_output_folder,
    configs_of_the_test,
    folders_of_the_test,
    read_recorded_hashes,
    read_source_configs,
    steps_of_the_test,
    write_or_check_configs,
)

OUTPUT_FOLDER = "/made/up/folder/of_the_test"
HASHES = {"manifest_sha256": "manifest-hash", "input_list_sha256": "input-list-hash"}


@pytest.fixture
def source_configs(repo_root):
    return read_source_configs(repo_root / "configs")


def without_the_changed_fields(configs):
    """The configs with every field of CHANGED_FIELDS removed, so that the rest can be compared."""
    stripped = copy.deepcopy(configs)
    for name, path in CHANGED_FIELDS:
        part = stripped[name]
        for key in path[:-1]:
            part = part[key]
        del part[path[-1]]
    return stripped


def test_copies_differ_from_the_smoke_test_configs_in_the_listed_fields_only(source_configs):
    configs = configs_of_the_test(source_configs, OUTPUT_FOLDER)

    assert sorted(configs) == sorted(SOURCE_CONFIGS)
    assert without_the_changed_fields(configs) == without_the_changed_fields(source_configs)
    # and every listed field did change: none is on the list for nothing
    for name, path in CHANGED_FIELDS:
        new, old = configs[name], source_configs[name]
        for key in path:
            new, old = new[key], old[key]
        assert new != old, (name, path)


def test_the_source_configs_are_not_changed_by_making_the_copies(source_configs):
    before = copy.deepcopy(source_configs)
    configs_of_the_test(source_configs, OUTPUT_FOLDER)
    assert source_configs == before


def test_every_folder_that_is_written_to_lies_in_the_output_folder(source_configs):
    configs = configs_of_the_test(source_configs, OUTPUT_FOLDER)
    for folder in folders_of_the_test(OUTPUT_FOLDER).values():
        assert folder.startswith(OUTPUT_FOLDER + os.sep)
    written_to = [
        configs["stage1_pretraining"]["run"]["output_folder"],
        configs["stage2_supervised"]["run"]["runs_folder"],
        configs["stage2_dino"]["run"]["runs_folder"],
        configs["stage3_prediction"]["predictions_folder"],
        configs["stage4_analysis"]["output_folder"],
    ]
    for folder in written_to:
        assert folder.startswith(OUTPUT_FOLDER + os.sep)
    # the two files that are only read are the existing ones, untouched
    assert configs["stage1_pretraining"]["run"]["manifest_csv"] == source_configs["stage1_pretraining"]["run"]["manifest_csv"]
    assert configs["stage2_dino"]["run"]["input_list_csv"] == source_configs["stage2_dino"]["run"]["input_list_csv"]


def test_each_stage_reads_what_the_stage_before_it_writes(source_configs):
    configs = configs_of_the_test(source_configs, OUTPUT_FOLDER)

    # fine-tuning of the SSL arm starts from a checkpoint in the folder of this test's pretraining run
    checkpoint = configs["stage2_dino"]["run"]["dino_checkpoint"]
    assert os.path.dirname(checkpoint) == configs["stage1_pretraining"]["run"]["output_folder"]
    assert os.path.basename(checkpoint) == "checkpoint_epoch_0002.pth"   # two epochs are trained
    assert configs["stage1_pretraining"]["dino"]["epochs"] == 2
    assert configs["stage2_dino"]["run"]["dino_checkpoint_completed_epochs"] == 2
    # the analysis reads the folder the predictions are written to ...
    assert configs["stage4_analysis"]["predictions_folder"] == configs["stage3_prediction"]["predictions_folder"]
    # ... and exactly the two runs that fine-tuning writes, one for each arm
    assert configs["stage4_analysis"]["models"] == [
        {"architecture": "resnet50", "supervised": "resnet50_supervised_seed0", "dino": "resnet50_dino_seed0"}]
    # the analysis is told that it reads a smoke test, and of the validation set
    assert configs["stage4_analysis"]["smoke_test"] is True
    assert configs["stage3_prediction"]["partition"] == "val"
    assert configs["stage4_analysis"]["partition"] == "val"


def test_each_written_config_passes_the_check_of_its_stage(source_configs, tmp_path):
    from stage1.config import load_training_config
    from stage2.config import load_finetuning_config
    from stage3.predict import load_prediction_config
    from stage4.six_experiments import load_analysis_config

    configs = configs_of_the_test(source_configs, OUTPUT_FOLDER)
    configs_folder = str(tmp_path / "configs")
    write_or_check_configs(configs, configs_folder, starts_at_the_first_step=True)

    def path_of(name):
        return os.path.join(configs_folder, name + ".json")

    load_training_config(path_of("stage1_pretraining"))
    load_finetuning_config(path_of("stage2_supervised"))
    load_finetuning_config(path_of("stage2_dino"))
    load_prediction_config(path_of("stage3_prediction"))
    load_analysis_config(path_of("stage4_analysis"))
    # a test that continues finds the same configs and goes on; changed ones stop it
    write_or_check_configs(configs, configs_folder, starts_at_the_first_step=False)
    changed = copy.deepcopy(configs)
    changed["stage3_prediction"]["monte_carlo_passes"] = 7
    with pytest.raises(ValueError, match="stage3_prediction.json"):
        write_or_check_configs(changed, configs_folder, starts_at_the_first_step=False)


def test_the_steps_are_the_commands_of_the_stage_readmes(source_configs):
    configs = configs_of_the_test(source_configs, OUTPUT_FOLDER)
    steps = steps_of_the_test("python", 3, 29590, OUTPUT_FOLDER, configs, HASHES)

    assert [step["name"] for step in steps] == STEP_NAMES
    command_of = {step["name"]: step["command"] for step in steps}
    assert command_of["pretraining"] == [
        "launch/with_gpu.sh", "3", "29590", "python", "stage1/pretrain_dino.py",
        "--config", OUTPUT_FOLDER + "/configs/stage1_pretraining.json",
        "--manifest-sha256", "manifest-hash", "--num-workers", "16"]
    assert command_of["fine-tuning dino"] == [
        "launch/stage2_with_gpu.sh", "3", "python", "stage2/finetune.py",
        "--config", OUTPUT_FOLDER + "/configs/stage2_dino.json", "--seed", str(SEED),
        "--input-list-sha256", "input-list-hash", "--num-workers", "4", "--device", "cuda:0"]
    assert command_of["prediction supervised"] == [
        "launch/stage2_with_gpu.sh", "3", "python", "stage3/predict.py",
        "--config", OUTPUT_FOLDER + "/configs/stage3_prediction.json",
        "--run-folder", OUTPUT_FOLDER + "/stage2/runs/resnet50_supervised_seed0",
        "--input-list-sha256", "input-list-hash", "--num-workers", "4", "--device", "cuda:0"]
    assert command_of["analysis"] == ["python", "stage4/six_experiments.py",
                                      "--config", OUTPUT_FOLDER + "/configs/stage4_analysis.json"]
    assert command_of["figures"] == ["python", "stage4/paper_figures.py",
                                     "--analysis-folder", OUTPUT_FOLDER + "/stage4/six_experiments",
                                     "--output-folder", OUTPUT_FOLDER + "/stage4/figures"]


def test_the_gpu_steps_use_the_card_that_was_asked_for_and_the_others_use_none(source_configs):
    configs = configs_of_the_test(source_configs, OUTPUT_FOLDER)
    steps = steps_of_the_test("python", 5, 29590, OUTPUT_FOLDER, configs, HASHES)
    for step in steps:
        command = step["command"]
        if step["name"] in ["analysis", "figures"]:
            assert command[0] == "python"                     # no launch script, so no GPU is chosen
        else:
            assert command[0].startswith("launch/") and command[1] == "5"
            assert os.path.exists(command[0]), "the launch script exists in the repo"


def test_the_recorded_hashes_are_read_from_the_two_build_reports(source_configs, tmp_path):
    configs = configs_of_the_test(source_configs, OUTPUT_FOLDER)
    manifest_folder, input_list_folder = tmp_path / "manifest", tmp_path / "input_list"
    manifest_folder.mkdir()
    input_list_folder.mkdir()
    configs["stage1_pretraining"]["run"]["manifest_csv"] = str(manifest_folder / "manifest.csv")
    for name in ["stage2_supervised", "stage2_dino"]:
        configs[name]["run"]["input_list_csv"] = str(input_list_folder / "input_list.csv")
    (manifest_folder / "manifest_report.json").write_text(json.dumps({"manifest": {"sha256": "aaa", "images": 5}}))
    (input_list_folder / "input_list_report.json").write_text(json.dumps({"input_list_sha256": "bbb"}))

    assert read_recorded_hashes(configs) == {"manifest_sha256": "aaa", "input_list_sha256": "bbb"}


def test_the_output_folder_must_be_new_absolute_and_outside_the_repo(repo_root, tmp_path):
    new_folder = str(tmp_path / "new")
    check_output_folder(new_folder, repo_root, starts_at_the_first_step=True)            # accepted

    with pytest.raises(ValueError, match="absolute"):
        check_output_folder("relative/folder", repo_root, starts_at_the_first_step=True)
    with pytest.raises(ValueError, match="inside the repo"):
        check_output_folder(str(repo_root / "outputs_of_the_test"), repo_root, starts_at_the_first_step=True)
    with pytest.raises(ValueError, match="already exists"):
        check_output_folder(str(tmp_path), repo_root, starts_at_the_first_step=True)
    # a test that continues needs the folder of the test it continues
    with pytest.raises(ValueError, match="does not exist"):
        check_output_folder(new_folder, repo_root, starts_at_the_first_step=False)
    check_output_folder(str(tmp_path), repo_root, starts_at_the_first_step=False)        # accepted
