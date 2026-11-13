"""
Tests of the pretraining configs (configs/stage1_*.json, stage1/config.py).

The main point: the DINO settings of the redo are the 2024 settings, read from the
2024 runs' own `training_args` records, apart from differences listed here by name.
"""

import copy
import json

import pytest

from stage1.config import list_config_differences, load_training_config, make_fork_style_arguments

CONFIG_FILE_OF_ARCHITECTURE = {
    "densenet121": "stage1_densenet121.json",
    "resnet50": "stage1_resnet50.json",
    "efficientnet_v2_s": "stage1_efficientnet_v2_s.json",
}

# 2024 arguments that the redo's "dino" settings do not carry, and why:
#   arch            replaced by run.architecture, with exact names
#   patch_size      only used by Vision Transformers
#   drop_path_rate  only used by Vision Transformers
#   data_path       replaced by the manifest (run.manifest_csv)
#   output_dir      replaced by run.output_folder
#   saveckp_freq    replaced by run.checkpoint_every_epochs (10 instead of 20)
#   dist_url        a fixed value in stage1/config.py, not a setting
#   local_rank      unused by the fork's own code
ARGUMENTS_OF_2024_NOT_CARRIED_OVER = {
    "arch", "patch_size", "drop_path_rate", "data_path", "output_dir", "saveckp_freq", "dist_url", "local_rank",
}

# The number of data-loading workers is a speed setting. It is set from the speed
# measurement and may differ from 2024's value (10) without changing the method.
SETTINGS_THAT_MAY_DIFFER_FROM_2024 = {"num_workers"}

A_VALID_HASH = "0" * 64


def read_json(path):
    with open(path) as json_file:
        return json.load(json_file)


def write_config_with_a_hash(repo_root, tmp_path, file_name, changes=None):
    """Copy a repo config to a temporary file with a well-formed manifest hash, plus optional changes."""
    config = read_json(repo_root / "configs" / file_name)
    config["run"]["manifest_sha256"] = A_VALID_HASH
    if changes is not None:
        changes(config)
    config_path = tmp_path / file_name
    config_path.write_text(json.dumps(config))
    return config_path


@pytest.mark.parametrize("architecture", ["densenet121", "resnet50", "efficientnet_v2_s"])
def test_dino_settings_are_the_2024_settings(repo_root, architecture):
    arguments_2024 = read_json(repo_root / "provenance" / "dino_runs_2024" / architecture / "training_args")
    dino_settings = read_json(repo_root / "configs" / CONFIG_FILE_OF_ARCHITECTURE[architecture])["dino"]

    for name, value in dino_settings.items():
        assert name in arguments_2024, name
        if name in SETTINGS_THAT_MAY_DIFFER_FROM_2024:
            continue
        assert value == arguments_2024[name], name

    assert set(arguments_2024.keys()) - set(dino_settings.keys()) == ARGUMENTS_OF_2024_NOT_CARRIED_OVER


def test_the_three_configs_differ_only_in_name_architecture_and_folder(repo_root):
    densenet = read_json(repo_root / "configs" / "stage1_densenet121.json")
    resnet = read_json(repo_root / "configs" / "stage1_resnet50.json")
    efficientnet = read_json(repo_root / "configs" / "stage1_efficientnet_v2_s.json")
    expected_differences = ["run.architecture", "run.output_folder", "run.run_name"]
    assert list_config_differences(densenet, resnet, []) == expected_differences
    assert list_config_differences(densenet, efficientnet, []) == expected_differences


def test_the_smoke_test_differs_from_the_real_run_only_where_listed(repo_root):
    real_run = read_json(repo_root / "configs" / "stage1_resnet50.json")
    smoke_test = read_json(repo_root / "configs" / "stage1_smoke_test_resnet50.json")
    assert list_config_differences(real_run, smoke_test, []) == [
        "run.checkpoint_every_epochs",   # 1 instead of 10
        "run.maximum_number_of_images",  # 200 instead of all
        "run.output_folder",
        "run.run_name",
        "dino.epochs",                   # 2 instead of 100
        "dino.warmup_epochs",            # 1 instead of 10 (it cannot exceed the number of epochs)
    ]
    assert smoke_test["dino"]["epochs"] == 2
    assert smoke_test["run"]["maximum_number_of_images"] == 200
    assert real_run["dino"]["epochs"] == 100
    assert real_run["run"]["maximum_number_of_images"] is None
    assert real_run["run"]["checkpoint_every_epochs"] == 10


@pytest.mark.parametrize("file_name", sorted(CONFIG_FILE_OF_ARCHITECTURE.values()) + ["stage1_smoke_test_resnet50.json"])
def test_every_config_loads_once_its_manifest_hash_is_set(repo_root, tmp_path, file_name):
    config = load_training_config(write_config_with_a_hash(repo_root, tmp_path, file_name))
    assert config["run"]["starting_weights"] == "supervised_imagenet"
    assert config["run"]["partitions_whose_women_are_excluded"] == ["test", "test2"]


def test_a_config_without_a_real_manifest_hash_is_refused(repo_root, tmp_path):
    def break_the_hash(config):
        config["run"]["manifest_sha256"] = "not set yet"
    with pytest.raises(ValueError) as error:
        load_training_config(write_config_with_a_hash(repo_root, tmp_path, "stage1_resnet50.json", break_the_hash))
    assert "manifest_sha256" in str(error.value)


def test_unknown_and_missing_keys_are_refused(repo_root, tmp_path):
    def add_a_misspelt_key(config):
        config["dino"]["learning_rate"] = 0.03
    with pytest.raises(ValueError) as error:
        load_training_config(write_config_with_a_hash(repo_root, tmp_path, "stage1_resnet50.json", add_a_misspelt_key))
    assert "unexpected keys ['learning_rate']" in str(error.value)

    def remove_a_key(config):
        del config["dino"]["lr"]
    with pytest.raises(ValueError) as error:
        load_training_config(write_config_with_a_hash(repo_root, tmp_path, "stage1_resnet50.json", remove_a_key))
    assert "missing keys ['lr']" in str(error.value)


def test_settings_the_redo_does_not_allow_are_refused(repo_root, tmp_path):
    def use_the_2024_architecture_name(config):
        config["run"]["architecture"] = "dino_resnet50"

    def use_other_starting_weights(config):
        config["run"]["starting_weights"] = "dino_imagenet"

    def use_another_optimizer(config):
        config["dino"]["optimizer"] = "adamw"

    def warm_up_longer_than_the_run(config):
        config["dino"]["warmup_epochs"] = 101

    for change in [use_the_2024_architecture_name, use_other_starting_weights, use_another_optimizer, warm_up_longer_than_the_run]:
        with pytest.raises(ValueError):
            load_training_config(write_config_with_a_hash(repo_root, tmp_path, "stage1_resnet50.json", change))


def test_fork_style_arguments_carry_the_settings_unchanged(repo_root, tmp_path):
    config = load_training_config(write_config_with_a_hash(repo_root, tmp_path, "stage1_resnet50.json"))
    config_before = copy.deepcopy(config)
    args = make_fork_style_arguments(config)

    assert args.lr == 0.03
    assert args.batch_size_per_gpu == 64
    assert args.epochs == 100
    assert args.global_crops_scale == [0.14, 1.0]
    assert args.dist_url == "env://"

    # changing the arguments object must not change the config it came from
    args.epochs = 1
    args.global_crops_scale.append(99)
    assert config == config_before
