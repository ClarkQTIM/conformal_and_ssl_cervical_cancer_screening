"""
Tests of the fine-tuning configs (configs/stage2_*.json, stage2/config.py).

The main points: the training settings of the redo are the 2024 settings, read from the
2024 runs' own `params.json` files, apart from differences listed here by name; the two
arms of an architecture have the same settings; and the smoke-test configs differ from
the real ones only in what is listed here.
"""

import copy
import json

import pytest

from stage2.config import load_finetuning_config, run_folder_of, run_name_of

ARCHITECTURES = ["densenet121", "resnet50", "efficientnet_v2_s"]
ARMS = ["supervised", "dino"]
RUNS_OF_2024 = ["RN50", "EffNetV2S", "DINO_DN121", "DINO_RN50", "DINO_EffNetV2S"]

# The one recipe setting that 2024 did not have (analysis plan, section 6).
RECIPE_KEYS_ADDED_IN_THE_REDO = {"early_stopping_patience"}

# 2024 settings that the redo's recipe does not carry, and why:
#   architecture          replaced by run.architecture, with exact names
#   chkpt_path            replaced by run.dino_checkpoint
#   device                given on the command line; the launch script picks the GPU
#   seed                  given on the command line; five runs per arm share one config
#   data_origin           "None" in 2024: no subsetting by study. Not carried over.
#   train_frac, test_frac only used when a table has no partition column
#   custom_norms          null in 2024. The redo has one input definition, in stage2/image_steps.py
#   custom_transforms     false in 2024. As above.
#   train_transforms, val_transforms
#                         written out in stage2/image_steps.py; tests/test_stage2_image_steps.py
#                         compares them with these 2024 files
#   foc_gamma, foc_kappa_adjustment, foc_coeff, kappa_coeff
#                         null in 2024: settings of other losses
SETTINGS_OF_2024_NOT_CARRIED_OVER = {
    "architecture", "chkpt_path", "device", "seed", "data_origin", "train_frac", "test_frac",
    "custom_norms", "custom_transforms", "train_transforms", "val_transforms",
    "foc_gamma", "foc_kappa_adjustment", "foc_coeff", "kappa_coeff",
}


def read_json(path):
    with open(path) as json_file:
        return json.load(json_file)


def params_of_2024(repo_root, run_name):
    return read_json(repo_root / "provenance" / "gray_zone_20261112" / "runs_2024" / run_name / "params.json")


def write_changed_config(repo_root, tmp_path, changes):
    """Copy the DINO DenseNet121 config to a temporary file after applying `changes` to it."""
    config = read_json(repo_root / "configs" / "stage2_densenet121_dino.json")
    changes(config)
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    return config_path


# --------------------------------------------------------------------------- the settings are those of 2024

@pytest.mark.parametrize("run_name", RUNS_OF_2024)
@pytest.mark.parametrize("architecture", ARCHITECTURES)
@pytest.mark.parametrize("arm", ARMS)
def test_recipe_is_the_2024_recipe(repo_root, run_name, architecture, arm):
    params = params_of_2024(repo_root, run_name)
    recipe = load_finetuning_config(repo_root / "configs" / f"stage2_{architecture}_{arm}.json")["recipe"]

    for name, value in recipe.items():
        if name in RECIPE_KEYS_ADDED_IN_THE_REDO:
            assert name not in params
        else:
            assert value == params[name], name
    # No 2024 setting is forgotten: each is either carried over or listed above with its reason.
    assert set(params.keys()) == (set(recipe.keys()) - RECIPE_KEYS_ADDED_IN_THE_REDO) | SETTINGS_OF_2024_NOT_CARRIED_OVER


@pytest.mark.parametrize("run_name", RUNS_OF_2024)
def test_the_2024_settings_that_are_not_carried_over_were_switched_off_in_2024(repo_root, run_name):
    params = params_of_2024(repo_root, run_name)
    assert params["data_origin"] == "None"
    assert params["custom_norms"] is None
    assert params["custom_transforms"] is False
    assert [params[name] for name in ["foc_gamma", "foc_kappa_adjustment", "foc_coeff", "kappa_coeff"]] == [None] * 4
    assert params["seed"] == 0


def test_the_values_of_the_recipe(repo_root):
    """Written out once, so that the numbers of the analysis plan (section 6) can be seen in one place."""
    recipe = load_finetuning_config(repo_root / "configs" / "stage2_densenet121_dino.json")["recipe"]
    assert recipe == {
        "model_type": "classification",
        "loss": "qwk",
        "batch_size": 8,
        "lr": 1e-05,
        "n_epochs": 75,
        "val_metric": "custom_cervix",
        "dropout_rate": 0.1,
        "is_weighted_loss": False,
        "is_weighted_sampling": False,
        "n_class": 3,
        "early_stopping_patience": 20,
    }


# --------------------------------------------------------------------------- the six arms

@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_the_two_arms_of_an_architecture_differ_in_the_starting_weights_only(repo_root, architecture):
    supervised = load_finetuning_config(repo_root / "configs" / f"stage2_{architecture}_supervised.json")
    dino = load_finetuning_config(repo_root / "configs" / f"stage2_{architecture}_dino.json")

    assert supervised["recipe"] == dino["recipe"]
    keys_that_differ = {name for name in supervised["run"] if supervised["run"][name] != dino["run"][name]}
    assert keys_that_differ == {"arm", "dino_checkpoint", "dino_checkpoint_completed_epochs"}
    assert supervised["run"]["architecture"] == dino["run"]["architecture"] == architecture
    assert (supervised["run"]["arm"], dino["run"]["arm"]) == ("supervised", "dino")
    assert supervised["run"]["maximum_number_of_images_per_class"] is None       # every image is used


def test_all_six_arms_share_one_recipe_one_input_list_and_one_folder_for_runs(repo_root):
    configs = [load_finetuning_config(repo_root / "configs" / f"stage2_{architecture}_{arm}.json")
               for architecture in ARCHITECTURES for arm in ARMS]
    for config in configs:
        assert config["recipe"] == configs[0]["recipe"]
        assert config["run"]["input_list_csv"] == configs[0]["run"]["input_list_csv"]
        assert config["run"]["runs_folder"] == configs[0]["run"]["runs_folder"]
    assert len({run_name_of(config) for config in configs}) == 6

    # The input list is the one that stage2/build_input_list.py writes.
    list_config = read_json(repo_root / "configs" / "stage2_input_list.json")
    assert configs[0]["run"]["input_list_csv"] == list_config["output_folder"] + "/input_list.csv"
    assert configs[0]["recipe"]["n_class"] == list_config["number_of_classes"]


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_dino_arm_starts_from_the_last_checkpoint_of_the_stage1_run_of_its_architecture(repo_root, architecture):
    stage1 = read_json(repo_root / "configs" / f"stage1_{architecture}.json")
    dino = load_finetuning_config(repo_root / "configs" / f"stage2_{architecture}_dino.json")

    assert stage1["run"]["architecture"] == architecture
    assert stage1["dino"]["epochs"] == 100
    assert dino["run"]["dino_checkpoint_completed_epochs"] == 100
    assert dino["run"]["dino_checkpoint"] == stage1["run"]["output_folder"] + "/checkpoint_epoch_0100.pth"


def test_run_folder_is_named_after_architecture_arm_and_seed(repo_root):
    config = load_finetuning_config(repo_root / "configs" / "stage2_efficientnet_v2_s_dino.json")
    assert run_name_of(config) == "efficientnet_v2_s_dino"
    assert run_folder_of(config, 3) == config["run"]["runs_folder"] + "/efficientnet_v2_s_dino_seed3"


# --------------------------------------------------------------------------- the smoke-test configs

@pytest.mark.parametrize("architecture, arm", [
    ("densenet121", "supervised"), ("resnet50", "supervised"), ("efficientnet_v2_s", "supervised"), ("resnet50", "dino"),
])
def test_smoke_test_config_differs_from_the_real_one_only_in_what_is_listed(repo_root, architecture, arm):
    real = load_finetuning_config(repo_root / "configs" / f"stage2_{architecture}_{arm}.json")
    smoke = load_finetuning_config(repo_root / "configs" / f"stage2_smoke_test_{architecture}_{arm}.json")

    allowed_to_differ = {"run.runs_folder", "run.maximum_number_of_images_per_class", "recipe.n_epochs"}
    if arm == "dino":
        allowed_to_differ |= {"run.dino_checkpoint", "run.dino_checkpoint_completed_epochs"}
    differing = {f"{part}.{name}" for part in ["run", "recipe"] for name in real[part] if real[part][name] != smoke[part][name]}
    assert differing == allowed_to_differ

    assert smoke["run"]["maximum_number_of_images_per_class"] == 16
    assert smoke["recipe"]["n_epochs"] == 2
    assert smoke["run"]["runs_folder"] != real["run"]["runs_folder"]       # smoke tests never write among the real runs
    assert smoke["run"]["runs_folder"].endswith("/stage2/smoke_tests")


def test_dino_smoke_test_uses_the_checkpoint_of_the_stage1_smoke_run(repo_root):
    stage1_smoke = read_json(repo_root / "configs" / "stage1_smoke_test_resnet50.json")
    smoke = load_finetuning_config(repo_root / "configs" / "stage2_smoke_test_resnet50_dino.json")
    assert stage1_smoke["dino"]["epochs"] == 2
    assert smoke["run"]["dino_checkpoint_completed_epochs"] == 2
    assert smoke["run"]["dino_checkpoint"] == stage1_smoke["run"]["output_folder"] + "/checkpoint_epoch_0002.pth"


# --------------------------------------------------------------------------- a config that is not as expected

def set_value(part, name, value):
    def change(config):
        config[part][name] = value
    return change


def remove_key(part, name):
    def change(config):
        del config[part][name]
    return change


@pytest.mark.parametrize("changes, expected_message", [
    (remove_key("recipe", "lr"), "missing keys \\['lr'\\]"),
    (set_value("recipe", "learning_rate", 1e-5), "unexpected keys \\['learning_rate'\\]"),
    (set_value("run", "seed", 0), "unexpected keys \\['seed'\\]"),                      # the seed is not a config setting
    (set_value("run", "architecture", "dino_densenet121"), "architecture must be one of"),
    (set_value("run", "arm", "ssl"), "arm must be one of"),
    (set_value("run", "dino_checkpoint", None), "the dino arm needs dino_checkpoint"),
    (set_value("run", "maximum_number_of_images_per_class", 0), "must be null"),
    (set_value("recipe", "model_type", "ordinal"), "only the model type"),
    (set_value("recipe", "loss", "ce"), "only the loss"),
    (set_value("recipe", "val_metric", "auc"), "only the selection metric"),
    (set_value("recipe", "is_weighted_sampling", True), "no class weights and no weighted sampling"),
    (set_value("recipe", "n_class", 2), "n_class must be at least 3"),
    (set_value("recipe", "early_stopping_patience", 0), "must be at least 1"),
    (set_value("recipe", "dropout_rate", 1.5), "dropout_rate must be between 0 and 1"),
])
def test_a_config_that_is_not_as_expected_is_refused(repo_root, tmp_path, changes, expected_message):
    config_path = write_changed_config(repo_root, tmp_path, changes)
    with pytest.raises(ValueError, match=expected_message):
        load_finetuning_config(config_path)


def test_supervised_arm_must_not_name_a_checkpoint(repo_root, tmp_path):
    config = read_json(repo_root / "configs" / "stage2_densenet121_supervised.json")
    with_checkpoint = copy.deepcopy(config)
    with_checkpoint["run"]["dino_checkpoint"] = "/some/checkpoint.pth"
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(with_checkpoint))
    with pytest.raises(ValueError, match="the supervised arm uses no DINO checkpoint"):
        load_finetuning_config(config_path)
