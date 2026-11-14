"""
Reading the settings of a fine-tuning run.

Why this file exists
--------------------
As in Stage 1, a run's settings are one JSON file with a fixed set of keys. A
missing key is an error, a misspelt or extra key is an error, and there are no
defaults.

The file has two parts:

  "run"     what this redo adds: which architecture, which arm, which input
            list, which DINO checkpoint, where to write.
  "recipe"  the training settings, under the SAME NAMES the 2024 `params.json`
            files used, so the file can be compared key by key with the 2024
            records (tests/test_stage2_config.py does exactly that). One key is
            new: `early_stopping_patience`.

Four things are deliberately NOT in the file. They are given on the command
line when a run is started, and written into the run's records:

  the seed                  five runs per arm share one config file;
  the input list's SHA-256  known only once the list has been built;
  the number of workers     a speed setting, chosen for the machine at hand;
  the device                "cuda:0" for every real run ("cpu" exists for tests).

Some 2024 settings can only have the value they had in 2024, because the redo
carries over that one case and nothing else (for example `loss` must be "qwk").
They are kept in the file, and checked, so that the file says in full what a
run does.
"""

import json
import os

from common.backbones import KNOWN_ARCHITECTURES

RUN_KEYS = [
    "architecture",
    "arm",
    "input_list_csv",
    "dino_checkpoint",
    "dino_checkpoint_completed_epochs",
    "runs_folder",
    "maximum_number_of_images_per_class",
]

# The names of the 2024 `params.json` files, apart from the last one.
RECIPE_KEYS = [
    "model_type",
    "loss",
    "batch_size",
    "lr",
    "n_epochs",
    "val_metric",
    "dropout_rate",
    "is_weighted_loss",
    "is_weighted_sampling",
    "n_class",
    "early_stopping_patience",
]

ARM_SUPERVISED = "supervised"
ARM_DINO = "dino"
KNOWN_ARMS = [ARM_SUPERVISED, ARM_DINO]


def check_keys_are_exactly(actual_dictionary, expected_keys, name):
    """Stop unless a dictionary has exactly the expected keys: none missing, none extra."""
    missing_keys = sorted(set(expected_keys) - set(actual_dictionary.keys()))
    extra_keys = sorted(set(actual_dictionary.keys()) - set(expected_keys))
    if len(missing_keys) > 0 or len(extra_keys) > 0:
        raise ValueError(f"config part {name!r}: missing keys {missing_keys}, unexpected keys {extra_keys}")


def load_finetuning_config(config_path):
    """Read a fine-tuning config file and stop if anything about it is not as expected."""
    with open(config_path) as config_file:
        config = json.load(config_file)

    check_keys_are_exactly(config, ["run", "recipe"], "top level")
    check_keys_are_exactly(config["run"], RUN_KEYS, "run")
    check_keys_are_exactly(config["recipe"], RECIPE_KEYS, "recipe")

    run_settings = config["run"]
    recipe = config["recipe"]

    if run_settings["architecture"] not in KNOWN_ARCHITECTURES:
        raise ValueError(f"architecture must be one of {KNOWN_ARCHITECTURES}, not {run_settings['architecture']!r}")
    if run_settings["arm"] not in KNOWN_ARMS:
        raise ValueError(f"arm must be one of {KNOWN_ARMS}, not {run_settings['arm']!r}")

    checkpoint_settings = [run_settings["dino_checkpoint"], run_settings["dino_checkpoint_completed_epochs"]]
    if run_settings["arm"] == ARM_SUPERVISED and checkpoint_settings != [None, None]:
        raise ValueError("the supervised arm uses no DINO checkpoint: both dino_checkpoint settings must be null")
    if run_settings["arm"] == ARM_DINO and None in checkpoint_settings:
        raise ValueError("the dino arm needs dino_checkpoint and dino_checkpoint_completed_epochs")

    maximum_per_class = run_settings["maximum_number_of_images_per_class"]
    if maximum_per_class is not None and maximum_per_class < 1:
        raise ValueError("maximum_number_of_images_per_class must be null (use every image) or a positive number")

    # Settings that can only have their 2024 value, because only that case is carried over.
    if recipe["model_type"] != "classification":
        raise ValueError("the redo supports only the model type the 2024 runs used: 'classification'")
    if recipe["loss"] != "qwk":
        raise ValueError("the redo supports only the loss the 2024 runs used: 'qwk'")
    if recipe["val_metric"] != "custom_cervix":
        raise ValueError("the redo supports only the selection metric the 2024 runs used: 'custom_cervix'")
    if recipe["is_weighted_loss"] is not False or recipe["is_weighted_sampling"] is not False:
        raise ValueError("the redo, like the 2024 runs, uses no class weights and no weighted sampling")
    if recipe["n_class"] < 3:
        raise ValueError("n_class must be at least 3 (with 2 classes the 2024 code built a different kind of model)")

    if recipe["batch_size"] < 1 or recipe["n_epochs"] < 1 or recipe["early_stopping_patience"] < 1:
        raise ValueError("batch_size, n_epochs and early_stopping_patience must be at least 1")
    if not (0 < recipe["lr"] < 1):
        raise ValueError("lr must be a positive number below 1")
    if not (0 < recipe["dropout_rate"] < 1):
        raise ValueError("dropout_rate must be between 0 and 1")
    return config


def run_name_of(config):
    """The name of an arm, for example 'densenet121_dino'."""
    return f"{config['run']['architecture']}_{config['run']['arm']}"


def run_folder_of(config, seed):
    """Where one run writes: <runs_folder>/<architecture>_<arm>_seed<seed>."""
    return os.path.join(config["run"]["runs_folder"], f"{run_name_of(config)}_seed{seed}")
