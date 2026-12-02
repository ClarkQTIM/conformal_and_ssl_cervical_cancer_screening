"""
Reading the settings of a pretraining run.

Why this file exists
--------------------
The fork took its settings from about thirty command-line arguments with default
values, so a run could silently use a default nobody had chosen. Here a run's
settings are one JSON file with a fixed set of keys. A missing key is an error, a
misspelt or extra key is an error, and there are no defaults.

The file has two parts:

  "run"   what this redo adds: which architecture, which manifest, where to write.
  "dino"  the DINO settings, under the SAME NAMES the fork's arguments had, so the
          file can be compared key by key with a 2024 `training_args` record
          (tests/test_stage1_config.py does exactly that).

Two things are deliberately NOT in the file. They are given on the command line
when a run is started, and written into the run's records:

  the manifest's SHA-256   known only once the manifest has been built;
  the number of workers    a speed setting, chosen for the machine the run is on.
"""

import copy
import json
import types

from common.backbones import KNOWN_ARCHITECTURES

RUN_KEYS = [
    "run_name",
    "architecture",
    "starting_weights",
    "manifest_csv",
    "split_csv",
    "partitions_whose_women_are_excluded",
    "output_folder",
    "maximum_number_of_images",
    "checkpoint_every_epochs",
]

DINO_KEYS = [
    "out_dim",
    "norm_last_layer",
    "momentum_teacher",
    "use_bn_in_head",
    "warmup_teacher_temp",
    "teacher_temp",
    "warmup_teacher_temp_epochs",
    "use_fp16",
    "weight_decay",
    "weight_decay_end",
    "clip_grad",
    "batch_size_per_gpu",
    "epochs",
    "freeze_last_layer",
    "lr",
    "warmup_epochs",
    "min_lr",
    "optimizer",
    "global_crops_scale",
    "local_crops_number",
    "local_crops_scale",
    "seed",
]

# The only starting weights the redo allows (audit finding T5).
STARTING_WEIGHTS_SUPERVISED_IMAGENET = "supervised_imagenet"

# How the fork's code finds its process group. `env://` means "read the address
# from environment variables", which the launch script sets. Not a tunable setting.
DISTRIBUTED_URL = "env://"


def check_keys_are_exactly(actual_dictionary, expected_keys, name):
    """Stop unless a dictionary has exactly the expected keys: none missing, none extra."""
    missing_keys = sorted(set(expected_keys) - set(actual_dictionary.keys()))
    extra_keys = sorted(set(actual_dictionary.keys()) - set(expected_keys))
    if len(missing_keys) > 0 or len(extra_keys) > 0:
        raise ValueError(f"config part {name!r}: missing keys {missing_keys}, unexpected keys {extra_keys}")


def load_training_config(config_path):
    """Read a pretraining config file and stop if anything about it is not as expected."""
    with open(config_path) as config_file:
        config = json.load(config_file)

    check_keys_are_exactly(config, ["run", "dino"], "top level")
    check_keys_are_exactly(config["run"], RUN_KEYS, "run")
    check_keys_are_exactly(config["dino"], DINO_KEYS, "dino")

    run_settings = config["run"]
    dino_settings = config["dino"]

    if run_settings["architecture"] not in KNOWN_ARCHITECTURES:
        raise ValueError(f"architecture must be one of {KNOWN_ARCHITECTURES}, not {run_settings['architecture']!r}")
    if run_settings["starting_weights"] != STARTING_WEIGHTS_SUPERVISED_IMAGENET:
        raise ValueError(f"starting_weights must be {STARTING_WEIGHTS_SUPERVISED_IMAGENET!r}")
    if run_settings["maximum_number_of_images"] is not None and run_settings["maximum_number_of_images"] < 1:
        raise ValueError("maximum_number_of_images must be null (use every image) or a positive number")
    if run_settings["checkpoint_every_epochs"] < 1:
        raise ValueError("checkpoint_every_epochs must be at least 1")

    if dino_settings["optimizer"] != "sgd":
        raise ValueError("the redo supports only the optimizer the 2024 runs used: 'sgd'")
    if dino_settings["warmup_epochs"] > dino_settings["epochs"]:
        raise ValueError("warmup_epochs cannot be larger than epochs")
    if dino_settings["warmup_teacher_temp_epochs"] > dino_settings["epochs"]:
        raise ValueError("warmup_teacher_temp_epochs cannot be larger than epochs")
    return config


def make_fork_style_arguments(config, num_workers):
    """Return the DINO settings as an object with attributes, which is what the fork's code expects.

    Why: the lines copied from the fork read their settings as `args.lr`,
    `args.epochs` and so on. Giving them an object with those same names lets the
    copied lines stay word for word. `num_workers` (the number of data-loading
    processes) comes from the command line, not from the config file.
    """
    arguments = types.SimpleNamespace(**copy.deepcopy(config["dino"]))
    arguments.num_workers = num_workers
    arguments.dist_url = DISTRIBUTED_URL
    return arguments


def list_config_differences(first_config, second_config, keys_allowed_to_differ):
    """Return the settings on which two configs differ, as 'part.key' strings.

    `keys_allowed_to_differ` lists 'part.key' strings that are ignored. It is used
    when a run is resumed: everything must be as it was, except what is listed.
    """
    differences = []
    for part in ["run", "dino"]:
        all_keys = sorted(set(first_config[part].keys()) | set(second_config[part].keys()))
        for key in all_keys:
            full_name = f"{part}.{key}"
            if full_name in keys_allowed_to_differ:
                continue
            if first_config[part].get(key) != second_config[part].get(key):
                differences.append(full_name)
    return differences
