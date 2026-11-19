"""
Tests of stage4/table_over_seeds.py: the comparisons between the arms, side by side over the training seeds.

Three kinds of tests:
- arithmetic on numbers small enough to check by hand;
- tiny analysis folders written by hand, to show what is read, what is refused and what is written;
- two real (small) analyses of made-up predictions, to show the table agrees with the files it was made from.
A last group checks the committed configs of seeds 1 to 4 against the seed 0 config.
"""

import contextlib
import csv
import io
import json
import math
import os

import pytest

from made_up_predictions import made_up_analysis_config, made_up_images, made_up_passes, write_made_up_prediction_folder
from stage4.six_experiments import load_analysis_config, run_analysis
from stage4.table_over_seeds import (
    comparisons_between_the_arms,
    load_table_config,
    make_table,
    mean_of,
    standard_deviation_of,
    summary_over_seeds,
)

COMPARISON_COLUMNS = [
    "family", "tested", "conformal_version", "architecture", "statistic", "first_arm", "first_predicted_class",
    "first_true_class", "second_arm", "second_predicted_class", "second_true_class", "first_value", "second_value",
    "difference", "interval_low", "interval_high", "draws_in_which_it_existed", "p_value", "p_value_holm",
    "comparisons_in_family",
]


def read_csv_rows(path):
    with open(path, newline="") as file:
        return list(csv.DictReader(file))


def quietly(function, *arguments):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*arguments)


# --------------------------------------------------------------------------- arithmetic by hand

def test_mean_and_standard_deviation_by_hand():
    # 0.1, 0.2, 0.3: the mean is 0.2; the squared distances are 0.01, 0, 0.01; divided by 3 - 1 that is 0.01; its root is 0.1
    assert mean_of([0.1, 0.2, 0.3]) == pytest.approx(0.2)
    assert standard_deviation_of([0.1, 0.2, 0.3]) == pytest.approx(0.1)
    # 2 and 4: mean 3, squared distances 1 and 1, divided by 2 - 1 is 2, root 1.4142...
    assert standard_deviation_of([2.0, 4.0]) == pytest.approx(math.sqrt(2.0))
    assert standard_deviation_of([5.0, 5.0, 5.0]) == 0.0
    assert math.isnan(standard_deviation_of([5.0]))            # one seed has no spread
    assert math.isnan(mean_of([]))


def comparison_row(first_value, second_value, p_value_holm="", difference=None, **what):
    """One row of a comparisons.csv, SSL (first) against supervised (second) unless told otherwise."""
    row = {column: "" for column in COMPARISON_COLUMNS}
    row.update({"family": "E1", "tested": "yes", "conformal_version": "none", "architecture": "resnet50",
                "statistic": "auc_against_the_rest", "first_arm": "dino", "first_true_class": "Normal",
                "second_arm": "supervised", "second_true_class": "Normal", "comparisons_in_family": "6"})
    row.update(what)
    row["first_value"], row["second_value"] = repr(first_value), repr(second_value)
    row["difference"] = repr(first_value - second_value) if difference is None else difference
    row["interval_low"], row["interval_high"] = repr(first_value - second_value - 0.05), repr(first_value - second_value + 0.05)
    row["p_value"] = row["p_value_holm"] = p_value_holm
    return row


def test_the_summary_of_one_comparison_over_three_seeds_by_hand():
    rows = {
        0: comparison_row(0.90, 0.80, p_value_holm="0.01"),       # difference +0.10
        1: comparison_row(0.85, 0.80, p_value_holm="0.2"),        # difference +0.05
        2: comparison_row(0.75, 0.80, p_value_holm="0.04"),       # difference -0.05
    }
    summary = summary_over_seeds(rows)
    assert summary["seeds_in_which_it_existed"] == 3
    assert summary["mean_dino"] == pytest.approx((0.90 + 0.85 + 0.75) / 3)
    assert summary["mean_supervised"] == pytest.approx(0.80)
    # the differences are 0.10, 0.05, -0.05: mean 0.1 / 3; around it the squared distances add to 0.011666..., halved 0.005833...
    assert summary["mean_difference"] == pytest.approx(0.1 / 3)
    assert summary["standard_deviation_of_the_difference"] == pytest.approx(math.sqrt(0.0116666666667 / 2))
    assert summary["smallest_difference"] == pytest.approx(-0.05)
    assert summary["largest_difference"] == pytest.approx(0.10)
    assert summary["seeds_with_a_positive_difference"] == 2
    assert summary["seeds_with_a_negative_difference"] == 1
    assert summary["seeds_with_p_value_holm_below_0.05"] == 2      # 0.01 and 0.04; a significant difference of either sign counts


def test_a_seed_in_which_the_number_does_not_exist_is_left_out_and_counted():
    rows = {
        0: comparison_row(0.9, 0.5),                                # +0.4, nothing tested
        1: comparison_row(0.3, 0.5),                                # -0.2
        2: comparison_row(float("nan"), 0.5, difference="nan"),     # no image of that kind in any split
    }
    summary = summary_over_seeds(rows)
    assert summary["seeds_in_which_it_existed"] == 2
    assert summary["mean_difference"] == pytest.approx(0.1)
    assert summary["standard_deviation_of_the_difference"] == pytest.approx(math.sqrt(0.18))   # (0.3² + 0.3²) / (2 - 1)
    assert summary["seeds_with_a_positive_difference"] == 1 and summary["seeds_with_a_negative_difference"] == 1
    assert summary["seeds_with_p_value_holm_below_0.05"] == 0      # an empty p-value is no test


def test_only_ssl_against_supervised_counts_as_a_comparison_between_the_arms():
    between = comparison_row(0.9, 0.8)
    within_one_model = comparison_row(2.0, 1.5, family="E2", first_arm="dino", second_arm="dino",
                                      first_predicted_class="Severe", second_predicted_class="Normal")
    found = comparisons_between_the_arms([between, within_one_model])
    assert list(found.values()) == [between]
    with pytest.raises(ValueError, match="twice"):
        comparisons_between_the_arms([between, dict(between)])
    with pytest.raises(ValueError, match="no comparison between the two arms"):
        comparisons_between_the_arms([within_one_model])


# --------------------------------------------------------------------------- tiny analysis folders written by hand

FAMILIES_OF_THE_TEXT = [("E1", "none"), ("E6", "marginal"), ("claim", "marginal"), ("claim_reported_without_a_test", "marginal"),
                        ("E6", "class_conditional"), ("claim", "class_conditional"),
                        ("claim_reported_without_a_test", "class_conditional")]


def write_tiny_analysis(folder, seed, difference_of_the_auc, change_record=None, change_config=None, leave_out_family=None):
    """A folder that looks like a finished analysis of one architecture at one seed, with one comparison in each family."""
    os.makedirs(folder)
    rows = []
    for family, version in FAMILIES_OF_THE_TEXT:
        if family == leave_out_family:
            continue
        value = 0.80 + difference_of_the_auc if family == "E1" else 1.5 + 0.01 * seed
        rows.append(comparison_row(value, 0.80 if family == "E1" else 1.5, p_value_holm="" if "without" in family else "0.5",
                                   family=family, conformal_version=version,
                                   tested="no" if "without" in family else "yes", statistic=f"statistic_of_{family}"))
    rows.append(comparison_row(2.0, 1.0, family="E2", conformal_version="marginal", first_arm="supervised"))   # within one model
    with open(os.path.join(folder, "comparisons.csv"), "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=COMPARISON_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    record = {
        "smoke_test": False, "architectures_with_one_arm_only": [], "partition": "test2",
        "as_analysed": {"images": 10, "women": 7}, "split_file_sha256": "the same splits",
        "images_whose_box_was_cut_were_left_out": False, "class_names_in_the_order_of_the_labels": ["Normal", "Indeterminate", "Severe"],
        "finished_at_utc": f"2026-01-0{seed + 1}T00:00:00+00:00", "git_commit": f"{seed}" * 40,
        "models": [{"architecture": "resnet50", "arm": arm, "run_name": f"resnet50_{arm}_seed{seed}", "seed": seed,
                    "whole_partition_was_predicted": True} for arm in ["supervised", "dino"]],
    }
    record.update(change_record or {})
    config = {"alpha": 0.1, "number_of_splits": 100, "models": [f"the models of seed {seed}"], "output_folder": folder}
    config.update(change_config or {})
    for name, content in [("analysis_record.json", record), ("effective_config.json", {"config": config})]:
        with open(os.path.join(folder, name), "w") as file:
            json.dump(content, file)
    return folder


def tiny_table_config(tmp_path, folders):
    return {"analysis_folder_of_each_seed": {str(seed): folder for seed, folder in folders.items()},
            "output_folder": str(tmp_path / "table")}


def test_the_table_of_three_tiny_analyses(tmp_path):
    folders = {seed: write_tiny_analysis(str(tmp_path / f"seed{seed}"), seed, difference)
               for seed, difference in [(0, 0.10), (1, 0.20), (2, 0.30)]}
    output_folder = quietly(make_table, tiny_table_config(tmp_path, folders), "made-up commit")

    rows = read_csv_rows(os.path.join(output_folder, "table_over_seeds.csv"))
    assert len(rows) == 7                                          # one in each family and version; the E2 row is not there
    assert all(row["family"] != "E2" for row in rows)
    auc = [row for row in rows if row["family"] == "E1"][0]
    assert (auc["architecture"], auc["true_class"], auc["predicted_class"]) == ("resnet50", "Normal", "")
    # each seed's numbers are copied, digit for digit, from that seed's file
    for seed, folder in folders.items():
        in_the_file = [row for row in read_csv_rows(os.path.join(folder, "comparisons.csv")) if row["family"] == "E1"][0]
        assert auc[f"difference_seed{seed}"] == in_the_file["difference"]
        assert auc[f"dino_seed{seed}"] == in_the_file["first_value"]
        assert auc[f"supervised_seed{seed}"] == in_the_file["second_value"]
        assert auc[f"p_value_holm_seed{seed}"] == in_the_file["p_value_holm"]
    # the differences of the AUC are 0.10, 0.20, 0.30: mean 0.20, standard deviation 0.10, all three positive
    assert float(auc["mean_difference"]) == pytest.approx(0.20)
    assert float(auc["standard_deviation_of_the_difference"]) == pytest.approx(0.10)
    assert auc["seeds_with_a_positive_difference"] == "3" and auc["seeds_in_which_it_existed"] == "3"
    assert auc["seeds_with_p_value_holm_below_0.05"] == "0"

    text = open(os.path.join(output_folder, "table_over_seeds.txt")).read()
    assert "seed 0   seed 1   seed 2   mean    SD      positive in" in text
    assert "0.100    0.200    0.300    0.200   0.100   3 of 3" in text
    record = json.load(open(os.path.join(output_folder, "table_record.json")))
    assert record["seeds"] == [0, 1, 2] and record["comparisons_between_the_arms"] == 7
    assert record["analyses_read"]["1"]["runs"] == ["resnet50_dino_seed1", "resnet50_supervised_seed1"]
    assert record["git_commit"] == "made-up commit"

    # a second table into the same folder is refused
    with pytest.raises(RuntimeError, match="already holds"):
        quietly(make_table, tiny_table_config(tmp_path, folders), "made-up commit")


@pytest.mark.parametrize("changes, message", [
    ({"change_record": {"smoke_test": True}}, "smoke test"),
    ({"change_record": {"architectures_with_one_arm_only": ["resnet50"]}}, "one arm only"),
    ({"change_record": {"split_file_sha256": "other splits"}}, "split_file_sha256"),
    ({"change_record": {"as_analysed": {"images": 9, "women": 7}}}, "as_analysed"),
    ({"change_record": {"images_whose_box_was_cut_were_left_out": True}}, "images_whose_box_was_cut_were_left_out"),
    ({"change_config": {"alpha": 0.2}}, "different settings"),
    ({"leave_out_family": "E6"}, "do not have the same comparisons"),
])
def test_analyses_that_do_not_belong_together_are_refused_and_nothing_is_written(tmp_path, changes, message):
    folders = {0: write_tiny_analysis(str(tmp_path / "seed0"), 0, 0.1),
               1: write_tiny_analysis(str(tmp_path / "seed1"), 1, 0.2, **changes)}
    with pytest.raises(ValueError, match=message):
        quietly(make_table, tiny_table_config(tmp_path, folders), "made-up commit")
    assert not os.path.exists(tmp_path / "table")


def test_an_analysis_of_the_runs_of_another_seed_is_refused(tmp_path):
    folders = {0: write_tiny_analysis(str(tmp_path / "seed0"), 0, 0.1),
               1: write_tiny_analysis(str(tmp_path / "also_seed0"), 0, 0.2)}      # listed under seed 1, holds runs of seed 0
    with pytest.raises(ValueError, match="is a run of seed 0"):
        quietly(make_table, tiny_table_config(tmp_path, folders), "made-up commit")


def test_a_folder_that_is_not_a_finished_analysis_is_refused(tmp_path):
    folders = {0: write_tiny_analysis(str(tmp_path / "seed0"), 0, 0.1), 1: str(tmp_path / "nothing_here")}
    with pytest.raises(FileNotFoundError, match="not the folder of a finished analysis"):
        quietly(make_table, tiny_table_config(tmp_path, folders), "made-up commit")


def test_a_table_config_has_exactly_its_keys_and_at_least_two_seeds(tmp_path):
    def loaded(config):
        path = tmp_path / "config.json"
        path.write_text(json.dumps(config))
        return load_table_config(str(path))
    good = {"analysis_folder_of_each_seed": {"0": "a", "1": "b"}, "output_folder": "c"}
    assert loaded(good) == good
    for bad, message in [
        (dict(good, extra=1), "keys must be exactly"),
        ({"analysis_folder_of_each_seed": {"0": "a"}, "output_folder": "c"}, "at least two seeds"),
        ({"analysis_folder_of_each_seed": {"0": "a", "one": "b"}, "output_folder": "c"}, "is not a seed"),
        ({"analysis_folder_of_each_seed": {"0": "a", "1": "a"}, "output_folder": "c"}, "named for two seeds"),
    ]:
        with pytest.raises(ValueError, match=message):
            loaded(bad)


# --------------------------------------------------------------------------- two real analyses of made-up predictions

ARCHITECTURES = ["resnet50", "densenet121", "efficientnet_v2_s"]


@pytest.fixture(scope="module")
def two_seeds(tmp_path_factory):
    """Six made-up models at seed 0 and six at seed 1, each seed analysed by the real analysis, then the table."""
    folder = str(tmp_path_factory.mktemp("seeds"))
    predictions_folder = os.path.join(folder, "predictions")
    rows = made_up_images(150, seed=1)
    analysis_folders = {}
    for seed in [0, 1]:
        models = []
        for number, architecture in enumerate(ARCHITECTURES):
            for arm, sharpness in [("supervised", 1.0 + 0.3 * number), ("dino", 1.2 + 0.3 * number + 0.5 * seed)]:
                run_name = f"{architecture}_{arm}_seed{seed}"
                write_made_up_prediction_folder(
                    predictions_folder, run_name, architecture, arm, rows,
                    made_up_passes(rows, seed=1000 * seed + 10 * number + (arm == "dino"), sharpness=sharpness), seed=seed)
            models.append({"architecture": architecture, "supervised": f"{architecture}_supervised_seed{seed}",
                           "dino": f"{architecture}_dino_seed{seed}"})
        analysis_folders[seed] = os.path.join(folder, f"analysis_seed{seed}")
        quietly(run_analysis, made_up_analysis_config(predictions_folder, analysis_folders[seed], models, 8, 40), "made-up commit")
    config = {"analysis_folder_of_each_seed": {str(seed): path for seed, path in analysis_folders.items()},
              "output_folder": os.path.join(folder, "table")}
    output_folder = quietly(make_table, config, "made-up commit")
    return {"analysis_folders": analysis_folders, "output_folder": output_folder,
            "table": read_csv_rows(os.path.join(output_folder, "table_over_seeds.csv")),
            "text": open(os.path.join(output_folder, "table_over_seeds.txt")).read()}


def test_the_table_has_every_comparison_between_the_arms_of_the_plan(two_seeds):
    # E1: 6. For each of the two conformal versions: E6 9, the tested number 3, the six numbers reported with it 18.
    assert len(two_seeds["table"]) == 6 + 2 * (9 + 3 + 18)
    counted = {}
    for row in two_seeds["table"]:
        counted[(row["family"], row["conformal_version"])] = counted.get((row["family"], row["conformal_version"]), 0) + 1
    assert counted[("E1", "none")] == 6 and counted[("E6", "marginal")] == 9 and counted[("claim", "class_conditional")] == 3
    assert counted[("claim_reported_without_a_test", "marginal")] == 18


def test_every_number_of_the_table_is_the_number_of_that_seed_s_file(two_seeds):
    for seed, folder in two_seeds["analysis_folders"].items():
        comparisons = [row for row in read_csv_rows(os.path.join(folder, "comparisons.csv"))
                       if row["first_arm"] == "dino" and row["second_arm"] == "supervised"]
        assert len(comparisons) == len(two_seeds["table"])
        for comparison in comparisons:
            in_the_table = [row for row in two_seeds["table"]
                            if (row["family"], row["conformal_version"], row["architecture"], row["statistic"],
                                row["predicted_class"], row["true_class"])
                            == (comparison["family"], comparison["conformal_version"], comparison["architecture"],
                                comparison["statistic"], comparison["first_predicted_class"], comparison["first_true_class"])]
            assert len(in_the_table) == 1
            assert in_the_table[0][f"difference_seed{seed}"] == comparison["difference"]
            assert in_the_table[0][f"dino_seed{seed}"] == comparison["first_value"]
            assert in_the_table[0][f"supervised_seed{seed}"] == comparison["second_value"]
            assert in_the_table[0][f"interval_low_seed{seed}"] == comparison["interval_low"]
            assert in_the_table[0][f"p_value_seed{seed}"] == comparison["p_value"]


def test_mean_and_spread_of_two_seeds_are_the_plain_ones(two_seeds):
    for row in two_seeds["table"]:
        first, second = float(row["difference_seed0"]), float(row["difference_seed1"])
        if math.isnan(first) or math.isnan(second):
            continue
        assert float(row["mean_difference"]) == pytest.approx((first + second) / 2)
        # for two numbers the standard deviation with n - 1 is their distance divided by the root of 2
        assert float(row["standard_deviation_of_the_difference"]) == pytest.approx(abs(first - second) / math.sqrt(2), abs=1e-12)
        assert int(row["seeds_with_a_positive_difference"]) == (first > 0) + (second > 0)


def test_the_text_names_no_image_and_no_woman_and_shows_each_family(two_seeds):
    text = two_seeds["text"]
    assert "MADE_UP" not in text
    for title in ["E1 (the paper's Table 1)", "E6 (Table 4)", "The central claim: the tested number",
                  "The central claim: reported without a test", "CONFORMAL VERSION: marginal", "CONFORMAL VERSION: class_conditional"]:
        assert title in text
    auc_row = [row for row in two_seeds["table"] if row["family"] == "E1"][0]
    assert f"{float(auc_row['difference_seed0']):.3f}" in text and f"{float(auc_row['mean_difference']):.3f}" in text


# --------------------------------------------------------------------------- the committed configs

def test_the_configs_of_seeds_1_to_4_are_the_seed_0_config_with_the_runs_of_their_seed(repo_root):
    seed_0 = load_analysis_config(str(repo_root / "configs" / "stage4_six_experiments_seed0.json"))
    for seed in [1, 2, 3, 4]:
        config = load_analysis_config(str(repo_root / "configs" / f"stage4_six_experiments_seed{seed}.json"))
        assert {key: value for key, value in config.items() if key not in ["models", "output_folder"]} \
            == {key: value for key, value in seed_0.items() if key not in ["models", "output_folder"]}
        assert config["output_folder"] == seed_0["output_folder"].replace("seed0", f"seed{seed}")
        for model, model_of_seed_0 in zip(config["models"], seed_0["models"]):
            assert model["architecture"] == model_of_seed_0["architecture"]
            assert model["supervised"] == f"{model['architecture']}_supervised_seed{seed}"
            assert model["dino"] == f"{model['architecture']}_dino_seed{seed}"


def test_the_config_without_cut_boxes_is_the_seed_0_config_with_that_one_switch(repo_root):
    seed_0 = load_analysis_config(str(repo_root / "configs" / "stage4_six_experiments_seed0.json"))
    without = load_analysis_config(str(repo_root / "configs" / "stage4_six_experiments_seed0_without_cut_boxes.json"))
    assert seed_0["leave_out_images_whose_box_was_cut"] is False and without["leave_out_images_whose_box_was_cut"] is True
    assert without["output_folder"] == seed_0["output_folder"] + "_without_cut_boxes"
    different = [key for key in seed_0 if seed_0[key] != without[key]]
    assert sorted(different) == ["leave_out_images_whose_box_was_cut", "output_folder"]


def test_the_table_config_names_the_output_folders_of_the_five_analysis_configs(repo_root):
    table = load_table_config(str(repo_root / "configs" / "stage4_table_over_seeds.json"))
    assert sorted(table["analysis_folder_of_each_seed"]) == ["0", "1", "2", "3", "4"]
    for seed_text, folder in table["analysis_folder_of_each_seed"].items():
        config = load_analysis_config(str(repo_root / "configs" / f"stage4_six_experiments_seed{seed_text}.json"))
        assert folder == config["output_folder"]
    assert table["output_folder"] not in table["analysis_folder_of_each_seed"].values()
