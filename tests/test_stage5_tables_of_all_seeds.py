"""
Check the supplementary tables added for claims that had no table: three of the primary seed, and the
tables that give every model of every seed (stage5/tables_of_all_seeds.py). Made-up outputs
(tests/made_up_saved_outputs.py), for the seeds 0 and 1.
"""

import decimal

import pytest

from made_up_saved_outputs import made_up_outputs
from stage4.report import rows_where, the_row_where
from stage5 import (tables_of_all_seeds, tables_of_classification, tables_of_set_length, tables_of_the_data,
                    tables_of_the_sets)

NOMINAL = decimal.Decimal("0.9")


def tex(table):
    return "\n".join(table.tex_lines)


def without_seed(rows, seed):
    return [{column: text for column, text in row.items() if column != "seed"} for row in rows if row["seed"] == str(seed)]


@pytest.fixture
def two_seeds():
    return {0: made_up_outputs(0), 1: made_up_outputs(1)}


# --------------------------------------------------------------------------- three tables of the primary seed

def test_calibration_images_are_the_counts_of_the_record():
    table = tables_of_the_data.calibration_images(made_up_outputs(0)["analysis_record"])
    assert table.rows == [
        {"true_class": "Normal", "mean": "20.5", "smallest": "18", "largest": "23"},
        {"true_class": "Indeterminate", "mean": "10.3", "smallest": "8", "largest": "12"},   # 10.25, half goes up
        {"true_class": "Severe", "mean": "4.0", "smallest": "3", "largest": "5"},
        {"true_class": "All", "mean": "34.8", "smallest": "31", "largest": "38"}]            # 34.75
    assert r"Severe & 4.0 & 3 & 5 \\" in tex(table)


def test_calibration_images_stop_if_the_classes_do_not_add_up_to_all_images():
    record = made_up_outputs(0)["analysis_record"]
    record["splits"]["calibration_images_in_a_split"]["mean"] = 40.0   # the classes add up to 34.75
    with pytest.raises(ValueError, match="34.75 calibration images on average, all classes together 40.0"):
        tables_of_the_data.calibration_images(record)


def test_share_of_normal_predictions_from_nhs_is_its_count_over_the_sum_of_the_studies():
    by_study = made_up_outputs(0)["by_study"]
    # every model predicts 10 images of each study as Normal; give ResNet50 (SSL) 30 in NHS: 30 of 70
    the_row_where(by_study, study="NHS", architecture="resnet50", arm="dino", statistic="positive_predictive_value",
                  true_class="Normal")["images_in_the_denominator"] = "30"
    table = tables_of_classification.predicted_normal_by_study(by_study)
    assert r"DenseNet121 (SL) & 10 & 10 & 10 & 10 & 10 & 50 & 0.200 \\" in tex(table)
    assert r"ResNet50 (SSL) & 10 & 10 & 10 & 10 & 30 & 70 & 0.429 \\" in tex(table)   # 30 / 70 = 0.42857...


def test_share_from_nhs_stops_if_a_model_predicted_no_image_as_normal():
    by_study = made_up_outputs(0)["by_study"]
    for saved in rows_where(by_study, architecture="densenet121", arm="dino", statistic="positive_predictive_value",
                            true_class="Normal"):
        saved["images_in_the_denominator"] = "0"
    with pytest.raises(ValueError, match="DenseNet121 \\(SSL\\): no image was predicted as Normal"):
        tables_of_classification.predicted_normal_by_study(by_study)


def test_cpsl_of_the_nine_cells_of_each_model():
    table = tables_of_set_length.cpsl_by_predicted_and_true(made_up_outputs(0)["numbers"])
    # made-up mean CPSL: 1.x on the diagonal, 2.x off it, x the model's place; 3x.5 images, printed half up
    assert r"DenseNet121 (SL) & Normal & 1.00 (31) & 2.00 (31) & 2.00 (31) \\" in tex(table)
    assert r" & Severe & 2.00 (31) & 2.00 (31) & 1.00 (31) \\" in tex(table)
    assert r"EffNetV2S (SSL) & Normal & 1.50 (36) & 2.50 (36) & 2.50 (36) \\" in tex(table)
    assert len(table.rows) == 18


# --------------------------------------------------------------------------- every model of every seed

def test_rows_of_a_seed_are_the_rows_of_that_seeds_own_table(two_seeds):
    # make seed 1 differ from seed 0 in one comparison of each family
    comparisons = two_seeds[1]["comparisons"]
    the_row_where(comparisons, family="E1", architecture="resnet50", first_true_class="Severe").update(
        first_value="0.70", difference="-0.10", interval_low="-0.15", interval_high="-0.05", p_value_holm="0.004")
    the_row_where(comparisons, family="claim", architecture="densenet121").update(difference="0.11")
    the_row_where(comparisons, family="E6", architecture="resnet50", first_predicted_class="Normal").update(difference="-0.25")

    auc = tables_of_all_seeds.all_seeds_auc(two_seeds)
    lengths = tables_of_all_seeds.all_seeds_ssl_sl_set_lengths(two_seeds)
    detection = tables_of_all_seeds.all_seeds_ssl_sl_error_detection(two_seeds)
    for seed in [0, 1]:
        outputs = two_seeds[seed]
        assert without_seed(auc.rows, seed) == tables_of_classification.ssl_sl_performance(outputs["comparisons"]).rows
        assert without_seed(lengths.rows, seed) == \
            tables_of_set_length.ssl_sl_pred_set_lengths(outputs["numbers"], outputs["comparisons"]).rows
        assert without_seed(detection.rows, seed) == tables_of_set_length.ssl_sl_error_detection(outputs["comparisons"]).rows
    assert (len(auc.rows), len(lengths.rows), len(detection.rows)) == (12, 18, 6)
    # the changed comparison is on a row of seed 1, and the seed is written on the first row of its block only
    lines = auc.tex_lines
    assert lines[4] == r"0 & DenseNet121 & Normal & 0.800 & 0.850 & $+0.050$ [$0.010$, $0.090$] & 0.020 & 0.120 \\"
    assert lines[5] == r" &  & Severe & 0.800 & 0.850 & $+0.050$ [$0.010$, $0.090$] & 0.020 & 0.120 \\"
    assert lines[11] == r"1 & DenseNet121 & Normal & 0.800 & 0.850 & $+0.050$ [$0.010$, $0.090$] & 0.020 & 0.120 \\"
    assert lines[14] == r" &  & Severe & 0.800 & 0.700 & $-0.100$ [$-0.150$, $-0.050$] & 0.020 & 0.004 \\"
    assert tex(auc).count(r"\midrule") == 2
    assert r"1 & DenseNet121 & 0.80 & 0.85 & $+0.11$ [$0.01$, $0.09$] & 0.020 & 0.120 \\" in tex(detection)
    assert r" & ResNet50 & Normal & 0.80 (102) & 0.85 (103) & $-0.25$ [$0.01$, $0.09$] & 0.020 & 0.120 \\" in tex(lengths)


def test_coverage_of_all_seeds_has_the_single_threshold_rows_with_their_marks(two_seeds):
    the_row_where(two_seeds[1]["additions"], conformal_version="marginal", architecture="resnet50", arm="dino",
                  statistic="coverage_by_true", true_class="Severe").update(value="0.80", interval_low="0.75",
                                                                            interval_high="0.85")
    table = tables_of_all_seeds.all_seeds_coverage(two_seeds, NOMINAL)
    assert len(table.rows) == 12 and "thresholds" not in table.columns
    assert r"0 & DenseNet121 (SL) & 0.500 & 0.920 [0.880, 0.950] & 0.920 [0.880, 0.950] & 0.920 [0.880, 0.950] \\" in tex(table)
    assert (r" & ResNet50 (SSL) & 0.530 & 0.920 [0.880, 0.950] & 0.920 [0.880, 0.950] & 0.800 [0.750, 0.850] $\downarrow$ \\"
            in tex(table))
    single_threshold_rows = [row for row in tables_of_the_sets.coverage(two_seeds[1]["additions"], NOMINAL).rows
                             if row["thresholds"] == "Single threshold"]
    assert [row["truly_Severe_side"] for row in without_seed(table.rows, 1)] == \
        [row["truly_Severe_side"] for row in single_threshold_rows] == ["", "", "", "below", "", ""]


def test_coverage_by_study_of_all_seeds_has_a_row_for_each_model_and_a_column_for_each_study(two_seeds):
    the_row_where(two_seeds[1]["sets_by_study"], study="CVT", architecture="densenet121", arm="dino", statistic="coverage",
                  true_class="")["value"] = "0.6914"
    table = tables_of_all_seeds.all_seeds_coverage_by_study(two_seeds)
    # the made-up coverage of a model is 0.50 to 0.55 by its place, the same in every study
    assert r"0 & DenseNet121 (SL) & 0.500 & 0.500 & 0.500 & 0.500 & 0.500 \\" in tex(table)
    assert r"1 & DenseNet121 (SL) & 0.500 & 0.500 & 0.500 & 0.500 & 0.500 \\" in tex(table)
    assert r" & DenseNet121 (SSL) & 0.510 & 0.510 & 0.691 & 0.510 & 0.510 \\" in tex(table)
    assert len(table.rows) == 12 and table.columns[2:] == ["coverage_ALTS", "coverage_Biop", "coverage_CVT", "coverage_D Biop",
                                                           "coverage_NHS"]


def test_cpsl_by_predicted_class_of_all_seeds_gives_three_means_and_three_differences(two_seeds):
    the_row_where(two_seeds[1]["comparisons"], family="E2", architecture="efficientnet_v2_s", first_arm="dino",
                  first_predicted_class="Severe", second_predicted_class="Indeterminate")["p_value_holm"] = "0.0004"
    table = tables_of_all_seeds.all_seeds_cpsl_by_predicted_class(two_seeds)
    # made-up means: Normal 1.5, Indeterminate 2.5, Severe 2.0
    assert r"0 & DenseNet121 (SL) & 1.50 & 2.50 & 2.00 & $+1.00$ (0.120) & $+0.50$ (0.120) & $-0.50$ (0.120) \\" in tex(table)
    assert r" & EffNetV2S (SSL) & 1.50 & 2.50 & 2.00 & $+1.00$ (0.120) & $+0.50$ (0.120) & $-0.50$ ($<0.001$) \\" in tex(table)
    row = the_row_where(table.rows, seed="1", model="EffNetV2S (SSL)")
    assert (row["Severe_minus_Indeterminate"], row["Severe_minus_Indeterminate_adjusted_p"]) == ("-0.50", "<0.001")
    assert len(table.rows) == 12


def test_cpsl_by_predicted_class_stops_if_two_comparisons_give_a_class_two_means(two_seeds):
    the_row_where(two_seeds[0]["comparisons"], family="E2", architecture="resnet50", first_arm="supervised",
                  first_predicted_class="Severe", second_predicted_class="Normal")["first_value"] = "2.1"  # 2.0 elsewhere
    with pytest.raises(ValueError, match="seed 0, ResNet50 \\(SL\\): two means for predicted Severe"):
        tables_of_all_seeds.all_seeds_cpsl_by_predicted_class(two_seeds)


def test_cpsl_of_incorrect_groups_of_all_seeds_gives_four_differences(two_seeds):
    the_row_where(two_seeds[0]["comparisons"], family="E4", architecture="densenet121", first_arm="supervised",
                  first_predicted_class="Severe", first_true_class="Normal").update(difference="-0.004", p_value_holm="1.0")
    table = tables_of_all_seeds.all_seeds_cpsl_of_incorrect_groups(two_seeds)
    # the four columns: predicted Normal and truly Indeterminate, truly Severe; predicted Severe and truly Normal,
    # truly Indeterminate
    assert r"0 & DenseNet121 (SL) & $+0.05$ (0.120) & $+0.05$ (0.120) & $-0.00$ (1.000) & $+0.05$ (0.120) \\" in tex(table)
    assert (r"\textbf{Seed} & \textbf{Model} & \textbf{Indeterminate} & \textbf{Severe} & \textbf{Normal} & "
            r"\textbf{Indeterminate} \\") in tex(table)
    assert len(table.rows) == 12 and len(table.columns) == 2 + 4 * 2


def test_review_rule_of_all_seeds_has_the_four_measures_of_the_main_text(two_seeds):
    table = tables_of_all_seeds.all_seeds_review_rule(two_seeds)
    for seed in [0, 1]:
        assert without_seed(table.rows, seed) == tables_of_set_length.review_rule(two_seeds[seed]["additions"]).rows
    assert r" &  & \textbf{Sent for} & \textbf{Accuracy,} & \textbf{Errors sent} & \textbf{Severe accepted} \\" in tex(table)
    assert r"\textbf{Seed} & \textbf{Model} & \textbf{review} & \textbf{accepted} & \textbf{for review} & \textbf{as other} \\" \
        in tex(table)
    assert (r"1 & DenseNet121 (SL) & 0.500 [0.400, 0.600] & 0.500 [0.400, 0.600] & 0.500 [0.400, 0.600] & "
            r"0.500 [0.400, 0.600] \\") in tex(table)


def test_seeds_are_laid_out_in_order_whatever_the_order_they_are_given_in():
    given_backwards = {1: made_up_outputs(1), 0: made_up_outputs(0)}
    table = tables_of_all_seeds.all_seeds_ssl_sl_error_detection(given_backwards)
    assert [row["seed"] for row in table.rows] == ["0", "0", "0", "1", "1", "1"]
    assert table.tex_lines[4].startswith("0 & DenseNet121")
