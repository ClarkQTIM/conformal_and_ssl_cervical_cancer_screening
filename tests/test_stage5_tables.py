"""
Check single tables of stage 5 against made-up saved outputs (tests/made_up_saved_outputs.py).

In the made-up outputs a number that belongs to one model is 0.50 for the first model of the
paper's order (DenseNet121, supervised) and 0.55 for the last (EfficientNetV2-S, DINO); a
difference between the arms is 0.05 with the interval 0.01 to 0.09. Each test says what else it changes.
"""

import decimal

import pytest

from stage4.report import rows_where, the_row_where
from stage5 import (tables_of_classification, tables_of_set_length, tables_of_the_data, tables_of_the_sets,
                    tables_over_the_seeds)
from made_up_saved_outputs import made_up_input_list_report, made_up_outputs

NOMINAL = decimal.Decimal("0.9")


def csv_row(table, **wanted):
    return the_row_where(table.rows, **wanted)


def tex(table):
    return "\n".join(table.tex_lines)


# --------------------------------------------------------------------------- the data

def test_the_partitions_are_the_counts_of_the_report():
    outputs = made_up_outputs(0)
    table = tables_of_the_data.dataset_partitions(made_up_input_list_report(), outputs["analysis_record"])
    assert csv_row(table, partition="Training") == {
        "partition": "Training", "women": "3,300", "images": "4,000", "images_Normal": "2,000",
        "images_Indeterminate": "1,500", "images_Severe": "500"}
    assert [row["partition"] for row in table.rows] == ["Training", "Validation", "Test Set 1", "Test Set 2"]
    assert r"Test Set 2 & 50 & 100 & 50 & 30 & 20 \\" in tex(table)


def test_the_partitions_table_stops_when_the_report_does_not_fit_the_analysis():
    outputs = made_up_outputs(0)
    report = made_up_input_list_report()
    report["table_counts_by_partition"]["test2"]["women"] = 51
    with pytest.raises(ValueError, match="count the partition test2 differently"):
        tables_of_the_data.dataset_partitions(report, outputs["analysis_record"])
    with pytest.raises(ValueError, match="does not hold every row"):
        tables_of_the_data.dataset_partitions(dict(made_up_input_list_report(), rows_with_a_problem=2),
                                              outputs["analysis_record"])
    with pytest.raises(ValueError, match="the hashes differ"):
        tables_of_the_data.dataset_partitions(dict(made_up_input_list_report(), input_list_sha256="another list"),
                                              outputs["analysis_record"])


def test_the_row_of_all_studies_is_the_analysis_record_and_the_sum_of_the_studies():
    outputs = made_up_outputs(0)
    table = tables_of_the_data.test2_by_study(outputs["counts_by_study"], outputs["analysis_record"])
    # five studies of 20 images and 10 women each, 10/6/4 images and 5/3/2 women by class
    assert r"ALTS & 20 & 10 & 10 & 6 & 4 & 5 & 3 & 2 \\" in tex(table)
    assert r"All & 100 & 50 & 50 & 30 & 20 & 25 & 15 & 10 \\" in tex(table)
    outputs["counts_by_study"][0]["images"] = "21"
    with pytest.raises(ValueError, match="images: the studies add up to 101, the analysis record says 100"):
        tables_of_the_data.test2_by_study(outputs["counts_by_study"], outputs["analysis_record"])


# --------------------------------------------------------------------------- classification

def test_auc_table_puts_the_supervised_arm_first_and_gives_ssl_minus_sl():
    table = tables_of_classification.ssl_sl_performance(made_up_outputs(0)["comparisons"])
    assert csv_row(table, model="DenseNet121", **{"class": "Normal"}) == {
        "model": "DenseNet121", "class": "Normal", "sl": "0.800", "ssl": "0.850", "difference": "+0.050",
        "interval_low": "0.010", "interval_high": "0.090", "p": "0.020", "adjusted_p": "0.120"}
    assert r"DenseNet121 & Normal & 0.800 & 0.850 & $+0.050$ [$0.010$, $0.090$] & 0.020 & 0.120 \\" in tex(table)
    assert len(table.rows) == 6


def test_auc_table_stops_if_a_difference_is_not_ssl_minus_sl():
    comparisons = made_up_outputs(0)["comparisons"]
    saved = the_row_where(comparisons, family="E1", architecture="resnet50", first_true_class="Severe")
    saved["first_arm"], saved["second_arm"] = "supervised", "dino"
    with pytest.raises(ValueError, match="dino \\(first\\) against supervised \\(second\\)"):
        tables_of_classification.ssl_sl_performance(comparisons)


def test_classwise_table_has_each_models_own_numbers():
    table = tables_of_classification.classwise_performance(made_up_outputs(0)["additions"])
    assert r"DenseNet121 (SL) & Normal & 0.50 [0.40, 0.60] & 0.50 [0.40, 0.60]" in tex(table)
    # ResNet50, DINO is the fourth model of the paper's order: 0.53
    assert csv_row(table, model="ResNet50 (SSL)", **{"class": "Severe"})["sensitivity"] == "0.53"
    assert len(table.rows) == 12


def test_by_study_ranges_are_the_lowest_and_highest_of_the_six_models():
    by_study = made_up_outputs(0)["by_study"]
    table = tables_of_classification.performance_by_study(by_study)
    assert r"ALTS & 10 (5) & 0.500--0.550 & 0.500--0.550 & 4 (2) & 0.500--0.550 & 0.500--0.550 \\" in tex(table)
    for saved in rows_where(by_study, study="CVT", statistic="specificity", true_class="Normal"):
        saved["value"] = "1.0"
    table = tables_of_classification.performance_by_study(by_study)
    assert r"CVT & 10 (5) & 0.500--0.550 & 1.000 & 4 (2)" in tex(table)  # one number when all six are the same


def test_by_study_table_stops_if_the_models_have_different_denominators():
    by_study = made_up_outputs(0)["by_study"]
    the_row_where(by_study, study="NHS", architecture="resnet50", arm="dino", statistic="sensitivity",
                  true_class="Severe")["images_in_the_denominator"] = "5"
    with pytest.raises(ValueError, match="NHS, sensitivity of Severe: the models have different denominators"):
        tables_of_classification.performance_by_study(by_study)


def test_a_predictive_value_without_a_denominator_is_printed_as_two_dashes():
    by_study = made_up_outputs(0)["by_study"]
    saved = the_row_where(by_study, study="Biop", architecture="densenet121", arm="supervised",
                          statistic="positive_predictive_value", true_class="Normal")
    saved.update(value="nan", images_in_the_denominator="0", wilson_interval_low="nan", wilson_interval_high="nan")
    table = tables_of_classification.by_study_full(by_study, "Normal", "by_study_normal_full")
    assert r"DenseNet121 (SL) & 0.500 [0.300, 0.700] & 0.500 [0.300, 0.700] & -- & 0.500 [0.300, 0.700] \\" in tex(table)
    assert csv_row(table, study="Biop", model="DenseNet121 (SL)")["positive_predictive_value"] == ""
    assert r"\textit{Biop: 10 truly ``Normal'' images of 5 women; 10 other images of 5 women}" in tex(table)
    # a value that is missing although there are images in the denominator is not a dash: it stops
    saved["images_in_the_denominator"] = "3"
    with pytest.raises(ValueError):
        tables_of_classification.by_study_full(by_study, "Normal", "by_study_normal_full")


# --------------------------------------------------------------------------- the sets

def test_coverage_is_marked_only_when_the_whole_interval_is_on_one_side_of_the_nominal_level():
    additions = made_up_outputs(0)["additions"]

    def coverage_of(architecture, true_class):
        return the_row_where(additions, conformal_version="marginal", architecture=architecture, arm="supervised",
                             statistic="coverage_by_true", true_class=true_class)
    coverage_of("densenet121", "Normal").update(value="0.93", interval_low="0.901", interval_high="0.95")  # wholly above
    coverage_of("densenet121", "Severe").update(value="0.85", interval_low="0.80", interval_high="0.8996")  # wholly below
    table = tables_of_the_sets.coverage(additions, NOMINAL)
    assert (r"DenseNet121 (SL) & 0.500 & 0.930 [0.901, 0.950] $\uparrow$ & 0.920 [0.880, 0.950] & "
            r"0.850 [0.800, 0.900] $\downarrow$ \\") in tex(table)
    row = csv_row(table, thresholds="Single threshold", model="DenseNet121 (SL)")
    assert (row["truly_Normal_side"], row["truly_Indeterminate_side"], row["truly_Severe_side"]) == ("above", "", "below")
    # with one threshold per class there is no interval and no mark
    assert r"DenseNet121 (SL) & 0.500 & 0.920 & 0.920 & 0.920 \\" in tex(table)


def test_ranges_within_a_study_keep_their_signs():
    table = tables_of_the_sets.sets_by_study(made_up_outputs(0)["sets_by_study"])
    # coverage 0.50 to 0.55; minus expected -0.30 to -0.35; mean length 2.0 to 2.5; length minus expected 0.10 to 0.15
    assert r"ALTS & 10 & 20 & 0.500 to 0.550 & $-$0.350 to $-$0.300 & 2.00 to 2.50 & $+$0.10 to $+$0.15 \\" in tex(table)
    assert csv_row(table, study="NHS")["coverage_minus_expected_lowest"] == "-0.350"


def test_full_table_by_study_has_wilson_interval_for_coverage_and_resampling_interval_for_the_rest():
    table = tables_of_the_sets.sets_by_study_full(made_up_outputs(0)["sets_by_study"])
    assert (r"DenseNet121 & SL & ALTS & 0.500 [0.300, 0.700] & 0.900 & $-$0.300 [$-$0.500, $+$3.000] & "
            r"2.00 [-0.50, 3.00] & $+$0.10 [$-$0.50, $+$3.00] \\") in tex(table)
    assert len(table.rows) == 30 and tex(table).count(r"\addlinespace") == 5


def test_set_composition_stops_if_the_empty_set_occurred():
    additions = made_up_outputs(0)["additions"]
    table = tables_of_the_sets.set_composition(additions)
    assert r"DenseNet121 (SL) & 0.125 & 0.125 & 0.125 & 0.125 & 0.125 & 0.125 & 0.125 \\" in tex(table)
    the_row_where(additions, conformal_version="marginal", architecture="resnet50", arm="dino", statistic="share_by_set",
                  set="{}")["value"] = "0.001"
    with pytest.raises(ValueError, match="ResNet50 \\(SSL\\): the empty set occurred"):
        tables_of_the_sets.set_composition(additions)


def test_every_set_is_listed_with_images_and_share():
    table = tables_of_the_sets.prediction_sets(made_up_outputs(0)["additions"], "class_conditional", "prediction_sets_per_class")
    # 12.5 images are printed as 13: half goes up
    assert r"DenseNet121 & \{\} & 13 [10, 15] & 0.000 [0.000, 0.200] & 13 [10, 15] & 0.000 [0.000, 0.200] \\" in tex(table)
    assert r" & \{N, I\} & 13 [10, 15] & 0.125 [0.000, 0.200] & 13 [10, 15] & 0.125 [0.000, 0.200] \\" in tex(table)
    assert r" & with I &  & 0.500 [0.400, 0.600] &  & 0.510 [0.400, 0.600] \\" in tex(table)
    assert len(table.rows) == 27  # three architectures, eight sets and the last row each


def test_share_without_the_true_class_is_one_minus_the_coverage_with_the_interval_turned_round():
    table = tables_of_the_sets.sets_by_true_class(made_up_outputs(0)["additions"])
    # coverage 0.92 [0.88, 0.95], so 0.08 of the images have a set without the true class, [0.05, 0.12]
    row = csv_row(table, true_class="Severe", model="ResNet50 (SL)")
    assert (row["not_in_the_set"], row["not_in_the_set_low"], row["not_in_the_set_high"]) == ("0.080", "0.050", "0.120")
    assert (r"ResNet50 (SL) & 0.250 [0.200, 0.300] & 0.250 [0.200, 0.300] & 0.250 [0.200, 0.300] & "
            r"0.080 [0.050, 0.120] \\") in tex(table)
    assert len(table.rows) == 12


def test_full_table_by_true_class_has_the_fifth_column_only_with_a_single_threshold():
    additions = made_up_outputs(0)["additions"]
    single = tables_of_the_sets.sets_by_true_class_full(additions, "marginal", "sets_by_true_class_single_full")
    per_class = tables_of_the_sets.sets_by_true_class_full(additions, "class_conditional", "sets_by_true_class_per_class")
    assert (r"\textbf{Model} & \textbf{\{I\}} & \textbf{\{N, I\}} & \textbf{\{I, S\}} & \textbf{\{N, I, S\}} & "
            r"\textbf{Without I} \\") in tex(single)
    assert r"DenseNet121 (SL) & 0.250 & 0.250 & 0.250 & 0.250 & 0.080 \\" in tex(single)
    assert r" & {\scriptsize [0.200, 0.300]} & {\scriptsize [0.200, 0.300]} & {\scriptsize [0.200, 0.300]} & " \
           r"{\scriptsize [0.200, 0.300]} & {\scriptsize [0.050, 0.120]} \\[2pt]" in tex(single)
    assert "Without" not in tex(per_class)
    assert (len(single.rows), len(per_class.rows)) == (90, 72)  # 3 classes x 6 models x 5 or 4 columns


# --------------------------------------------------------------------------- set length

def test_predicted_class_table_gives_b_minus_a_with_the_images_of_each_class():
    outputs = made_up_outputs(0)
    table = tables_of_set_length.predicted_class_setlengths(outputs["numbers"], outputs["comparisons"], ["resnet50"],
                                                            "predicted_class_setlengths_appendix", "supplement")
    # ResNet50 supervised is the third model: 102.4 images, printed as 102. The saved first side (2.5) is class B.
    assert (r"ResNet50 (SL) & Normal, 1.50 (102) & Indeterminate, 2.50 (102) & $+1.00$ [$0.90$, $1.10$] & 0.120 \\"
            in tex(table))
    assert r" & Indeterminate, 2.50 (102) & Severe, 2.00 (102) & $-0.50$ [$-0.60$, $-0.40$] & 0.120 \\" in tex(table)
    assert len(table.rows) == 6 and table.document == "supplement"


def test_the_number_of_images_is_refused_when_some_of_their_sets_were_empty():
    outputs = made_up_outputs(0)
    the_row_where(outputs["numbers"], architecture="densenet121", arm="dino", statistic="nonempty_sets_by_predicted",
                  predicted_class="Severe")["value"] = "100.0"
    with pytest.raises(ValueError, match="DenseNet121 \\(SSL\\), predicted Severe: 101.4 images but 100.0 sets"):
        tables_of_set_length.ssl_sl_pred_set_lengths(outputs["numbers"], outputs["comparisons"])


def test_incorrect_groups_are_set_against_the_correct_one():
    outputs = made_up_outputs(0)
    table = tables_of_set_length.model_confidence_by_pred_class(outputs["numbers"], outputs["comparisons"], ["densenet121"],
                                                                "model_confidence_by_pred_class", "main")
    lines = table.tex_lines
    start = lines.index(r"DenseNet121 (SL) & Normal & Normal & 0.80 (31) & Ref &  \\")  # 30.5 images, printed as 31
    assert lines[start + 1] == r" & Normal & Indeterminate & 0.85 (31) & $+0.05$ [$0.01$, $0.09$] & 0.120 \\"
    assert lines[start + 3] == r" & Severe & Severe & 0.80 (31) & Ref &  \\"
    assert lines[start + 4] == r" & Severe & Normal & 0.85 (31) & $+0.05$ [$0.01$, $0.09$] & 0.120 \\"
    assert len(table.rows) == 12


def test_accuracy_by_set_length_has_the_images_in_brackets():
    table = tables_of_set_length.accuracy_by_setlength(made_up_outputs(0)["numbers"], ["efficientnet_v2_s"],
                                                       "accuracy_by_setlength_appendix", "supplement")
    assert r"EffNetV2S (SSL) & Normal & 0.55 [0.40, 0.60] (7) & 0.55 [0.40, 0.60] (7) & 0.55 [0.40, 0.60] (7) \\" in tex(table)
    assert len(table.rows) == 12  # two models, two predicted classes, three lengths


def test_review_rule_tables_have_four_and_six_measures():
    additions = made_up_outputs(0)["additions"]
    short = tables_of_set_length.review_rule(additions)
    full = tables_of_set_length.review_rule_full(additions, "marginal", "review_rule_single_full")
    assert r"ResNet50 (SL) & 0.520 [0.400, 0.600] & 0.520 [0.400, 0.600] & 0.520 [0.400, 0.600] & 0.520 [0.400, 0.600] \\" \
        in tex(short)
    assert r" & \textbf{Sent for} & \textbf{Accuracy,} & \textbf{Accuracy,} & \textbf{Errors sent} & \textbf{Review} & " \
           r"\textbf{Severe accepted} \\" in tex(full)
    assert r"ResNet50 (SL) & 0.520 & 0.520 & 0.520 & 0.520 & 0.520 & 0.520 \\" in tex(full)
    assert len(short.columns) == 1 + 4 * 3 and len(full.columns) == 1 + 6 * 3


def test_arms_compared_by_set_length_and_by_error_detection():
    outputs = made_up_outputs(0)
    the_row_where(outputs["comparisons"], family="claim", architecture="resnet50").update(p_value="0.0002", p_value_holm="0.0006")
    lengths = tables_of_set_length.ssl_sl_pred_set_lengths(outputs["numbers"], outputs["comparisons"])
    detection = tables_of_set_length.ssl_sl_error_detection(outputs["comparisons"])
    # DenseNet121: 100.4 images for the supervised model and 101.4 for the DINO model
    assert r"DenseNet121 & Normal & 0.80 (100) & 0.85 (101) & $+0.05$ [$0.01$, $0.09$] & 0.020 & 0.120 \\" in tex(lengths)
    assert r"ResNet50 & 0.80 & 0.85 & $+0.05$ [$0.01$, $0.09$] & $<0.001$ & 0.001 \\" in tex(detection)


# --------------------------------------------------------------------------- over the seeds

def test_counts_over_the_seeds_follow_significance_and_direction():
    outputs_of_each_seed = {0: made_up_outputs(0), 1: made_up_outputs(1)}
    comparisons = outputs_of_each_seed[1]["comparisons"]
    auc = rows_where(comparisons, family="E1")
    auc[0].update(p_value_holm="0.01")                       # significant, SSL higher
    auc[1].update(p_value_holm="0.049")                      # significant, SSL higher
    auc[2].update(p_value_holm="0.01", difference="-0.05")   # significant, SSL lower
    auc[3].update(p_value_holm="0.05")                       # exactly 0.05 is not below 0.05
    incorrect = rows_where(comparisons, family="E4")
    incorrect[0].update(difference="-0.02", p_value_holm="0.001")   # lower CPSL: not among the higher ones, significant or not
    incorrect[1].update(p_value_holm="0.001")
    incorrect[2].update(p_value_holm="0.03")
    lengths = rows_where(comparisons, family="E6")
    lengths[0].update(difference="-0.3", p_value_holm="0.002")      # SSL shorter
    for saved in rows_where(outputs_of_each_seed[1]["additions"], conformal_version="marginal", statistic="coverage_by_true",
                            true_class="Severe")[:2]:
        saved["value"] = "0.85"

    table = tables_over_the_seeds.reproducibility(outputs_of_each_seed, NOMINAL)

    def cells(result):
        row = csv_row(table, result=result)
        return row["seed_0"], row["seed_1"]
    assert cells("AUC sig., SSL higher / lower (of 6)") == ("0 / 0", "2 / 1")
    assert cells("Coverage, all images") == ("0.500--0.550", "0.500--0.550")
    assert cells("Coverage, Severe images") == ("0.920", "0.850--0.920")
    assert cells("Severe coverage below 0.90 (of 6 models)") == ("0", "2")
    assert cells("Models with CPSL ordered N $<$ S $<$ I (of 6)") == ("6", "6")
    assert cells("Predicted-class differences sig. (of 18)") == ("0", "0")
    assert cells("Incorrect groups with higher CPSL (of 24)") == ("24", "23")
    assert cells(r"\quad of which sig.") == ("0", "2")
    assert cells("CPSL sig., SSL shorter / longer (of 9)") == ("0 / 0", "1 / 0")
    assert cells("Error detection sig., SSL better / worse (of 3)") == ("0 / 0", "0 / 0")
    assert r"\textbf{Result} & \textbf{Seed 0} & \textbf{Seed 1} \\" in tex(table)
    assert len(table.rows) == 13


def test_table_over_the_seeds_stops_if_a_family_is_not_whole():
    outputs = made_up_outputs(0)
    outputs["comparisons"].remove(rows_where(outputs["comparisons"], family="E2")[0])
    with pytest.raises(ValueError, match="family E2: 17 comparisons, expected 18"):
        tables_over_the_seeds.reproducibility({0: outputs}, NOMINAL)


def test_a_model_not_ordered_normal_severe_indeterminate_is_not_counted():
    outputs = made_up_outputs(0)
    the_row_where(outputs["numbers"], architecture="resnet50", arm="dino", statistic="mean_length_of_nonempty_sets_by_predicted",
                  predicted_class="Severe")["value"] = "2.6"  # above Indeterminate (2.5)
    table = tables_over_the_seeds.reproducibility({0: outputs}, NOMINAL)
    assert csv_row(table, result="Models with CPSL ordered N $<$ S $<$ I (of 6)")["seed_0"] == "5"
