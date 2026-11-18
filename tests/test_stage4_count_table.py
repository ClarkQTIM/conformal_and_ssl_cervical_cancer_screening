"""
Tests of the count table and of the statistics read off it (stage4/count_table.py).

Two made-up examples carry most of the tests, and both can be followed by hand:

  * NINE IMAGES with a given predicted class, true class and set length, for the statistics;
  * 27 CALIBRATION IMAGES AND 5 EVALUATION IMAGES with given probabilities, for the path from
    probabilities to a table through calibration, with both conformal versions.
"""

import math

import numpy as np
import pytest

from stage4.conformal import CLASS_CONDITIONAL, MARGINAL, scores_of_every_class
from stage4.count_table import (
    AXES_OF_EACH_STATISTIC,
    average_over_splits,
    count_table,
    divide_where_possible,
    names_of_the_numbers,
    numbers_in_one_row,
    statistics_of_tables,
    tables_of_every_split,
)

NOT_A_NUMBER = float("nan")


def same(computed, expected):
    """True if two arrays hold the same numbers, "not a number" in the same places included."""
    return np.allclose(np.asarray(computed, dtype=float), np.asarray(expected, dtype=float), rtol=0, atol=1e-12, equal_nan=True)


# --------------------------------------------------------------------------- the nine images

#                 A  B  C  D  E  F  G  H  I
NINE_PREDICTED = [0, 0, 0, 0, 0, 2, 2, 1, 2]
NINE_TRUE      = [0, 0, 0, 1, 2, 2, 0, 1, 1]          # noqa: E221
NINE_LENGTHS   = [1, 1, 2, 2, 3, 1, 2, 0, 1]          # noqa: E221
# Predicted correctly: A, B, C, F, H (set lengths 1, 1, 2, 1, 0). Predicted wrongly: D, E, G, I (2, 3, 2, 1).


def table_of_the_nine_images():
    return count_table(NINE_PREDICTED, NINE_TRUE, NINE_LENGTHS, np.ones(9), number_of_classes=3)


def test_count_table_on_the_example_of_its_docstring():
    table = count_table(predicted=[0, 0], labels=[0, 0], lengths=[1, 2], weights=[1, 3], number_of_classes=3)
    assert table.shape == (3, 3, 4)
    assert table[0, 0, 1] == 1 and table[0, 0, 2] == 3
    assert table.sum() == 4


def test_count_table_of_the_nine_images():
    table = table_of_the_nine_images()
    assert table.sum() == 9
    assert table[0, 0].tolist() == [0, 2, 1, 0]        # predicted 0, truly 0: A and B with length 1, C with length 2
    assert table[0, 1].tolist() == [0, 0, 1, 0]        # D
    assert table[0, 2].tolist() == [0, 0, 0, 1]        # E
    assert table[1, 1].tolist() == [1, 0, 0, 0]        # H, the empty set
    assert table[2, 0].tolist() == [0, 0, 1, 0]        # G
    assert table[2, 1].tolist() == [0, 1, 0, 0]        # I
    assert table[2, 2].tolist() == [0, 1, 0, 0]        # F


def test_a_weight_of_two_is_the_image_listed_twice():
    weights = np.ones(9)
    weights[3] = 2                                                               # image D twice
    with_a_weight = count_table(NINE_PREDICTED, NINE_TRUE, NINE_LENGTHS, weights, 3)
    listed_twice = count_table(NINE_PREDICTED + [0], NINE_TRUE + [1], NINE_LENGTHS + [2], np.ones(10), 3)
    assert np.array_equal(with_a_weight, listed_twice)


def test_a_weight_of_zero_is_the_image_left_out():
    weights = np.ones(9)
    weights[7] = 0                                                               # image H left out
    without = [position for position in range(9) if position != 7]
    left_out = count_table(np.array(NINE_PREDICTED)[without], np.array(NINE_TRUE)[without], np.array(NINE_LENGTHS)[without],
                           np.ones(8), 3)
    assert np.array_equal(count_table(NINE_PREDICTED, NINE_TRUE, NINE_LENGTHS, weights, 3), left_out)


def test_statistics_of_the_nine_images():
    statistics = statistics_of_tables(table_of_the_nine_images())

    # E2 and E6. Predicted 0: A to E, none with an empty set, lengths 1 + 1 + 2 + 2 + 3 = 9 over 5 images.
    # Predicted 1: H alone, and its set is empty, so no set is left to take a mean over.
    # Predicted 2: F, G, I, lengths 1 + 2 + 1 = 4 over 3 images.
    assert statistics["count_by_predicted"].tolist() == [5, 1, 3]
    assert statistics["nonempty_sets_by_predicted"].tolist() == [5, 0, 3]
    assert same(statistics["mean_length_of_nonempty_sets_by_predicted"], [9 / 5, NOT_A_NUMBER, 4 / 3])

    # E3 and E4. Predicted 0 and truly 0: A, B, C, lengths 1 + 1 + 2 = 4 over 3 images.
    assert statistics["count_by_predicted_and_true"].tolist() == [[3, 1, 1], [0, 1, 0], [1, 1, 1]]
    assert statistics["nonempty_sets_by_predicted_and_true"].tolist() == [[3, 1, 1], [0, 0, 0], [1, 1, 1]]
    assert same(statistics["mean_length_of_nonempty_sets_by_predicted_and_true"], [
        [4 / 3, 2, 3],
        [NOT_A_NUMBER, NOT_A_NUMBER, NOT_A_NUMBER],          # the one image predicted 1 has an empty set
        [2, 1, 1],
    ])

    # E5. Columns: set lengths 0, 1, 2, 3. The empty set of H is counted here, in the column for length 0.
    assert statistics["count_by_predicted_and_length"].tolist() == [[0, 2, 2, 1], [1, 0, 0, 0], [0, 2, 1, 0]]
    share = statistics["share_of_true_by_predicted_and_length"]
    assert same(share[0, :, 1], [1, 0, 0])            # predicted 0 with length 1: A and B, both truly 0
    assert same(share[0, :, 2], [0.5, 0.5, 0])        # predicted 0 with length 2: C (truly 0) and D (truly 1)
    assert same(share[0, :, 3], [0, 0, 1])            # predicted 0 with length 3: E (truly 2)
    assert np.isnan(share[0, :, 0]).all()             # no image predicted 0 has an empty set
    assert same(share[1, :, 0], [0, 1, 0])            # predicted 1 with an empty set: H (truly 1)
    assert same(share[2, :, 1], [0, 0.5, 0.5])        # predicted 2 with length 1: F (truly 2) and I (truly 1)
    assert same(share[2, :, 2], [1, 0, 0])            # predicted 2 with length 2: G (truly 0)
    assert same(statistics["accuracy_by_predicted_and_length"], [
        [NOT_A_NUMBER, 1, 0.5, 0],
        [1, NOT_A_NUMBER, NOT_A_NUMBER, NOT_A_NUMBER],
        [NOT_A_NUMBER, 0.5, 0, NOT_A_NUMBER],
    ])

    # Section 9.7. One empty set of nine (H). Sets of exactly one class: A, B, F, I, four of nine; of
    # these A, B and F are predicted correctly.
    assert statistics["share_of_empty_sets"] == pytest.approx(1 / 9)
    assert statistics["share_of_sets_of_one"] == pytest.approx(4 / 9)
    assert statistics["accuracy_among_sets_of_one"] == pytest.approx(3 / 4)
    # Error detection by the length of non-empty sets. H is left out. Wrong: D (2), E (3), G (2), I (1).
    # Right: A (1), B (1), C (2), F (1). 4 x 4 = 16 pairs.
    #   D (2): longer than A, B, F, equal to C: 3.5      E (3): longer than all four: 4
    #   G (2): 3.5                                       I (1): equal to A, B, F: 1.5
    # 12.5 of 16.
    assert statistics["error_detection_by_length_of_nonempty_sets"] == pytest.approx(12.5 / 16)
    # Error detection by sets of one, every image. Of the four wrong ones, D, E and G have a set that is not exactly
    # one class: 3 of 4. Of the five right ones, A, B and F have a set of exactly one class (C has two, H none): 3 of 5.
    assert statistics["share_of_wrong_without_a_set_of_one"] == pytest.approx(3 / 4)
    assert statistics["share_of_right_with_a_set_of_one"] == pytest.approx(3 / 5)
    assert statistics["error_detection_by_sets_of_one"] == pytest.approx((3 / 4 + 3 / 5) / 2)


def test_error_detection_by_length_is_scikit_learn_s_auc_of_the_set_length_among_the_non_empty_sets():
    from sklearn.metrics import roc_auc_score
    has_a_set = [length > 0 for length in NINE_LENGTHS]
    is_wrong = [predicted != true for predicted, true, kept in zip(NINE_PREDICTED, NINE_TRUE, has_a_set) if kept]
    lengths = [length for length, kept in zip(NINE_LENGTHS, has_a_set) if kept]
    statistics = statistics_of_tables(table_of_the_nine_images())
    assert statistics["error_detection_by_length_of_nonempty_sets"] == pytest.approx(roc_auc_score(is_wrong, lengths))


def test_error_detection_by_sets_of_one_is_the_chance_that_a_wrong_one_is_marked_and_a_right_one_is_not():
    """Counted pair by pair on the nine images, with the mark "the set is not exactly one class".

    Marks of the wrong ones D, E, G, I: yes, yes, yes, no. Marks of the right ones A, B, C, F, H: no, no, yes, no, yes.
    D, E and G each: marked while A, B, F are not (3), the same mark as C and H (2 halves): 4 each. I: the same
    mark as A, B, F (3 halves): 1.5. Together 13.5 of 20 pairs, which is (3/4 + 3/5) / 2.
    """
    statistics = statistics_of_tables(table_of_the_nine_images())
    assert statistics["error_detection_by_sets_of_one"] == pytest.approx(13.5 / 20)


def test_an_image_with_an_empty_set_changes_no_mean_set_length_and_not_the_tested_number():
    """The rule of 2026-11-18: empty sets are counted and set aside. The nine images with three more images
    that have empty sets (one predicted rightly, two wrongly) must give the same mean set lengths and the
    same error detection by length as the nine alone, and the empty sets must show in the counts."""
    nine = statistics_of_tables(table_of_the_nine_images())
    with_three_empty_sets = statistics_of_tables(count_table(
        NINE_PREDICTED + [0, 0, 2], NINE_TRUE + [0, 1, 0], NINE_LENGTHS + [0, 0, 0], np.ones(12), 3))
    for name in ["mean_length_of_nonempty_sets_by_predicted", "mean_length_of_nonempty_sets_by_predicted_and_true",
                 "nonempty_sets_by_predicted", "nonempty_sets_by_predicted_and_true", "error_detection_by_length_of_nonempty_sets"]:
        assert same(with_three_empty_sets[name], nine[name]), name
    assert with_three_empty_sets["count_by_predicted"].tolist() == [7, 1, 4]
    assert with_three_empty_sets["count_by_predicted_and_length"][:, 0].tolist() == [2, 1, 1]
    assert with_three_empty_sets["share_of_empty_sets"] == pytest.approx(4 / 12)
    # the number by sets of one takes every image, so it does change: the two wrong ones with empty sets are "not decisive"
    assert with_three_empty_sets["share_of_wrong_without_a_set_of_one"] == pytest.approx(5 / 6)
    assert with_three_empty_sets["share_of_right_with_a_set_of_one"] == pytest.approx(3 / 6)


def test_empty_sets_of_wrong_predictions_are_left_out_of_one_number_and_marked_by_the_other():
    """Two wrong predictions with empty sets, two right ones with sets of one class.

    By the length of non-empty sets nothing can be said: no wrong prediction has a set. By sets of one,
    both wrong ones are "not decisive" and both right ones decisive: 1.
    """
    table = count_table(predicted=[0, 0, 1, 2], labels=[1, 2, 1, 2], lengths=[0, 0, 1, 1], weights=np.ones(4), number_of_classes=3)
    statistics = statistics_of_tables(table)
    assert math.isnan(statistics["error_detection_by_length_of_nonempty_sets"])
    assert statistics["error_detection_by_sets_of_one"] == 1.0
    assert statistics["share_of_empty_sets"] == 0.5


def test_without_empty_sets_and_without_sets_of_three_the_two_error_detection_numbers_agree():
    """If every set has one or two classes, "longer" and "not exactly one class" are the same thing."""
    table = count_table(predicted=[0, 0, 0, 1, 2, 2], labels=[0, 1, 0, 1, 0, 2], lengths=[1, 2, 2, 1, 1, 2],
                        weights=np.ones(6), number_of_classes=3)
    statistics = statistics_of_tables(table)
    assert statistics["error_detection_by_length_of_nonempty_sets"] == pytest.approx(statistics["error_detection_by_sets_of_one"])
    assert statistics["share_of_empty_sets"] == 0.0


def test_the_shares_of_the_true_classes_add_up_to_one_where_there_are_images():
    statistics = statistics_of_tables(table_of_the_nine_images())
    sums = statistics["share_of_true_by_predicted_and_length"].sum(axis=1)       # over the true classes
    has_images = statistics["count_by_predicted_and_length"] > 0
    assert np.allclose(sums[has_images], 1.0)
    assert np.isnan(sums[~has_images]).all()


def test_error_detection_is_one_half_when_the_sets_say_nothing_and_one_when_they_say_everything():
    # predicted 0, 0, 1, 2 and truly 0, 1, 1, 0: the first and third are right, the second and fourth wrong
    every_set_has_two_classes = statistics_of_tables(count_table([0, 0, 1, 2], [0, 1, 1, 0], [2, 2, 2, 2], np.ones(4), 3))
    assert every_set_has_two_classes["error_detection_by_length_of_nonempty_sets"] == 0.5
    assert every_set_has_two_classes["error_detection_by_sets_of_one"] == 0.5
    wrong_ones_are_longer = statistics_of_tables(count_table([0, 0, 1, 2], [0, 1, 1, 0], [1, 2, 1, 3], np.ones(4), 3))
    assert wrong_ones_are_longer["error_detection_by_length_of_nonempty_sets"] == 1.0
    assert wrong_ones_are_longer["error_detection_by_sets_of_one"] == 1.0
    wrong_ones_are_shorter = statistics_of_tables(count_table([0, 0, 1, 2], [0, 1, 1, 0], [2, 1, 3, 1], np.ones(4), 3))
    assert wrong_ones_are_shorter["error_detection_by_length_of_nonempty_sets"] == 0.0
    assert wrong_ones_are_shorter["error_detection_by_sets_of_one"] == 0.0


def test_error_detection_does_not_exist_without_a_wrong_or_without_a_right_prediction():
    all_right = statistics_of_tables(count_table([0, 1], [0, 1], [1, 2], np.ones(2), 3))
    all_wrong = statistics_of_tables(count_table([0, 1], [1, 0], [1, 2], np.ones(2), 3))
    for statistics in [all_right, all_wrong]:
        assert math.isnan(statistics["error_detection_by_length_of_nonempty_sets"])
        assert math.isnan(statistics["error_detection_by_sets_of_one"])
    assert all_right["share_of_right_with_a_set_of_one"] == 0.5 and math.isnan(all_right["share_of_wrong_without_a_set_of_one"])
    assert all_wrong["share_of_wrong_without_a_set_of_one"] == 0.5 and math.isnan(all_wrong["share_of_right_with_a_set_of_one"])


def test_statistics_of_several_tables_at_once_are_those_of_each_table():
    first = table_of_the_nine_images()
    second = count_table([0, 1, 2, 2], [0, 1, 2, 0], [1, 1, 3, 2], np.ones(4), 3)
    together = statistics_of_tables(np.stack([first, second]))
    for name, values in together.items():
        assert same(values[0], statistics_of_tables(first)[name]), name
        assert same(values[1], statistics_of_tables(second)[name]), name


def test_divide_where_possible():
    assert same(divide_where_possible([1.0, 2.0, 0.0], [2.0, 0.0, 0.0]), [0.5, NOT_A_NUMBER, NOT_A_NUMBER])


# --------------------------------------------------------------------------- from probabilities to a table

def calibration_and_evaluation_images():
    """27 calibration images and 5 evaluation images, as (probabilities, labels).

    Calibration, positions 0 to 26, nine of each class, with these probabilities of the true class:
        class 0:  0.9, 0.8, ..., 0.1        scores 0.1 to 0.9
        class 1:  0.95, 0.90, ..., 0.55     scores 0.05 to 0.45
        class 2:  0.99, 0.98, ..., 0.91     scores 0.01 to 0.09
    Marginal: 27 scores, k = 26, the 26th smallest is 0.8: a class is in a set if its probability is at least 0.2.
    Class-conditional: 0.9, 0.45 and 0.09: class 0 is in if its probability is at least 0.1, class 1 if at
    least 0.55, class 2 if at least 0.91.

    Evaluation, positions 27 to 31:                        marginal set        class-conditional set
        (0.80, 0.15, 0.05)  truly 0, predicted 0           {0}        1        {0}       1
        (0.33, 0.25, 0.42)  truly 2, predicted 2           {0, 1, 2}  3        {0}       1
        (0.05, 0.60, 0.35)  truly 1, predicted 1           {1, 2}     2        {1}       1
        (0.04, 0.03, 0.93)  truly 2, predicted 2           {2}        1        {2}       1
        (0.05, 0.50, 0.45)  truly 1, predicted 1           {1, 2}     2        empty     0
    """
    probabilities, labels = [], []
    for tenths in range(9, 0, -1):
        true_class = tenths / 10
        probabilities.append([true_class, (1 - true_class) / 2, (1 - true_class) / 2])
        labels.append(0)
    for twentieths in range(19, 10, -1):
        true_class = twentieths / 20
        probabilities.append([(1 - true_class) / 2, true_class, (1 - true_class) / 2])
        labels.append(1)
    for hundredths in range(99, 90, -1):
        true_class = hundredths / 100
        probabilities.append([(1 - true_class) / 2, (1 - true_class) / 2, true_class])
        labels.append(2)
    probabilities += [[0.80, 0.15, 0.05], [0.33, 0.25, 0.42], [0.05, 0.60, 0.35], [0.04, 0.03, 0.93], [0.05, 0.50, 0.45]]
    labels += [0, 2, 1, 2, 1]
    return np.array(probabilities), np.array(labels)


CALIBRATION = np.arange(0, 27)
EVALUATION = np.arange(27, 32)


def tables_of_the_example(version, image_weights=None, calibration=CALIBRATION):
    probabilities, labels = calibration_and_evaluation_images()
    if image_weights is None:
        image_weights = np.ones(32, dtype=np.int64)
    return tables_of_every_split(
        scores_of_every_class(probabilities), labels, probabilities.argmax(axis=1),
        [calibration], [EVALUATION], image_weights, 0.10, version, 3)


def test_marginal_version_from_probabilities_to_the_table():
    tables, thresholds = tables_of_the_example(MARGINAL)
    assert tables.shape == (1, 3, 3, 4) and thresholds.shape == (1, 3)
    assert same(thresholds[0], [0.8, 0.8, 0.8])
    expected = np.zeros((3, 3, 4))
    expected[0, 0, 1] = 1          # first evaluation image
    expected[2, 2, 3] = 1          # second
    expected[1, 1, 2] = 2          # third and fifth
    expected[2, 2, 1] = 1          # fourth
    assert np.array_equal(tables[0], expected)


def test_class_conditional_version_from_probabilities_to_the_table():
    tables, thresholds = tables_of_the_example(CLASS_CONDITIONAL)
    assert same(thresholds[0], [0.9, 0.45, 0.09])
    expected = np.zeros((3, 3, 4))
    expected[0, 0, 1] = 1          # first evaluation image
    expected[2, 2, 1] = 2          # second and fourth
    expected[1, 1, 1] = 1          # third
    expected[1, 1, 0] = 1          # fifth: the empty set
    assert np.array_equal(tables[0], expected)


def test_weights_reach_the_calibration_and_the_counts():
    """The calibration image with the largest score (0.9, position 8) is left out and the one with the
    smallest score of class 0 (0.1, position 0) counts twice: still 27 scores, the two largest are now
    0.8 and 0.7, so q_hat is 0.7 and a class is in a set if its probability is at least 0.3.
    Sets: {0}, {0, 2}, {1, 2}, {2}, {1, 2}. The first evaluation image counts twice, the fifth not at all.
    """
    image_weights = np.ones(32, dtype=np.int64)
    image_weights[8] = 0
    image_weights[0] = 2
    image_weights[27] = 2
    image_weights[31] = 0
    tables, thresholds = tables_of_the_example(MARGINAL, image_weights)
    assert same(thresholds[0], [0.7, 0.7, 0.7])
    expected = np.zeros((3, 3, 4))
    expected[0, 0, 1] = 2          # first evaluation image, twice
    expected[2, 2, 2] = 1          # second: {0, 2}
    expected[1, 1, 2] = 1          # third; the fifth is left out
    expected[2, 2, 1] = 1          # fourth
    assert np.array_equal(tables[0], expected)


def test_a_class_without_enough_calibration_images_is_in_every_set():
    """Calibration with the nine images of class 0 only: q_hat of class 0 is 0.9, and classes 1 and 2
    have no calibration image, so their thresholds are infinite and both are in every set.
    Sets: {0, 1, 2}, {0, 1, 2}, {1, 2}, {1, 2}, {1, 2}.
    """
    tables, thresholds = tables_of_the_example(CLASS_CONDITIONAL, calibration=np.arange(0, 9))
    assert thresholds[0].tolist() == [pytest.approx(0.9), math.inf, math.inf]
    expected = np.zeros((3, 3, 4))
    expected[0, 0, 3] = 1
    expected[2, 2, 3] = 1
    expected[1, 1, 2] = 2
    expected[2, 2, 2] = 1
    assert np.array_equal(tables[0], expected)


def test_every_split_gets_its_own_calibration():
    probabilities, labels = calibration_and_evaluation_images()
    tables, thresholds = tables_of_every_split(
        scores_of_every_class(probabilities), labels, probabilities.argmax(axis=1),
        [CALIBRATION, np.arange(0, 9)], [EVALUATION, EVALUATION], np.ones(32, dtype=np.int64), 0.10, MARGINAL, 3)
    assert same(thresholds, [[0.8, 0.8, 0.8], [0.9, 0.9, 0.9]])
    # second split: a class is in a set if its probability is at least 0.1: {0, 1}, {0, 1, 2}, {1, 2}, {2}, {1, 2}
    assert tables[0, 0, 0].tolist() == [0, 1, 0, 0]
    assert tables[1, 0, 0].tolist() == [0, 0, 1, 0]


def test_weights_give_the_same_tables_as_listing_the_images_that_many_times():
    """The property the resampling of women rests on: a woman drawn twice is her images listed twice."""
    random_generator = np.random.default_rng(5)
    number_of_images = 120
    labels = random_generator.integers(0, 3, number_of_images)
    logits = random_generator.normal(size=(number_of_images, 3)) + 1.5 * np.eye(3)[labels]
    probabilities = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    scores = scores_of_every_class(probabilities)
    predicted = probabilities.argmax(axis=1)
    weights = random_generator.integers(0, 4, number_of_images)                   # each image 0, 1, 2 or 3 times

    calibration_of_each_split, evaluation_of_each_split = [], []
    for _ in range(6):
        order = random_generator.permutation(number_of_images)
        calibration_of_each_split.append(np.sort(order[:60]))
        evaluation_of_each_split.append(np.sort(order[60:]))

    # the same images, each listed as many times as its weight
    listed = np.repeat(np.arange(number_of_images), weights)
    listed_calibration = [np.flatnonzero(np.isin(listed, calibration)) for calibration in calibration_of_each_split]
    listed_evaluation = [np.flatnonzero(np.isin(listed, evaluation)) for evaluation in evaluation_of_each_split]

    for version in [MARGINAL, CLASS_CONDITIONAL]:
        with_weights, thresholds_with_weights = tables_of_every_split(
            scores, labels, predicted, calibration_of_each_split, evaluation_of_each_split, weights, 0.10, version, 3)
        listed_out, thresholds_listed_out = tables_of_every_split(
            scores[listed], labels[listed], predicted[listed], listed_calibration, listed_evaluation,
            np.ones(len(listed), dtype=np.int64), 0.10, version, 3)
        assert np.array_equal(with_weights, listed_out)
        assert np.array_equal(thresholds_with_weights, thresholds_listed_out)
        assert with_weights.sum() > 0


# --------------------------------------------------------------------------- averaging over the splits

def test_a_split_in_which_a_statistic_does_not_exist_is_left_out_of_its_average():
    statistics_of_three_splits = {
        "mean_length_of_nonempty_sets_by_predicted": np.array(
            [[1.0, 2.0, NOT_A_NUMBER], [3.0, NOT_A_NUMBER, NOT_A_NUMBER], [2.0, 3.0, NOT_A_NUMBER]]),
        "share_of_sets_of_one": np.array([0.5, 0.25, 0.75]),
    }
    averages, existed = average_over_splits(statistics_of_three_splits)
    assert same(averages["mean_length_of_nonempty_sets_by_predicted"], [2.0, 2.5, NOT_A_NUMBER])
    assert existed["mean_length_of_nonempty_sets_by_predicted"].tolist() == [3, 2, 0]
    assert averages["share_of_sets_of_one"] == 0.5
    assert existed["share_of_sets_of_one"] == 3


def test_counts_are_averaged_like_everything_else():
    first = table_of_the_nine_images()
    second = count_table([0, 1, 2, 2], [0, 1, 2, 0], [1, 1, 3, 2], np.ones(4), 3)
    averages, existed = average_over_splits(statistics_of_tables(np.stack([first, second])))
    assert averages["count_by_predicted"].tolist() == [3.0, 1.0, 2.5]              # (5 + 1) / 2, (1 + 1) / 2, (3 + 2) / 2
    assert existed["count_by_predicted"].tolist() == [2, 2, 2]


# --------------------------------------------------------------------------- one row of named numbers

def test_there_are_103_named_numbers_for_three_classes_and_no_name_twice():
    names = names_of_the_numbers(3)
    assert len(names) == 3 * 3 + 3 * 9 + 12 + 36 + 12 + 7
    assert len(set(names)) == len(names)
    assert names[0] == ("count_by_predicted", 0, None, None)
    assert names[-1] == ("error_detection_by_sets_of_one", None, None, None)


def test_the_axes_listed_for_each_statistic_are_the_axes_it_has():
    statistics = statistics_of_tables(table_of_the_nine_images())
    assert list(statistics.keys()) == list(AXES_OF_EACH_STATISTIC.keys())
    size_of_axis = {"predicted": 3, "true": 3, "length": 4}
    for statistic, axes in AXES_OF_EACH_STATISTIC.items():
        assert np.shape(statistics[statistic]) == tuple(size_of_axis[axis] for axis in axes), statistic


def test_each_number_of_the_row_is_the_one_its_name_says():
    statistics = statistics_of_tables(table_of_the_nine_images())
    row = numbers_in_one_row(statistics)
    names = names_of_the_numbers(3)
    assert len(row) == len(names)
    number = dict(zip(names, row))
    assert number[("count_by_predicted", 2, None, None)] == 3
    assert number[("mean_length_of_nonempty_sets_by_predicted_and_true", 0, 2, None)] == 3    # image E
    assert number[("mean_length_of_nonempty_sets_by_predicted_and_true", 2, 0, None)] == 2    # image G
    assert number[("nonempty_sets_by_predicted", 1, None, None)] == 0                         # H's set is empty
    assert number[("count_by_predicted_and_length", 0, None, 3)] == 1                         # image E
    assert number[("share_of_true_by_predicted_and_length", 2, 1, 1)] == 0.5                  # I, of F and I
    assert number[("share_of_true_by_predicted_and_length", 0, 1, 2)] == 0.5                  # D, of C and D
    assert number[("accuracy_by_predicted_and_length", 0, None, 2)] == 0.5                    # C, of C and D
    assert number[("error_detection_by_length_of_nonempty_sets", None, None, None)] == pytest.approx(12.5 / 16)
    assert number[("error_detection_by_sets_of_one", None, None, None)] == pytest.approx(13.5 / 20)
    # and every number of every statistic, against the arrays themselves
    for (statistic, predicted, true, length), value in number.items():
        position = tuple(part for part in (predicted, true, length) if part is not None)
        expected = np.asarray(statistics[statistic])[position]
        assert (np.isnan(value) and np.isnan(expected)) or value == expected
