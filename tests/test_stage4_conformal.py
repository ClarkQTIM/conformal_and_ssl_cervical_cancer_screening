"""
Tests of the conformal procedure (stage4/conformal.py): the rank of the quantile, q_hat with and
without weights, the two readings of the paper's quantile formula, the thresholds of the two
versions, and the prediction sets.

The examples are small enough to follow by hand. Two tests at the end check a property instead:
that sets built by this code cover the true class as often as the theory says.
"""

import math
from fractions import Fraction

import numpy as np
import pytest

from stage4.conformal import (
    CLASS_CONDITIONAL,
    MARGINAL,
    conformal_quantile,
    prediction_sets,
    quantile_as_numpy_higher,
    rank_of_the_quantile,
    scores_of_every_class,
    scores_of_the_true_class,
    set_lengths,
    thresholds_of_every_class,
)


# --------------------------------------------------------------------------- scores

def test_the_score_of_a_class_is_one_minus_its_probability():
    scores = scores_of_every_class([[0.75, 0.25, 0.0], [0.5, 0.25, 0.25]])
    assert scores.tolist() == [[0.25, 0.75, 1.0], [0.5, 0.75, 0.75]]


def test_the_score_of_the_true_class_is_picked_by_the_label():
    scores = np.array([[0.25, 0.75, 1.0], [0.5, 0.75, 0.875]])
    assert scores_of_the_true_class(scores, [1, 2]).tolist() == [0.75, 0.875]


# --------------------------------------------------------------------------- the rank

def test_rank_on_the_examples_of_its_docstring():
    assert rank_of_the_quantile(9, 0.10) == 9          # ceil(0.9 x 10) = 9
    assert rank_of_the_quantile(19, 0.10) == 18        # ceil(0.9 x 20) = 18
    assert rank_of_the_quantile(20, 0.10) == 19        # ceil(0.9 x 21) = ceil(18.9) = 19
    assert rank_of_the_quantile(338, 0.10) == 306      # ceil(0.9 x 339) = ceil(305.1) = 306: the paper's calibration set
    assert rank_of_the_quantile(8, 0.10) == 9          # more than the 8 scores there are: q_hat will be infinite


def test_rank_equals_the_rank_computed_with_exact_fractions():
    """The rank is computed with floating-point numbers. Fractions have no rounding, so they say what it should be."""
    for alpha_text in ["0.10", "0.05", "0.20", "0.01", "0.18", "0.25"]:
        for number_of_scores in range(1, 5001):
            exact = math.ceil((1 - Fraction(alpha_text)) * (number_of_scores + 1))
            assert rank_of_the_quantile(number_of_scores, float(alpha_text)) == exact


def test_the_case_the_small_subtraction_is_there_for():
    # (1 - 0.18) x 150 is 123 exactly, but comes out a hair above it; without the guard the rank would be 124
    assert (1.0 - 0.18) * 150 > 123
    assert rank_of_the_quantile(149, 0.18) == 123


def test_with_alpha_one_tenth_the_small_subtraction_changes_nothing():
    for number_of_scores in range(1, 5001):
        assert rank_of_the_quantile(number_of_scores, 0.10) == math.ceil((1.0 - 0.10) * (number_of_scores + 1))


# --------------------------------------------------------------------------- q_hat

def test_q_hat_of_nine_scores_is_the_largest():
    nine_scores = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    assert conformal_quantile(nine_scores, 0.10) == 0.9                     # k = 9: the 9th smallest
    assert conformal_quantile(list(reversed(nine_scores)), 0.10) == 0.9     # the order of the scores does not matter


def test_q_hat_of_nineteen_scores_is_the_eighteenth_smallest():
    nineteen_scores = [number / 100 for number in range(1, 20)]            # 0.01, 0.02, ..., 0.19
    assert conformal_quantile(nineteen_scores, 0.10) == 0.18


def test_q_hat_is_infinite_with_too_few_scores():
    assert conformal_quantile([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], 0.10) == math.inf      # 8 scores, k = 9
    assert conformal_quantile([], 0.10) == math.inf


def test_a_weight_counts_a_score_that_many_times():
    # 0.1 three times, 0.2 not at all, 0.3 six times: nine scores, k = 9, the 9th smallest is 0.3
    assert conformal_quantile([0.1, 0.2, 0.3], 0.10, weights=[3, 0, 6]) == 0.3
    assert conformal_quantile([0.1] * 3 + [0.3] * 6, 0.10) == 0.3
    # 0.3 seventeen times and 0.5 twice: nineteen scores, k = 18, and the 18th smallest is the first 0.5
    assert conformal_quantile([0.5, 0.3], 0.10, weights=[2, 17]) == 0.5
    assert conformal_quantile([0.5, 0.3], 0.10, weights=[1, 18]) == 0.3     # now the 18th smallest is still a 0.3


def test_weights_of_one_change_nothing():
    scores = np.random.default_rng(0).random(57)
    assert conformal_quantile(scores, 0.10, weights=np.ones(57, dtype=np.int64)) == conformal_quantile(scores, 0.10)


def test_weights_that_are_all_zero_leave_no_score():
    assert conformal_quantile([0.1, 0.2], 0.10, weights=[0, 0]) == math.inf


# --------------------------------------------------------------------------- the two readings of the paper's formula

def test_numpy_higher_gives_the_next_score_up_from_nineteen_scores_on():
    for number_of_scores in [19, 20, 100, 338, 1000]:
        scores = np.arange(1, number_of_scores + 1) / 10000.0          # the j-th smallest score is j / 10000
        rank = rank_of_the_quantile(number_of_scores, 0.10)
        assert conformal_quantile(scores, 0.10) == rank / 10000.0
        assert quantile_as_numpy_higher(scores, 0.10) == (rank + 1) / 10000.0


def test_numpy_higher_gives_the_same_score_when_the_rank_is_the_number_of_scores():
    for number_of_scores in range(9, 19):                                # here k = n: there is no next score up
        scores = np.arange(1, number_of_scores + 1) / 10000.0
        assert rank_of_the_quantile(number_of_scores, 0.10) == number_of_scores
        assert quantile_as_numpy_higher(scores, 0.10) == conformal_quantile(scores, 0.10) == number_of_scores / 10000.0


def test_numpy_higher_is_infinite_with_too_few_scores():
    assert quantile_as_numpy_higher([0.1, 0.2, 0.3], 0.10) == math.inf


# --------------------------------------------------------------------------- thresholds of the two versions

def made_up_calibration():
    """27 calibration images, 9 of each class, with these scores of their true class:

        class 0:  0.1, 0.2, ..., 0.9          9th smallest: 0.9
        class 1:  0.05, 0.10, ..., 0.45       9th smallest: 0.45
        class 2:  0.01, 0.02, ..., 0.09       9th smallest: 0.09

    All 27 together: k = ceil(0.9 x 28) = ceil(25.2) = 26. The two largest are 0.9 and 0.8, so the 26th smallest is 0.8.
    """
    scores = [number / 10 for number in range(1, 10)] + [number / 20 for number in range(1, 10)] + [number / 100 for number in range(1, 10)]
    labels = [0] * 9 + [1] * 9 + [2] * 9
    return np.array(scores), np.array(labels)


def test_marginal_version_holds_every_class_to_the_same_q_hat():
    scores, labels = made_up_calibration()
    assert thresholds_of_every_class(scores, labels, 0.10, MARGINAL, 3) == [0.8, 0.8, 0.8]


def test_class_conditional_version_has_one_q_hat_for_each_class():
    scores, labels = made_up_calibration()
    assert thresholds_of_every_class(scores, labels, 0.10, CLASS_CONDITIONAL, 3) == [0.9, 0.45, 0.09]


def test_a_class_with_too_few_calibration_images_gets_an_infinite_threshold():
    scores, labels = made_up_calibration()
    without_one_image_of_class_2 = np.arange(27) != 26
    thresholds = thresholds_of_every_class(
        scores[without_one_image_of_class_2], labels[without_one_image_of_class_2], 0.10, CLASS_CONDITIONAL, 3)
    assert thresholds == [0.9, 0.45, math.inf]


def test_thresholds_take_weights():
    scores, labels = made_up_calibration()
    # Every image of class 2 counted twice: 18 scores, k = ceil(0.9 x 19) = 18, the 18th smallest is still 0.09.
    # Class 0 with its largest score left out (weight 0): 8 scores, fewer than k = 9: infinite.
    weights = np.ones(27, dtype=np.int64)
    weights[labels == 2] = 2
    weights[8] = 0
    assert thresholds_of_every_class(scores, labels, 0.10, CLASS_CONDITIONAL, 3, weights=weights) == [math.inf, 0.45, 0.09]


def test_an_unknown_version_is_refused():
    scores, labels = made_up_calibration()
    with pytest.raises(ValueError, match="conformal version"):
        thresholds_of_every_class(scores, labels, 0.10, "something_else", 3)


# --------------------------------------------------------------------------- prediction sets

def test_sets_on_the_examples_of_the_docstring():
    scores = scores_of_every_class([[0.7, 0.2, 0.1]])                        # scores 0.3, 0.8, 0.9
    assert prediction_sets(scores, [0.75, 0.75, 0.75]).tolist() == [[True, False, False]]
    assert prediction_sets(scores, [0.85, 0.85, 0.85]).tolist() == [[True, True, False]]
    assert prediction_sets(scores, [0.2, 0.2, 0.2]).tolist() == [[False, False, False]]       # the empty set


def test_a_score_equal_to_the_threshold_is_in_the_set():
    scores = scores_of_every_class([[0.75, 0.25, 0.0]])                      # scores 0.25, 0.75, 1.0, all exact
    assert prediction_sets(scores, [0.25, 0.25, 0.25]).tolist() == [[True, False, False]]
    assert prediction_sets(scores, [0.75, 0.75, 0.75]).tolist() == [[True, True, False]]


def test_an_infinite_threshold_puts_the_class_in_every_set():
    scores = scores_of_every_class([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    assert prediction_sets(scores, [math.inf, 0.5, 0.5]).tolist() == [[True, False, False], [True, False, True]]


def test_each_class_is_held_to_its_own_threshold():
    # thresholds 0.9, 0.45, 0.09: class 0 is in the set if its probability is at least 0.1,
    # class 1 if at least 0.55, class 2 if at least 0.91
    probabilities = [
        [0.80, 0.15, 0.05],       # {0}
        [0.30, 0.30, 0.40],       # {0}: the most probable class, 2, is NOT in its own set
        [0.05, 0.60, 0.35],       # {1}
        [0.04, 0.03, 0.93],       # {2}
        [0.05, 0.50, 0.45],       # empty
    ]
    sets = prediction_sets(scores_of_every_class(probabilities), [0.9, 0.45, 0.09])
    assert sets.tolist() == [
        [True, False, False], [True, False, False], [False, True, False], [False, False, True], [False, False, False]]
    assert set_lengths(sets).tolist() == [1, 1, 1, 1, 0]


def test_set_lengths_count_the_classes():
    assert set_lengths([[True, True, True], [False, False, False], [False, True, False]]).tolist() == [3, 0, 1]


# --------------------------------------------------------------------------- a property: coverage

def made_up_probabilities(number_of_images, random_generator):
    """A made-up classifier that is right more often than not, with labels in unequal shares."""
    labels = random_generator.choice(3, size=number_of_images, p=[0.6, 0.25, 0.15])
    logits = random_generator.normal(size=(number_of_images, 3)) + 1.5 * np.eye(3)[labels]
    probabilities = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    return probabilities, labels


def test_marginal_sets_cover_the_true_class_as_often_as_the_theory_says():
    """With n calibration images drawn at random from a pool, the chance that a further image's set
    holds its true class is exactly k / (n + 1) for the k-th smallest score, and (k + 1) / (n + 1)
    for the next score up. Averaged over 400 random splits of 2,000 made-up images, the share of
    covered evaluation images must come close to that. n = 400: k = 361, so 361 / 401 = 0.9002
    and 362 / 401 = 0.9027. (An average over 400 splits is not exact: it may fall a little to
    either side, also below 0.90.)
    """
    random_generator = np.random.default_rng(20261118)
    probabilities, labels = made_up_probabilities(2000, random_generator)
    scores = scores_of_every_class(probabilities)
    true_class_scores = scores_of_the_true_class(scores, labels)
    covered_kth, covered_higher = [], []
    for _ in range(400):
        order = random_generator.permutation(2000)
        calibration, evaluation = order[:400], order[400:]
        q_hat = conformal_quantile(true_class_scores[calibration], 0.10)
        q_hat_higher = quantile_as_numpy_higher(true_class_scores[calibration], 0.10)
        covered_kth.append(np.mean(true_class_scores[evaluation] <= q_hat))
        covered_higher.append(np.mean(true_class_scores[evaluation] <= q_hat_higher))
    assert np.mean(covered_kth) == pytest.approx(361 / 401, abs=0.003)
    assert np.mean(covered_higher) == pytest.approx(362 / 401, abs=0.003)
    # The two readings differ by one calibration score, which is 1 / 401 of coverage. Both were
    # computed on the same splits, so their difference is known far more closely than either.
    assert np.mean(covered_higher) - np.mean(covered_kth) == pytest.approx(1 / 401, abs=0.0005)


def test_class_conditional_sets_cover_each_true_class_as_often_as_the_theory_says():
    """The same property within each true class: for a class with n_c calibration images the chance is k_c / (n_c + 1).

    The split takes exactly 240, 100 and 60 calibration images of the three classes:
    k = 217, 91 and 55, so the chances are 217/241 = 0.9004, 91/101 = 0.9010 and 55/61 = 0.9016.
    """
    random_generator = np.random.default_rng(20261119)
    probabilities, labels = made_up_probabilities(2000, random_generator)
    scores = scores_of_every_class(probabilities)
    true_class_scores = scores_of_the_true_class(scores, labels)
    calibration_images_of_class = {0: 240, 1: 100, 2: 60}
    covered = {0: [], 1: [], 2: []}
    for _ in range(400):
        is_calibration = np.zeros(2000, dtype=bool)
        for class_number, number in calibration_images_of_class.items():
            of_this_class = np.flatnonzero(labels == class_number)
            is_calibration[random_generator.choice(of_this_class, size=number, replace=False)] = True
        thresholds = thresholds_of_every_class(
            true_class_scores[is_calibration], labels[is_calibration], 0.10, CLASS_CONDITIONAL, 3)
        sets = prediction_sets(scores[~is_calibration], thresholds)
        evaluation_labels = labels[~is_calibration]
        true_class_is_in_the_set = sets[np.arange(len(evaluation_labels)), evaluation_labels]
        for class_number in range(3):
            covered[class_number].append(true_class_is_in_the_set[evaluation_labels == class_number].mean())
    assert np.mean(covered[0]) == pytest.approx(217 / 241, abs=0.004)
    assert np.mean(covered[1]) == pytest.approx(91 / 101, abs=0.006)
    assert np.mean(covered[2]) == pytest.approx(55 / 61, abs=0.008)
