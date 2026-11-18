"""
Tests of the resampling tools (stage4/resampling.py): the weights of a draw of women, the
percentile interval, the p-value, Holm's correction and the AUC with weights.
"""

import math

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from stage4.resampling import (
    draw_weights_of_women,
    groups_of_equal_scores,
    holm_adjusted,
    percentile_interval,
    two_sided_p_value,
    weighted_auc,
)
from stage4.splits import PURPOSE_RESAMPLING_OF_WOMEN, random_numbers_for

NOT_A_NUMBER = float("nan")


# --------------------------------------------------------------------------- one draw of women

def test_a_draw_gives_every_woman_a_whole_number_and_they_add_up_to_the_number_of_women():
    weights = draw_weights_of_women(938, random_numbers_for(0, PURPOSE_RESAMPLING_OF_WOMEN, 0))
    assert weights.shape == (938,)
    assert weights.dtype.kind == "i"
    assert weights.min() >= 0
    assert weights.sum() == 938


def test_the_same_draw_number_gives_the_same_weights_and_another_number_other_weights():
    first = draw_weights_of_women(938, random_numbers_for(0, PURPOSE_RESAMPLING_OF_WOMEN, 7))
    again = draw_weights_of_women(938, random_numbers_for(0, PURPOSE_RESAMPLING_OF_WOMEN, 7))
    other = draw_weights_of_women(938, random_numbers_for(0, PURPOSE_RESAMPLING_OF_WOMEN, 8))
    assert np.array_equal(first, again)
    assert not np.array_equal(first, other)


def test_about_37_percent_of_the_women_are_left_out_of_a_draw():
    """Drawing n of n with replacement leaves a woman out with chance (1 - 1/n)^n, about 0.368."""
    left_out = [
        np.mean(draw_weights_of_women(938, random_numbers_for(0, PURPOSE_RESAMPLING_OF_WOMEN, draw)) == 0)
        for draw in range(200)
    ]
    assert np.mean(left_out) == pytest.approx((1 - 1 / 938) ** 938, abs=0.005)


# --------------------------------------------------------------------------- interval

def test_percentile_interval_of_the_numbers_1_to_101():
    # 101 values in order: the 2.5th percentile lies halfway between the 3rd and 4th value, the 97.5th between the 98th and 99th
    assert percentile_interval(np.arange(1, 102)) == (3.5, 98.5)
    assert percentile_interval(np.arange(101, 0, -1)) == (3.5, 98.5)             # the order does not matter


def test_percentile_interval_leaves_out_draws_in_which_the_number_does_not_exist():
    values = list(np.arange(1.0, 102.0)) + [NOT_A_NUMBER] * 7
    assert percentile_interval(values) == (3.5, 98.5)
    low, high = percentile_interval([NOT_A_NUMBER, NOT_A_NUMBER])
    assert math.isnan(low) and math.isnan(high)


# --------------------------------------------------------------------------- p-value

def test_p_value_on_the_examples_of_its_docstring():
    one_below_eight_above = [-0.1] + [0.2] * 8
    assert two_sided_p_value(one_below_eight_above) == pytest.approx(0.4)          # twice (1 + 1) / (9 + 1)
    assert two_sided_p_value([0.3] * 9999) == pytest.approx(0.0002)                # twice (0 + 1) / (9999 + 1)
    assert two_sided_p_value([-0.3] * 9999) == pytest.approx(0.0002)               # the other side: the same


def test_p_value_is_never_above_one_and_a_zero_counts_on_both_sides():
    assert two_sided_p_value([-1.0, 1.0, -2.0, 2.0]) == 1.0                        # twice (2 + 1) / 5 = 1.2, held at 1
    assert two_sided_p_value([0.0, 0.0, 0.0]) == 1.0
    # nine draws: 0 once, the rest above. At or below zero: 1. At or above: 9. Twice (1 + 1) / 10.
    assert two_sided_p_value([0.0] + [0.5] * 8) == pytest.approx(0.4)


def test_p_value_leaves_out_draws_in_which_the_difference_does_not_exist():
    assert two_sided_p_value([-0.1] + [0.2] * 8 + [NOT_A_NUMBER] * 5) == pytest.approx(0.4)
    assert math.isnan(two_sided_p_value([NOT_A_NUMBER]))


def test_p_value_is_small_when_zero_is_far_from_the_draws_and_large_when_it_is_in_their_middle():
    random_generator = np.random.default_rng(3)
    far_from_zero = random_generator.normal(loc=5.0, scale=1.0, size=9999)
    around_zero = random_generator.normal(loc=0.0, scale=1.0, size=9999)
    assert two_sided_p_value(far_from_zero) == pytest.approx(0.0002)
    assert two_sided_p_value(around_zero) > 0.9


# --------------------------------------------------------------------------- Holm

def test_holm_on_the_example_of_its_docstring():
    # sorted: 0.01 x 3 = 0.03; 0.03 x 2 = 0.06; 0.04 x 1 = 0.04, raised to 0.06
    assert holm_adjusted([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_holm_never_goes_above_one_and_leaves_a_single_p_value_as_it_is():
    assert holm_adjusted([0.5, 0.6, 0.9]) == pytest.approx([1.0, 1.0, 1.0])       # 1.5, 1.2 and 0.9, held at 1 and never falling
    assert holm_adjusted([0.03]) == pytest.approx([0.03])
    assert len(holm_adjusted([])) == 0


def test_holm_with_equal_p_values():
    # 0.02 x 3 = 0.06 and 0.02 x 2 = 0.04, raised to 0.06; 0.5 x 1 = 0.5
    assert holm_adjusted([0.02, 0.5, 0.02]) == pytest.approx([0.06, 0.5, 0.06])


def test_a_comparison_that_could_not_be_computed_is_not_part_of_the_family():
    adjusted = holm_adjusted([0.01, NOT_A_NUMBER, 0.04, 0.03])
    assert adjusted[[0, 2, 3]] == pytest.approx([0.03, 0.06, 0.06])               # a family of three, as above
    assert math.isnan(adjusted[1])


def holm_by_its_definition(p_values):
    """Holm's correction written out a second time, straight from its definition: the corrected value of the
    i-th smallest p-value is the largest of (m - j) x (the j-th smallest), for j up to i (counting from 0), held at 1."""
    family_size = len(p_values)
    in_order = sorted(range(family_size), key=lambda position: p_values[position])
    corrected = [0.0] * family_size
    for rank, position in enumerate(in_order):
        corrected[position] = max(min(1.0, (family_size - earlier) * p_values[in_order[earlier]]) for earlier in range(rank + 1))
    return corrected


def test_holm_equals_its_definition_written_out_again_on_many_made_up_families():
    random_generator = np.random.default_rng(0)
    for _ in range(500):
        family_size = int(random_generator.integers(1, 30))
        p_values = np.round(random_generator.random(family_size) ** 3, 3)          # many small ones, and some equal
        assert holm_adjusted(p_values) == pytest.approx(holm_by_its_definition(list(p_values)), abs=1e-15)


def test_holm_is_never_below_the_p_value_and_never_above_bonferroni():
    p_values = np.random.default_rng(11).random(24) * 0.2
    adjusted = holm_adjusted(p_values)
    assert (adjusted >= p_values).all()
    assert (adjusted <= np.minimum(1.0, p_values * 24) + 1e-15).all()
    assert adjusted[np.argmin(p_values)] == pytest.approx(min(1.0, p_values.min() * 24))


# --------------------------------------------------------------------------- AUC with weights

def auc(scores, is_positive, weights):
    group_of_each_image, number_of_groups = groups_of_equal_scores(scores)
    return weighted_auc(group_of_each_image, number_of_groups, is_positive, weights)


def test_groups_of_equal_scores():
    group_of_each_image, number_of_groups = groups_of_equal_scores([0.9, 0.4, 0.5, 0.3, 0.4])
    assert group_of_each_image.tolist() == [3, 1, 2, 0, 1]
    assert number_of_groups == 4


def test_auc_on_the_example_of_its_docstring():
    scores = [0.9, 0.4, 0.5, 0.3, 0.4]
    is_positive = [True, True, False, False, False]
    assert auc(scores, is_positive, np.ones(5)) == pytest.approx(0.75)             # 4.5 of 6 pairs


def test_auc_is_one_zero_and_a_half_in_the_three_plain_cases():
    assert auc([0.9, 0.8, 0.2, 0.1], [True, True, False, False], np.ones(4)) == 1.0
    assert auc([0.1, 0.2, 0.8, 0.9], [True, True, False, False], np.ones(4)) == 0.0
    assert auc([0.5, 0.5, 0.5, 0.5], [True, True, False, False], np.ones(4)) == 0.5


def test_auc_does_not_exist_without_a_positive_or_without_a_negative():
    assert math.isnan(auc([0.9, 0.8], [True, True], np.ones(2)))
    assert math.isnan(auc([0.9, 0.8], [False, False], np.ones(2)))
    assert math.isnan(auc([0.9, 0.8, 0.1], [True, False, False], [0, 1, 1]))       # the only positive has weight 0


def test_a_weight_of_two_is_the_image_listed_twice():
    scores = [0.9, 0.4, 0.5, 0.3, 0.4]
    is_positive = [True, True, False, False, False]
    with_a_weight = auc(scores, is_positive, [1, 2, 1, 1, 1])                      # the second image twice
    listed_twice = auc(scores + [0.4], is_positive + [True], np.ones(6))
    assert with_a_weight == pytest.approx(listed_twice)
    # by hand: positives 0.9, 0.4, 0.4 against negatives 0.5, 0.3, 0.4: 3 + 1.5 + 1.5 = 6 of 9 pairs
    assert with_a_weight == pytest.approx(6 / 9)


def test_auc_equals_scikit_learn_with_and_without_weights():
    random_generator = np.random.default_rng(2)
    number_of_images = 500
    is_positive = random_generator.random(number_of_images) < 0.3
    scores = np.round(random_generator.normal(size=number_of_images) + 0.8 * is_positive, 1)      # rounded: many equal scores
    assert len(np.unique(scores)) < 100
    weights = random_generator.integers(0, 4, number_of_images)
    assert auc(scores, is_positive, np.ones(number_of_images)) == pytest.approx(roc_auc_score(is_positive, scores), abs=1e-12)
    assert auc(scores, is_positive, weights) == pytest.approx(
        roc_auc_score(is_positive, scores, sample_weight=weights), abs=1e-12)
