"""
Intervals and tests that respect women: resampling women, percentile intervals, p-values, Holm.
Also the AUC of experiment E1, computed with weights so that it can be resampled the same way.

Why this file exists
--------------------
The paper tested with DeLong's test and with t-tests, which treat every image as independent. A
woman has about 1.8 images in `test2`, and under a resampling of women the paper's Table 1 claim
did not survive (handoff A2). The reviewers asked for methods that account for repeated images
per patient and for multiple comparisons, with effect sizes and intervals (their item 8).

The method (analysis plan, section 9.5)
---------------------------------------
  * Draw as many women as `test2` has, with replacement, many times. In a draw, a woman drawn
    twice counts twice, with all her images: every image gets its woman's whole-number weight.
  * Repeat the whole computation for each draw (in the conformal experiments that includes the
    calibration quantile in every split).
  * A number's 95 % interval: the 2.5th and 97.5th percentiles of its values over the draws.
  * A comparison is a difference between two numbers. Its two-sided p-value: twice the smaller
    of (draws with a difference at or below zero) and (draws with a difference at or above
    zero), each with one added, divided by the number of draws plus one. The added one keeps a
    p-value from ever being exactly zero.
  * Within a family of comparisons, the p-values are corrected by Holm's method.
"""

import numpy as np


def draw_weights_of_women(number_of_women, random_generator):
    """One draw: how many times each woman is drawn when `number_of_women` women are drawn with replacement.

    The weights are whole numbers that add up to the number of women; most women get 0, 1 or 2.
    """
    equal_chances = np.full(number_of_women, 1.0 / number_of_women)
    return random_generator.multinomial(number_of_women, equal_chances)


def percentile_interval(values_of_the_draws):
    """The 2.5th and 97.5th percentiles of a number's values over the draws, as (low, high).

    Draws in which the number does not exist are left out. With no draw left the interval is (nan, nan).
    """
    values = np.asarray(values_of_the_draws, dtype=np.float64)
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return float("nan"), float("nan")
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def two_sided_p_value(differences_of_the_draws):
    """The p-value of a difference, from its values over the draws.

    Example with 9 draws, of which 1 has a difference at or below zero and 8 at or above:
    twice (1 + 1) / (9 + 1) = 0.4. A difference that is on one side of zero in every one of
    9,999 draws gives twice 1 / 10,000 = 0.0002. The result is never above 1.
    """
    differences = np.asarray(differences_of_the_draws, dtype=np.float64)
    differences = differences[~np.isnan(differences)]
    if len(differences) == 0:
        return float("nan")
    at_or_below_zero = int((differences <= 0).sum())
    at_or_above_zero = int((differences >= 0).sum())
    p_value = 2.0 * (min(at_or_below_zero, at_or_above_zero) + 1) / (len(differences) + 1)
    return min(1.0, p_value)


def holm_adjusted(p_values):
    """Holm's correction for a family of p-values. Returns the corrected values in the given order.

    The smallest p-value is multiplied by the size of the family, the second smallest by one
    less, and so on; a corrected value is never smaller than the one before it, and never above 1.
    Example: 0.01, 0.04, 0.03 -> 0.03, 0.06, 0.06
      (sorted: 0.01 x 3 = 0.03; 0.03 x 2 = 0.06; 0.04 x 1 = 0.04, raised to 0.06).
    A comparison that could not be computed ("not a number") is not part of the family.
    """
    p_values = np.asarray(p_values, dtype=np.float64)
    adjusted = np.full(len(p_values), np.nan)
    positions = [position for position in range(len(p_values)) if not np.isnan(p_values[position])]
    positions_by_size = sorted(positions, key=lambda position: p_values[position])
    family_size = len(positions_by_size)
    largest_so_far = 0.0
    for rank, position in enumerate(positions_by_size):
        corrected = min(1.0, p_values[position] * (family_size - rank))
        largest_so_far = max(largest_so_far, corrected)
        adjusted[position] = largest_so_far
    return adjusted


# --------------------------------------------------------------------------- the AUC of experiment E1

def groups_of_equal_scores(scores):
    """Number the images by the size of their score, equal scores sharing a number: 0 for the lowest score.

    Returns (the group of each image, the number of groups). It is computed once per model and
    class; the weights change from draw to draw, the scores do not.
    """
    _values, group_of_each_image = np.unique(np.asarray(scores, dtype=np.float64), return_inverse=True)
    return group_of_each_image, int(group_of_each_image.max()) + 1


def weighted_auc(group_of_each_image, number_of_groups, is_positive, weights):
    """The area under the ROC curve of a score for telling positives from negatives, with weights.

    It is the chance that a positive image has a higher score than a negative one, ties counting
    half, when an image counts as many times as its weight.
    Example, all weights 1: positives score 0.9 and 0.4; negatives score 0.5, 0.3 and 0.4.
      0.9 beats all three negatives (3). 0.4 beats 0.3 (1), ties 0.4 (0.5), loses to 0.5 (0).
      4.5 of 6 pairs: AUC = 0.75.
    Returns "not a number" if there is no positive or no negative.
    """
    weights = np.asarray(weights, dtype=np.float64)
    is_positive = np.asarray(is_positive, dtype=bool)
    positives_by_group = np.bincount(group_of_each_image, weights=weights * is_positive, minlength=number_of_groups)
    negatives_by_group = np.bincount(group_of_each_image, weights=weights * ~is_positive, minlength=number_of_groups)
    negatives_with_a_lower_score = np.cumsum(negatives_by_group) - negatives_by_group
    pairs_won = (positives_by_group * (negatives_with_a_lower_score + 0.5 * negatives_by_group)).sum()
    pairs_in_all = positives_by_group.sum() * negatives_by_group.sum()
    if pairs_in_all == 0:
        return float("nan")
    return float(pairs_won / pairs_in_all)
