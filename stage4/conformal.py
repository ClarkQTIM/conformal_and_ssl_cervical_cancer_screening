"""
Conformal prediction sets by the Least Ambiguous Classifier (LAC), as in the paper, and a
class-conditional version of it.

Why this file exists
--------------------
It is the conformal procedure of the paper's section 3.4, written once, in small functions that
can be checked by hand. The handoff asks that the old analysis code not be carried over (A4).

The procedure (analysis plan, section 9.3)
------------------------------------------
    score of an image for a class     1 - the probability the network gives that class
    calibration                       take the score of the TRUE class of every calibration image;
                                      q_hat is the k-th smallest of these n scores, where
                                      k = ceil((1 - alpha) * (n + 1))
    prediction set of a new image     every class whose score is at most q_hat
                                      (the same as: whose probability is at least 1 - q_hat)
    set length                        the number of classes in the set: 0, 1, 2 or 3

The paper writes the calibration step as "the quantile of the scores at the level
ceil((1 - alpha)(n + 1)) / n". There are two common ways to turn that into a number:

  * the k-th smallest score, with k as above. That is the smallest score at which the share of
    calibration scores at or below it reaches the level, and it is the value the guarantee of
    conformal prediction is proved for. THIS FILE USES IT.
  * `numpy.quantile(scores, level, method="higher")`, the call in the tutorial the paper cites.
    For most n it returns the NEXT score up, the (k+1)-th smallest, so its sets are a little
    larger. `quantile_as_numpy_higher` below gives it, for the comparison with the 2024 code.

Which of the two the 2024 analysis used is checked in the legacy run (analysis plan, section 9.9).

If k is larger than n (with alpha = 0.10: fewer than 9 calibration scores) no score is large
enough, q_hat is infinite and every class is in every set.

An empty set is possible: when even the most probable class has a score above q_hat. Its length
is 0. What the analysis does with empty sets is decided in `stage4/count_table.py`: they are
counted and set aside (Chris, 2026-11-18).

The class-conditional version
-----------------------------
One q_hat for each class, from the calibration images whose true class it is, by the same rule;
a class is in an image's set if its score is at most THAT class's q_hat. It aims at 1 - alpha
coverage within each true class, where the paper's version aims at it overall.

Resampling women
----------------
When women are resampled (stage4/resampling.py), a woman drawn twice brings her images twice.
`conformal_quantile` therefore takes a whole-number weight for each score: a score with weight 2
counts as two scores, and a score with weight 0 as none.
"""

import math

import numpy as np

MARGINAL = "marginal"                      # the paper's version: one q_hat
CLASS_CONDITIONAL = "class_conditional"    # one q_hat for each true class
KNOWN_VERSIONS = [MARGINAL, CLASS_CONDITIONAL]


def scores_of_every_class(probabilities):
    """The LAC score of every image for every class: 1 - probability. Shape: images x classes."""
    return 1.0 - np.asarray(probabilities, dtype=np.float64)


def scores_of_the_true_class(scores, labels):
    """For each image, the score of its true class."""
    labels = np.asarray(labels)
    return scores[np.arange(len(labels)), labels]


def rank_of_the_quantile(number_of_scores, alpha):
    """k = ceil((1 - alpha) * (n + 1)): q_hat is the k-th smallest calibration score.

    Examples with alpha = 0.10:  n = 9 -> k = 9;  n = 19 -> k = 18;  n = 20 -> k = 19;  n = 338 -> k = 306.

    The small subtraction guards against a product that should be a whole number coming out a hair
    above it, which would make the rank one too large: with alpha = 0.18 and n = 149 the product
    (1 - 0.18) * 150 is 123 and comes out as 123.00000000000001. With alpha = 0.10 this does not
    happen for any n up to 5,000, so there the subtraction changes nothing; both are tested against
    exact fractions.
    """
    return math.ceil((1.0 - alpha) * (number_of_scores + 1) - 1e-9)


def conformal_quantile(calibration_scores, alpha, weights=None):
    """q_hat: the k-th smallest calibration score, or infinity if there are fewer than k scores.

    `weights`, if given, are whole numbers: how many times each score counts.
    Example: scores 0.1, 0.2, ..., 0.9 (nine of them), alpha = 0.10 -> k = 9 -> q_hat = 0.9.
    """
    scores = np.asarray(calibration_scores, dtype=np.float64)
    if weights is not None:
        scores = np.repeat(scores, np.asarray(weights, dtype=np.int64))
    number_of_scores = len(scores)
    if number_of_scores == 0:
        return math.inf
    rank = rank_of_the_quantile(number_of_scores, alpha)
    if rank > number_of_scores:
        return math.inf
    return float(np.sort(scores)[rank - 1])


def quantile_as_numpy_higher(calibration_scores, alpha):
    """The other reading of the paper's formula: numpy's quantile at the level k / n, method "higher".

    Not used by the redo's experiments. It exists so that the two readings can be compared and
    the 2024 numbers reproduced if the 2024 code used this one.
    """
    scores = np.asarray(calibration_scores, dtype=np.float64)
    level = rank_of_the_quantile(len(scores), alpha) / len(scores)
    if level > 1.0:
        return math.inf
    return float(np.quantile(scores, level, method="higher"))


def thresholds_of_every_class(calibration_scores_of_true_class, calibration_labels, alpha, version, number_of_classes,
                              weights=None):
    """The q_hat each class is held to: the same one for every class (marginal), or one per class.

    Returns a list with one value per class.
    """
    scores = np.asarray(calibration_scores_of_true_class, dtype=np.float64)
    labels = np.asarray(calibration_labels)
    if version == MARGINAL:
        q_hat = conformal_quantile(scores, alpha, weights)
        return [q_hat] * number_of_classes
    if version == CLASS_CONDITIONAL:
        thresholds = []
        for class_number in range(number_of_classes):
            of_this_class = labels == class_number
            weights_of_this_class = None if weights is None else np.asarray(weights)[of_this_class]
            thresholds.append(conformal_quantile(scores[of_this_class], alpha, weights_of_this_class))
        return thresholds
    raise ValueError(f"the conformal version must be one of {KNOWN_VERSIONS}, not {version!r}")


def prediction_sets(scores, thresholds):
    """Which classes are in each image's set: True where the class's score is at most its threshold.

    `scores` has one row per image and one column per class; `thresholds` has one value per class.
    Example with thresholds 0.75 for every class: probabilities 0.7, 0.2, 0.1 give scores 0.3, 0.8, 0.9
    and the set {class 0}; with thresholds 0.85 the set is {class 0, class 1}; with thresholds 0.2 it is empty.
    """
    return np.asarray(scores) <= np.asarray(thresholds, dtype=np.float64)[np.newaxis, :]


def set_lengths(sets):
    """The number of classes in each image's set."""
    return np.asarray(sets).sum(axis=1)
