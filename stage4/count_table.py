"""
One table of counts per split, and everything the conformal experiments report, read off it.

Why this file exists
--------------------
Every number of the paper's conformal experiments (E2 to E6, analysis plan section 9.6) and of
the test of its central claim (section 9.7) is a count, a share or a mean of set lengths within
groups of evaluation images, and the groups are made of three things only:

    the predicted class, the true class, and the set length.

So for each split one table is counted,

    table[p, t, l] = how many evaluation images were predicted as class p, are truly class t,
                     and have a prediction set of length l,

and every statistic is computed from that table by a few lines that can be followed by hand.
The table for three classes has 3 x 3 x 4 = 36 cells (set lengths 0, 1, 2, 3).

When women are resampled, an image counts as many times as its woman was drawn, so the "counts"
are sums of whole-number weights.

A statistic that does not exist in a split (the mean set length of a group with no image, for
example) is "not a number" in that split, is left out of the average over the splits, and the
number of splits in which it existed is reported (analysis plan, section 9.4).
"""

import warnings

import numpy as np

from stage4.conformal import prediction_sets, scores_of_the_true_class, set_lengths, thresholds_of_every_class


def count_table(predicted, labels, lengths, weights, number_of_classes):
    """Count the images of one split's evaluation part by predicted class, true class and set length.

    Returns an array of shape classes x classes x (classes + 1): table[p, t, l].
    Example with two images, both predicted 0, truly 0, with set lengths 1 and 2, and weights 1 and 3:
    table[0, 0, 1] = 1 and table[0, 0, 2] = 3; every other cell is 0.
    """
    predicted = np.asarray(predicted, dtype=np.int64)
    labels = np.asarray(labels, dtype=np.int64)
    lengths = np.asarray(lengths, dtype=np.int64)
    number_of_lengths = number_of_classes + 1
    cell_of_each_image = (predicted * number_of_classes + labels) * number_of_lengths + lengths
    counts = np.bincount(cell_of_each_image, weights=weights, minlength=number_of_classes * number_of_classes * number_of_lengths)
    return counts.reshape(number_of_classes, number_of_classes, number_of_lengths).astype(np.float64)


def tables_of_every_split(scores, labels, predicted, calibration_images_of_each_split, evaluation_images_of_each_split,
                          image_weights, alpha, version, number_of_classes):
    """For one model: calibrate and build the prediction sets in every split, and count each split's table.

    scores: images x classes, the LAC scores (1 - probability).
    calibration_images_of_each_split, evaluation_images_of_each_split: for each split, the positions of its images.
    image_weights: how many times each image counts (all ones, unless women are being resampled).
    Returns (tables, thresholds):
      tables      shape splits x classes x classes x (classes + 1)
      thresholds  shape splits x classes: the q_hat each class was held to in each split
    """
    true_class_scores = scores_of_the_true_class(scores, labels)
    number_of_splits = len(calibration_images_of_each_split)
    tables = np.zeros((number_of_splits, number_of_classes, number_of_classes, number_of_classes + 1))
    thresholds = np.zeros((number_of_splits, number_of_classes))
    for split_number in range(number_of_splits):
        calibration = calibration_images_of_each_split[split_number]
        evaluation = evaluation_images_of_each_split[split_number]
        thresholds[split_number] = thresholds_of_every_class(
            true_class_scores[calibration], labels[calibration], alpha, version, number_of_classes,
            weights=image_weights[calibration])
        lengths = set_lengths(prediction_sets(scores[evaluation], thresholds[split_number]))
        tables[split_number] = count_table(
            predicted[evaluation], labels[evaluation], lengths, image_weights[evaluation], number_of_classes)
    return tables, thresholds


def divide_where_possible(numerator, denominator):
    """numerator / denominator, and "not a number" where the denominator is zero."""
    numerator = np.asarray(numerator, dtype=np.float64)
    denominator = np.asarray(denominator, dtype=np.float64)
    result = np.full(np.broadcast(numerator, denominator).shape, np.nan)
    np.divide(numerator, denominator, out=result, where=denominator > 0)
    return result


def statistics_of_tables(tables):
    """Everything the experiments report, for each table. `tables` may have any number of leading axes.

    With p a predicted class, t a true class and l a set length, the result holds:

      count_by_predicted[p]                    images predicted p                                   (E2, E6)
      mean_length_by_predicted[p]              their mean set length                                (E2, E6)
      count_by_predicted_and_true[p, t]        images predicted p that are truly t                  (E3, E4)
      mean_length_by_predicted_and_true[p, t]  their mean set length                                (E3, E4)
      count_by_predicted_and_length[p, l]      images predicted p with a set of length l            (E5)
      share_of_true_by_predicted_and_length[p, t, l]   of those, the share that is truly t          (E5)
      accuracy_by_predicted_and_length[p, l]   of those, the share that is truly p                  (E5)
      share_of_sets_of_one                     share of all images whose set has exactly one class  (section 9.7)
      accuracy_among_sets_of_one               of those, the share predicted correctly              (section 9.7)
      share_of_wrong_without_a_set_of_one      of the wrongly predicted images, the share whose set is NOT
                                               exactly one class (it is empty, or has two or three) (section 9.7)
      share_of_right_with_a_set_of_one         of the correctly predicted images, the share whose set is
                                               exactly one class                                    (section 9.7)
      error_detection_by_sets_of_one           the mean of the two shares above                     (section 9.7)
      error_detection_by_set_length            the chance that a wrongly predicted image has a longer set than a
                                               correctly predicted one, ties counting half          (section 9.7)

    The two "error detection" numbers answer one question, whether the prediction set tells wrong
    predictions from right ones, and both are 0.5 when it tells nothing and 1 when it tells everything.

      * By set length: a longer set is read as "less sure". This fails when there are empty sets.
        With LAC an image gets an empty set when no class is probable enough, so an empty set is
        the mark of an UNSURE image, yet it is the shortest set there is (length 0).
      * By sets of one: a set of exactly one class is read as a decisive answer and every other
        set, the empty one included, as "not decisive". This reading does not depend on whether
        empty sets occur. The number is the same kind of chance as the first: the chance that a
        wrongly predicted image is "not decisive" while a correctly predicted one is decisive,
        ties counting half; for a yes-or-no mark that chance is the mean of the two shares.
    """
    tables = np.asarray(tables, dtype=np.float64)
    number_of_classes = tables.shape[-3]
    every_length = np.arange(number_of_classes + 1)

    count_by_predicted_and_true = tables.sum(axis=-1)
    summed_lengths_by_predicted_and_true = (tables * every_length).sum(axis=-1)
    count_by_predicted = count_by_predicted_and_true.sum(axis=-1)
    summed_lengths_by_predicted = summed_lengths_by_predicted_and_true.sum(axis=-1)
    count_by_predicted_and_length = tables.sum(axis=-2)
    # the cells in which the predicted class is the true class: tables[..., p, p, l]
    correct_by_predicted_and_length = np.stack(
        [tables[..., class_number, class_number, :] for class_number in range(number_of_classes)], axis=-2)

    number_of_images = count_by_predicted.sum(axis=-1)
    sets_of_one = count_by_predicted_and_length[..., 1].sum(axis=-1)
    correct_sets_of_one = correct_by_predicted_and_length[..., 1].sum(axis=-1)

    # Error detection. For each set length: how many images were predicted correctly, how many wrongly.
    right_by_length = correct_by_predicted_and_length.sum(axis=-2)
    wrong_by_length = count_by_predicted_and_length.sum(axis=-2) - right_by_length
    # A wrong image with a set of length l "wins" against every right image with a shorter set,
    # and half-wins against every right image with a set of the same length.
    right_with_a_shorter_set = np.cumsum(right_by_length, axis=-1) - right_by_length
    pairs_won = (wrong_by_length * (right_with_a_shorter_set + 0.5 * right_by_length)).sum(axis=-1)
    right_in_all = right_by_length.sum(axis=-1)
    wrong_in_all = wrong_by_length.sum(axis=-1)
    pairs_in_all = wrong_in_all * right_in_all

    # The same question with sets of one: is a wrong prediction marked by a set that is not exactly one class?
    share_of_wrong_without_a_set_of_one = divide_where_possible(wrong_in_all - wrong_by_length[..., 1], wrong_in_all)
    share_of_right_with_a_set_of_one = divide_where_possible(right_by_length[..., 1], right_in_all)

    return {
        "count_by_predicted": count_by_predicted,
        "mean_length_by_predicted": divide_where_possible(summed_lengths_by_predicted, count_by_predicted),
        "count_by_predicted_and_true": count_by_predicted_and_true,
        "mean_length_by_predicted_and_true": divide_where_possible(
            summed_lengths_by_predicted_and_true, count_by_predicted_and_true),
        "count_by_predicted_and_length": count_by_predicted_and_length,
        "share_of_true_by_predicted_and_length": divide_where_possible(
            tables, count_by_predicted_and_length[..., :, np.newaxis, :]),
        "accuracy_by_predicted_and_length": divide_where_possible(
            correct_by_predicted_and_length, count_by_predicted_and_length),
        "share_of_sets_of_one": divide_where_possible(sets_of_one, number_of_images),
        "accuracy_among_sets_of_one": divide_where_possible(correct_sets_of_one, sets_of_one),
        "share_of_wrong_without_a_set_of_one": share_of_wrong_without_a_set_of_one,
        "share_of_right_with_a_set_of_one": share_of_right_with_a_set_of_one,
        # "not a number" plus anything is "not a number": it exists only where both shares exist
        "error_detection_by_sets_of_one": (share_of_wrong_without_a_set_of_one + share_of_right_with_a_set_of_one) / 2,
        "error_detection_by_set_length": divide_where_possible(pairs_won, pairs_in_all),
    }


def average_over_splits(statistics_of_every_split):
    """Average each statistic over the splits (the first axis), leaving out the splits in which it does not exist.

    Returns (averages, number of splits in which each statistic existed), two dictionaries with the same keys.
    A statistic that exists in no split has the average "not a number".
    """
    averages = {}
    splits_in_which_it_existed = {}
    for name, values in statistics_of_every_split.items():
        exists = ~np.isnan(values)
        splits_in_which_it_existed[name] = exists.sum(axis=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)       # "mean of empty slice", when it exists in no split
            averages[name] = np.nanmean(values, axis=0)
    return averages, splits_in_which_it_existed


# --------------------------------------------------------------------------- the statistics as one row of named numbers

# Which parts each statistic of `statistics_of_tables` has, in the order of its array's axes.
AXES_OF_EACH_STATISTIC = {
    "count_by_predicted": ["predicted"],
    "mean_length_by_predicted": ["predicted"],
    "count_by_predicted_and_true": ["predicted", "true"],
    "mean_length_by_predicted_and_true": ["predicted", "true"],
    "count_by_predicted_and_length": ["predicted", "length"],
    "share_of_true_by_predicted_and_length": ["predicted", "true", "length"],
    "accuracy_by_predicted_and_length": ["predicted", "length"],
    "share_of_sets_of_one": [],
    "accuracy_among_sets_of_one": [],
    "share_of_wrong_without_a_set_of_one": [],
    "share_of_right_with_a_set_of_one": [],
    "error_detection_by_sets_of_one": [],
    "error_detection_by_set_length": [],
}


def names_of_the_numbers(number_of_classes):
    """The name of every number that `numbers_in_one_row` lays out, in the same order.

    A name is (statistic, predicted class, true class, set length); a part a statistic does not
    have is None. Example: ("mean_length_by_predicted_and_true", 0, 2, None) is the mean set
    length of the images predicted as class 0 that are truly class 2.
    With three classes there are 3 + 3 + 9 + 9 + 12 + 36 + 12 + 6 = 90 numbers.
    """
    names = []
    for statistic, axes in AXES_OF_EACH_STATISTIC.items():
        sizes = [number_of_classes + 1 if axis == "length" else number_of_classes for axis in axes]
        for position in np.ndindex(*sizes):
            part = dict(zip(axes, position))
            names.append((statistic, part.get("predicted"), part.get("true"), part.get("length")))
    return names


def numbers_in_one_row(statistics):
    """Lay statistics (already averaged over the splits) out as one row of numbers, in the order of `names_of_the_numbers`."""
    return np.concatenate([
        np.asarray(statistics[statistic], dtype=np.float64).ravel() for statistic in AXES_OF_EACH_STATISTIC
    ])
