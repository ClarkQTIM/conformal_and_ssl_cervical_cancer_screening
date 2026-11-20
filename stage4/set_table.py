"""
Counting by WHICH classes are in a prediction set (analysis plan, section 9.10 and amendment 3).

Why this file exists
--------------------
The paper's six experiments need only the LENGTH of each prediction set (count_table.py). The
reviewers ask for things that need to know which classes are in the set:

  item 3   coverage: is the true class in the set? Overall and for each true class.
  item 4   how often each of the eight possible sets occurs, the empty one and {Normal, Severe} included.
  item 5   how often the class between the two others is in a set of two or three, and set length by true class.
  item 6   a review rule: accept a prediction whose set has exactly one class, send everything else to review.
  item 7   sensitivity, specificity and predictive values of each class (from the predicted class alone, no set).

Items 3 to 6 are read off one table per split: the number of evaluation images by predicted
class, true class and set. Item 7 is read off the table of predicted by true class of all images.
As in count_table.py, a table is computed once per split and every statistic is an exact
function of it, so that the resampling of women repeats the counting and nothing else.

How a set is stored
-------------------
As one whole number, its code: class c adds 2 to the power c. With the three classes in the
order Normal, Indeterminate, Severe:

    0 {}            1 {Normal}              2 {Indeterminate}            3 {Normal, Indeterminate}
    4 {Severe}      5 {Normal, Severe}      6 {Indeterminate, Severe}    7 {Normal, Indeterminate, Severe}

"Right" and "wrong" always refer to the predicted class, the class with the largest probability,
as everywhere in the six experiments. With one q_hat for all classes a set of one class always
holds the predicted class. With one q_hat per class it need not; how often it does not is counted.
"""

import numpy as np

from stage4.conformal import prediction_sets, scores_of_the_true_class, thresholds_of_every_class
from stage4.count_table import divide_where_possible


# --------------------------------------------------------------------------- sets and their codes

def code_of_each_set(sets):
    """The code of each image's set. `sets` has one row per image and one column per class, True where the class is in."""
    sets = np.asarray(sets, dtype=bool)
    return (sets * (2 ** np.arange(sets.shape[1]))).sum(axis=1)


def classes_of_the_set(code, number_of_classes):
    """The classes in the set with this code, as a list of class numbers."""
    return [class_number for class_number in range(number_of_classes) if (code >> class_number) & 1]


def name_of_the_set(code, class_names):
    """The set written out, for example "{Normal, Severe}"; the empty set is "{}"."""
    return "{" + ", ".join(class_names[class_number] for class_number in classes_of_the_set(code, len(class_names))) + "}"


def length_of_every_set(number_of_classes):
    """For every code, in order: how many classes the set has."""
    return np.array([len(classes_of_the_set(code, number_of_classes)) for code in range(2 ** number_of_classes)])


def which_sets_hold_which_class(number_of_classes):
    """An array classes x codes: True where the class is in the set with that code."""
    return np.array([[(code >> class_number) & 1 == 1 for code in range(2 ** number_of_classes)]
                     for class_number in range(number_of_classes)])


# --------------------------------------------------------------------------- the tables

def set_table(predicted, labels, set_codes, weights, number_of_classes):
    """Count images by predicted class, true class and set.

    Returns an array of shape classes x classes x (2 to the power classes):
    table[p, t, s] is the (weighted) number of images predicted as class p, truly class t, whose set has code s.
    """
    number_of_sets = 2 ** number_of_classes
    cell_of_each_image = (np.asarray(predicted) * number_of_classes + np.asarray(labels)) * number_of_sets + np.asarray(set_codes)
    counts = np.bincount(cell_of_each_image, weights=weights, minlength=number_of_classes * number_of_classes * number_of_sets)
    return counts.reshape(number_of_classes, number_of_classes, number_of_sets).astype(np.float64)


def set_tables_of_every_split(scores, labels, predicted, calibration_images_of_each_split, evaluation_images_of_each_split,
                              image_weights, alpha, version, number_of_classes):
    """For one model: calibrate and build the prediction sets in every split, and count each split's table by set.

    The calibration and the sets are those of count_table.tables_of_every_split: the same functions
    with the same arguments. Only what is counted differs.

    Returns (tables, thresholds):
      tables      shape splits x classes x classes x (2 to the power classes)
      thresholds  shape splits x classes: the q_hat each class was held to in each split
    """
    true_class_scores = scores_of_the_true_class(scores, labels)
    number_of_splits = len(calibration_images_of_each_split)
    tables = np.zeros((number_of_splits, number_of_classes, number_of_classes, 2 ** number_of_classes))
    thresholds = np.zeros((number_of_splits, number_of_classes))
    for split_number in range(number_of_splits):
        calibration = calibration_images_of_each_split[split_number]
        evaluation = evaluation_images_of_each_split[split_number]
        thresholds[split_number] = thresholds_of_every_class(
            true_class_scores[calibration], labels[calibration], alpha, version, number_of_classes,
            weights=image_weights[calibration])
        set_codes = code_of_each_set(prediction_sets(scores[evaluation], thresholds[split_number]))
        tables[split_number] = set_table(
            predicted[evaluation], labels[evaluation], set_codes, image_weights[evaluation], number_of_classes)
    return tables, thresholds


def confusion_table(predicted, labels, weights, number_of_classes):
    """Count images by predicted class and true class: table[p, t]. No prediction set is involved."""
    cell_of_each_image = np.asarray(predicted) * number_of_classes + np.asarray(labels)
    counts = np.bincount(cell_of_each_image, weights=weights, minlength=number_of_classes * number_of_classes)
    return counts.reshape(number_of_classes, number_of_classes).astype(np.float64)


# --------------------------------------------------------------------------- what is read off a table by set

def statistics_of_set_tables(tables, middle_class, class_not_to_miss, class_that_needs_no_review):
    """Everything items 3 to 6 report, for each table. `tables` may have any number of leading axes.

    middle_class: the number of the class that lies between the two others (Indeterminate).
    class_not_to_miss: the number of the class whose images the review rule must not let through (Severe).
    class_that_needs_no_review: the number of the class for which a correct prediction needs no second look (Normal).

    With t a true class and s a set (by its code), the result holds:

      coverage                         share of all images whose set holds the true class            (item 3)
      coverage_by_true[t]              the same among the images that are truly t                    (item 3)
      count_by_set[s]                  images whose set is s                                         (item 4)
      share_by_set[s]                  the same as a share of all images                             (item 4)
      count_by_true_and_set[t, s]      images that are truly t and whose set is s                    (item 4)
      share_of_set_within_true[t, s]   the same as a share of the images that are truly t            (item 4)
      share_of_sets_of_two_or_three_with_the_middle_class
                                       of the sets with two or three classes, the share that hold the middle class  (item 5)
      share_of_sets_with_every_class_but_the_middle_one
                                       share of all images whose set is every class but the middle one,
                                       {Normal, Severe}                                              (items 4, 5)
      nonempty_sets_by_true[t]         images that are truly t and whose set is not empty            (item 5)
      mean_length_of_nonempty_sets_by_true[t]    the mean set length of the latter                   (item 5)

    The review rule (item 6): an image whose set has exactly one class is ACCEPTED, with the predicted
    class as its answer; every other image, the ones with an empty set included, is SENT TO REVIEW.

      share_sent_to_review             share of all images sent to review
      accuracy_without_the_rule        of all images, the share predicted correctly: what the rule starts from
      accuracy_among_accepted          of the accepted images, the share predicted correctly
      share_of_reviewed_that_are_misclassified   of the images sent to review, the share predicted wrongly
      share_of_reviewed_by_true[t]     of the images sent to review, the share that is truly t
      share_of_reviewed_that_warranted_review    of the images sent to review, the share that is predicted wrongly
                                       or is truly not the class that needs no review. Left over are the images
                                       sent to review that are that class and were predicted as it.
      share_of_misclassified_sent_to_review      of all wrongly predicted images, the share sent to review
      share_of_correct_accepted        of all correctly predicted images, the share accepted
      of_the_class_not_to_miss_accepted_as_it         of the images truly of that class: accepted and predicted as it
      of_the_class_not_to_miss_sent_to_review         ... sent to review
      of_the_class_not_to_miss_accepted_as_another    ... accepted and predicted as another class: the rule lets them through
      share_of_sets_of_one_without_the_predicted_class
                                       of the sets with exactly one class, the share whose class is not the predicted one

    A share whose denominator is zero is "not a number". The three shares of the class not to miss add to 1.
    """
    tables = np.asarray(tables, dtype=np.float64)
    number_of_classes = tables.shape[-2]
    length = length_of_every_set(number_of_classes)                       # by set
    holds = which_sets_hold_which_class(number_of_classes)                # class x set
    one, long = length == 1, length >= 2

    by_true_and_set = tables.sum(axis=-3)
    by_set = by_true_and_set.sum(axis=-2)
    images = by_set.sum(axis=-1)
    images_by_true = by_true_and_set.sum(axis=-1)
    covered_by_true = (by_true_and_set * holds).sum(axis=-1)

    every_class_but_the_middle_one = sum(2 ** class_number for class_number in range(number_of_classes) if class_number != middle_class)
    nonempty_by_true = by_true_and_set[..., length >= 1].sum(axis=-1)

    # right: predicted class = true class. np.diagonal puts the diagonal of the two class axes last.
    right_by_set = np.diagonal(tables, axis1=-3, axis2=-2).sum(axis=-1)
    wrong_by_set = by_set - right_by_set
    accepted = by_set[..., one].sum(axis=-1)
    reviewed = images - accepted
    # sent to review although predicted correctly as the class that needs no review
    reviewed_without_need = tables[..., class_that_needs_no_review, class_that_needs_no_review, :][..., ~one].sum(axis=-1)

    of_the_class = tables[..., :, class_not_to_miss, :]                   # predicted x set
    images_of_the_class = of_the_class.sum(axis=(-2, -1))
    accepted_as_it = of_the_class[..., class_not_to_miss, :][..., one].sum(axis=-1)
    accepted_at_all = of_the_class[..., one].sum(axis=(-2, -1))

    # sets of one class whose class is not the predicted class
    by_predicted_and_set = tables.sum(axis=-2)
    sets_of_one_with_the_predicted_class = sum(
        by_predicted_and_set[..., class_number, 2 ** class_number] for class_number in range(number_of_classes))

    return {
        "coverage": divide_where_possible(covered_by_true.sum(axis=-1), images),
        "coverage_by_true": divide_where_possible(covered_by_true, images_by_true),
        "count_by_set": by_set,
        "share_by_set": divide_where_possible(by_set, images[..., np.newaxis]),
        "count_by_true_and_set": by_true_and_set,
        "share_of_set_within_true": divide_where_possible(by_true_and_set, images_by_true[..., np.newaxis]),
        "share_of_sets_of_two_or_three_with_the_middle_class": divide_where_possible(
            by_set[..., long & holds[middle_class]].sum(axis=-1), by_set[..., long].sum(axis=-1)),
        "share_of_sets_with_every_class_but_the_middle_one": divide_where_possible(by_set[..., every_class_but_the_middle_one], images),
        "nonempty_sets_by_true": nonempty_by_true,
        "mean_length_of_nonempty_sets_by_true": divide_where_possible((by_true_and_set * length).sum(axis=-1), nonempty_by_true),
        "share_sent_to_review": divide_where_possible(reviewed, images),
        "accuracy_without_the_rule": divide_where_possible(right_by_set.sum(axis=-1), images),
        "accuracy_among_accepted": divide_where_possible(right_by_set[..., one].sum(axis=-1), accepted),
        "share_of_reviewed_that_are_misclassified": divide_where_possible(wrong_by_set[..., ~one].sum(axis=-1), reviewed),
        "share_of_reviewed_by_true": divide_where_possible(by_true_and_set[..., ~one].sum(axis=-1), reviewed[..., np.newaxis]),
        "share_of_reviewed_that_warranted_review": divide_where_possible(reviewed - reviewed_without_need, reviewed),
        "share_of_misclassified_sent_to_review": divide_where_possible(wrong_by_set[..., ~one].sum(axis=-1), wrong_by_set.sum(axis=-1)),
        "share_of_correct_accepted": divide_where_possible(right_by_set[..., one].sum(axis=-1), right_by_set.sum(axis=-1)),
        "of_the_class_not_to_miss_accepted_as_it": divide_where_possible(accepted_as_it, images_of_the_class),
        "of_the_class_not_to_miss_sent_to_review": divide_where_possible(images_of_the_class - accepted_at_all, images_of_the_class),
        "of_the_class_not_to_miss_accepted_as_another": divide_where_possible(accepted_at_all - accepted_as_it, images_of_the_class),
        "share_of_sets_of_one_without_the_predicted_class": divide_where_possible(
            accepted - sets_of_one_with_the_predicted_class, accepted),
    }


def statistics_of_confusion_tables(tables):
    """Everything item 7 reports, for each table of predicted by true class. `tables` may have leading axes.

    With c a class told from the two others together:

      count_by_predicted_and_true[p, t]   images predicted p that are truly t
      accuracy                            share of all images predicted correctly
      sensitivity[c]                      of the images truly c, the share predicted c
      specificity[c]                      of the images truly not c, the share not predicted c
      positive_predictive_value[c]        of the images predicted c, the share truly c
      negative_predictive_value[c]        of the images not predicted c, the share truly not c

    The two predictive values depend on how common each class is among the images counted.
    """
    tables = np.asarray(tables, dtype=np.float64)
    images = tables.sum(axis=(-2, -1))
    right = np.diagonal(tables, axis1=-2, axis2=-1)            # predicted c and truly c
    predicted_as = tables.sum(axis=-1)                         # by predicted class
    truly = tables.sum(axis=-2)                                # by true class
    neither = images[..., np.newaxis] - predicted_as - truly + right      # not predicted c and truly not c
    return {
        "count_by_predicted_and_true": tables,
        "accuracy": divide_where_possible(right.sum(axis=-1), images),
        "sensitivity": divide_where_possible(right, truly),
        "specificity": divide_where_possible(neither, images[..., np.newaxis] - truly),
        "positive_predictive_value": divide_where_possible(right, predicted_as),
        "negative_predictive_value": divide_where_possible(neither, images[..., np.newaxis] - predicted_as),
    }


# --------------------------------------------------------------------------- the statistics as one row of named numbers

# Which parts each statistic has, in the order of its array's axes. "class" is a class told from the rest.
AXES_OF_EACH_SET_STATISTIC = {
    "coverage": [],
    "coverage_by_true": ["true"],
    "count_by_set": ["set"],
    "share_by_set": ["set"],
    "count_by_true_and_set": ["true", "set"],
    "share_of_set_within_true": ["true", "set"],
    "share_of_sets_of_two_or_three_with_the_middle_class": [],
    "share_of_sets_with_every_class_but_the_middle_one": [],
    "nonempty_sets_by_true": ["true"],
    "mean_length_of_nonempty_sets_by_true": ["true"],
    "share_sent_to_review": [],
    "accuracy_without_the_rule": [],
    "accuracy_among_accepted": [],
    "share_of_reviewed_that_are_misclassified": [],
    "share_of_reviewed_by_true": ["true"],
    "share_of_reviewed_that_warranted_review": [],
    "share_of_misclassified_sent_to_review": [],
    "share_of_correct_accepted": [],
    "of_the_class_not_to_miss_accepted_as_it": [],
    "of_the_class_not_to_miss_sent_to_review": [],
    "of_the_class_not_to_miss_accepted_as_another": [],
    "share_of_sets_of_one_without_the_predicted_class": [],
}
AXES_OF_EACH_CONFUSION_STATISTIC = {
    "count_by_predicted_and_true": ["predicted", "true"],
    "accuracy": [],
    "sensitivity": ["true"],
    "specificity": ["true"],
    "positive_predictive_value": ["true"],
    "negative_predictive_value": ["true"],
}


def names_of_the_numbers(axes_of_each_statistic, number_of_classes):
    """The name of every number that `numbers_in_one_row` lays out, in the same order.

    A name is (statistic, predicted class, true class, code of the set); a part a statistic does
    not have is None. For sensitivity, specificity and the predictive values the "true class" is
    the class that is told from the rest.
    With three classes the statistics by set are 1 + 3 + 8 + 8 + 24 + 24 + 2 + 3 + 3 + 4 + 3 + 7 = 90 numbers,
    and those of the table of predicted by true class 9 + 1 + 4 x 3 = 22.
    """
    names = []
    for statistic, axes in axes_of_each_statistic.items():
        sizes = [2 ** number_of_classes if axis == "set" else number_of_classes for axis in axes]
        for position in np.ndindex(*sizes):
            part = dict(zip(axes, position))
            names.append((statistic, part.get("predicted"), part.get("true"), part.get("set")))
    return names


def numbers_in_one_row(axes_of_each_statistic, statistics):
    """Lay the statistics out as one row of numbers, in the order of `names_of_the_numbers`."""
    return np.concatenate([np.asarray(statistics[statistic], dtype=np.float64).reshape(-1) for statistic in axes_of_each_statistic])
