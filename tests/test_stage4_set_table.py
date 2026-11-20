"""
Tests of the table by set and of the statistics read off it (stage4/set_table.py).

One made-up example carries most of the tests and can be followed by hand: TWELVE IMAGES with a
given predicted class, true class and prediction set. The path from probabilities to a table
through calibration is tested on the 27 calibration and 5 evaluation images of
tests/test_stage4_count_table.py, whose sets are written out there, and against the count table
of the six experiments on made-up probabilities.
"""

import numpy as np
import pytest

from stage4.conformal import CLASS_CONDITIONAL, MARGINAL, scores_of_every_class
from stage4.count_table import statistics_of_tables, tables_of_every_split
from stage4.set_table import (
    AXES_OF_EACH_CONFUSION_STATISTIC,
    AXES_OF_EACH_SET_STATISTIC,
    classes_of_the_set,
    code_of_each_set,
    confusion_table,
    length_of_every_set,
    name_of_the_set,
    names_of_the_numbers,
    numbers_in_one_row,
    set_table,
    set_tables_of_every_split,
    statistics_of_confusion_tables,
    statistics_of_set_tables,
    which_sets_hold_which_class,
)
from test_stage4_count_table import CALIBRATION, EVALUATION, calibration_and_evaluation_images

NOT_A_NUMBER = float("nan")
CLASS_NAMES = ["Normal", "Indeterminate", "Severe"]
NORMAL, INDETERMINATE, SEVERE = 0, 1, 2


def same(computed, expected):
    """True if two arrays hold the same numbers, "not a number" in the same places included."""
    return np.allclose(np.asarray(computed, dtype=float), np.asarray(expected, dtype=float), rtol=0, atol=1e-12, equal_nan=True)


# --------------------------------------------------------------------------- sets and their codes

def test_the_code_of_a_set_and_its_name():
    every_set = [[False, False, False], [True, False, False], [False, True, False], [True, True, False],
                 [False, False, True], [True, False, True], [False, True, True], [True, True, True]]
    assert code_of_each_set(every_set).tolist() == [0, 1, 2, 3, 4, 5, 6, 7]
    assert [name_of_the_set(code, CLASS_NAMES) for code in range(8)] == [
        "{}", "{Normal}", "{Indeterminate}", "{Normal, Indeterminate}",
        "{Severe}", "{Normal, Severe}", "{Indeterminate, Severe}", "{Normal, Indeterminate, Severe}"]
    assert classes_of_the_set(5, 3) == [0, 2]
    assert length_of_every_set(3).tolist() == [0, 1, 1, 2, 1, 2, 2, 3]
    holds = which_sets_hold_which_class(3)
    assert holds[INDETERMINATE].tolist() == [False, False, True, True, False, False, True, True]
    assert holds.sum(axis=0).tolist() == length_of_every_set(3).tolist()


# --------------------------------------------------------------------------- the twelve images

# Each image: (predicted class, true class, the classes in its set).
#   accepted = its set has exactly one class;   right = predicted class is the true class
TWELVE_IMAGES = [
    (0, 0, [0]),          # 1   accepted, right
    (0, 0, [0]),          # 2   accepted, right
    (0, 0, [0, 1]),       # 3   to review, right, and truly Normal predicted Normal: reviewed without need
    (0, 1, [0]),          # 4   accepted, wrong; the true class is not in the set
    (0, 2, [0, 2]),       # 5   to review, wrong, truly Severe; the set is {Normal, Severe}
    (1, 1, [1, 2]),       # 6   to review, right
    (1, 0, [0, 1, 2]),    # 7   to review, wrong
    (2, 2, [2]),          # 8   accepted, right: truly Severe accepted as Severe
    (2, 2, []),           # 9   to review (empty set), right; the true class is not in the set
    (2, 1, [1]),          # 10  accepted, wrong; a set of one whose class is not the predicted class
    (0, 2, [0]),          # 11  accepted, wrong: truly Severe accepted as Normal; the true class is not in the set
    (1, 1, [0, 1]),       # 12  to review, right
]


def as_arrays(images):
    predicted = np.array([image[0] for image in images])
    labels = np.array([image[1] for image in images])
    sets = np.array([[class_number in image[2] for class_number in range(3)] for image in images])
    return predicted, labels, code_of_each_set(sets)


def table_of_the_twelve_images(weights=None):
    predicted, labels, set_codes = as_arrays(TWELVE_IMAGES)
    return set_table(predicted, labels, set_codes, np.ones(12) if weights is None else weights, number_of_classes=3)


def statistics_of_the_twelve_images():
    return statistics_of_set_tables(table_of_the_twelve_images(), middle_class=INDETERMINATE, class_not_to_miss=SEVERE,
                                    class_that_needs_no_review=NORMAL)


def test_set_table_of_the_twelve_images():
    table = table_of_the_twelve_images()
    assert table.shape == (3, 3, 8) and table.sum() == 12
    assert table[0, 0].tolist() == [0, 2, 0, 1, 0, 0, 0, 0]        # predicted 0, truly 0: images 1 and 2 {0}, image 3 {0, 1}
    assert table[0, 2].tolist() == [0, 1, 0, 0, 0, 1, 0, 0]        # predicted 0, truly 2: image 11 {0}, image 5 {0, 2}
    assert table[2, 2].tolist() == [1, 0, 0, 0, 1, 0, 0, 0]        # predicted 2, truly 2: image 9 empty, image 8 {2}
    assert table[2, 1, 2] == 1 and table[1, 0, 7] == 1             # images 10 and 7


def test_weights_count_an_image_as_often_as_they_say():
    weights = np.array([3, 1, 1, 0, 2, 1, 1, 1, 1, 1, 1, 1])
    repeated = [image for image, weight in zip(TWELVE_IMAGES, weights) for _ in range(weight)]
    predicted, labels, set_codes = as_arrays(repeated)
    assert np.array_equal(table_of_the_twelve_images(weights), set_table(predicted, labels, set_codes, np.ones(len(repeated)), 3))


def test_coverage_of_the_twelve_images():
    statistics = statistics_of_the_twelve_images()
    # the true class is in the set of every image but 4, 9 and 11
    assert same(statistics["coverage"], 9 / 12)
    # truly 0: images 1, 2, 3, 7, all covered. Truly 1: 4, 6, 10, 12, all but 4. Truly 2: 5, 8, 9, 11, of which 5 and 8.
    assert same(statistics["coverage_by_true"], [4 / 4, 3 / 4, 2 / 4])


def test_counts_of_every_set_of_the_twelve_images():
    statistics = statistics_of_the_twelve_images()
    #                                          {}  {N}  {I}  {N,I}  {S}  {N,S}  {I,S}  {N,I,S}
    assert statistics["count_by_set"].tolist() == [1, 4, 1, 2, 1, 1, 1, 1]
    assert same(statistics["share_by_set"], np.array([1, 4, 1, 2, 1, 1, 1, 1]) / 12)
    assert statistics["count_by_true_and_set"].tolist() == [
        [0, 2, 0, 1, 0, 0, 0, 1],          # truly Normal: images 1, 2 / 3 / 7
        [0, 1, 1, 1, 0, 0, 1, 0],          # truly Indeterminate: 4 / 10 / 12 / 6
        [1, 1, 0, 0, 1, 1, 0, 0],          # truly Severe: 9 / 11 / 8 / 5
    ]
    assert same(statistics["share_of_set_within_true"], np.array(statistics["count_by_true_and_set"]) / 4)


def test_the_middle_class_and_set_length_of_the_twelve_images():
    statistics = statistics_of_the_twelve_images()
    # sets of two or three classes: images 3, 5, 6, 7, 12; all but image 5 hold Indeterminate
    assert same(statistics["share_of_sets_of_two_or_three_with_the_middle_class"], 4 / 5)
    assert same(statistics["share_of_sets_with_every_class_but_the_middle_one"], 1 / 12)          # image 5
    assert statistics["nonempty_sets_by_true"].tolist() == [4, 4, 3]                            # image 9 has an empty set
    # truly 0: lengths 1, 1, 2, 3. Truly 1: 1, 2, 1, 2. Truly 2: 2, 1, 1 (image 9 left out).
    assert same(statistics["mean_length_of_nonempty_sets_by_true"], [7 / 4, 6 / 4, 4 / 3])


def test_the_review_rule_on_the_twelve_images():
    statistics = statistics_of_the_twelve_images()
    # accepted: 1, 2, 4, 8, 10, 11. Sent to review: 3, 5, 6, 7, 9, 12.
    assert same(statistics["share_sent_to_review"], 6 / 12)
    # right: 1, 2, 3, 6, 8, 9, 12. Wrong: 4, 5, 7, 10, 11.
    assert same(statistics["accuracy_without_the_rule"], 7 / 12)
    assert same(statistics["accuracy_among_accepted"], 3 / 6)                          # 1, 2 and 8 of the six accepted
    assert same(statistics["share_of_reviewed_that_are_misclassified"], 2 / 6)         # 5 and 7 of the six sent to review
    assert same(statistics["share_of_reviewed_by_true"], [2 / 6, 2 / 6, 2 / 6])        # 3, 7 / 6, 12 / 5, 9
    # sent to review although truly Normal and predicted Normal: image 3 only
    assert same(statistics["share_of_reviewed_that_warranted_review"], 5 / 6)
    assert same(statistics["share_of_misclassified_sent_to_review"], 2 / 5)            # 5 and 7 of the five wrong
    assert same(statistics["share_of_correct_accepted"], 3 / 7)                        # 1, 2 and 8 of the seven right
    # truly Severe: 5 (to review), 8 (accepted as Severe), 9 (to review), 11 (accepted as Normal)
    assert same(statistics["of_the_class_not_to_miss_accepted_as_it"], 1 / 4)
    assert same(statistics["of_the_class_not_to_miss_sent_to_review"], 2 / 4)
    assert same(statistics["of_the_class_not_to_miss_accepted_as_another"], 1 / 4)
    # of the six sets of one, image 10's class (Indeterminate) is not its predicted class (Severe)
    assert same(statistics["share_of_sets_of_one_without_the_predicted_class"], 1 / 6)


def test_what_is_called_warranted_is_misclassified_or_not_the_class_without_review():
    """The share "warranted review", counted image by image from its definition."""
    reviewed = [(predicted, true) for predicted, true, in_the_set in TWELVE_IMAGES if len(in_the_set) != 1]
    warranted = [(predicted, true) for predicted, true in reviewed if predicted != true or true != NORMAL]
    assert same(statistics_of_the_twelve_images()["share_of_reviewed_that_warranted_review"], len(warranted) / len(reviewed))


def test_every_set_statistic_has_its_axes_and_nothing_is_left_out():
    statistics = statistics_of_the_twelve_images()
    assert list(statistics.keys()) == list(AXES_OF_EACH_SET_STATISTIC.keys())
    size_of = {"true": 3, "predicted": 3, "set": 8}
    for name, axes in AXES_OF_EACH_SET_STATISTIC.items():
        assert np.asarray(statistics[name]).shape == tuple(size_of[axis] for axis in axes), name


def test_a_share_without_a_denominator_is_not_a_number():
    # two images, both sent to review, none truly Severe, none predicted wrongly
    predicted, labels, set_codes = as_arrays([(0, 0, [0, 1]), (1, 1, [])])
    statistics = statistics_of_set_tables(set_table(predicted, labels, set_codes, np.ones(2), 3), INDETERMINATE, SEVERE, NORMAL)
    assert same(statistics["share_sent_to_review"], 1.0)
    for name in ["accuracy_among_accepted", "share_of_sets_of_one_without_the_predicted_class",
                 "share_of_misclassified_sent_to_review", "of_the_class_not_to_miss_accepted_as_it",
                 "of_the_class_not_to_miss_sent_to_review", "of_the_class_not_to_miss_accepted_as_another"]:
        assert np.isnan(statistics[name]), name
    assert same(statistics["coverage_by_true"], [1.0, 0.0, NOT_A_NUMBER])
    assert same(statistics["mean_length_of_nonempty_sets_by_true"], [2.0, NOT_A_NUMBER, NOT_A_NUMBER])


def test_set_statistics_of_many_tables_at_once():
    first = table_of_the_twelve_images()
    predicted, labels, set_codes = as_arrays([(0, 0, [0]), (1, 2, [1, 2]), (2, 2, [2]), (2, 0, [0, 2])])
    second = set_table(predicted, labels, set_codes, np.ones(4), 3)
    together = statistics_of_set_tables(np.stack([first, second]), INDETERMINATE, SEVERE, NORMAL)
    for name, values in together.items():
        assert same(values[0], statistics_of_set_tables(first, INDETERMINATE, SEVERE, NORMAL)[name]), name
        assert same(values[1], statistics_of_set_tables(second, INDETERMINATE, SEVERE, NORMAL)[name]), name


# --------------------------------------------------------------------------- predicted class by true class

def confusion_table_of_the_twelve_images():
    predicted, labels, _set_codes = as_arrays(TWELVE_IMAGES)
    return confusion_table(predicted, labels, np.ones(12), number_of_classes=3)


def test_confusion_table_of_the_twelve_images():
    #                                                      truly 0, 1, 2
    assert confusion_table_of_the_twelve_images().tolist() == [[3, 1, 2],          # predicted 0: 1, 2, 3 / 4 / 5, 11
                                                              [1, 2, 0],          # predicted 1: 7 / 6, 12
                                                              [0, 1, 2]]          # predicted 2: 10 / 8, 9


def test_sensitivity_specificity_and_predictive_values_of_the_twelve_images():
    statistics = statistics_of_confusion_tables(confusion_table_of_the_twelve_images())
    assert same(statistics["accuracy"], 7 / 12)
    # Normal against the rest: 4 truly Normal, 3 of them predicted Normal. 8 truly not Normal, 3 of them predicted Normal.
    # 6 predicted Normal, 3 of them truly Normal. 6 not predicted Normal, 5 of them truly not Normal.
    # Indeterminate: 4 truly, 2 predicted so. 8 truly not, 1 predicted so. 3 predicted, 2 truly. 9 not predicted, 7 truly not.
    # Severe: 4 truly, 2 predicted so. 8 truly not, 1 predicted so. 3 predicted, 2 truly. 9 not predicted, 7 truly not.
    assert same(statistics["sensitivity"], [3 / 4, 2 / 4, 2 / 4])
    assert same(statistics["specificity"], [5 / 8, 7 / 8, 7 / 8])
    assert same(statistics["positive_predictive_value"], [3 / 6, 2 / 3, 2 / 3])
    assert same(statistics["negative_predictive_value"], [5 / 6, 7 / 9, 7 / 9])
    assert list(statistics.keys()) == list(AXES_OF_EACH_CONFUSION_STATISTIC.keys())


def test_the_four_numbers_of_a_class_against_the_plainest_count():
    """Each of the four, counted image by image from yes-or-no answers, with weights."""
    random_generator = np.random.default_rng(5)
    predicted = random_generator.integers(0, 3, size=200)
    labels = random_generator.integers(0, 3, size=200)
    weights = random_generator.integers(0, 4, size=200)
    statistics = statistics_of_confusion_tables(confusion_table(predicted, labels, weights, 3))
    for class_number in range(3):
        says_yes, is_yes = predicted == class_number, labels == class_number
        assert same(statistics["sensitivity"][class_number], weights[says_yes & is_yes].sum() / weights[is_yes].sum())
        assert same(statistics["specificity"][class_number], weights[~says_yes & ~is_yes].sum() / weights[~is_yes].sum())
        assert same(statistics["positive_predictive_value"][class_number], weights[says_yes & is_yes].sum() / weights[says_yes].sum())
        assert same(statistics["negative_predictive_value"][class_number], weights[~says_yes & ~is_yes].sum() / weights[~says_yes].sum())


def test_a_class_that_is_never_predicted_has_no_positive_predictive_value():
    statistics = statistics_of_confusion_tables(confusion_table([0, 0, 1], [0, 2, 1], np.ones(3), 3))
    assert same(statistics["positive_predictive_value"], [1 / 2, 1.0, NOT_A_NUMBER])
    assert same(statistics["sensitivity"], [1.0, 1.0, 0.0])


# --------------------------------------------------------------------------- from probabilities to a table by set

def set_tables_of_the_example(version):
    probabilities, labels = calibration_and_evaluation_images()
    return set_tables_of_every_split(
        scores_of_every_class(probabilities), labels, probabilities.argmax(axis=1),
        [CALIBRATION], [EVALUATION], np.ones(32, dtype=np.int64), 0.10, version, 3)


def test_marginal_version_from_probabilities_to_the_table_by_set():
    """The sets are written out in tests/test_stage4_count_table.py: {0}, {0, 1, 2}, {1, 2}, {2}, {1, 2}."""
    tables, thresholds = set_tables_of_the_example(MARGINAL)
    assert tables.shape == (1, 3, 3, 8) and same(thresholds[0], [0.8, 0.8, 0.8])
    expected = np.zeros((3, 3, 8))
    expected[0, 0, 1] = 1          # first evaluation image: {0}
    expected[2, 2, 7] = 1          # second: every class
    expected[1, 1, 6] = 2          # third and fifth: {1, 2}
    expected[2, 2, 4] = 1          # fourth: {2}
    assert np.array_equal(tables[0], expected)


def test_class_conditional_version_from_probabilities_to_the_table_by_set():
    """The sets: {0}, {0}, {1}, {2}, empty. The second image is predicted 2 and its set is {0}."""
    tables, thresholds = set_tables_of_the_example(CLASS_CONDITIONAL)
    assert same(thresholds[0], [0.9, 0.45, 0.09])
    expected = np.zeros((3, 3, 8))
    expected[0, 0, 1] = 1          # first evaluation image: {0}
    expected[2, 2, 1] = 1          # second: {0}, a set of one whose class is not the predicted class
    expected[1, 1, 2] = 1          # third: {1}
    expected[2, 2, 4] = 1          # fourth: {2}
    expected[1, 1, 0] = 1          # fifth: the empty set
    assert np.array_equal(tables[0], expected)
    statistics = statistics_of_set_tables(tables[0], INDETERMINATE, SEVERE, NORMAL)
    assert same(statistics["share_of_sets_of_one_without_the_predicted_class"], 1 / 4)
    assert same(statistics["coverage"], 3 / 5)                     # the second and the fifth image are not covered


def made_up_study(seed):
    """300 images with made-up probabilities, three splits, and whole-number weights.

    The made-up network is very sure of class 0, fairly sure of class 2 and unsure of class 1, so
    that the three classes get very different q_hat in the class-conditional version, and so that
    there are empty sets, sets of every class, and sets of one whose class is not the predicted one.
    """
    random_generator = np.random.default_rng(seed)
    labels = random_generator.integers(0, 3, size=300)
    logits = random_generator.normal(size=(300, 3))
    logits[np.arange(300), labels] += np.array([4.0, 1.0, 2.5])[labels]
    probabilities = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    order = random_generator.permutation(300)
    calibration = [np.sort(order[start:start + 60]) for start in (0, 60, 120)]
    evaluation = [np.setdiff1d(np.arange(300), images) for images in calibration]
    weights = random_generator.integers(0, 3, size=300)
    return probabilities, labels, calibration, evaluation, weights


@pytest.mark.parametrize("version", [MARGINAL, CLASS_CONDITIONAL])
def test_the_table_by_set_adds_up_to_the_count_table_of_the_six_experiments(version):
    """Grouping the sets by their length must give the table the six experiments count, cell for cell,
    with the same thresholds: the two are made from the same calibration and the same sets."""
    probabilities, labels, calibration, evaluation, weights = made_up_study(seed=11)
    arguments = (scores_of_every_class(probabilities), labels, probabilities.argmax(axis=1), calibration, evaluation,
                 weights, 0.10, version, 3)
    by_set, thresholds_here = set_tables_of_every_split(*arguments)
    by_length, thresholds_there = tables_of_every_split(*arguments)
    assert np.array_equal(thresholds_here, thresholds_there)
    for length in range(4):
        assert np.array_equal(by_set[..., length_of_every_set(3) == length].sum(axis=-1), by_length[..., length])


def test_the_made_up_study_has_the_sets_the_tests_need():
    """The two tests around this one mean little if, say, no set were ever empty."""
    probabilities, labels, calibration, evaluation, weights = made_up_study(seed=11)
    arguments = (scores_of_every_class(probabilities), labels, probabilities.argmax(axis=1), calibration, evaluation, weights, 0.10)
    marginal, _thresholds = set_tables_of_every_split(*arguments, MARGINAL, 3)
    assert (marginal.sum(axis=(0, 1, 2)) > 0).all()                       # each of the eight sets occurs, the empty one included
    class_conditional, thresholds = set_tables_of_every_split(*arguments, CLASS_CONDITIONAL, 3)
    assert class_conditional[..., 0].sum() > 0                             # empty sets
    assert thresholds[0].max() - thresholds[0].min() > 0.5                 # very different q_hat for the classes
    statistics = statistics_of_set_tables(class_conditional, INDETERMINATE, SEVERE, NORMAL)
    assert (statistics["share_of_sets_of_one_without_the_predicted_class"] > 0).all()


@pytest.mark.parametrize("version", [MARGINAL, CLASS_CONDITIONAL])
def test_the_review_rule_agrees_with_the_numbers_of_the_central_claim(version):
    """Four numbers of the review rule are numbers of the six experiments under another name."""
    probabilities, labels, calibration, evaluation, weights = made_up_study(seed=11)
    arguments = (scores_of_every_class(probabilities), labels, probabilities.argmax(axis=1), calibration, evaluation,
                 weights, 0.10, version, 3)
    here = statistics_of_set_tables(set_tables_of_every_split(*arguments)[0], INDETERMINATE, SEVERE, NORMAL)
    there = statistics_of_tables(tables_of_every_split(*arguments)[0])
    assert same(here["share_sent_to_review"], 1 - there["share_of_sets_of_one"])
    assert same(here["accuracy_among_accepted"], there["accuracy_among_sets_of_one"])
    assert same(here["share_of_misclassified_sent_to_review"], there["share_of_wrong_without_a_set_of_one"])
    assert same(here["share_of_correct_accepted"], there["share_of_right_with_a_set_of_one"])
    assert same(here["share_by_set"][..., 0], there["share_of_empty_sets"])


def test_with_one_q_hat_for_all_classes_a_set_of_one_holds_the_predicted_class():
    probabilities, labels, calibration, evaluation, weights = made_up_study(seed=11)
    tables, _thresholds = set_tables_of_every_split(
        scores_of_every_class(probabilities), labels, probabilities.argmax(axis=1), calibration, evaluation, weights, 0.10, MARGINAL, 3)
    statistics = statistics_of_set_tables(tables, INDETERMINATE, SEVERE, NORMAL)
    assert same(statistics["share_of_sets_of_one_without_the_predicted_class"], [0.0, 0.0, 0.0])


# --------------------------------------------------------------------------- the statistics as one row of named numbers

def test_the_names_and_the_numbers_are_in_the_same_order():
    names = names_of_the_numbers(AXES_OF_EACH_SET_STATISTIC, 3)
    row = numbers_in_one_row(AXES_OF_EACH_SET_STATISTIC, statistics_of_the_twelve_images())
    assert len(names) == len(row) == 90 and len(set(names)) == 90
    of = dict(zip(names, row))
    assert of[("coverage", None, None, None)] == 9 / 12
    assert of[("coverage_by_true", None, SEVERE, None)] == 2 / 4
    assert of[("count_by_set", None, None, 5)] == 1                               # {Normal, Severe}: image 5
    assert of[("count_by_true_and_set", None, INDETERMINATE, 6)] == 1             # truly Indeterminate, {Indeterminate, Severe}: image 6
    assert of[("share_of_set_within_true", None, NORMAL, 1)] == 2 / 4
    assert of[("share_of_reviewed_by_true", None, INDETERMINATE, None)] == 2 / 6
    assert of[("of_the_class_not_to_miss_accepted_as_another", None, None, None)] == 1 / 4

    names = names_of_the_numbers(AXES_OF_EACH_CONFUSION_STATISTIC, 3)
    row = numbers_in_one_row(AXES_OF_EACH_CONFUSION_STATISTIC, statistics_of_confusion_tables(confusion_table_of_the_twelve_images()))
    assert len(names) == len(row) == 22 and len(set(names)) == 22
    of = dict(zip(names, row))
    assert of[("count_by_predicted_and_true", 0, 2, None)] == 2                   # predicted Normal, truly Severe: images 5 and 11
    assert of[("specificity", None, NORMAL, None)] == 5 / 8
    assert of[("negative_predictive_value", None, SEVERE, None)] == 7 / 9
