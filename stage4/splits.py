"""
Splitting `test2` into calibration and evaluation, by woman, many times.

Why this file exists
--------------------
The paper used one split of `test2`, by image: 237 of its 309 calibration women also had images
in the evaluation part (handoff A1). The reviewers asked that every partition be independent at
the level of the patient (their item 1).

Chris decided on 2026-11-18: 100 splits, by woman, so that no woman is ever on both sides; one
fifth for calibration; stratified for class.

How a split is drawn (analysis plan, section 9.2)
-------------------------------------------------
  * A woman is the `woman` column of the input list (study together with ID).
  * A split by woman needs one class per woman. A woman's stratum is the most severe label among
    her images (label 2 before 1 before 0).
  * In each stratum, the women are put in alphabetical order (so that the result does not depend
    on the order of the rows), and one fifth of them, rounded to the nearest whole number, are
    drawn at random for calibration. All images of a woman go where she goes.
  * Split number s is drawn from its own stream of random numbers, derived from one recorded
    seed and s. So split 17 is the same split whether 20 or 100 splits are drawn, and the same
    100 splits serve every model.

Nothing here prints a woman or an image. `write_splits` writes the women of every split to a
file that stays on the server.
"""

import csv
import math

import numpy as np

# Each use of random numbers in the analysis has a purpose number, as in stage2/seeding.py, so
# that the splits and the resampling of women never share a stream.
PURPOSE_SPLIT = 1
PURPOSE_RESAMPLING_OF_WOMEN = 2

SPLIT_FILE_COLUMNS = ["split", "woman", "stratum", "side"]
CALIBRATION = "calibration"
EVALUATION = "evaluation"


def stratum_of_each_woman(women_of_images, labels_of_images):
    """The stratum of every woman: the most severe label among her images.

    Example: a woman with images labelled 0 and 2 is in stratum 2.
    Returns a dictionary from woman to stratum.
    """
    stratum = {}
    for woman, label in zip(women_of_images, labels_of_images):
        label = int(label)
        if woman not in stratum or label > stratum[woman]:
            stratum[woman] = label
    return stratum


def women_with_more_than_one_label(women_of_images, labels_of_images):
    """How many women have images with different labels. For them the stratum is not the label of every image."""
    labels_of_woman = {}
    for woman, label in zip(women_of_images, labels_of_images):
        labels_of_woman.setdefault(woman, set()).add(int(label))
    return sum(1 for labels in labels_of_woman.values() if len(labels) > 1)


def number_of_calibration_women(number_of_women_in_stratum, calibration_share):
    """The share of a stratum that calibrates, rounded to the nearest whole number (a half is rounded up).

    Examples with a share of one fifth: 10 women -> 2;  7 -> 1 (1.4);  8 -> 2 (1.6);  2 -> 0 (0.4).

    The small addition guards against a half coming out a hair below itself and being rounded
    down: 0.29 * 50 is 14.5 and comes out as 14.499999999999998. With a share of one fifth no
    half can occur, so there the addition changes nothing.
    """
    return int(math.floor(number_of_women_in_stratum * calibration_share + 0.5 + 1e-9))


def random_numbers_for(analysis_seed, purpose, number):
    """A stream of random numbers of its own for one purpose and one number (a split, for example)."""
    return np.random.default_rng([analysis_seed, purpose, number, 0])


def draw_one_split(stratum_of_woman, calibration_share, random_generator):
    """Draw the calibration women of one split. Returns them as a set; every other woman evaluates."""
    calibration_women = set()
    for stratum in sorted(set(stratum_of_woman.values())):
        women = sorted(woman for woman, stratum_of_this_woman in stratum_of_woman.items() if stratum_of_this_woman == stratum)
        number = number_of_calibration_women(len(women), calibration_share)
        chosen_positions = random_generator.choice(len(women), size=number, replace=False)
        calibration_women.update(women[position] for position in chosen_positions)
    return calibration_women


def draw_splits(stratum_of_woman, calibration_share, number_of_splits, analysis_seed):
    """Draw the calibration women of every split. Returns a list with one set per split."""
    return [
        draw_one_split(stratum_of_woman, calibration_share, random_numbers_for(analysis_seed, PURPOSE_SPLIT, split_number))
        for split_number in range(number_of_splits)
    ]


def images_that_calibrate(women_of_images, calibration_women):
    """For each image, True if its woman calibrates in this split."""
    return np.array([woman in calibration_women for woman in women_of_images], dtype=bool)


def check_no_woman_is_on_both_sides(women_of_images, image_calibrates):
    """Stop if a woman has an image in the calibration part and another in the evaluation part.

    With the functions above this cannot happen, because an image's side is looked up by its
    woman. The check does not rely on that: it looks at the images' sides themselves.
    """
    women_in_calibration = {woman for woman, calibrates in zip(women_of_images, image_calibrates) if calibrates}
    women_in_evaluation = {woman for woman, calibrates in zip(women_of_images, image_calibrates) if not calibrates}
    women_on_both_sides = len(women_in_calibration & women_in_evaluation)
    if women_on_both_sides > 0:
        raise ValueError(f"{women_on_both_sides} women have images in both the calibration and the evaluation part of a split")


def describe_splits(women_of_images, labels_of_images, splits, number_of_classes):
    """Counts that describe the splits, for the record. No woman is named."""
    stratum_of_woman = stratum_of_each_woman(women_of_images, labels_of_images)
    labels = np.asarray(labels_of_images)
    women_per_split = [len(calibration_women) for calibration_women in splits]
    images_per_split = []
    images_of_each_class_per_split = [[] for _ in range(number_of_classes)]
    for calibration_women in splits:
        calibrates = images_that_calibrate(women_of_images, calibration_women)
        images_per_split.append(int(calibrates.sum()))
        for class_number in range(number_of_classes):
            images_of_each_class_per_split[class_number].append(int((calibrates & (labels == class_number)).sum()))
    women_in_each_stratum = {str(stratum): sum(1 for s in stratum_of_woman.values() if s == stratum)
                             for stratum in sorted(set(stratum_of_woman.values()))}

    def smallest_mean_largest(values):
        return {"smallest": int(min(values)), "mean": float(np.mean(values)), "largest": int(max(values))}

    return {
        "number_of_splits": len(splits),
        "women": len(stratum_of_woman),
        "images": len(labels),
        "women_in_each_stratum": women_in_each_stratum,
        "women_with_images_of_more_than_one_label": women_with_more_than_one_label(women_of_images, labels_of_images),
        "calibration_women_in_a_split": smallest_mean_largest(women_per_split),
        "calibration_images_in_a_split": smallest_mean_largest(images_per_split),
        "calibration_images_of_each_class_in_a_split": {
            str(class_number): smallest_mean_largest(images_of_each_class_per_split[class_number])
            for class_number in range(number_of_classes)
        },
        "different_splits": len({frozenset(calibration_women) for calibration_women in splits}),
    }


def write_splits(split_csv, stratum_of_woman, splits):
    """Write every woman's side in every split. The file names women: it stays on the server."""
    with open(split_csv, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=SPLIT_FILE_COLUMNS)
        writer.writeheader()
        for split_number, calibration_women in enumerate(splits):
            for woman in sorted(stratum_of_woman.keys()):
                writer.writerow({
                    "split": split_number,
                    "woman": woman,
                    "stratum": stratum_of_woman[woman],
                    "side": CALIBRATION if woman in calibration_women else EVALUATION,
                })
