"""
The prediction file: one row per image, with every probability in a column of its own.

Why this file exists
--------------------
In 2024 the predictions of a model were saved by `gray_zone/evaluate.py` (lines
86 to 99): the test table joined with a column `pred` (the plain pass, the three
probabilities written as a list in one cell) and 50 columns `mc_epistemic_0` to
`mc_epistemic_49` (the passes with dropout on, each again a list in one cell).
The mean of the 50 passes was not in the file. The old analysis code computed it
afterwards and attached it as `soft_mc_prediction`, and that is where the audit
found columns attached in file order to shuffled rows (handoff A4).

Chris decided on 2026-11-18 that every experiment uses the mean of the Monte
Carlo passes. So the redo writes that mean into the file itself, once, in three
columns that cannot be mistaken for anything else, and every probability is a
plain number in a column of its own.

The columns, for three classes and 50 passes
--------------------------------------------
    image_name, partition, label, woman, box_was_cut      copied from the input list (the partition is the true one, handoff A5)
    plain_p0, plain_p1, plain_p2                          one pass with dropout off
    mc_mean_p0, mc_mean_p1, mc_mean_p2                    the mean of the 50 passes below: WHAT THE EXPERIMENTS USE
    mc00_p0, mc00_p1, mc00_p2, ..., mc49_p2               each of the 50 passes with dropout on

`p0` is the probability of label 0, `p1` of label 1, `p2` of label 2.

The file holds one row per image with its label and its woman: it is patient-level
and stays on the server. Nothing in this module prints a row.
"""

import csv
import math

IDENTITY_COLUMNS = ["image_name", "partition", "label", "woman", "box_was_cut"]
PLAIN_PASS = "plain"
MONTE_CARLO_MEAN = "mc_mean"

# How far the three probabilities of one pass may be from adding up to 1. They come out of a
# softmax in 32-bit numbers, which adds up to 1 to about seven digits.
ALLOWED_DISTANCE_OF_A_SUM_FROM_ONE = 1e-5
# How far the stored mean may be from the mean of the stored passes. Both were written with every digit.
ALLOWED_DISTANCE_OF_THE_MEAN = 1e-12


def monte_carlo_pass_name(pass_number):
    """The name of one Monte Carlo pass in the column names: 'mc00' for the first, 'mc49' for the fiftieth."""
    return f"mc{pass_number:02d}"


def probability_columns(name, number_of_classes):
    """The columns that hold one set of probabilities, for example ['plain_p0', 'plain_p1', 'plain_p2']."""
    return [f"{name}_p{class_number}" for class_number in range(number_of_classes)]


def prediction_file_columns(number_of_classes, number_of_passes):
    """Every column of the file, in order."""
    columns = list(IDENTITY_COLUMNS)
    columns += probability_columns(PLAIN_PASS, number_of_classes)
    columns += probability_columns(MONTE_CARLO_MEAN, number_of_classes)
    for pass_number in range(number_of_passes):
        columns += probability_columns(monte_carlo_pass_name(pass_number), number_of_classes)
    return columns


def mean_of_passes(passes):
    """The mean of the Monte Carlo passes of one image, class by class.

    `passes` is a list with one entry per pass, each a list with one probability per class.
    Example with two passes and three classes: [[0.6, 0.3, 0.1], [0.2, 0.5, 0.3]] -> [0.4, 0.4, 0.2].
    """
    number_of_passes = len(passes)
    number_of_classes = len(passes[0])
    return [
        sum(one_pass[class_number] for one_pass in passes) / number_of_passes
        for class_number in range(number_of_classes)
    ]


def build_prediction_row(input_list_row, plain_probabilities, passes):
    """Put together one row of the file from a row of the input list and the image's probabilities."""
    row = {name: input_list_row[name] for name in IDENTITY_COLUMNS}
    number_of_classes = len(plain_probabilities)
    for column, value in zip(probability_columns(PLAIN_PASS, number_of_classes), plain_probabilities):
        row[column] = value
    for column, value in zip(probability_columns(MONTE_CARLO_MEAN, number_of_classes), mean_of_passes(passes)):
        row[column] = value
    for pass_number, one_pass in enumerate(passes):
        for column, value in zip(probability_columns(monte_carlo_pass_name(pass_number), number_of_classes), one_pass):
            row[column] = value
    return row


def write_prediction_file(prediction_csv, rows, number_of_classes, number_of_passes):
    """Write the rows as a CSV file. Probabilities are written with every digit, so reading gives back the same numbers."""
    columns = prediction_file_columns(number_of_classes, number_of_passes)
    with open(prediction_csv, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            if sorted(row.keys()) != sorted(columns):
                raise ValueError("a prediction row does not have exactly the columns of the file")
            written = {name: row[name] for name in IDENTITY_COLUMNS}
            for name in columns[len(IDENTITY_COLUMNS):]:
                written[name] = repr(float(row[name]))
            writer.writerow(written)


def check_one_set_of_probabilities(probabilities, what, row_number):
    """Stop unless these are probabilities: finite, between 0 and 1, adding up to 1."""
    for value in probabilities:
        if not math.isfinite(value) or value < 0.0 or value > 1.0:
            raise ValueError(f"row {row_number}: a probability of the {what} is not a number between 0 and 1")
    if abs(sum(probabilities) - 1.0) > ALLOWED_DISTANCE_OF_A_SUM_FROM_ONE:
        raise ValueError(f"row {row_number}: the probabilities of the {what} do not add up to 1")


def read_prediction_file(prediction_csv, number_of_classes, number_of_passes):
    """Read a prediction file and stop if anything about it is not as expected.

    Returns a list of rows. Each row is a dictionary with the identity columns (label and
    box_was_cut as whole numbers) and three more entries:
        "plain"     the probabilities of the plain pass, one per class
        "mc_mean"   the mean of the Monte Carlo passes, one per class
        "passes"    the Monte Carlo passes: one list per pass, each with one probability per class

    Checked: the columns are exactly the expected ones; no image appears twice; every label is a
    class; every set of probabilities is one (see above); and the stored mean is the mean of the
    stored passes. Row numbers in error messages count data rows from 1; no image name is printed.
    """
    columns = prediction_file_columns(number_of_classes, number_of_passes)
    rows = []
    image_names_seen = set()
    with open(prediction_csv, newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != columns:
            raise ValueError(
                f"the prediction file does not have exactly the expected columns "
                f"({number_of_classes} classes, {number_of_passes} Monte Carlo passes)"
            )
        for row_number, raw in enumerate(reader, start=1):
            if raw["image_name"] in image_names_seen:
                raise ValueError(f"row {row_number}: this image is in the prediction file more than once")
            image_names_seen.add(raw["image_name"])

            row = {name: raw[name] for name in IDENTITY_COLUMNS}
            row["label"] = int(raw["label"])
            row["box_was_cut"] = int(raw["box_was_cut"])
            if not (0 <= row["label"] < number_of_classes):
                raise ValueError(f"row {row_number}: the label is not one of the {number_of_classes} classes")

            row["plain"] = [float(raw[name]) for name in probability_columns(PLAIN_PASS, number_of_classes)]
            row["mc_mean"] = [float(raw[name]) for name in probability_columns(MONTE_CARLO_MEAN, number_of_classes)]
            row["passes"] = [
                [float(raw[name]) for name in probability_columns(monte_carlo_pass_name(pass_number), number_of_classes)]
                for pass_number in range(number_of_passes)
            ]

            check_one_set_of_probabilities(row["plain"], "plain pass", row_number)
            check_one_set_of_probabilities(row["mc_mean"], "Monte Carlo mean", row_number)
            for one_pass in row["passes"]:
                check_one_set_of_probabilities(one_pass, "Monte Carlo passes", row_number)
            for stored, recomputed in zip(row["mc_mean"], mean_of_passes(row["passes"])):
                if abs(stored - recomputed) > ALLOWED_DISTANCE_OF_THE_MEAN:
                    raise ValueError(f"row {row_number}: the stored Monte Carlo mean is not the mean of the stored passes")
            rows.append(row)
    if len(rows) == 0:
        raise ValueError("the prediction file has no rows")
    return rows
