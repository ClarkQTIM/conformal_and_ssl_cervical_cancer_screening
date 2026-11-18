"""
Made-up prediction folders for the tests of the analysis (stage4).

A prediction folder is what `stage3/predict.py` writes for one model: `predictions.csv` and
`prediction_record.json`. The folders made here hold made-up women, made-up labels and made-up
probabilities, written with the real writer of the prediction file, and a record with the
entries the analysis reads.

Nothing here is patient data. Every woman and image is named MADE_UP.
"""

import json
import os

import numpy as np

from common.run_records import sha256_of_file
from stage3.prediction_file import build_prediction_row, write_prediction_file

NUMBER_OF_PASSES = 3
CLASS_NAMES = ["Normal", "Indeterminate", "Severe"]


def made_up_images(number_of_women, seed, share_of_each_class=(0.55, 0.25, 0.20)):
    """Made-up women with one to three images each. Returns a list of input-list rows (the columns a prediction file copies).

    Every image of a woman usually has her label; about one woman in ten has one image with another label.
    About one image in twenty has `box_was_cut` 1.
    """
    random_generator = np.random.default_rng(seed)
    rows = []
    for woman_number in range(number_of_women):
        label_of_woman = int(random_generator.choice(3, p=share_of_each_class))
        number_of_images = int(random_generator.choice([1, 2, 3], p=[0.45, 0.35, 0.20]))
        for image_number in range(number_of_images):
            label = label_of_woman
            if image_number == 1 and random_generator.random() < 0.2:
                label = int((label_of_woman + 1) % 3)
            rows.append({
                "image_name": f"MADE_UP_{woman_number:04d}_{image_number}.jpg",
                "partition": "test2",
                "label": label,
                "woman": f"MADE_UP|{woman_number:04d}",
                "box_was_cut": int(random_generator.random() < 0.05),
            })
    return rows


def made_up_passes(rows, seed, sharpness):
    """Made-up Monte Carlo passes for every image: for each image, NUMBER_OF_PASSES lists of three probabilities.

    `sharpness` says how strongly the made-up network leans towards the true class: 0 is a
    network that knows nothing, 2 is a good one.
    """
    random_generator = np.random.default_rng(seed)
    passes_of_each_image = []
    for row in rows:
        logits = random_generator.normal(size=3)
        logits[row["label"]] += sharpness
        passes = []
        for _ in range(NUMBER_OF_PASSES):
            noisy = logits + 0.1 * random_generator.normal(size=3)
            # rounded to float32 and back, as real probabilities come out of a 32-bit softmax
            probabilities = np.float32(np.exp(noisy) / np.exp(noisy).sum()).astype(np.float64)
            passes.append([float(value) for value in probabilities])
        passes_of_each_image.append(passes)
    return passes_of_each_image


def write_made_up_prediction_folder(predictions_folder, run_name, architecture, arm, rows, passes_of_each_image, seed=0,
                                    order_seed=None, maximum_number_of_images_per_class=None, input_list_sha256="made-up list"):
    """Write one model's `predictions.csv` and `prediction_record.json`. Returns the folder.

    The rows are written in a shuffled order if `order_seed` is given, so that tests can show the
    analysis joins models by image name and not by the order of rows.
    """
    folder = os.path.join(predictions_folder, run_name)
    os.makedirs(folder)
    order = np.arange(len(rows))
    if order_seed is not None:
        order = np.random.default_rng(order_seed).permutation(len(rows))
    prediction_rows = [
        build_prediction_row(rows[position], passes_of_each_image[position][0], passes_of_each_image[position])
        for position in order
    ]
    prediction_csv = os.path.join(folder, "predictions.csv")
    write_prediction_file(prediction_csv, prediction_rows, 3, NUMBER_OF_PASSES)
    record = {
        "prediction_file": "predictions.csv",
        "prediction_file_sha256": sha256_of_file(prediction_csv),
        "git_commit": "made-up commit of the prediction",
        "model": {
            "run_name": run_name, "architecture": architecture, "arm": arm, "seed": seed,
            "best_metric_epoch": 3, "epochs_completed": 5, "best_metric_model_weights_sha256": "made-up weights",
        },
        "input_list": {
            "input_list_sha256": input_list_sha256, "partition": rows[0]["partition"],
            "maximum_number_of_images_per_class": maximum_number_of_images_per_class,
        },
        "monte_carlo": {"passes": NUMBER_OF_PASSES},
        "rows_written": len(prediction_rows),
    }
    with open(os.path.join(folder, "prediction_record.json"), "w") as record_file:
        json.dump(record, record_file, indent=2, sort_keys=True)
    return folder


def made_up_analysis_config(predictions_folder, output_folder, models, number_of_splits=8, number_of_resamplings=40):
    """An analysis config for made-up predictions. `models` as in a real config."""
    return {
        "smoke_test": False,
        "predictions_folder": predictions_folder,
        "partition": "test2",
        "class_names": list(CLASS_NAMES),
        "monte_carlo_passes": NUMBER_OF_PASSES,
        "models": models,
        "leave_out_images_whose_box_was_cut": False,
        "alpha": 0.10,
        "calibration_share": 0.2,
        "number_of_splits": number_of_splits,
        "number_of_resamplings_of_women": number_of_resamplings,
        "analysis_seed": 0,
        "classes_of_experiment_1": ["Normal", "Severe"],
        "classes_of_experiment_4": ["Normal", "Severe"],
        "tested_statistic_of_the_central_claim": "error_detection_by_length_of_nonempty_sets",
        "output_folder": output_folder,
    }
