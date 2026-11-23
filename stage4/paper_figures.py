"""Draw the paper's Figure 1 from a finished analysis of the six experiments.

Figure 1 (experiment E3): for one model, predicted class against true class; each cell holds the mean
length of the prediction sets (over the sets that are not empty) with its 95 % interval from the
resampling of the women, and the number of evaluation images; mean and number are averaged over the splits. One picture is written for each model of the analysis.

Nothing is computed here. Every number in a picture is read from the `numbers.csv` that
`stage4/six_experiments.py` wrote, so the pictures show exactly what the tables show.

Usage:
    python stage4/paper_figures.py --analysis-folder <folder with numbers.csv> --output-folder <new folder>
        [--conformal-version marginal]

It writes `<architecture>_<arm>_setlength_heatmap.png` for each model, and `figures_record.json`, which
names the numbers file it read and its SHA-256.
"""
import argparse
import csv
import hashlib
import json
import os

import matplotlib

matplotlib.use("Agg")  # draw to files; no screen is needed
import matplotlib.pyplot as plt

MEAN_LENGTH = "mean_length_of_nonempty_sets_by_predicted_and_true"
NUMBER_OF_IMAGES = "nonempty_sets_by_predicted_and_true"
CLASS_ORDER = ["Normal", "Indeterminate", "Severe"]

# One colour scale for every picture, so that two pictures can be compared by eye:
# a set holds one to three classes, so the mean length lies between 1 and 3.
SMALLEST_LENGTH = 1.0
LARGEST_LENGTH = 3.0
COLOUR_MAP = "Blues"  # one hue, light to dark: the darker the cell, the longer the sets


def sha256_of_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as opened:
        for block in iter(lambda: opened.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_cells(numbers_path, conformal_version):
    """Return {(architecture, arm): {(predicted, true): {"mean": ..., "images": ...}}} for one version."""
    cells = {}
    with open(numbers_path, newline="") as opened:
        for row in csv.DictReader(opened):
            if row["conformal_version"] != conformal_version:
                continue
            if row["statistic"] == MEAN_LENGTH:
                what = "mean"
            elif row["statistic"] == NUMBER_OF_IMAGES:
                what = "images"
            else:
                continue
            model = (row["architecture"], row["arm"])
            cell = (row["predicted_class"], row["true_class"])
            if what in cells.setdefault(model, {}).setdefault(cell, {}):
                raise ValueError(f"{numbers_path} has two rows for {model}, {cell}, {row['statistic']}")
            cells[model][cell][what] = row["value"]
            if what == "mean":
                # the 95 % interval of the mean, from the resampling of the women
                cells[model][cell]["interval_low"] = row["interval_low"]
                cells[model][cell]["interval_high"] = row["interval_high"]
    if not cells:
        raise ValueError(f"{numbers_path} has no row of the conformal version {conformal_version!r}")
    return cells


def check_cells_are_complete(model, cells_of_model):
    for predicted in CLASS_ORDER:
        for true in CLASS_ORDER:
            cell = cells_of_model.get((predicted, true), {})
            if "images" not in cell:
                raise ValueError(f"{model}: no number of images for predicted {predicted}, truly {true}")
            if "mean" not in cell:
                raise ValueError(f"{model}: no mean set length for predicted {predicted}, truly {true}")


def draw_heatmap(cells_of_model, output_path):
    """Draw the three by three picture of one model: rows are predicted classes, columns true classes."""
    figure, axes = plt.subplots(figsize=(4.6, 4.0))
    colour_of = matplotlib.colormaps[COLOUR_MAP]
    for row_index, predicted in enumerate(CLASS_ORDER):
        for column_index, true in enumerate(CLASS_ORDER):
            cell = cells_of_model[(predicted, true)]
            images = float(cell["images"])
            if cell["mean"] in ("", "nan"):
                # no image of this kind in any split: an empty, white cell that says so
                colour, text, share = "white", "none", 0.0
            else:
                mean = float(cell["mean"])
                share = (mean - SMALLEST_LENGTH) / (LARGEST_LENGTH - SMALLEST_LENGTH)
                colour = colour_of(share)
                text = (f"{mean:.2f}\n[{float(cell['interval_low']):.2f}, {float(cell['interval_high']):.2f}]"
                        f"\n(n = {images:.0f})")
            axes.add_patch(plt.Rectangle((column_index, row_index), 1, 1, facecolor=colour, edgecolor="white", linewidth=2))
            axes.text(column_index + 0.5, row_index + 0.5, text, ha="center", va="center", fontsize=9.5,
                      color="white" if share > 0.6 else "black")
    axes.set_xlim(0, len(CLASS_ORDER))
    axes.set_ylim(len(CLASS_ORDER), 0)  # the first predicted class at the top
    axes.set_xticks([index + 0.5 for index in range(len(CLASS_ORDER))], CLASS_ORDER)
    axes.set_yticks([index + 0.5 for index in range(len(CLASS_ORDER))], CLASS_ORDER, rotation=90, va="center")
    axes.set_xlabel("Ground truth")
    axes.set_ylabel("Predicted")
    axes.tick_params(length=0)
    for side in axes.spines.values():
        side.set_visible(False)
    axes.set_aspect("equal")
    scale = plt.cm.ScalarMappable(norm=plt.Normalize(SMALLEST_LENGTH, LARGEST_LENGTH), cmap=COLOUR_MAP)
    bar = figure.colorbar(scale, ax=axes, fraction=0.046, pad=0.04, ticks=[1.0, 1.5, 2.0, 2.5, 3.0])
    bar.set_label("Mean prediction set length")
    bar.outline.set_visible(False)
    figure.tight_layout()
    figure.savefig(output_path, dpi=300)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--analysis-folder", required=True, help="a finished analysis: the folder that holds numbers.csv")
    parser.add_argument("--output-folder", required=True, help="a folder that does not exist yet")
    parser.add_argument("--conformal-version", default="marginal", choices=["marginal", "class_conditional"])
    arguments = parser.parse_args()

    numbers_path = os.path.join(arguments.analysis_folder, "numbers.csv")
    cells = read_cells(numbers_path, arguments.conformal_version)
    os.makedirs(arguments.output_folder)  # stops if the folder exists: nothing is overwritten
    written = []
    for model in sorted(cells):
        check_cells_are_complete(model, cells[model])
        name = f"{model[0]}_{model[1]}_setlength_heatmap.png"
        draw_heatmap(cells[model], os.path.join(arguments.output_folder, name))
        written.append(name)
    record = {
        "numbers_file": os.path.abspath(numbers_path),
        "numbers_file_sha256": sha256_of_file(numbers_path),
        "conformal_version": arguments.conformal_version,
        "pictures": written,
    }
    with open(os.path.join(arguments.output_folder, "figures_record.json"), "w") as opened:
        json.dump(record, opened, indent=2)
    print(f"Wrote {len(written)} pictures and figures_record.json to {arguments.output_folder}.")


if __name__ == "__main__":
    main()
