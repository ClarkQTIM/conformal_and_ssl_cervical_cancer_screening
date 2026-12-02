"""Draw the paper's Figures 1 and 2 from a finished analysis of the six experiments.

Figure 1 (experiment E3): for one model, predicted class against true class; each cell holds the mean
length of the prediction sets (over the sets that are not empty) with its 95 % interval from the
resampling of the women, and the number of evaluation images; mean and number are averaged over the splits. One picture is written for each model of the analysis.

Figure 2 (experiment E5): for one model, one panel for each predicted class; in it one bar for each
length of the prediction set, divided by the true classes of the images with that prediction and
that length; above each bar the number of evaluation images, averaged over the splits.

Nothing is computed here. Every number in a picture is read from the `numbers.csv` that
`stage4/six_experiments.py` wrote, so the pictures show exactly what the tables show.

Usage:
    python stage4/paper_figures.py --analysis-folder <folder with numbers.csv> --output-folder <new folder>
        [--conformal-version marginal]

It writes `<architecture>_<arm>_setlength_heatmap.png` and `<architecture>_<arm>_stacked_gt_dist.png` for each model, and `figures_record.json`, which
names the numbers file it read and its SHA-256, the git commit of the code, and the SHA-256 of this script.
Like the other scripts, it refuses to start when the clone holds a changed or untracked file.
"""
import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files; no screen is needed
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from common.run_records import current_git_commit_of_clean_repo  # noqa: E402

SCRIPT_IN_REPO = "stage4/paper_figures.py"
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


SHARE_OF_TRUE = "share_of_true_by_predicted_and_length"
IMAGES_AT_LENGTH = "count_by_predicted_and_length"
SET_LENGTHS = ["1", "2", "3"]
# One colour for each true class, the same in every panel and picture. The three were checked for
# readers with colour-vision deficiencies; the white gaps between the parts help in a grey print.
COLOUR_OF_TRUE_CLASS = {"Normal": "#2a78d6", "Indeterminate": "#eb6834", "Severe": "#1baf7a"}


def read_bars(numbers_path, conformal_version):
    """Return {(architecture, arm): {(predicted, length): {"images": ..., "shares": {true: ...}}}}."""
    bars = {}
    with open(numbers_path, newline="") as opened:
        for row in csv.DictReader(opened):
            if row["conformal_version"] != conformal_version or row["set_length"] not in SET_LENGTHS:
                continue
            model = (row["architecture"], row["arm"])
            bar = bars.setdefault(model, {}).setdefault((row["predicted_class"], row["set_length"]), {"shares": {}})
            if row["statistic"] == IMAGES_AT_LENGTH:
                bar["images"] = row["value"]
            elif row["statistic"] == SHARE_OF_TRUE:
                bar["shares"][row["true_class"]] = row["value"]
    return bars


def draw_stacked_bars(bars_of_model, output_path):
    """Draw the three panels of one model: for each predicted class, the true classes by set length."""
    figure, panels = plt.subplots(1, len(CLASS_ORDER), figsize=(12, 4.2), sharey=True)
    for panel, predicted in zip(panels, CLASS_ORDER):
        for position, length in enumerate(SET_LENGTHS):
            bar = bars_of_model[(predicted, length)]
            images = float(bar["images"])
            bottom = 0.0
            for true in CLASS_ORDER:
                share = bar["shares"].get(true, "")
                if share in ("", "nan"):
                    continue  # no image with this prediction and this length in any split
                share = float(share)
                panel.bar(position, share, bottom=bottom, width=0.7, color=COLOUR_OF_TRUE_CLASS[true],
                          edgecolor="white", linewidth=1.5)
                bottom += share
            panel.text(position, 1.03, f"N = {images:.0f}", ha="center", va="bottom", fontsize=11)
        panel.set_title(f"Predicted class: {predicted}", fontsize=12, pad=22)
        panel.set_xticks(range(len(SET_LENGTHS)), SET_LENGTHS)
        panel.set_xlabel("Prediction set length")
        panel.set_ylim(0, 1)
        for side in ["top", "right"]:
            panel.spines[side].set_visible(False)
    panels[0].set_ylabel("Proportion of ground-truth classes")
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLOUR_OF_TRUE_CLASS[true]) for true in CLASS_ORDER]
    # one legend for the three panels, below them, so that it covers no bar
    figure.legend(handles, CLASS_ORDER, title="Ground truth", loc="lower center", ncol=len(CLASS_ORDER), frameon=False,
                  bbox_to_anchor=(0.5, -0.02))
    figure.tight_layout(rect=(0, 0.1, 1, 1))
    figure.savefig(output_path, dpi=300)
    plt.close(figure)


def figures_record(numbers_path, conformal_version, pictures, git_commit):
    """Return what ties the pictures to their sources: the numbers file, and the code that drew them.

    Why the commit and the script's own SHA-256: until 2026-12-02 the record named the numbers file
    alone. Which version of this script had drawn the paper's pictures could then only be settled by
    comparing the times of files, which is not a record.
    """
    return {
        "numbers_file": os.path.abspath(numbers_path),
        "numbers_file_sha256": sha256_of_file(numbers_path),
        "conformal_version": conformal_version,
        "git_commit": git_commit,
        "script": SCRIPT_IN_REPO,
        "script_sha256": sha256_of_file(REPO_ROOT / SCRIPT_IN_REPO),
        "pictures": pictures,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--analysis-folder", required=True, help="a finished analysis: the folder that holds numbers.csv")
    parser.add_argument("--output-folder", required=True, help="a folder that does not exist yet")
    parser.add_argument("--conformal-version", default="marginal", choices=["marginal", "class_conditional"])
    arguments = parser.parse_args()
    git_commit = current_git_commit_of_clean_repo(REPO_ROOT)  # stops unless the code on disk is exactly a commit

    numbers_path = os.path.join(arguments.analysis_folder, "numbers.csv")
    cells = read_cells(numbers_path, arguments.conformal_version)
    os.makedirs(arguments.output_folder)  # stops if the folder exists: nothing is overwritten
    written = []
    for model in sorted(cells):
        check_cells_are_complete(model, cells[model])
        name = f"{model[0]}_{model[1]}_setlength_heatmap.png"
        draw_heatmap(cells[model], os.path.join(arguments.output_folder, name))
        written.append(name)
    bars = read_bars(numbers_path, arguments.conformal_version)
    for model in sorted(bars):
        for predicted in CLASS_ORDER:
            for length in SET_LENGTHS:
                if "images" not in bars[model].get((predicted, length), {}):
                    raise ValueError(f"{model}: no number of images for predicted {predicted} at set length {length}")
        name = f"{model[0]}_{model[1]}_stacked_gt_dist.png"
        draw_stacked_bars(bars[model], os.path.join(arguments.output_folder, name))
        written.append(name)
    record = figures_record(numbers_path, arguments.conformal_version, written, git_commit)
    with open(os.path.join(arguments.output_folder, "figures_record.json"), "w") as opened:
        json.dump(record, opened, indent=2)
    print(f"Wrote {len(written)} pictures and figures_record.json to {arguments.output_folder}.")


if __name__ == "__main__":
    main()
