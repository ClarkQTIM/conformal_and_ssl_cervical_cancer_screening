"""
The two tables that describe the data: the partitions, and Test Set 2 by study.
"""

from stage5.formatting import fixed, whole
from stage5.names import BOTTOMRULE, MIDRULE, TOPRULE, bold, tabular
from stage5.saved_outputs import CLASS_NAMES
from stage5.table_files import GeneratedTable, tex_row

# The partitions as they are named in the label table, and as the paper names them.
PARTITIONS = [("train", "Training"), ("val", "Validation"), ("test", "Test Set 1"), ("test2", "Test Set 2")]


def dataset_partitions(input_list_report, analysis_record):
    """Women, images and images of each class in each partition (main text, label dataset_partitions).

    Read from the report that stage 2 wrote when it built the input list. The report counts the
    rows of the label table; the table is of those counts only if every row went into the input
    list, so the function stops if a row was left out. Two links tie the report to the analyses:
    it must be the report of the input list that every model was predicted from (by the hash of
    the list), and its counts of the analysed partition must be the ones in the analysis record.
    """
    lists_of_the_models = {model["input_list_sha256"] for model in analysis_record["models"]}
    if lists_of_the_models != {input_list_report["input_list_sha256"]}:
        raise ValueError("the report is not of the input list the models were predicted from: the hashes differ")
    if input_list_report["rows_with_a_problem"] != 0 or \
            input_list_report["rows_in_the_input_list"] != input_list_report["rows_in_the_table"]:
        raise ValueError("the input list does not hold every row of the label table, so the counts of the table "
                         "are not the counts of the images used")
    counts = input_list_report["table_counts_by_partition"]
    if sorted(counts) != sorted(name for name, _ in PARTITIONS):
        raise ValueError(f"the partitions are {sorted(counts)}; the table is written for {[name for name, _ in PARTITIONS]}")
    columns = ["partition", "women", "images"] + [f"images_{name}" for name in CLASS_NAMES]
    rows = []
    for name_in_the_table, name_in_the_paper in PARTITIONS:
        of_partition = counts[name_in_the_table]
        row = {"partition": name_in_the_paper, "women": whole(str(of_partition["women"])),
               "images": whole(str(of_partition["images"]))}
        for label, class_name in enumerate(CLASS_NAMES):
            row[f"images_{class_name}"] = whole(str(of_partition["images by class"][str(label)]))
        rows.append(row)

    analysed = counts[analysis_record["partition"]]
    as_analysed = analysis_record["as_analysed"]
    same = (analysed["women"] == as_analysed["women"] and analysed["images"] == as_analysed["images"] and
            all(analysed["images by class"][str(label)] == as_analysed["images_by_class"][class_name]
                for label, class_name in enumerate(CLASS_NAMES)))
    if not same:
        raise ValueError(f"the input list report and the analysis record count the partition "
                         f"{analysis_record['partition']} differently: {analysed} against {as_analysed}")

    lines = [TOPRULE,
             tex_row([bold("Partition"), bold("Women"), bold("Images")] + [bold(name) for name in CLASS_NAMES]),
             MIDRULE]
    lines += [tex_row([row[column] for column in columns]) for row in rows]
    lines += [BOTTOMRULE]
    return GeneratedTable("dataset_partitions", "main", columns, rows, tabular("lrrrrr", lines))


def test2_by_study(counts_by_study, analysis_record):
    """Images and women of each study in the analysed partition, by class (main text, label test2_by_study).

    The rows of the studies are the counts saved by the by-study analysis. The last row, of all
    studies together, is taken from the analysis record of the six experiments, and must be the
    sum of the rows above it.
    """
    image_columns = [f"images_truly_{name}" for name in CLASS_NAMES]
    women_columns = [f"women_whose_most_severe_label_is_{name}" for name in CLASS_NAMES]
    columns = ["study", "images", "women"] + image_columns + women_columns
    rows = [{column: (saved[column] if column == "study" else whole(saved[column])) for column in columns}
            for saved in counts_by_study]

    as_analysed, women_in_each_stratum = analysis_record["as_analysed"], analysis_record["splits"]["women_in_each_stratum"]
    of_all = {"study": "All", "images": as_analysed["images"], "women": as_analysed["women"]}
    for label, class_name in enumerate(CLASS_NAMES):
        of_all[f"images_truly_{class_name}"] = as_analysed["images_by_class"][class_name]
        of_all[f"women_whose_most_severe_label_is_{class_name}"] = women_in_each_stratum[str(label)]
    for column in columns[1:]:
        sum_of_the_studies = sum(int(saved[column]) for saved in counts_by_study)
        if sum_of_the_studies != of_all[column]:
            raise ValueError(f"{column}: the studies add up to {sum_of_the_studies}, the analysis record says {of_all[column]}")
        of_all[column] = whole(str(of_all[column]))
    rows.append({column: of_all[column] for column in columns})

    lines = [TOPRULE,
             r" & & & \multicolumn{3}{c}{\textbf{Images}} & \multicolumn{3}{c}{\textbf{Women}} \\",
             r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}",
             tex_row([bold("Study"), bold("Images"), bold("Women")] + [bold("Normal"), bold("Indet."), bold("Severe")] * 2),
             MIDRULE]
    lines += [tex_row([row[column] for column in columns]) for row in rows[:-1]]
    lines += [MIDRULE, tex_row([rows[-1][column] for column in columns]), BOTTOMRULE]
    return GeneratedTable("test2_by_study", "main", columns, rows, tabular("lcccccccc", lines))


def calibration_images(analysis_record):
    """How many calibration images of each true class a split has: the mean over the splits, the smallest
    and the largest number (supplement, label calibration_images). With one threshold per class, the
    threshold of a class is set from the calibration images of that class alone, so these numbers say
    how much each threshold rests on. Read from the record of the six experiments, which counted them
    when it drew the splits."""
    splits = analysis_record["splits"]
    columns = ["true_class", "mean", "smallest", "largest"]
    of_each_class = [(class_name, splits["calibration_images_of_each_class_in_a_split"][str(label)])
                     for label, class_name in enumerate(CLASS_NAMES)]
    of_all = splits["calibration_images_in_a_split"]
    # In every split the classes add up to all calibration images, so their means do too (to the rounding of the record).
    sum_of_means = sum(counted["mean"] for _, counted in of_each_class)
    if abs(sum_of_means - of_all["mean"]) > 0.02:
        raise ValueError(f"the classes have {sum_of_means} calibration images on average, all classes together {of_all['mean']}")
    rows = [{"true_class": name, "mean": fixed(str(counted["mean"]), 1), "smallest": whole(str(counted["smallest"])),
             "largest": whole(str(counted["largest"]))} for name, counted in of_each_class + [("All", of_all)]]
    lines = [TOPRULE, tex_row([bold("True class"), bold("Mean"), bold("Smallest"), bold("Largest")]), MIDRULE]
    lines += [tex_row([row[column] for column in columns]) for row in rows[:-1]]
    lines += [MIDRULE, tex_row([rows[-1][column] for column in columns]), BOTTOMRULE]
    return GeneratedTable("calibration_images", "supplement", columns, rows, tabular("lccc", lines))
