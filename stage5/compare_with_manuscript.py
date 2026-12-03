"""
Compare the generated tables with the tables typed in the manuscript, cell by cell.

Why this file exists
--------------------
A table typed in the manuscript is text that was copied from saved outputs by hand or by scratch
scripts. This script finds every place where a typed table and its generated twin differ, so that
each difference can be looked at. A table that the manuscript reads from its generated file
(\\input{generated/<document>/<label>} in place of the typed `tabular`) cannot differ from it, and
is reported as such.

How a table is found and compared
---------------------------------
A table of the manuscript is found by its \\label. The `tabular` environment that follows the
label is cut into rows (at every \\\\ and at every rule such as \\midrule) and each row into cells
(at every &). The generated .tex file is cut up the same way. Spaces are ignored, and so is the
difference between 3{,}300 and 3,300, which print the same. Everything else must be the same
text, cell for cell.

What it prints
--------------
For each table one line: read from the generated file, identical, how many cells differ, or that
the manuscript has no table with that label yet. Then every differing cell with both texts. It changes nothing.

Usage
-----
    python stage5/compare_with_manuscript.py --tables-folder <folder written by make_tables.py> \\
        --main-tex <main.tex> --supplement-tex <supplement.tex> [--report <file to write the lines to>]
"""

import argparse
import csv
import os
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

RULES = [r"\toprule", r"\midrule", r"\bottomrule", r"\addlinespace"]
RULE_WITH_ARGUMENTS = re.compile(r"\\cmidrule(\([a-z]*\))?\{[0-9]+-[0-9]+\}")
START_OF_TABULAR = re.compile(r"\\begin\{tabular\}\{[^{}]*\}")
END_OF_ROW = re.compile(r"\\\\(\[[^\]]*\])?")
COMMENT = re.compile(r"(?<!\\)%.*")
ROW_BREAK = "\x00"


def without_comments(text):
    return "\n".join(COMMENT.sub("", line) for line in text.split("\n"))


def tabular_after_label(tex_text, label):
    """The text of the first tabular environment after \\label{<label>}, from \\begin{tabular} to \\end{tabular}."""
    tex_text = without_comments(tex_text)
    marker = "\\label{" + label + "}"
    if tex_text.count(marker) != 1:
        raise ValueError(f"expected exactly one {marker}, found {tex_text.count(marker)}")
    start = tex_text.index("\\begin{tabular}", tex_text.index(marker))
    end = tex_text.index("\\end{tabular}", start) + len("\\end{tabular}")
    return tex_text[start:end]


def reads_the_generated_file(tex_text, document, label):
    """
    True when, after \\label{<label>}, the manuscript has \\input{generated/<document>/<label>} and not a typed
    tabular: whichever of the two comes first after the label decides.
    """
    tex_text = without_comments(tex_text)
    after_the_label = tex_text[tex_text.index("\\label{" + label + "}"):]
    position_of_input = after_the_label.find("\\input{generated/" + document + "/" + label + "}")
    position_of_tabular = after_the_label.find("\\begin{tabular}")
    if position_of_input == -1:
        return False
    return position_of_tabular == -1 or position_of_input < position_of_tabular


def rows_of_cells(tabular_text):
    """Cut a tabular environment into rows, and each row into cells with the spaces taken out of their ends.

    A rule (\\midrule and the like) is a row of its own with one cell. The first row is the
    \\begin{tabular}{...} line and the last is \\end{tabular}.
    """
    text = without_comments(tabular_text).replace("{,}", ",")
    for rule in RULES:
        text = text.replace(rule, ROW_BREAK + rule + ROW_BREAK)
    text = RULE_WITH_ARGUMENTS.sub(lambda found: ROW_BREAK + found.group(0) + ROW_BREAK, text)
    text = END_OF_ROW.sub(lambda found: " " + found.group(0) + ROW_BREAK, text)
    text = START_OF_TABULAR.sub(lambda found: found.group(0) + ROW_BREAK, text)
    text = text.replace("\\end{tabular}", ROW_BREAK + "\\end{tabular}")
    rows = []
    for row_text in text.split(ROW_BREAK):
        row_text = " ".join(row_text.split())
        if row_text == "":
            continue
        rows.append([" ".join(cell.split()) for cell in row_text.split("&")])
    return rows


def differences_between(manuscript_rows, generated_rows):
    """A list of (row number, column number, text in the manuscript, generated text) for every cell that differs.

    Rows and columns are counted from 1. If the two tables do not have the same number of rows, or a
    row does not have the same number of cells, that is reported as one difference for the table or the row.
    """
    if len(manuscript_rows) != len(generated_rows):
        return [(0, 0, f"{len(manuscript_rows)} rows", f"{len(generated_rows)} rows")]
    differences = []
    for row_number, (manuscript_row, generated_row) in enumerate(zip(manuscript_rows, generated_rows), start=1):
        if len(manuscript_row) != len(generated_row):
            differences.append((row_number, 0, " & ".join(manuscript_row), " & ".join(generated_row)))
            continue
        for column_number, (typed, generated) in enumerate(zip(manuscript_row, generated_row), start=1):
            if typed != generated:
                differences.append((row_number, column_number, typed, generated))
    return differences


def generated_tables_in(tables_folder):
    """(document, name, path of the .tex file) for every generated table, in the order of the folder listing."""
    found = []
    for document in ["main", "supplement"]:
        folder = os.path.join(tables_folder, document)
        for file_name in sorted(os.listdir(folder)):
            if file_name.endswith(".tex"):
                found.append((document, file_name[:-len(".tex")], os.path.join(folder, file_name)))
    return found


def comparison_lines(tables_folder, tex_text_of_each_document):
    """The lines of the comparison, and the number of tables that differ."""
    summary, details, tables_that_differ = [], [], 0
    for document, name, tex_path in generated_tables_in(tables_folder):
        with open(tex_path) as tex_file:
            generated_rows = rows_of_cells(tex_file.read())
        if "\\label{" + name + "}" not in without_comments(tex_text_of_each_document[document]):
            summary.append(f"  {document:<10} {name:<38} not in the manuscript (no table has this label)")
            continue
        if reads_the_generated_file(tex_text_of_each_document[document], document, name):
            summary.append(f"  {document:<10} {name:<38} read from the generated file (\\input)")
            continue
        manuscript_rows = rows_of_cells(tabular_after_label(tex_text_of_each_document[document], name))
        differences = differences_between(manuscript_rows, generated_rows)
        cells = sum(len(row) for row in generated_rows)
        if len(differences) == 0:
            summary.append(f"  {document:<10} {name:<38} identical ({cells} cells)")
            continue
        tables_that_differ += 1
        summary.append(f"  {document:<10} {name:<38} {len(differences)} of {cells} cells differ")
        details.append(f"{document}, {name}")
        for row_number, column_number, typed, generated in differences:
            if row_number == 0:
                details.append(f"    the manuscript's table has {typed}, the generated table has {generated}")
                continue
            first_cells = " | ".join(cell for cell in generated_rows[row_number - 1][:3] if cell != "")
            where = f"row {row_number}" + (f", column {column_number}" if column_number > 0 else ", number of cells")
            details.append(f"    {where} ({first_cells})")
            details.append(f"        manuscript: {typed}")
            details.append(f"        generated:  {generated}")
    return summary + [""] + details, tables_that_differ


NAME_USED = re.compile(r"\\fromtable\{([^{}]*)\}")


def names_used_in(tex_text):
    """The names of the numbers a manuscript asks for with \\fromtable{name}, each once, in the order of first use."""
    return list(dict.fromkeys(NAME_USED.findall(without_comments(tex_text))))


def numbers_lines(tables_folder, tex_text_of_each_document):
    """One line for each document on the names it uses, and the names that numbers.csv does not have."""
    with open(os.path.join(tables_folder, "numbers.csv"), newline="") as csv_file:
        defined = {row["name"] for row in csv.DictReader(csv_file)}
    lines, not_defined = [], 0
    for document, tex_text in tex_text_of_each_document.items():
        used = names_used_in(tex_text)
        missing = [name for name in used if name not in defined]
        not_defined += len(missing)
        lines.append(f"  {document:<10} uses {len(used)} of the {len(defined)} named numbers; not defined: {len(missing)}")
        lines += [f"      no number named {name!r}" for name in missing]
    return lines, not_defined


def main():
    parser = argparse.ArgumentParser(description="Compare the generated tables with the tables typed in the manuscript.")
    parser.add_argument("--tables-folder", required=True, help="the folder written by stage5/make_tables.py")
    parser.add_argument("--main-tex", required=True, help="the manuscript's main .tex file")
    parser.add_argument("--supplement-tex", required=True, help="the supplement's .tex file")
    parser.add_argument("--report", help="also write the lines to this file (it must not exist yet)")
    command_line = parser.parse_args()
    tex_text_of_each_document = {}
    for document, path in [("main", command_line.main_tex), ("supplement", command_line.supplement_tex)]:
        with open(path) as tex_file:
            tex_text_of_each_document[document] = tex_file.read()
    lines, tables_that_differ = comparison_lines(command_line.tables_folder, tex_text_of_each_document)
    not_in_the_manuscript = sum(1 for line in lines if "not in the manuscript" in line)
    read_from_file = sum(1 for line in lines if "read from the generated file" in line)
    typed = len(generated_tables_in(command_line.tables_folder)) - not_in_the_manuscript - read_from_file
    lines.append(f"RESULT: {read_from_file} tables are read from their generated file; of the {typed} typed tables "
                 f"{typed - tables_that_differ} are identical to the generated ones, {tables_that_differ} differ; "
                 f"{not_in_the_manuscript} generated tables are not in the manuscript.")
    lines_of_the_numbers, not_defined = numbers_lines(command_line.tables_folder, tex_text_of_each_document)
    lines += ["", "Numbers of the running text (\\fromtable):"] + lines_of_the_numbers
    lines.append(f"RESULT: {not_defined} names used in the manuscript are not defined in numbers.csv.")
    print("\n".join(lines))
    if command_line.report:
        with open(command_line.report, "x") as report_file:
            report_file.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
