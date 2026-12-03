# Stage 5: the tables of the paper, made from the saved outputs

Stage 4 saves every number with all its digits. Stage 5 turns those saved files into the tables
of the manuscript and of its supplement, so that no number in a table is typed or copied by hand.

## What it reads and writes

It reads, for each training seed, the saved files of the four analyses of stage 4 (`numbers.csv`,
`comparisons.csv`, `additions.csv`, `by_study.csv`, `sets_by_study.csv`, the two `counts_by_study.csv`
and the four records), and once the report of the input list of stage 2. All of these hold
aggregate numbers. It opens no prediction and no file with a row for an image or a woman.

It writes, into a new folder:

| File | What it is |
|---|---|
| `main/<label>.tex`, `supplement/<label>.tex` | one `tabular` environment for each table, named by the table's `\label` in the manuscript |
| `main/<label>.csv`, `supplement/<label>.csv` | the same cells, one printed number to a field |
| `numbers.tex`, `numbers.csv` | the numbers quoted in the running text, each defined from cells of the tables above |
| `tables_record.json` | the commit, the SHA-256 of every file read and of every file written |

The caption and the label of a table stay in the manuscript. The manuscript reads the body with
`\input{generated/main/<label>}` in place of the typed `tabular` environment.

## What it does to the numbers

It selects them, rounds them and lays them out. Four things go beyond selecting, and each is
written out in the function that does it:

- where a table gives a range over the six models, it takes the lowest and the highest;
- where the table over the seeds gives a count, it counts rows of `comparisons.csv`;
- the share of images whose set does not contain the true class is one minus the coverage;
- in the table `predicted_normal_by_study`, the saved counts of images predicted as Normal are added
  over the five studies, and the count of NHS is divided by that sum.

It computes no statistic, interval or p-value. Rounding is from the digits in the saved file, half
away from zero, and is done once (`formatting.py`).

Before it writes anything it checks that the files belong together: each analysis is finished and
is of the six models of its seed, the three later analyses were built on that seed's six
experiments (by the hash each of them recorded), and the seeds were analysed on the same images,
women and splits.

## The numbers in the running text

A number in a sentence is a number of a table said again. `numbers_in_the_text.py` gives each such
number a name and a definition: one cell of a generated table, the lowest or the highest of several
cells, a sum of whole-number cells, or (for the class mix of the test set) one count as a percentage
of another. `make_tables.py` evaluates the definitions on the tables it has just made and writes
`numbers.tex`. The manuscript reads that file once (`\input{generated/numbers}`) and writes
`\fromtable{name}` where the number goes; a name that does not exist stops LaTeX. `numbers.csv` lists,
for every name, its value and the table, columns and rows it was taken from.

Method settings (alpha, the number of splits and of resamplings, epochs and the like), numbers quoted
from other papers, and the two counts that come from run reports and are in no table (the size of
the pretraining pool, and the images whose bounding box was cut) are not defined here and stay typed
in the manuscript.

## How to run it

```bash
python stage5/make_tables.py --config configs/stage5_tables.json
```

The output folder named in the config must not exist yet, and the clone must have no uncommitted change.

## How to check the manuscript against it

```bash
python stage5/compare_with_manuscript.py --tables-folder <the output folder> \
    --main-tex <main.tex> --supplement-tex <supplement.tex>
```

This compares every typed table of the manuscript with its generated twin, cell by cell, and lists
the cells that differ. It also lists every `\fromtable{name}` of the manuscript whose name is not in
`numbers.csv`. It changes nothing.

## The files

| File | Contents |
|---|---|
| `make_tables.py` | the command; the list of all tables in the order of the manuscript |
| `saved_outputs.py` | reading the saved files, the checks, the hashes |
| `formatting.py` | rounding and the text of a number |
| `names.py` | the names of the models and small shared pieces of LaTeX |
| `table_files.py` | writing a table as `.tex` and `.csv` |
| `tables_of_the_data.py` | partitions; Test Set 2 by study; calibration images of each class in a split |
| `tables_of_classification.py` | AUC of the two arms; performance by class; performance within each study |
| `tables_of_the_sets.py` | coverage; which sets occur; sets within each study and each true class |
| `tables_of_set_length.py` | set length by predicted class and by correctness; the review rule; the two arms compared |
| `tables_over_the_seeds.py` | the main results of the five seeds side by side |
| `numbers_in_the_text.py` | the named numbers of the running text and their definitions; writes `numbers.tex` and `numbers.csv` |
| `tables_of_all_seeds.py` | supplementary tables with every model of every seed on its own row, put together from the rows of the tables above |
| `compare_with_manuscript.py` | the check of the manuscript's tables (typed, or read from the generated files) and of the names of its numbers |
