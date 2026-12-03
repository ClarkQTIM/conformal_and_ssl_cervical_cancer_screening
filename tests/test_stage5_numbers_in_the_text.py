"""
Check the numbers of the running text (stage5/numbers_in_the_text.py): how a number is taken from the
cells of a table, and that every number of the manuscript can be made from the generated tables.

The first tests use one small table written out here, so every expected value can be read off it.
"""

import pytest

from made_up_saved_outputs import made_up_input_list_report, made_up_outputs
from stage5 import make_tables
from stage5.numbers_in_the_text import (NumbersFromTables, first_of_pair, high_end, low_end, numbers_in_the_text,
                                        second_of_pair, sum_of_pair, write_numbers)

COVERAGE = [
    {"thresholds": "Single threshold", "model": "A (SL)", "severe": "0.841", "normal": "0.898", "images": "1,155"},
    {"thresholds": "Single threshold", "model": "A (SSL)", "severe": "0.962", "normal": "0.882", "images": "360"},
    {"thresholds": "Single threshold", "model": "B (SL)", "severe": "0.807", "normal": "0.914", "images": "171"},
    {"thresholds": "One threshold per class", "model": "A (SL)", "severe": "0.902", "normal": "0.907", "images": "1,155"},
]
OVER_SEEDS = [
    {"result": "accuracy", "seed_0": "0.957--0.973", "seed_1": "0.951--0.970", "seed_2": "0.960"},
    {"result": "shorter / longer", "seed_0": "0 / 1", "seed_1": "3 / 0", "seed_2": "5 / 2"},
    {"result": "difference", "seed_0": "+0.013", "seed_1": "+0.024", "seed_2": "-0.002"},
]
SINGLE = {"thresholds": "Single threshold"}


@pytest.fixture
def numbers():
    return NumbersFromTables({"main/coverage": COVERAGE, "main/over_seeds": OVER_SEEDS})


def value(numbers, name):
    (found,) = [number for number in numbers.numbers if number["name"] == name]
    return found["value"]


def test_one_cell_is_the_printed_text_of_that_cell(numbers):
    numbers.cell("severe-b", "main/coverage", "severe", {"thresholds": "Single threshold", "model": "B (SL)"})
    assert value(numbers, "severe-b") == "0.807"
    assert numbers.numbers[0] == {"name": "severe-b", "value": "0.807", "taken": "the cell", "table": "main/coverage",
                                  "columns": "severe", "rows": "thresholds = Single threshold; model = B (SL)"}


def test_one_cell_is_refused_when_several_rows_match(numbers):
    with pytest.raises(ValueError, match="expected one cell of main/coverage, found 3"):
        numbers.cell("severe", "main/coverage", "severe", SINGLE)


def test_lowest_and_highest_are_taken_over_the_matching_rows_and_the_named_columns(numbers):
    numbers.lowest("severe-lowest", "main/coverage", ["severe"], SINGLE)
    numbers.highest("severe-highest", "main/coverage", ["severe"], SINGLE)
    numbers.highest("either-class-highest", "main/coverage", ["severe", "normal"], {"model": ["A (SSL)", "B (SL)"]})
    assert (value(numbers, "severe-lowest"), value(numbers, "severe-highest")) == ("0.807", "0.962")
    assert value(numbers, "either-class-highest") == "0.962"
    # the row with one threshold per class (0.902) was not among the rows asked for
    numbers.lowest("images-lowest", "main/coverage", ["images"], SINGLE)
    assert value(numbers, "images-lowest") == "171"   # 171 is less than 360 and than 1,155: compared as numbers


def test_a_misspelt_row_label_stops_the_run(numbers):
    with pytest.raises(ValueError, match="no matching row has model = \\['B \\(SSL\\)'\\]"):
        numbers.lowest("severe-lowest", "main/coverage", ["severe"], {"model": ["A (SL)", "B (SSL)"]})
    with pytest.raises(ValueError, match="no row matches"):
        numbers.cell("x", "main/coverage", "severe", {"model": "C"})
    with pytest.raises(ValueError, match="no column 'sever'"):
        numbers.cell("x", "main/coverage", "sever", {"model": "B (SL)"})
    with pytest.raises(ValueError, match="no table 'main/covrage'"):
        numbers.cell("x", "main/covrage", "severe", {"model": "B (SL)"})


def test_counts_are_added_and_keep_their_thousands_comma(numbers):
    numbers.total("images", "main/coverage", ["images"], SINGLE)
    assert value(numbers, "images") == "1,686"   # 1,155 + 360 + 171
    with pytest.raises(ValueError, match="not a whole number"):
        numbers.total("coverage", "main/coverage", ["severe"], SINGLE)


def test_a_cell_as_a_percentage_of_another(numbers):
    numbers.cell("images-a", "main/coverage", "images", {"thresholds": "Single threshold", "model": "A (SL)"})
    table = {"main/classes": [{"study": "All", "normal": "1,155", "indeterminate": "360", "severe": "171", "images": "1,686"}]}
    classes = NumbersFromTables(table)
    for name in ["normal", "indeterminate", "severe"]:
        classes.percent(name, "main/classes", name, {"study": "All"}, of_column="images")
    # 1155 / 1686 = 68.5 per cent, 360 / 1686 = 21.4, 171 / 1686 = 10.1
    assert [number["value"] for number in classes.numbers] == ["69", "21", "10"]


def test_ranges_and_pairs_in_a_cell_are_taken_apart(numbers):
    seeds = ["seed_0", "seed_1", "seed_2"]
    numbers.lowest("accuracy-lowest", "main/over_seeds", seeds, {"result": "accuracy"}, of=low_end)
    numbers.highest("accuracy-highest", "main/over_seeds", seeds, {"result": "accuracy"}, of=high_end)
    numbers.total("shorter", "main/over_seeds", seeds, {"result": "shorter / longer"}, of=first_of_pair)
    numbers.total("longer", "main/over_seeds", seeds, {"result": "shorter / longer"}, of=second_of_pair)
    numbers.total("significant", "main/over_seeds", seeds, {"result": "shorter / longer"}, of=sum_of_pair)
    assert (value(numbers, "accuracy-lowest"), value(numbers, "accuracy-highest")) == ("0.951", "0.973")
    assert (value(numbers, "shorter"), value(numbers, "longer"), value(numbers, "significant")) == ("8", "3", "11")


def test_a_difference_given_as_an_amount_loses_its_plus_only_if_every_difference_is_above_zero(numbers):
    numbers.highest("gain-highest", "main/over_seeds", ["seed_0", "seed_1"], {"result": "difference"}, without_plus=True)
    assert value(numbers, "gain-highest") == "0.024"
    with pytest.raises(ValueError, match="not every difference is above zero"):
        numbers.lowest("gain-lowest", "main/over_seeds", ["seed_0", "seed_1", "seed_2"], {"result": "difference"},
                       without_plus=True)


def test_names_are_plain_and_defined_once(numbers):
    numbers.cell("severe-b", "main/coverage", "severe", {"thresholds": "Single threshold", "model": "B (SL)"})
    with pytest.raises(ValueError, match="defined twice"):
        numbers.cell("severe-b", "main/coverage", "normal", {"thresholds": "Single threshold", "model": "B (SL)"})
    with pytest.raises(ValueError, match="is not a name"):
        numbers.cell("Severe_B", "main/coverage", "normal", {"thresholds": "Single threshold", "model": "B (SL)"})


def test_the_two_files_hold_every_number(numbers, tmp_path):
    numbers.cell("severe-b", "main/coverage", "severe", {"thresholds": "Single threshold", "model": "B (SL)"})
    numbers.total("images", "main/coverage", ["images"], SINGLE)
    tex_path, csv_path = write_numbers(str(tmp_path), numbers.numbers)
    with open(tex_path) as tex_file:
        tex = tex_file.read()
    assert tex.splitlines()[0].startswith("% Generated by stage5/make_tables.py")
    assert r"\DeclareRobustCommand{\fromtable}[1]{%" in tex
    assert r"\@namedef{fromtable@severe-b}{0.807}" in tex and r"\@namedef{fromtable@images}{1,686}" in tex
    assert tex.rstrip().endswith(r"\makeatother")
    with open(csv_path) as csv_file:
        lines = csv_file.read().splitlines()
    assert lines[0] == "name,value,taken,table,columns,rows"
    assert lines[2] == 'images,"1,686",the sum of 3 cells,main/coverage,images,thresholds = Single threshold'


def test_every_number_of_the_manuscript_can_be_made_from_the_generated_tables():
    """On made-up outputs of two seeds: all definitions find their cells, and a few values are as the made-up data say."""
    outputs_of_each_seed = {0: made_up_outputs(0), 1: made_up_outputs(1)}
    tables = make_tables.all_tables(outputs_of_each_seed, 0, made_up_input_list_report())
    numbers = numbers_in_the_text({f"{table.document}/{table.name}": table.rows for table in tables})
    value_of = {number["name"]: number["value"] for number in numbers}
    assert len(value_of) == len(numbers) == 131
    # the made-up partitions hold 4,000 + 40 + 100 + 100 images; a model's own number is 0.50 to 0.55 by its place
    assert value_of["labelled-images"] == "4,240"
    assert (value_of["coverage-all-images-lowest"], value_of["coverage-all-images-highest"]) == ("0.500", "0.550")
    assert value_of["auc-severe-gain-with-ssl-highest"] == "0.050"
    assert value_of["percent-of-images-truly-normal"] == "50"   # 50 of the 100 made-up images
    assert value_of["cpsl-comparisons-significant"] == "0"      # no made-up comparison is significant
