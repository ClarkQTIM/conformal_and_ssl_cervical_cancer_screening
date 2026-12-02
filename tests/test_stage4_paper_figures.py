"""
Check the record that `stage4/paper_figures.py` writes next to its pictures.

The record is what ties a picture in the paper to the numbers it shows and to the code that drew
it. This file checks the record only; the drawing itself is not tested here.
"""

import hashlib

from stage4.paper_figures import figures_record


def test_record_names_the_numbers_file_the_script_and_the_commit(tmp_path, repo_root):
    numbers_file = tmp_path / "numbers.csv"
    numbers_file.write_bytes(b"abc")
    # SHA-256 of the three bytes "abc", the standard test value of the algorithm
    sha256_of_abc = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"

    record = figures_record(str(numbers_file), "marginal", ["one.png", "two.png"], git_commit="made-up-commit")

    assert record["numbers_file"] == str(numbers_file)
    assert record["numbers_file_sha256"] == sha256_of_abc
    assert record["conformal_version"] == "marginal"
    assert record["git_commit"] == "made-up-commit"
    assert record["script"] == "stage4/paper_figures.py"
    # the script's own hash, computed here a second time from the file in the repo
    script_bytes = (repo_root / "stage4" / "paper_figures.py").read_bytes()
    assert record["script_sha256"] == hashlib.sha256(script_bytes).hexdigest()
    assert record["pictures"] == ["one.png", "two.png"]
