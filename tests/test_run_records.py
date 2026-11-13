"""
Tests of the record-keeping helpers (common/run_records.py).
"""

import json
import subprocess

import pytest
import torch

from common.run_records import (
    current_git_commit_of_clean_repo,
    sha256_of_file,
    sha256_of_model_weights,
    write_json_file,
)


def run_git(repo_folder, *arguments):
    subprocess.run(
        ["git", "-C", str(repo_folder), "-c", "user.name=test", "-c", "user.email=test@example.com"] + list(arguments),
        check=True, capture_output=True,
    )


def test_sha256_of_a_known_file(tmp_path):
    # The SHA-256 of the three bytes "abc" is a published test value (FIPS 180-2).
    file_path = tmp_path / "abc.txt"
    file_path.write_bytes(b"abc")
    assert sha256_of_file(file_path) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_git_commit_is_returned_only_for_a_clean_repo(tmp_path):
    run_git(tmp_path, "init", "-q")
    (tmp_path / "code.py").write_text("x = 1\n")
    run_git(tmp_path, "add", "code.py")
    run_git(tmp_path, "commit", "-q", "-m", "first")

    commit = current_git_commit_of_clean_repo(tmp_path)
    assert len(commit) == 40

    # a changed file makes the repo dirty
    (tmp_path / "code.py").write_text("x = 2\n")
    with pytest.raises(RuntimeError) as error:
        current_git_commit_of_clean_repo(tmp_path)
    assert "1 changed or untracked files" in str(error.value)

    # so does a new file that git does not know
    run_git(tmp_path, "checkout", "-q", "code.py")
    (tmp_path / "new_file.py").write_text("y = 1\n")
    with pytest.raises(RuntimeError):
        current_git_commit_of_clean_repo(tmp_path)


def test_weight_hash_changes_when_one_number_changes():
    torch.manual_seed(0)
    model = torch.nn.Linear(3, 2)
    hash_before = sha256_of_model_weights(model)
    assert len(hash_before) == 64
    assert sha256_of_model_weights(model) == hash_before  # the same weights give the same hash

    with torch.no_grad():
        model.weight[0, 0] += 1.0
    assert sha256_of_model_weights(model) != hash_before


def test_json_file_is_written_with_sorted_keys(tmp_path):
    file_path = tmp_path / "record.json"
    write_json_file(file_path, {"b": 2, "a": 1})
    text = file_path.read_text()
    assert text.index('"a"') < text.index('"b"')
    assert json.loads(text) == {"a": 1, "b": 2}
