"""
Helpers for recording what a run actually did.

Why this file exists
--------------------
Most problems the audit found were code that ran without error and did something
other than what its configuration said. So every script in this repo writes down
what it really used: which code (git commit), which input files (SHA-256 hashes),
which settings. These helpers are shared by all stages.
"""

import hashlib
import json
import subprocess


def sha256_of_file(file_path):
    """Return the SHA-256 hash of a file's bytes, as 64 hexadecimal characters.

    Why: a hash pins down exactly which file was used without copying the file
    into git. Patient-level files (manifests, CSVs) are recorded this way.
    """
    hasher = hashlib.sha256()
    with open(file_path, "rb") as file:
        while True:
            chunk = file.read(1024 * 1024)
            if chunk == b"":
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def sha256_of_model_weights(model):
    """Return one SHA-256 hash over every tensor of a network, taken in name order.

    Why: it identifies a set of weights exactly, so the starting weights of a run
    can be compared with another run's, or with the library's, by one short string.
    The tensor names are part of the hash, so two networks only match if both the
    names and the values match.
    """
    state_dict = model.state_dict()
    hasher = hashlib.sha256()
    for tensor_name in sorted(state_dict.keys()):
        hasher.update(tensor_name.encode("utf-8"))
        hasher.update(state_dict[tensor_name].detach().cpu().numpy().tobytes())
    return hasher.hexdigest()


def current_git_commit_of_clean_repo(repo_root):
    """Return the git commit of the repo, and stop if any file differs from that commit.

    Why: a result is only traceable to its code if the code on disk is exactly the
    committed code. A changed or untracked file means the commit hash would not
    describe what ran, so the script refuses to start ("no dirty runs").
    """
    status = subprocess.run(
        ["git", "-C", str(repo_root), "status", "--porcelain"],
        capture_output=True, text=True, check=True,
    ).stdout
    changed_files = [line for line in status.split("\n") if line.strip() != ""]
    if len(changed_files) > 0:
        raise RuntimeError(
            f"the repo at {repo_root} has {len(changed_files)} changed or untracked files:\n"
            + "\n".join(changed_files)
            + "\nCommit or remove them, then run again."
        )

    commit = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    return commit


def write_json_file(file_path, content):
    """Write a dictionary or list as readable JSON, with keys in a fixed order.

    Why: every human-readable report in this repo has a machine-readable twin, so
    that numbers in the paper can be produced by code from saved outputs.
    """
    with open(file_path, "w") as file:
        json.dump(content, file, indent=2, sort_keys=True)
        file.write("\n")
