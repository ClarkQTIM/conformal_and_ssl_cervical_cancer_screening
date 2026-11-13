"""
Set-up shared by every test file. pytest reads this file automatically.

Why it exists: the tests import the repo's own folders (`common`, `stage1`) and
the fork's files in `dino_core`. The fork's files import each other by bare name
(`import utils`), so `dino_core` itself has to be on Python's search path, exactly
as it was when those files sat side by side in the fork.
"""

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "dino_core"))


@pytest.fixture
def repo_root():
    """The top folder of this repo, for tests that read files from it."""
    return REPO_ROOT
