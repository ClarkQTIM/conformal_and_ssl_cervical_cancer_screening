"""
Recording the software and hardware a run used.

Why this file exists
--------------------
The 2024 fine-tuning code on the server was changed after the runs, and nothing
recorded which library versions had been used. Each run of the redo writes down
its environment, so a later reader can tell what produced a result.

This is kept apart from `run_records.py` because it imports torch, and the
manifest builder (which uses `run_records.py`) does not need torch.
"""

import os
import resource
import socket
import subprocess
import sys

import monai
import numpy
import PIL
import torch
import torchvision

ENVIRONMENT_VARIABLES_TO_RECORD = [
    "CUDA_VISIBLE_DEVICES",
    "RANK",
    "WORLD_SIZE",
    "LOCAL_RANK",
    "MASTER_ADDR",
    "MASTER_PORT",
    "OMP_NUM_THREADS",
]


def collect_environment():
    """Return the library versions, the GPU, the host and the relevant environment variables."""
    environment_variables = {}
    for variable_name in ENVIRONMENT_VARIABLES_TO_RECORD:
        environment_variables[variable_name] = os.environ.get(variable_name)

    visible_gpus = []
    for gpu_number in range(torch.cuda.device_count()):
        visible_gpus.append(torch.cuda.get_device_name(gpu_number))

    return {
        "host": socket.gethostname(),
        "python": sys.version,
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "monai": monai.__version__,
        "PIL": PIL.__version__,
        "numpy": numpy.__version__,
        "cuda_version_torch_was_built_with": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "gpus_visible_to_this_run": visible_gpus,
        "cpu_cores_usable_by_this_run": len(os.sched_getaffinity(0)),
        "environment_variables": environment_variables,
    }


def pip_freeze_text():
    """Return the output of `pip freeze` for the Python that is running, as text."""
    completed = subprocess.run(
        [sys.executable, "-m", "pip", "freeze"],
        capture_output=True, text=True, check=True,
    )
    return completed.stdout


def raise_open_file_limit_to_maximum():
    """Raise this process's limit on open files as far as the system allows, and report it.

    Why: data-loading workers hand each finished batch to the training process
    through open file handles, about a dozen per waiting batch. With the 10
    workers of 2024 that stays far below the usual limit of 1024. With several
    dozen workers it does not, and the run would stop with "Too many open files".
    The system's own upper bound (the "hard" limit) is not changed.

    Returns the limit before and after, for the run records.
    """
    soft_limit_before, hard_limit = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (hard_limit, hard_limit))
    soft_limit_after, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
    return {
        "open_file_limit_before": soft_limit_before,
        "open_file_limit_now": soft_limit_after,
        "open_file_limit_allowed_by_the_system": hard_limit,
    }
