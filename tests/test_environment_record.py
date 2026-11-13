"""
Tests of the environment record (common/environment_record.py).
"""

import resource

from common.environment_record import collect_environment, raise_open_file_limit_to_maximum


def test_open_file_limit_is_raised_to_what_the_system_allows():
    report = raise_open_file_limit_to_maximum()
    soft_limit_now, hard_limit = resource.getrlimit(resource.RLIMIT_NOFILE)

    assert soft_limit_now == hard_limit
    assert report["open_file_limit_now"] == hard_limit
    assert report["open_file_limit_allowed_by_the_system"] == hard_limit
    assert report["open_file_limit_before"] <= hard_limit


def test_environment_record_names_the_libraries_and_the_machine():
    environment = collect_environment()
    for name in ["host", "python", "torch", "torchvision", "monai", "PIL", "numpy", "gpus_visible_to_this_run"]:
        assert name in environment
    assert environment["cpu_cores_usable_by_this_run"] >= 1
    assert "MASTER_PORT" in environment["environment_variables"]
