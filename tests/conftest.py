"""Keep CUDA tests opt-in even on a workstation with GPUs."""

import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--run-gpu-integration", action="store_true",
        help="run synthetic single-GPU and NCCL integration tests when hardware is available",
    )


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-gpu-integration"):
        return
    skip = pytest.mark.skip(reason="GPU integration tests require --run-gpu-integration")
    for item in items:
        if item.get_closest_marker("gpu"):
            item.add_marker(skip)
