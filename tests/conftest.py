"""Keep CUDA tests opt-in even on a workstation with GPUs."""

import socket

import pytest
import torch.distributed as dist
import torch.multiprocessing as mp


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


@pytest.fixture
def launch_cpu_ddp(monkeypatch):
    if not dist.is_gloo_available():
        pytest.skip("PyTorch Gloo backend unavailable")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    for name, value in {"MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port),
                        "WORLD_SIZE": "2", "LOCAL_WORLD_SIZE": "2"}.items():
        monkeypatch.setenv(name, value)

    def launch(worker, *args):
        mp.spawn(worker, args=args, nprocs=2)

    return launch
