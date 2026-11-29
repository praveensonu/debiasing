"""Opt-in hardware checks with generated fixtures and local miniature weights."""

import json
import os
import subprocess
import sys

import pyarrow.parquet as pq
import pytest
import torch
import torch.distributed as dist
from accelerate.state import AcceleratorState

from snpo.cli import main
from snpo import profiling

from test_cli import cli_experiment  # noqa: F401
from test_data import frame  # noqa: F401


pytestmark = pytest.mark.gpu


@pytest.fixture(autouse=True)
def reset_accelerate_state():
    AcceleratorState._reset_state(reset_partial_state=True)
    yield
    AcceleratorState._reset_state(reset_partial_state=True)


def _require_bf16_gpus(count):
    if not torch.cuda.is_available() or torch.cuda.device_count() < count:
        pytest.skip(f"requires {count} visible CUDA GPU(s)")
    if any(torch.cuda.get_device_capability(index)[0] < 8 for index in range(count)):
        pytest.skip("requires native NVIDIA BF16 support")


def test_single_gpu_bf16_training_then_inference(cli_experiment, capsys):
    _require_bf16_gpus(1)
    args, adapter, results = cli_experiment
    args = [*args, "--device", "cuda"]
    assert main([*args, "--mode", "train", "--verify-reload"]) == 0
    assert not dist.is_initialized()
    assert (adapter / "adapter.safetensors").is_file()
    assert not results.exists()
    assert main([*args, "--mode", "infer"]) == 0
    assert pq.read_table(results).num_rows == 2
    assert "adapter_reload_max_abs_logit_difference" in capsys.readouterr().out
    assert main([*args, "--mode", "verify-loss", "--adapter-path", str(adapter)]) == 0


def test_two_gpu_nccl_training_then_inference(cli_experiment):
    _require_bf16_gpus(2)
    if not dist.is_nccl_available():
        pytest.skip("requires a PyTorch build with NCCL")
    args, adapter, results = cli_experiment
    command = [
        sys.executable, "-m", "accelerate.commands.launch", "--multi_gpu", "--num_processes", "2",
        "--module", "snpo.cli", *args, "--device", "cuda",
    ]
    for mode in ("train", "infer"):
        run = subprocess.run(
            [*command, "--mode", mode], env={**os.environ, "OMP_NUM_THREADS": "1"},
            text=True, capture_output=True, timeout=180, check=False,
        )
        assert run.returncode == 0, run.stdout + run.stderr
        assert (adapter / "adapter.safetensors").is_file()
        if mode == "train":
            assert not results.exists()
    assert pq.read_table(results).column("id").to_pylist() == ["first", "second"]


def test_cuda_allocator_profile_on_miniature_model(cli_experiment, tmp_path, monkeypatch):
    _require_bf16_gpus(1)
    args, _, _ = cli_experiment
    path = tmp_path / "memory.json"
    monkeypatch.setattr(profiling, "PROFILE_LENGTHS", (32, 64))
    assert main([*args, "--device", "cuda", "--mode", "profile", "--set", f"output.profile_path={path}"]) == 0
    report = json.loads(path.read_text())
    assert report["status"] == "ok"
    assert report["model_loading"]["peak_allocated_bytes"] > 0
    assert [case["sequence_length"] for case in report["cases"]] == [32, 64]
    for case in report["cases"]:
        assert all(phase["status"] == "ok" for phase in case["phases"].values())
        assert set(case["phases"]) == {"forward", "backward", "optimizer_step"}
        assert case["peak_reserved_bytes"] >= case["peak_allocated_bytes"] > 0
        assert case["step_elapsed_seconds"] > 0
        assert case["tokens_per_second"] > 0
