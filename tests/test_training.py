import json
import os
from pathlib import Path

import torch
from torch import nn

from snpo import profiling, training
from snpo.config import DEFAULT_CONFIG, load_config
from snpo.loss import reference_simnpo


class MiniObjectiveModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = nn.Parameter(torch.tensor(0.23))
        self.expert = nn.Parameter(torch.tensor(-0.49))
        self.embedding = nn.Embedding(8, 4)
        self.head = nn.Linear(4, 8, bias=False)
        self.embedding.requires_grad_(False)
        self.head.requires_grad_(False)

    def get_input_embeddings(self):
        return self.embedding

    def get_output_embeddings(self):
        return self.head


def _adapters(model, group=None):
    return ((name, param) for name, param in model.named_parameters()
            if param.requires_grad and group in (None, name))


def _hidden(model, input_ids, attention_mask, checkpointing=True):
    basis = model.embedding(input_ids)
    hidden = basis + basis.tanh() * model.attention
    if input_ids[0, 0].item() == 1:
        hidden = hidden + basis.square() * model.expert
    return hidden


def _routes(model, attention_mask, token_kinds):
    return {}


def _batch(i):
    ids = torch.tensor([[i + 1, 2, 3, 4, 5, 6]])
    labels = ids.clone()
    labels[:, :i + 1] = -100
    return {
        "input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": labels,
        "token_kinds": labels.ne(-100).long(),
    }


def _exercise_accumulation(rank):
    torch.set_num_threads(1)
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), ACCELERATE_GRADIENT_ACCUMULATION_STEPS="99")
    accelerator = training.make_accelerator(cpu=True)
    try:
        training.adapter_parameters = _adapters
        training.training_hidden = _hidden
        training.routing_stats = _routes
        torch.manual_seed(5)
        model = MiniObjectiveModel()
        config = load_config(DEFAULT_CONFIG, ["simnpo.chunk_size=2", "simnpo.delta=2.1"])
        objective = training.TrainingObjective(model, config)
        optimizer = training.make_optimizer(model, config)
        scheduler = training.make_scheduler(optimizer, config["training"], total_steps=2)
        with torch.no_grad():
            # DDP should synchronize adapters and leave frozen parameters alone.
            frozen = model.embedding.weight.clone()
            model.attention.add_(rank)
            model.embedding.weight.add_(rank)
        objective, optimizer, scheduler = accelerator.prepare(objective, optimizer, scheduler)
        torch.testing.assert_close(model.attention, torch.tensor(0.23))
        torch.testing.assert_close(model.embedding.weight, frozen + rank, rtol=0, atol=0)
        with torch.no_grad():
            model.embedding.weight.copy_(frozen)
        for indices in ([0, 1, 2, 3, 4], [0]):
            model.zero_grad(set_to_none=True)
            expected_losses = []
            for index in indices:
                batch = _batch(index)
                results = reference_simnpo(
                    model.head(_hidden(model, batch["input_ids"], batch["attention_mask"])),
                    batch["labels"], beta=3.5, delta=2.1,
                )
                expected_losses.append(results.loss)
            expected = torch.stack(expected_losses).mean()
            expected_grads = torch.autograd.grad(expected, (model.attention, model.expert))
            sums = training.accumulate_window(accelerator, objective, _batch, indices)
            torch.testing.assert_close(sums[0].float() / len(indices), expected.detach())
            for param, grad in zip((model.attention, model.expert), expected_grads, strict=True):
                torch.testing.assert_close(param.grad, grad, atol=2e-7, rtol=2e-6)
            optimizer.step()
            scheduler.step()
    finally:
        accelerator.end_training()


def test_accumulation_weights_original_samples_on_two_ranks(launch_cpu_ddp):
    launch_cpu_ddp(_exercise_accumulation)


def test_profiler_records_missing_cuda_and_does_not_shorten_lengths(tmp_path):
    output = tmp_path / "report.json"
    config = load_config(DEFAULT_CONFIG, [f"output.profile_path={output}"])
    assert not profiling.profile_memory(config, torch.device("cpu"))
    report = json.loads(output.read_text())
    assert report["status"] == "cuda_unavailable"
    assert [(row["sequence_length"], row["status"]) for row in report["cases"]] == [
        (length, "unrun") for length in (2048, 4096, 8192, 11000, 16384)
    ]


def test_profile_records_exact_failed_phase_then_continues(tmp_path, monkeypatch):
    output = tmp_path / "report.json"
    config = load_config(DEFAULT_CONFIG, [f"output.profile_path={output}"])
    model = MiniObjectiveModel()
    torch_cuda = {
        "is_available": lambda: True, "mem_get_info": lambda device: (80, 96),
        "get_device_name": lambda device: "mock GPU", "synchronize": lambda device: None,
        "empty_cache": lambda: None, "reset_peak_memory_stats": lambda device: None,
        "memory_allocated": lambda device: 3, "memory_reserved": lambda device: 4,
        "max_memory_allocated": lambda device: 7, "max_memory_reserved": lambda device: 9,
    }
    for name, function in torch_cuda.items():
        monkeypatch.setattr(torch.cuda, name, function)
    monkeypatch.setattr(profiling, "adapter_parameters", _adapters)
    monkeypatch.setattr(training, "adapter_parameters", _adapters)
    monkeypatch.setattr(profiling, "architecture_report", lambda model: {})
    monkeypatch.setattr(profiling, "load_model", lambda config, device: (model, None))
    lengths = []

    def run_case(model, objective, config, length, device, phases):
        lengths.append(length)
        with profiling.measure_phase(phases, "forward", device):
            pass
        with profiling.measure_phase(phases, "backward", device):
            if length == 8192:
                raise torch.cuda.OutOfMemoryError("test failure")
        with profiling.measure_phase(phases, "optimizer_step", device):
            pass
        return {"tokens_per_second": 512.0, "step_elapsed_seconds": 4.0}

    monkeypatch.setattr(profiling, "_run_case", run_case)
    assert not profiling.profile_memory(config, torch.device("cuda", 0))
    report = json.loads(Path(output).read_text())
    assert report["status"] == "incomplete"
    assert lengths == [2048, 4096, 8192, 11000, 16384]
    assert report["model_loading"]["peak_allocated_bytes"] == 7
    case = report["cases"][2]
    assert case["status"] == "out_of_memory"
    assert case["failed_phase"] == "backward"
    assert case["peak_reserved_bytes"] == 9
    assert "optimizer_step" not in case["phases"]
    assert report["cases"][-1]["status"] == "ok"
