"""Measure complete, isolated CUDA optimizer steps at fixed sequence lengths."""

from contextlib import contextmanager
import gc
import json
from pathlib import Path
import time

import torch

from .model import adapter_parameters, architecture_report, load_model
from .training import TARGET_ROUTED_TOKENS, TrainingObjective, make_optimizer


PROFILE_LENGTHS = (2048, 4096, 8192, 11000, 16384)


def memory_snapshot(device):
    return {
        "allocated_bytes": torch.cuda.memory_allocated(device),
        "reserved_bytes": torch.cuda.memory_reserved(device),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
    }


@contextmanager
def measure_phase(report, name, device):
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    phase = report[name] = {"start": memory_snapshot(device), "status": "running"}
    start = time.perf_counter()
    try:
        yield
        torch.cuda.synchronize(device)
        phase["status"] = "ok"
    except Exception as error:
        phase["status"] = "out_of_memory" if isinstance(error, torch.cuda.OutOfMemoryError) else "failed"
        raise
    finally:
        phase["elapsed_seconds"] = time.perf_counter() - start
        phase.update(memory_snapshot(device))


def synthetic_batch(model, length, seed, device):
    """Build an exact-length causal batch with independent reasoning and answer masks."""
    vocab_size = model.get_input_embeddings().num_embeddings
    generator = torch.Generator().manual_seed(seed)
    input_ids = torch.randint(vocab_size, (1, length), generator=generator).to(device)
    attention_mask = torch.ones_like(input_ids)
    labels = input_ids.clone()
    token_kinds = torch.zeros_like(input_ids)
    prompt_end = max(1, length // 4)
    reasoning_end = length * 3 // 4
    labels[:, :prompt_end] = -100
    token_kinds[:, prompt_end:reasoning_end] = 1
    token_kinds[:, reasoning_end:] = 2
    return {
        "input_ids": input_ids, "attention_mask": attention_mask, "labels": labels,
        "token_kinds": token_kinds,
    }


def _run_case(model, objective, config, length, device, phases):
    optimizer = make_optimizer(model, config)
    params = [param for _, param in adapter_parameters(model)]
    expert = [param for _, param in adapter_parameters(model, "expert")]
    start = time.perf_counter()
    try:
        with measure_phase(phases, "forward", device):
            batch = synthetic_batch(model, length, config["training"]["seed"], device)
            loss, metrics = objective(batch)
        with measure_phase(phases, "backward", device):
            loss.backward()
        with measure_phase(phases, "optimizer_step", device):
            if not metrics[TARGET_ROUTED_TOKENS].item():
                for param in expert:
                    param.grad = None
            torch.nn.utils.clip_grad_norm_(params, config["training"]["max_grad_norm"], error_if_nonfinite=True)
            optimizer.step()
        elapsed = time.perf_counter() - start
        return {
            "step_elapsed_seconds": elapsed,
            "tokens_per_second": length / elapsed,
            "loss": loss.detach().item(),
            "target_expert_routed_tokens": int(metrics[TARGET_ROUTED_TOKENS].item()),
            "optimizer_parameter_states": len(optimizer.state),
        }
    finally:
        optimizer.zero_grad(set_to_none=True)


def _write_report(report, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(destination)


def profile_memory(config, device):
    """Write a report incrementally so each completed or failed length survives."""
    destination = config["output"]["profile_path"]
    report = {
        "model": config["model"]["name_or_path"], "revision": config["model"]["revision"],
        "dtype": "bfloat16", "allocation_units": "bytes", "micro_batch_size": 1,
        "gradient_accumulation_steps": 1,
        "gradient_checkpointing": config["model"]["gradient_checkpointing"],
        "loss_chunk_size": config["simnpo"]["chunk_size"],
        "seed": config["training"]["seed"],
        "input": "deterministic synthetic token IDs; about 75% supervised",
        "torch_version": str(torch.__version__),
        "cases": [],
    }

    def save():
        _write_report(report, destination)

    if device.type != "cuda" or not torch.cuda.is_available():
        report["status"] = "cuda_unavailable"
        report["cases"] = [{"sequence_length": length, "status": "unrun"} for length in PROFILE_LENGTHS]
        save()
        print(f"Memory profiling requires an available BF16 CUDA GPU. Report: {destination}", flush=True)
        return False

    free, total = torch.cuda.mem_get_info(device)
    report["gpu"] = {"name": torch.cuda.get_device_name(device), "total_bytes": total, "initial_free_bytes": free}
    torch.cuda.empty_cache()
    try:
        with measure_phase(report, "model_loading", device):
            model, _ = load_model(config, device)
    except torch.cuda.OutOfMemoryError as error:
        report["model_loading"]["error"] = str(error)
        report["status"] = "out_of_memory"
        report["cases"] = [
            {"sequence_length": length, "status": "unrun_model_load_oom"} for length in PROFILE_LENGTHS
        ]
        save()
        print(f"CUDA out of memory while loading the BF16 model. Report: {destination}", flush=True)
        return False
    except Exception as error:
        report["status"] = "model_loading_failed"
        report["model_loading"].update(status="failed", error_type=type(error).__name__)
        report["cases"] = [{"sequence_length": length, "status": "unrun"} for length in PROFILE_LENGTHS]
        save()
        raise

    report["architecture"] = architecture_report(model)
    report["status"] = "running"
    report["cases"] = [{"sequence_length": length, "status": "unrun"} for length in PROFILE_LENGTHS]
    save()

    model.train()
    objective = TrainingObjective(model, config)
    initial = {name: value.detach().cpu().clone() for name, value in adapter_parameters(model)}
    good = True
    for case in report["cases"]:
        length = case["sequence_length"]
        phases = case["phases"] = {}
        if length > config["model"]["max_seq_length"]:
            case["status"] = "exceeds_configured_context"
            good = False
        else:
            with torch.no_grad():
                for name, param in adapter_parameters(model):
                    param.copy_(initial[name])
            gc.collect()
            torch.cuda.empty_cache()
            torch.manual_seed(config["training"]["seed"])
            try:
                case.update(_run_case(model, objective, config, length, device, phases))
                case["status"] = "ok"
            except torch.cuda.OutOfMemoryError as error:
                case["status"] = "out_of_memory"
                case["failed_phase"] = next(
                    (name for name, result in phases.items() if result["status"] == "out_of_memory"),
                    "setup",
                )
                case["error"] = str(error)
                good = False
            finally:
                for _, param in adapter_parameters(model):
                    param.grad = None
            for key in ("peak_allocated_bytes", "peak_reserved_bytes"):
                case[key] = max((phase[key] for phase in phases.values()), default=None)
        save()
        print(json.dumps(case, allow_nan=False), flush=True)

    report["status"] = "ok" if good else "incomplete"
    save()
    return good
