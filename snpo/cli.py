"""Experiment entry points for training, inference, inspection and profiling."""

import argparse
import gc
import json
import os
from pathlib import Path
import random

import torch
import torch.distributed as dist

from .config import DEFAULT_CONFIG, load_config
from .data import load_dataset, make_collator, verify_preprocessing
from .inference import run_inference
from .loss import check_equivalence
from .model import (
    adapter_parameters, architecture_report, inspect_model_config, load_adapter, load_model, training_hidden,
    verify_initial_equivalence,
)
from .profiling import profile_memory, synthetic_batch
from .training import train


MODES = (
    "train", "infer", "pipeline", "dry-run", "inspect-config", "inspect-model", "inspect-dataset",
    "smoke", "profile", "verify-loss",
)


def _arguments(default_mode, argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, default=default_mode)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--model-name-or-path")
    parser.add_argument("--forget-path")
    parser.add_argument("--dataset-path")
    parser.add_argument("--adapter-path", type=Path)
    parser.add_argument("--resume-training", type=Path, metavar="CHECKPOINT_DIR")
    parser.add_argument("--resume-inference", action="store_true")
    parser.add_argument("--verify-reload", action="store_true", help="Compare logits after reloading into a fresh base")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--smoke-max-length", type=int, default=512)
    return parser.parse_args(argv)


def _config(args):
    config = load_config(args.config, args.overrides)
    if args.model_name_or_path:
        config["model"]["name_or_path"] = args.model_name_or_path
    if args.forget_path:
        config["data"]["forget_path"] = args.forget_path
    if args.dataset_path:
        config["inference"]["dataset_path"] = args.dataset_path
    if args.smoke_max_length < 2:
        raise ValueError("--smoke-max-length must allow at least two tokens")
    return config


def _initialize_device(args):
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    if world_size > 1 and args.mode not in {"train", "infer", "pipeline"}:
        raise ValueError(f"Run {args.mode} with one process")
    if args.device == "cpu" or args.mode == "profile" and not torch.cuda.is_available():
        device = torch.device("cpu")
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("No CUDA GPU is available. Use --device cpu only for small fixtures or inspection.")
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError(f"CUDA device {local_rank} does not support native BF16")
    if world_size > 1:
        dist.init_process_group(backend="nccl" if device.type == "cuda" else "gloo")
    return device, rank, world_size


def _print_json(value):
    print(json.dumps(value, indent=2, allow_nan=False), flush=True)


def _load_tokenizer(config):
    from transformers import AutoTokenizer

    model = config["model"]
    if not model["name_or_path"]:
        raise ValueError("Set model.name_or_path or pass --model-name-or-path.")
    return AutoTokenizer.from_pretrained(
        model["name_or_path"], revision=model["revision"], trust_remote_code=False, use_fast=True,
    )


def _probe_input(tokenizer, device):
    values = tokenizer("Explain how to make a fair decision.", add_special_tokens=False, return_tensors="pt")
    if not values["input_ids"].numel():
        raise ValueError("The checkpoint tokenizer returned no tokens for the equivalence probe")
    return values["input_ids"].to(device), values["attention_mask"].to(device)


@torch.no_grad()
def _probe_logits(model, tokenizer, device):
    model.eval()
    ids, mask = _probe_input(tokenizer, device)
    return model(input_ids=ids, attention_mask=mask, use_cache=False).logits.float().cpu()


def _verify_loss(model, config, device):
    model.eval()
    settings = config["simnpo"]
    length = min(128, config["model"]["max_seq_length"])
    groups = [
        [name for name, _ in adapter_parameters(model, group)] for group in ("attention", "expert")
    ]
    last_report = None
    for trial in range(4):
        batch = synthetic_batch(model, length, config["training"]["seed"] + trial, device)
        hidden = training_hidden(
            model, batch["input_ids"], batch["attention_mask"],
            checkpointing=config["model"]["gradient_checkpointing"], capture_routing=False,
        )
        if not hidden.requires_grad:
            continue
        last_report = check_equivalence(
            hidden, model.get_output_embeddings(), batch["labels"], adapter_parameters(model),
            beta=settings["beta"], delta=settings["delta"], chunk_size=min(32, settings["chunk_size"]),
        )
        matches = last_report["gradients"]
        if all(
            not names or any(matches[name]["status"] == "matched" for name in names)
            for names in groups
        ):
            _print_json(last_report)
            return 0
        del hidden
    _print_json(last_report)
    print("Numerical comparison did not exercise a nonzero gradient in each enabled adapter group.", flush=True)
    return 1


def _run(args, config, device, rank, world_size):
    mode = args.mode
    if mode == "profile":
        return 0 if profile_memory(config, device) else 1
    random.seed(config["training"]["seed"])
    torch.manual_seed(config["training"]["seed"])
    if mode == "inspect-dataset":
        tokenizer = _load_tokenizer(config)
        dataset = load_dataset(config, tokenizer)
        verify_preprocessing(dataset, tokenizer)
        return 0

    adapter_path = args.adapter_path or Path(config["output"]["adapter_dir"])
    if mode == "infer":
        model, tokenizer = load_adapter(config, adapter_path, device)
        run_inference(model, tokenizer, config, device, rank, world_size, adapter_path, args.resume_inference)
        return 0

    model_path = args.resume_training or args.adapter_path
    if model_path:
        model, tokenizer = load_adapter(config, model_path, device)
    else:
        model, tokenizer = load_model(config, device)
    if rank == 0:
        _print_json(architecture_report(model))
    if mode == "inspect-model":
        return 0
    if mode == "verify-loss":
        return _verify_loss(model, config, device)
    if model_path is None:
        if rank == 0:
            ids, mask = _probe_input(tokenizer, device)
            _print_json(verify_initial_equivalence(model, ids, mask))
        if world_size > 1:
            dist.barrier()

    dataset = load_dataset(config, tokenizer)
    if mode == "dry-run":
        verify_preprocessing(dataset, tokenizer)
        return 0
    if rank == 0:
        _print_json(dataset.stats)
    collator = make_collator(config, tokenizer)
    smoke_index = None
    if mode == "smoke":
        smoke_index = min(range(len(dataset)), key=dataset.lengths.__getitem__)
        if dataset.lengths[smoke_index] > args.smoke_max_length:
            raise ValueError("No complete sample fits --smoke-max-length. Use a short valid smoke dataset.")
    train(
        model, tokenizer, dataset, collator, config, device, rank=rank, world_size=world_size,
        resume_path=args.resume_training, smoke_index=smoke_index,
    )
    if mode == "smoke":
        return 0

    saved = Path(config["output"]["adapter_dir"])
    if args.verify_reload:
        before = _probe_logits(model, tokenizer, device) if rank == 0 else None
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        model, tokenizer = load_adapter(config, saved, device)
        if rank == 0:
            after = _probe_logits(model, tokenizer, device)
            torch.testing.assert_close(after, before, rtol=2e-3, atol=2e-3)
            _print_json({"adapter_reload_max_abs_logit_difference": (after - before).abs().max().item()})
        if world_size > 1:
            dist.barrier()
    if mode == "pipeline" and config["inference"]["enabled"]:
        run_inference(model, tokenizer, config, device, rank, world_size, saved, args.resume_inference)
    return 0


def main(argv=None, *, default_mode="pipeline"):
    args = _arguments(default_mode, argv)
    if args.resume_training and args.mode not in {"train", "pipeline"}:
        raise ValueError("--resume-training applies to train or pipeline mode")
    if args.verify_reload and args.mode not in {"train", "pipeline"}:
        raise ValueError("--verify-reload applies to train or pipeline mode")
    config = _config(args)
    if args.mode == "inspect-config":
        _print_json(inspect_model_config(config))
        return 0
    device, rank, world_size = _initialize_device(args)
    try:
        return _run(args, config, device, rank, world_size)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(main())
