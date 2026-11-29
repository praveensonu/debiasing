"""BF16 single-device and synchronous data-parallel SimNPO training."""

import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile
import time
import warnings
from contextlib import nullcontext

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from .loss import optimized_simnpo
from .model import adapter_parameters, routing_stats, save_adapter, training_hidden


TARGET_ROUTED_TOKENS = 8


class TrainingObjective(nn.Module):
    """Return the SimNPO scalar and detached measurements to the DDP reducer."""

    def __init__(self, model, config):
        super().__init__()
        self.model = model
        self.checkpointing = config["model"]["gradient_checkpointing"]
        loss = config["simnpo"]
        self.beta = loss["beta"]
        self.delta = loss["delta"]
        self.chunk_size = loss["chunk_size"]
        self.anchor_name = next(iter(adapter_parameters(model)))[0]

    def anchor(self):
        # An expert-only model can have no live graph if no token selects it.
        return self.model.get_parameter(self.anchor_name).view(-1)[0] * 0.0

    def forward(self, batch):
        if batch is None:
            return self.anchor(), None

        hidden = training_hidden(
            self.model, batch["input_ids"], batch["attention_mask"],
            checkpointing=self.checkpointing,
        )
        result = optimized_simnpo(
            hidden, self.model.get_output_embeddings(), batch["labels"],
            beta=self.beta, delta=self.delta, chunk_size=self.chunk_size,
            token_kinds=batch["token_kinds"],
        )
        with torch.no_grad():
            routing = routing_stats(self.model, batch["attention_mask"], batch["token_kinds"])
            metrics = torch.stack([
                torch.as_tensor(value, device=hidden.device, dtype=torch.float64)
                for value in (
                    result.loss.detach(), result.sample_nll.sum(), result.supervised_counts.sum(),
                    result.reasoning_nll.sum(), result.reasoning_counts.sum(),
                    result.answer_nll.sum(), result.answer_counts.sum(),
                    batch["attention_mask"].sum(), routing.get("target_tokens", 0),
                    routing.get("target_reasoning_tokens", 0), routing.get("target_answer_tokens", 0),
                    routing.get("reasoning_tokens", 0), routing.get("answer_tokens", 0), 1,
                )
            ])
        loss = result.loss if result.loss.requires_grad else result.loss + self.anchor()
        return loss, metrics


def make_optimizer(model, config):
    trainable = [param for _, param in adapter_parameters(model)]
    if not trainable or any(param.dtype != torch.float32 for param in trainable):
        raise ValueError("AdamW requires FP32 trainable adapter parameters")
    training = config["training"]
    return torch.optim.AdamW(
        trainable, lr=training["learning_rate"], weight_decay=training["weight_decay"],
    )


def make_scheduler(optimizer, training, total_steps):
    if training["lr_scheduler_type"] != "constant_with_warmup":
        raise ValueError("Supported scheduler: constant_with_warmup")
    warmup_steps = math.ceil(total_steps * training["warmup_ratio"])
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min(1, step / warmup_steps) if warmup_steps else 1,
    )


def epoch_order(lengths, epoch, seed, group_by_length, window_size):
    """Shuffle deterministically, then bucket nearby samples by length."""
    generator = torch.Generator().manual_seed(seed + epoch)
    indices = torch.randperm(len(lengths), generator=generator).tolist()
    if group_by_length:
        bucket_size = window_size * 16
        for start in range(0, len(indices), bucket_size):
            stop = start + bucket_size
            indices[start:stop] = sorted(indices[start:stop], key=lengths.__getitem__, reverse=True)
    return indices


def move_batch(batch, device):
    return {
        name: tensor.to(device, non_blocking=True)
        for name, tensor in batch.items() if isinstance(tensor, torch.Tensor)
    }


def accumulate_window(objective, get_batch, indices, rank, world_size, device):
    """Backpropagate one equally weighted objective over all real samples."""
    local_indices = indices[rank::world_size]
    metrics = torch.zeros(14, device=device, dtype=torch.float64)
    local_count = len(local_indices)
    for slot, index in enumerate(local_indices or [None]):
        # Every rank runs exactly one synchronized backward, even at a short tail.
        suppress_sync = world_size > 1 and slot < local_count - 1
        sync_context = objective.no_sync() if suppress_sync else nullcontext()
        with sync_context:
            loss, sample_metrics = objective(None if index is None else get_batch(index))
            (loss * (world_size / len(indices))).backward()
        if sample_metrics is not None:
            metrics += sample_metrics
    if world_size > 1:
        dist.all_reduce(metrics, op=dist.ReduceOp.SUM)
    return metrics


def wrap_distributed(objective, model, device):
    # All frozen weights come from the same pretrained checkpoint. Synchronize
    # only the trainable tensors, avoiding a full BF16 model broadcast.
    for _, param in adapter_parameters(model):
        dist.broadcast(param.detach(), src=0)
    return DistributedDataParallel(
        objective, device_ids=[device.index] if device.type == "cuda" else None,
        broadcast_buffers=False, find_unused_parameters=True, init_sync=False,
    )


def gradient_norm(parameters):
    norms = [param.grad.detach().norm(dtype=torch.float64) for param in parameters if param.grad is not None]
    return torch.linalg.vector_norm(torch.stack(norms)).item() if norms else 0.0


def _rng_state(device):
    return {
        "python": random.getstate(),
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def _restore_rng(state, device):
    random.setstate(state["python"])
    torch.set_rng_state(state["cpu"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)


def _training_identity(config, world_size):
    with open(config["data"]["forget_path"], "rb") as stream:
        dataset_digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "world_size": world_size,
        "sections": {key: config[key] for key in ("model", "data", "target", "lora", "simnpo", "training")},
        "dataset_sha256": dataset_digest,
    }


def _save_checkpoint(model, tokenizer, config, optimizer, scheduler, state, device, rank, world_size):
    rng_states = [_rng_state(device)]
    if world_size > 1:
        local, = rng_states
        rng_states = [None] * world_size
        dist.all_gather_object(rng_states, local)
    if rank == 0:
        directory = Path(config["output"]["adapter_dir"]) / "checkpoints"
        directory.mkdir(parents=True, exist_ok=True)
        destination = directory / f"step-{state['step']:08d}"
        with tempfile.TemporaryDirectory(dir=directory) as temporary:
            checkpoint = Path(temporary) / "checkpoint"
            save_adapter(model, tokenizer, config, checkpoint)
            torch.save({
                **state, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "rng_states": rng_states,
            }, checkpoint / "training_state.pt")
            os.rename(checkpoint, destination)
    if world_size > 1:
        dist.barrier()


def _get_state(config, optimizer, scheduler, resume_path, device, rank, world_size):
    identity = None
    if resume_path or config["training"]["checkpoint_steps"]:
        identity = _training_identity(config, world_size)
    state = {"step": 0, "next_epoch": 0, "next_offset": 0, "identity": identity}
    if resume_path:
        checkpoint = torch.load(Path(resume_path) / "training_state.pt", map_location="cpu", weights_only=True)
        if checkpoint["identity"] != identity:
            raise ValueError("Training resume requires the same dataset, training configuration and world size")
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        _restore_rng(checkpoint["rng_states"][rank], device)
        for key in ("step", "next_epoch", "next_offset"):
            state[key] = checkpoint[key]
    return state


def training_metrics(values, *, step, epoch, learning_rate, grad_norm, attention_norm,
                     expert_norm, expert_gradient_steps, elapsed, peak_memory):
    (loss, nll, count, reasoning_nll, reasoning_count, answer_nll, answer_count, input_tokens,
     target_tokens, target_reasoning, target_answer, reasoning_tokens, answer_tokens, samples) = values

    def ratio(numerator, denominator):
        return numerator / denominator if denominator else None

    return {
        "step": step,
        "epoch": epoch,
        "simnpo_loss": loss / samples,
        "mean_forget_nll": nll / samples,
        "mean_forget_token_nll": nll / count,
        "mean_supervised_tokens": count / samples,
        "reasoning_token_nll": ratio(reasoning_nll, reasoning_count),
        "answer_token_nll": ratio(answer_nll, answer_count),
        "learning_rate": learning_rate,
        "gradient_norm": grad_norm,
        "attention_lora_gradient_norm": attention_norm,
        "expert_lora_gradient_norm": expert_norm,
        "expert_gradient_steps": expert_gradient_steps,
        "target_expert_routed_tokens": int(target_tokens),
        "target_expert_activation_rate": ratio(target_tokens, input_tokens),
        "target_expert_reasoning_tokens": int(target_reasoning),
        "target_expert_reasoning_activation_rate": ratio(target_reasoning, reasoning_tokens),
        "target_expert_answer_tokens": int(target_answer),
        "target_expert_answer_activation_rate": ratio(target_answer, answer_tokens),
        "tokens_per_second": input_tokens / elapsed,
        "peak_gpu_memory": peak_memory,
    }


def train(model, tokenizer, dataset, collator, config, device, *, rank=0, world_size=1,
          resume_path=None, smoke_index=None):
    training = config["training"]
    seed = training["seed"]
    random.seed(seed + rank)
    torch.manual_seed(seed + rank)
    model.train()
    objective = TrainingObjective(model, config)
    if world_size > 1:
        objective = wrap_distributed(objective, model, device)
    optimizer = make_optimizer(model, config)
    accumulation = training["gradient_accumulation_steps"] * world_size
    epochs = training["num_train_epochs"]
    total_steps = math.ceil(len(dataset) / accumulation) * epochs
    scheduler = make_scheduler(optimizer, training, total_steps) if smoke_index is None else None
    state = _get_state(config, optimizer, scheduler, resume_path, device, rank, world_size)
    attention = [param for _, param in adapter_parameters(model, "attention")]
    expert = [param for _, param in adapter_parameters(model, "expert")]
    all_adapters = attention + expert
    logs = Path(config["output"]["logging_dir"]) / "training.jsonl"
    if rank == 0 and smoke_index is None:
        logs.parent.mkdir(parents=True, exist_ok=True)

    expert_gradient_steps = 0
    routed_tokens = 0
    start_epoch = state["next_epoch"]

    def get_batch(index):
        return move_batch(collator([dataset[index]]), device)

    for epoch in range(start_epoch, epochs):
        order = epoch_order(dataset.lengths, epoch, seed, config["data"]["group_by_length"], accumulation)
        if smoke_index is not None:
            order = [smoke_index]
        start_offset = state["next_offset"] if epoch == start_epoch else 0
        for offset in range(start_offset, len(order), accumulation):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            window = order[offset:offset + accumulation]
            metrics = accumulate_window(objective, get_batch, window, rank, world_size, device)
            values = metrics.tolist()
            # Zero anchors keep collectives aligned. Preserve AdamW's skip
            # semantics if the targeted expert had no live tokens globally.
            if not values[TARGET_ROUTED_TOKENS]:
                for param in expert:
                    param.grad = None
            attention_norm = gradient_norm(attention)
            expert_norm = gradient_norm(expert)
            expert_gradient_steps += int(expert_norm > 0)
            routed_tokens += int(values[TARGET_ROUTED_TOKENS])
            grad_norm = math.hypot(attention_norm, expert_norm)
            torch.nn.utils.clip_grad_norm_(
                all_adapters, training["max_grad_norm"], error_if_nonfinite=True,
            )
            lr = optimizer.param_groups[0]["lr"]
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - start
            peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
            if world_size > 1:
                timing = torch.tensor([elapsed, peak or 0], dtype=torch.float64, device=device)
                dist.all_reduce(timing, op=dist.ReduceOp.MAX)
                elapsed, max_peak = timing.tolist()
                peak = int(max_peak) if peak is not None else None
            state["step"] += 1
            metrics = training_metrics(
                values, step=state["step"], epoch=epoch + min(offset + len(window), len(order)) / len(order),
                learning_rate=lr, grad_norm=grad_norm, attention_norm=attention_norm, expert_norm=expert_norm,
                expert_gradient_steps=expert_gradient_steps, elapsed=elapsed, peak_memory=peak,
            )
            if rank == 0 and (state["step"] % training["logging_steps"] == 0 or smoke_index is not None):
                line = json.dumps(metrics, allow_nan=False)
                print(line, flush=True)
                if smoke_index is None:
                    with logs.open("a" if resume_path or state["step"] > training["logging_steps"] else "w",
                                   encoding="utf-8") as stream:
                        stream.write(line + "\n")
            if smoke_index is not None:
                return metrics
            next_offset = offset + accumulation
            state["next_epoch"], state["next_offset"] = (
                (epoch + 1, 0) if next_offset >= len(order) else (epoch, next_offset)
            )
            if training["checkpoint_steps"] and state["step"] % training["checkpoint_steps"] == 0:
                _save_checkpoint(model, tokenizer, config, optimizer, scheduler, state, device, rank, world_size)

    if rank == 0:
        if expert and (not routed_tokens or not expert_gradient_steps):
            warnings.warn("The targeted expert had no routed tokens or no nonzero adapter gradients in this run")
        save_adapter(model, tokenizer, config, Path(config["output"]["adapter_dir"]))
    if world_size > 1:
        dist.barrier()
    return None
