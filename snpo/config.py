"""Read and validate the experiment's YAML and CLI overrides."""

from pathlib import Path

import yaml


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "snpo_v1.yaml"


def merge_config(base, updates, prefix=""):
    for key, value in updates.items():
        path = f"{prefix}{key}"
        if key not in base:
            raise ValueError(f"Unknown configuration key {path}")
        if isinstance(base[key], dict):
            if not isinstance(value, dict):
                raise ValueError(f"{path} must contain a mapping")
            merge_config(base[key], value, prefix=f"{path}.")
        else:
            base[key] = value


def load_config(path, overrides=()):
    with DEFAULT_CONFIG.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if Path(path).resolve() != DEFAULT_CONFIG:
        with Path(path).open(encoding="utf-8") as stream:
            changes = yaml.safe_load(stream)
        if not isinstance(changes, dict):
            raise ValueError("Configuration file must contain a mapping")
        merge_config(config, changes)

    for override in overrides:
        key, separator, value = override.partition("=")
        if not separator:
            raise ValueError(f"Expected KEY=VALUE override, got {override!r}")
        update = yaml.safe_load(value)
        for part in reversed(key.split(".")):
            update = {part: update}
        merge_config(config, update)
    validate_config(config)
    return config


def validate_config(config):
    model = config["model"]
    training = config["training"]
    data = config["data"]
    if model["dtype"] != "bfloat16" or training["bf16"] is not True:
        raise ValueError("The base model must use BF16")
    if model["use_cache"] is not False:
        raise ValueError("Training requires model.use_cache=false")
    if training["per_device_train_batch_size"] != 1:
        raise ValueError("Training requires a micro-batch size of 1")
    if data["packing"]:
        raise ValueError("Packing is unavailable for this hybrid model: recurrent state isolation is unverified")
    for name, value in {
        "model.max_seq_length": model["max_seq_length"],
        "simnpo.chunk_size": config["simnpo"]["chunk_size"],
        "training.num_train_epochs": training["num_train_epochs"],
        "training.gradient_accumulation_steps": training["gradient_accumulation_steps"],
        "training.logging_steps": training["logging_steps"],
    }.items():
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if model["max_seq_length"] < 2:
        raise ValueError("model.max_seq_length must allow at least two tokens")
    if config["simnpo"]["beta"] <= 0:
        raise ValueError("simnpo.beta must be positive")
    if not 0 <= training["warmup_ratio"] <= 1:
        raise ValueError("training.warmup_ratio must be between zero and one")
    if type(training["checkpoint_steps"]) is not int or training["checkpoint_steps"] < 0:
        raise ValueError("training.checkpoint_steps must be a nonnegative integer")
