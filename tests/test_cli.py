import json
import math
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from safetensors.torch import load_file
from tokenizers.pre_tokenizers import ByteLevel
from transformers import Qwen3_5MoeConfig, Qwen3_5MoeForConditionalGeneration, Qwen3_5Tokenizer

from snpo.cli import main

from test_data import TEMPLATE, frame  # noqa: F401
from test_model import tiny_model


def test_inspect_config_reports_exact_targets_without_weights_or_device(tmp_path, monkeypatch, capsys):
    Qwen3_5MoeConfig().save_pretrained(tmp_path)

    def unexpected(*args, **kwargs):
        pytest.fail("Config-only inspection must not load checkpoint weights or initialize a device")

    monkeypatch.setattr(Qwen3_5MoeForConditionalGeneration, "from_pretrained", unexpected)
    monkeypatch.setattr("snpo.cli.make_accelerator", unexpected)
    assert main([
        "--mode", "inspect-config", "--model-name-or-path", str(tmp_path),
        "--set", "model.max_seq_length=32768",
    ]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["inspection"] == "config_only"
    assert report["num_layers"] == 40
    assert report["experts_per_token"] == 8
    assert report["expert_tensor_shapes"] == {
        "gate_up_proj": [256, 1024, 2048], "down_proj": [256, 2048, 512],
    }
    assert report["trainable_parameters"] == 352_256
    target = report["target"]
    assert target["attention_type"] == "linear_attention"
    prefix = "model.language_model.layers.26"
    assert target["attention_weights"] == {
        name: f"{prefix}.linear_attn.in_proj_qkv.weight[{start}:{stop}, :]"
        for name, start, stop in (("q_proj", 0, 2048), ("k_proj", 2048, 4096), ("v_proj", 4096, 8192))
    }
    assert target["expert_weights"] == {
        "gate_proj": f"{prefix}.mlp.experts.gate_up_proj[236, :512, :]",
        "up_proj": f"{prefix}.mlp.experts.gate_up_proj[236, 512:, :]",
        "down_proj": f"{prefix}.mlp.experts.down_proj[236]",
    }


@pytest.fixture
def cli_experiment(tmp_path, frame):
    model = tmp_path / "base"
    tokens = ["<pad>", "<bos>", "<|im_end|>", "<unk>", *sorted(ByteLevel.alphabet())]
    tokenizer = Qwen3_5Tokenizer(
        vocab={token: index for index, token in enumerate(tokens)},
        pad_token="<pad>", bos_token="<bos>", eos_token="<|im_end|>", unk_token="<unk>",
        chat_template=TEMPLATE,
    )
    tokenizer.add_tokens(["<|im_start|>", "<think>", "</think>"], special_tokens=True)
    base = tiny_model()
    base.resize_token_embeddings(len(tokenizer), mean_resizing=False)
    base.save_pretrained(model)
    tokenizer.save_pretrained(model)
    corpus = tmp_path / "forget.parquet"
    frame.loc[1, "reasoning"] = None
    frame.to_parquet(corpus)
    output = tmp_path / "adapter"
    results = tmp_path / "results.parquet"
    args = [
        "--device", "cpu", "--model-name-or-path", str(model), "--forget-path", str(corpus),
        "--set", "model.max_seq_length=128", "--set", "target.layer_idx=1",
        "--set", "target.expert_idx=2", "--set", "lora.rank=2", "--set", "lora.alpha=4",
        "--set", "simnpo.delta=3.0", "--set", "simnpo.chunk_size=2",
        "--set", "training.gradient_accumulation_steps=1", "--set", "training.warmup_ratio=0",
        "--set", "training.checkpoint_steps=1", "--set", "inference.max_new_tokens=2",
        "--set", "inference.do_sample=false", "--set", f"output.adapter_dir={output}",
        "--set", f"output.results_path={results}", "--set", f"output.logging_dir={tmp_path / 'logs'}",
    ]
    return args, output, results


def test_separate_training_and_inference_with_saved_metrics(cli_experiment, tmp_path, capsys):
    args, output, results = cli_experiment
    args = [*args, "--set", "training.logging_steps=10"]
    log = tmp_path / "logs" / "training.jsonl"
    assert main([*args, "--mode", "dry-run"]) == 0
    assert main([*args, "--mode", "smoke"]) == 0
    assert not dist.is_initialized()
    assert not output.exists()
    assert not log.exists()

    assert main([*args, "--verify-reload"]) == 0
    assert (output / "adapter.safetensors").is_file()
    assert not results.exists()
    records = [json.loads(line) for line in log.read_text().splitlines()]
    assert [record["step"] for record in records] == [1, 2]
    assert sum(record["reasoning_token_nll"] is None for record in records) == 1
    for record in records:
        for metric in ("simnpo_loss", "gradient_norm", "attention_lora_gradient_norm", "expert_lora_gradient_norm"):
            assert math.isfinite(record[metric]) and record[metric] >= 0
    assert "adapter_reload_max_abs_logit_difference" in capsys.readouterr().out
    assert main([*args, "--mode", "verify-loss", "--adapter-path", str(output)]) == 0
    assert main([*args, "--mode", "infer"]) == 0
    assert results.exists()
    assert main([*args, "--mode", "infer", "--resume-inference"]) == 0
    assert records == [json.loads(line) for line in log.read_text().splitlines()]

    resumed = tmp_path / "resumed"
    checkpoint = output / "checkpoints" / "step-00000001"
    assert (checkpoint / "training_state.pt").exists()
    assert main([
        *args, "--mode", "train", "--resume-training", str(checkpoint),
        "--set", f"output.adapter_dir={resumed}", "--set", f"output.logging_dir={resumed / 'logs'}",
    ]) == 0
    original = load_file(Path(output) / "adapter.safetensors")
    after_resume = load_file(resumed / "adapter.safetensors")
    assert original.keys() == after_resume.keys()
    for name in original:
        torch.testing.assert_close(after_resume[name], original[name], atol=0, rtol=0)
