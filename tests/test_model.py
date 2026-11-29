import pytest
import torch

from snpo.model import (
    FusedExpertLoRA,
    adapter_parameters,
    architecture_report,
    inject_lora,
    load_adapter,
    load_model,
    routing_stats,
    save_adapter,
    training_hidden,
    verify_initial_equivalence,
)


def tiny_model():
    from transformers import Qwen3_5MoeConfig, Qwen3_5MoeForConditionalGeneration

    config = Qwen3_5MoeConfig(
        text_config={
            "vocab_size": 32, "hidden_size": 16, "num_hidden_layers": 3,
            "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 8,
            "layer_types": ["linear_attention", "linear_attention", "full_attention"],
            "linear_num_key_heads": 2, "linear_num_value_heads": 2,
            "linear_key_head_dim": 4, "linear_value_head_dim": 4,
            "num_experts": 4, "num_experts_per_tok": 3, "moe_intermediate_size": 8,
            "shared_expert_intermediate_size": 8, "max_position_embeddings": 128,
            "pad_token_id": 0, "bos_token_id": 1, "eos_token_id": 2,
        },
        vision_config={
            "depth": 1, "hidden_size": 16, "intermediate_size": 16, "num_heads": 2,
            "patch_size": 2, "temporal_patch_size": 2, "spatial_merge_size": 2,
            "out_hidden_size": 16, "num_position_embeddings": 16,
        },
    )
    torch.manual_seed(42)
    return Qwen3_5MoeForConditionalGeneration._from_config(config, experts_implementation="eager")


def adapter_config():
    return {
        "model": {"max_seq_length": 128, "dtype": "bfloat16", "use_cache": False},
        "target": {
            "layer_idx": 1, "expert_idx": 2, "enable_attention_lora": True,
            "enable_expert_lora": True, "attention_projections": ["q_proj", "k_proj", "v_proj"],
            "expert_projections": ["gate_proj", "up_proj", "down_proj"],
        },
        "lora": {"rank": 2, "alpha": 4, "dropout": 0.0, "bias": "none"},
        "simnpo": {"beta": 3.5, "delta": 0.0},
    }


@pytest.fixture
def batch():
    ids = torch.tensor([[4, 5, 6, 7, 8, 9, 10], [11, 12, 13, 14, 15, 0, 0]])
    mask = ids.ne(0).long()
    labels = ids.masked_fill(mask.eq(0), -100)
    labels[:, :2] = -100
    return ids, mask, labels


def test_frozen_prefix_suffix_and_native_equivalence(batch):
    model = tiny_model()
    ids, mask, _ = batch
    baseline = model.eval()(input_ids=ids, attention_mask=mask, use_cache=False).logits
    layers = model.model.language_model.layers
    before = layers[1].mlp.experts
    inject_lora(model, adapter_config())
    assert layers[1].mlp.experts.gate_up_proj is before.gate_up_proj
    assert layers[1].mlp.experts.down_proj is before.down_proj
    torch.testing.assert_close(
        model(input_ids=ids, attention_mask=mask, use_cache=False).logits, baseline, rtol=0, atol=0,
    )
    assert verify_initial_equivalence(model, ids, mask)["training_path_max_abs_logit_difference"] == 0.0

    model.train()
    tracking = []
    hooks = [layer.register_forward_pre_hook(lambda *_: tracking.append(torch.is_grad_enabled())) for layer in layers]
    hidden = training_hidden(model, ids, mask)
    assert tracking == [False, True, True]
    assert hidden.requires_grad
    stats = routing_stats(model, mask, torch.tensor([[0, 0, 1, 1, 1, 2, 2], [0, 0, 1, 1, 2, 0, 0]]))
    assert stats["target_tokens"] > 0
    assert stats["reasoning_tokens"] == 5
    assert stats["answer_tokens"] == 3
    assert stats["input_tokens"] == 12
    model.get_output_embeddings()(hidden).square().mean().backward()
    for hook in hooks:
        hook.remove()
    expected = dict(adapter_parameters(model))
    assert expected.keys() == {name for name, param in model.named_parameters() if param.requires_grad}
    assert all(param.grad is not None for param in expected.values())
    assert all(param.grad is None for name, param in model.named_parameters() if name not in expected)
    assert all(torch.count_nonzero(param.grad) for name, param in expected.items() if name.endswith(".b"))
    assert architecture_report(model)["trainable_parameters"] == 288


def test_expert_adapter_affects_only_routes_to_selected_expert():
    model = tiny_model()
    base = model.model.language_model.layers[1].mlp.experts
    experts = FusedExpertLoRA(base, 2, ["gate_proj", "up_proj", "down_proj"], 2, 4, 0.0)
    x = torch.randn(3, 16)
    indices = torch.tensor([[0, 1], [0, 2], [1, 3]])
    weights = torch.full((3, 2), 0.5)
    with torch.no_grad():
        baseline = base(x, indices, weights)
        for adapter in experts.lora.values():
            adapter.b.fill_(0.5)
        adapted = experts(x, indices, weights)
    torch.testing.assert_close(adapted[[0, 2]], baseline[[0, 2]], atol=0, rtol=0)
    assert not torch.equal(adapted[1], baseline[1])
    experts(x, indices, weights).square().sum().backward()
    assert all(param.grad is not None for param in experts.lora.parameters())


def test_bfloat16_native_qwen_loss_and_target_gradient_equivalence(batch):
    from snpo.loss import check_equivalence

    model = inject_lora(tiny_model().to(torch.bfloat16), adapter_config())
    with torch.no_grad():
        for name, param in adapter_parameters(model):
            if name.endswith(".b"):
                param.normal_(std=0.01)
    ids, mask, labels = batch
    hidden = training_hidden(model, ids, mask)
    stats = routing_stats(model, mask)
    assert stats["target_tokens"] > 0
    equivalence = check_equivalence(
        hidden, model.get_output_embeddings(), labels, adapter_parameters(model), chunk_size=2,
    )
    assert all(gradient["status"] == "matched" for gradient in equivalence["gradients"].values())


def test_bfloat16_checkpoint_load_and_adapter_reload(tmp_path, batch):
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    model_path, adapter_path = tmp_path / "base", tmp_path / "adapter"
    tiny_model().save_pretrained(model_path)
    inner = Tokenizer(models.WordLevel({"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3}, unk_token="<unk>"))
    PreTrainedTokenizerFast(
        tokenizer_object=inner, pad_token="<pad>", eos_token="</s>", bos_token="<s>", unk_token="<unk>",
    ).save_pretrained(model_path)
    cfg = adapter_config()
    cfg["model"]["name_or_path"] = str(model_path)
    model, tokenizer = load_model(cfg, "cpu")
    assert all(param.dtype == torch.bfloat16 for param in model.parameters() if not param.requires_grad)
    assert model.model.language_model.config.use_cache is False
    for name, param in adapter_parameters(model):
        if name.endswith(".b"):
            param.data.normal_(std=0.02)
    ids, mask, _ = batch
    save_adapter(model, tokenizer, cfg, adapter_path)
    reloaded, _ = load_adapter(cfg, adapter_path, "cpu")
    with torch.inference_mode():
        expected = model.eval()(input_ids=ids, attention_mask=mask, use_cache=False).logits
        actual = reloaded(input_ids=ids, attention_mask=mask, use_cache=False).logits
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        generation = reloaded.generate(
            input_ids=ids[:1], attention_mask=mask[:1], max_new_tokens=2, use_cache=True, do_sample=False,
        )
    assert ids.shape[1] < generation.shape[1] <= ids.shape[1] + 2
