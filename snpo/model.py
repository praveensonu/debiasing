"""Text-only training and adapter serialization for the Qwen3.5-MoE implementation."""

import json
import math
from collections import Counter
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class LowRankUpdate(nn.Module):
    """Train in FP32 so AdamW keeps its moment buffers in FP32."""

    def __init__(self, input_dim, output_dim, rank, alpha, dropout, device):
        super().__init__()
        self.a = nn.Parameter(torch.empty(rank, input_dim, dtype=torch.float32, device=device))
        self.b = nn.Parameter(torch.zeros(output_dim, rank, dtype=torch.float32, device=device))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        low_rank = F.linear(self.dropout(x), self.a.to(x.dtype))
        return self.scaling * F.linear(low_rank, self.b.to(x.dtype))


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha, dropout):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.lora = LowRankUpdate(base.in_features, base.out_features, rank, alpha, dropout, base.weight.device)
        self.enabled = True

    def forward(self, x):
        result = self.base(x)
        if self.enabled:
            result = result + self.lora(x).to(result.dtype)
        return result


class SlicedLoRALinear(nn.Module):
    """Independently adapt named output slices of the native, fused QKV projection."""

    def __init__(self, base, sizes, projections, rank, alpha, dropout):
        super().__init__()
        self.base = base
        self.sizes = sizes
        self.lora = nn.ModuleDict({
            name: LowRankUpdate(base.in_features, sizes[name], rank, alpha, dropout, base.weight.device)
            for name in projections
        })
        self.enabled = True

    def forward(self, x):
        result = self.base(x)
        if not self.enabled:
            return result
        start = 0
        for name, size in self.sizes.items():
            if name in self.lora:
                # Linear backward needs the original input/weight, not its output.
                result[..., start:start + size].add_(self.lora[name](x))
            start += size
        return result


class FusedExpertLoRA(nn.Module):
    """Use views of the frozen stacked weights and update the selected expert's outputs."""

    def __init__(self, base, expert_idx, projections, rank, alpha, dropout):
        super().__init__()
        self.gate_up_proj = base.gate_up_proj
        self.down_proj = base.down_proj
        self.act_fn = base.act_fn
        self.config = base.config
        self._native_forward = type(base).forward
        self.num_experts = base.num_experts
        self.expert_idx = expert_idx
        _, hidden, intermediate = self.down_proj.shape
        dims = {"gate_proj": (hidden, intermediate), "up_proj": (hidden, intermediate),
                "down_proj": (intermediate, hidden)}
        self.lora = nn.ModuleDict({
            name: LowRankUpdate(*dims[name], rank, alpha, dropout, self.down_proj.device)
            for name in projections
        })
        self.enabled = True

    def forward(self, hidden_states, top_k_index, top_k_weights):
        if not self.enabled:
            return self._native_forward(self, hidden_states, top_k_index, top_k_weights)
        output = torch.zeros_like(hidden_states)
        n_tokens = hidden_states.shape[0]
        if n_tokens == 0:
            return output

        # Stable expert grouping preserves the native eager order (top-k slot, then token).
        # A flattened sort avoids allocating the one-hot [tokens, top-k, experts] tensor.
        with torch.no_grad():
            ids = top_k_index.transpose(0, 1).reshape(-1)
            order = torch.argsort(ids, stable=True)
            counts = torch.bincount(ids, minlength=self.num_experts + 1).tolist()

        offset = 0
        for index, count in enumerate(counts[:self.num_experts]):
            if count == 0:
                continue
            selected = order.narrow(0, offset, count)
            offset += count
            positions, tokens = selected // n_tokens, selected % n_tokens
            x = hidden_states[tokens]
            gate, up = F.linear(x, self.gate_up_proj[index]).chunk(2, dim=-1)
            adapt = index == self.expert_idx
            if adapt and "gate_proj" in self.lora:
                gate = gate + self.lora["gate_proj"](x).to(gate.dtype)
            if adapt and "up_proj" in self.lora:
                up = up + self.lora["up_proj"](x).to(up.dtype)
            activated = self.act_fn(gate) * up
            result = F.linear(activated, self.down_proj[index])
            if adapt and "down_proj" in self.lora:
                result = result + self.lora["down_proj"](activated).to(result.dtype)
            result = result * top_k_weights[tokens, positions, None]
            output.index_add_(0, tokens, result.to(output.dtype))
        return output


def _text_model(model):
    from transformers import Qwen3_5MoeForConditionalGeneration
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeTextModel

    if not isinstance(model, Qwen3_5MoeForConditionalGeneration):
        raise TypeError("This workflow requires native Qwen3_5MoeForConditionalGeneration.")
    text = model.model.language_model
    if not isinstance(text, Qwen3_5MoeTextModel) or not isinstance(model.model.visual, nn.Module):
        raise TypeError("The expected Qwen3.5-MoE text and vision modules were not found.")
    return text


def inject_lora(model, config):
    """Verify the runtime module layout, then isolate all trainable parameters."""
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        Qwen3_5MoeAttention,
        Qwen3_5MoeExperts,
        Qwen3_5MoeGatedDeltaNet,
        Qwen3_5MoeTopKRouter,
    )

    if hasattr(model, "_snpo_target"):
        raise ValueError("The model already contains SimNPO adapters.")
    text = _text_model(model)
    target = config["target"]
    lora = config["lora"]
    layer_idx, expert_idx = target["layer_idx"], target["expert_idx"]
    if not 0 <= layer_idx < len(text.layers):
        raise ValueError(f"Layer index {layer_idx} is outside the zero-based decoder layers.")
    layer = text.layers[layer_idx]
    experts = layer.mlp.experts
    hidden, intermediate, n_experts = text.config.hidden_size, text.config.moe_intermediate_size, text.config.num_experts
    if (
        not isinstance(experts, Qwen3_5MoeExperts)
        or not experts.is_concatenated or experts.is_transposed or experts.has_bias
        or not isinstance(layer.mlp.gate, Qwen3_5MoeTopKRouter)
        or experts.gate_up_proj.shape != (n_experts, 2 * intermediate, hidden)
        or experts.down_proj.shape != (n_experts, hidden, intermediate)
        or experts.num_experts != n_experts
    ):
        raise ValueError("Unsupported expert layout. Expected native concatenated gate/up and stacked down weights.")
    if not 0 <= expert_idx < n_experts:
        raise ValueError(f"Expert index {expert_idx} is outside the zero-based routed experts.")

    rank, alpha, dropout = lora["rank"], lora["alpha"], lora["dropout"]
    if rank <= 0 or alpha <= 0 or not 0 <= dropout < 1 or lora["bias"] != "none":
        raise ValueError("LoRA requires positive rank and alpha, dropout in [0, 1), and bias='none'.")
    attention = tuple(target["attention_projections"]) if target["enable_attention_lora"] else ()
    expert = tuple(target["expert_projections"]) if target["enable_expert_lora"] else ()
    if (target["enable_attention_lora"] and not attention) or (target["enable_expert_lora"] and not expert):
        raise ValueError("Each enabled adapter group needs at least one projection.")
    if not attention and not expert:
        raise ValueError("Enable at least one LoRA target.")
    if len(set(attention)) != len(attention) or len(set(expert)) != len(expert):
        raise ValueError("Duplicate LoRA projections are unsupported.")
    if set(expert) - {"gate_proj", "up_proj", "down_proj"}:
        raise ValueError(f"Unsupported routed expert projections: {expert}.")

    model.requires_grad_(False)
    prefix = f"model.language_model.layers.{layer_idx}"
    attention_weights = {}
    if attention:
        if layer.block_type == "linear_attention" and isinstance(layer.linear_attn, Qwen3_5MoeGatedDeltaNet):
            mixer = layer.linear_attn
            sizes = {"q_proj": mixer.key_dim, "k_proj": mixer.key_dim, "v_proj": mixer.value_dim}
            if set(attention) - {*sizes, "o_proj"}:
                raise ValueError(f"Unsupported GatedDeltaNet projections: {attention}.")
            if not isinstance(mixer.in_proj_qkv, nn.Linear) or sum(sizes.values()) != mixer.in_proj_qkv.out_features:
                raise ValueError("The native fused QKV projection did not match the Q/K/V layout.")
            start = 0
            for name, size in sizes.items():
                if name in attention:
                    attention_weights[name] = f"{prefix}.linear_attn.in_proj_qkv.weight[{start}:{start + size}, :]"
                start += size
            fused_names = [name for name in attention if name in sizes]
            if fused_names:
                mixer.in_proj_qkv = SlicedLoRALinear(mixer.in_proj_qkv, sizes, fused_names, rank, alpha, dropout)
            if "o_proj" in attention:
                mixer.out_proj = LoRALinear(mixer.out_proj, rank, alpha, dropout)
                attention_weights["o_proj"] = f"{prefix}.linear_attn.out_proj.weight"
        elif layer.block_type == "full_attention" and isinstance(layer.self_attn, Qwen3_5MoeAttention):
            if set(attention) - {"q_proj", "k_proj", "v_proj", "o_proj"}:
                raise ValueError(f"Unsupported full-attention projections: {attention}.")
            for name in attention:
                projection = getattr(layer.self_attn, name)
                if not isinstance(projection, nn.Linear):
                    raise ValueError(f"Expected a native linear projection at {prefix}.self_attn.{name}.")
                setattr(layer.self_attn, name, LoRALinear(projection, rank, alpha, dropout))
                attention_weights[name] = f"{prefix}.self_attn.{name}.weight"
        else:
            raise ValueError(f"Unsupported attention implementation in layer {layer_idx}: {layer.block_type}.")

    expert_weights = {}
    if expert:
        layer.mlp.experts = FusedExpertLoRA(experts, expert_idx, expert, rank, alpha, dropout)
        source = f"{prefix}.mlp.experts"
        slices = {"gate_proj": f"{source}.gate_up_proj[{expert_idx}, :{intermediate}, :]",
                  "up_proj": f"{source}.gate_up_proj[{expert_idx}, {intermediate}:, :]",
                  "down_proj": f"{source}.down_proj[{expert_idx}]"}
        expert_weights = {name: slices[name] for name in expert}

    model._snpo_target = {
        "layer_idx": layer_idx, "expert_idx": expert_idx, "index_base": 0,
        "attention_type": layer.block_type, "expert_weight_layout": "stacked",
        "attention_weights": attention_weights, "expert_weights": expert_weights,
    }
    model._snpo_routes = None
    architecture_report(model)
    return model


def adapter_parameters(model, group=None):
    layer = _text_model(model).layers[model._snpo_target["layer_idx"]]
    ids = set()
    for module in layer.modules():
        if isinstance(module, (LoRALinear, SlicedLoRALinear)) and group in (None, "attention"):
            ids.update(id(param) for param in module.lora.parameters())
        elif isinstance(module, FusedExpertLoRA) and group in (None, "expert"):
            ids.update(id(param) for param in module.lora.parameters())
    return ((name, param) for name, param in model.named_parameters() if id(param) in ids)


def architecture_report(model):
    text = _text_model(model)
    adapters = dict(adapter_parameters(model))
    actual = {name for name, param in model.named_parameters() if param.requires_grad}
    if actual != set(adapters) or not adapters:
        raise RuntimeError(f"Trainable parameters differ from the target: {sorted(actual ^ set(adapters))}.")
    if any(param.dtype != torch.float32 for param in adapters.values()):
        raise RuntimeError("LoRA weights must remain FP32.")
    groups = {
        group: {name: param.numel() for name, param in adapter_parameters(model, group)}
        for group in ("attention", "expert")
    }
    total = sum(param.numel() for param in model.parameters())
    trainable = sum(param.numel() for param in adapters.values())
    experts = text.layers[model._snpo_target["layer_idx"]].mlp.experts
    return {
        "model_type": model.config.model_type, "model_class": type(model).__name__,
        "num_layers": len(text.layers), "layer_types": dict(Counter(text.config.layer_types)),
        "num_experts": text.config.num_experts, "experts_per_token": text.config.num_experts_per_tok,
        "expert_tensor_shapes": {name: list(getattr(experts, name).shape)
                                 for name in ("gate_up_proj", "down_proj")},
        "vision_module": "model.visual",
        "attention_backend": text.config._attn_implementation,
        "expert_backend": text.config._experts_implementation,
        "target": model._snpo_target,
        "total_parameters": total, "frozen_parameters": total - trainable,
        "trainable_parameters": trainable, "trainable_percent": 100.0 * trainable / total,
        "trainable_parameter_names": list(adapters), "trainable_groups": groups,
    }


def _load_base_config(settings):
    from transformers import AutoConfig

    source = settings.get("name_or_path")
    if not source:
        raise ValueError("Set model.name_or_path or pass --model-name-or-path.")
    if settings.get("dtype", "bfloat16") != "bfloat16" or settings.get("use_cache", False):
        raise ValueError("Training requires bfloat16 base weights and use_cache=false.")
    revision = settings.get("revision")
    model_config = AutoConfig.from_pretrained(source, revision=revision, trust_remote_code=False)
    if model_config.model_type != "qwen3_5_moe":
        raise ValueError(f"Unsupported checkpoint type: {model_config.model_type!r}; expected qwen3_5_moe.")
    if getattr(model_config, "quantization_config", None) is not None:
        raise ValueError("Use the original unquantized Qwen checkpoint for BF16 training.")
    limit = model_config.text_config.max_position_embeddings
    if settings["max_seq_length"] > limit:
        raise ValueError(f"Configured context length {settings['max_seq_length']} exceeds checkpoint limit {limit}.")
    commit = getattr(model_config, "_commit_hash", None) or revision
    return source, model_config, commit


def inspect_model_config(config):
    """Inspect native module shapes from configuration only, with no stored weights."""
    from transformers import Qwen3_5MoeForConditionalGeneration

    source, model_config, revision = _load_base_config(config["model"])
    with torch.device("meta"):
        model = Qwen3_5MoeForConditionalGeneration._from_config(
            model_config, dtype=torch.bfloat16, experts_implementation="eager",
        )
    inject_lora(model, config)
    return {
        "inspection": "config_only", "model_source": str(source), "revision": revision,
        "checkpoint_context_limit": model_config.text_config.max_position_embeddings,
        **architecture_report(model),
    }


def load_model(config, device, *, tokenizer_path=None):
    """Load each frozen shard directly onto the specified local device in BF16."""
    from transformers import AutoTokenizer, Qwen3_5MoeForConditionalGeneration

    settings = config["model"]
    source, model_config, commit = _load_base_config(settings)
    model, loading_info = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        source, config=model_config, revision=commit, dtype=torch.bfloat16,
        device_map={"": str(torch.device(device))},
        attn_implementation=settings.get("attn_implementation", "sdpa"),
        experts_implementation="eager",
        use_kernels=settings.get("use_kernels", False),
        use_safetensors=True,
        output_loading_info=True,
    )
    invalid_load = {key: loading_info[key] for key in ("missing_keys", "mismatched_keys", "error_msgs")
                    if loading_info.get(key)}
    if invalid_load:
        raise RuntimeError(f"Could not load all native model parameters: {invalid_load}.")
    invalid = [name for name, param in model.named_parameters() if param.dtype != torch.bfloat16]
    if invalid:
        raise RuntimeError(f"Base checkpoint parameters outside BF16: {invalid[:10]}.")
    text = _text_model(model)
    text.config.use_cache = False
    text.config.output_router_logits = False
    model._snpo_base_source = str(source)
    model._snpo_base_revision = commit
    inject_lora(model, config)
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_path or source, revision=None if tokenizer_path else commit,
        trust_remote_code=False, use_fast=True,
    )
    return model, tokenizer


def training_hidden(model, input_ids, attention_mask, checkpointing=True, *, capture_routing=True):
    """Run native text decoder layers without materializing logits or enabling embedding gradients."""
    from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

    text = _text_model(model)
    target = model._snpo_target
    target_layer = target["layer_idx"]
    model._snpo_routes = None

    positions = torch.arange(input_ids.shape[1], device=input_ids.device).expand(input_ids.shape[0], -1)
    with torch.no_grad():
        hidden = text.embed_tokens(input_ids)
        mask_args = dict(config=text.config, inputs_embeds=hidden, attention_mask=attention_mask,
                         cache=None, position_ids=positions)
        # A causal query in the valid prefix cannot see right-padding keys.
        # Passing no padding mask lets SDPA use an implicit causal mask.
        full_mask_args = mask_args
        if attention_mask is not None and not (attention_mask[:, 1:] > attention_mask[:, :-1]).any():
            full_mask_args = {**mask_args, "attention_mask": None}
        masks = {
            "full_attention": create_causal_mask(**full_mask_args),
            "linear_attention": create_recurrent_attention_mask(**mask_args),
        }
        rotary = text.rotary_emb(hidden, positions.unsqueeze(0).expand(3, -1, -1))
        for idx, layer in enumerate(text.layers[:target_layer]):
            hidden = layer(hidden, attention_mask=masks[text.config.layer_types[idx]], position_ids=positions,
                           position_embeddings=rotary, cache=None, use_cache=False)

    def capture(_, _inputs, outputs):
        with torch.no_grad():
            model._snpo_routes = outputs[2].eq(target["expert_idx"]).any(dim=-1).view_as(input_ids)

    hook = text.layers[target_layer].mlp.gate.register_forward_hook(capture) if capture_routing else None
    try:
        for idx in range(target_layer, len(text.layers)):
            layer = text.layers[idx]
            args = dict(attention_mask=masks[text.config.layer_types[idx]], position_ids=positions,
                        position_embeddings=rotary, cache=None, use_cache=False)
            if checkpointing and torch.is_grad_enabled():
                hidden = checkpoint(layer, hidden, use_reentrant=False, **args)
            else:
                hidden = layer(hidden, **args)
            if hook is not None:
                hook.remove()
                hook = None
    finally:
        if hook is not None:
            hook.remove()
    return text.norm(hidden)


@torch.no_grad()
def routing_stats(model, attention_mask, token_kinds=None):
    selected = model._snpo_routes
    model._snpo_routes = None
    if selected is None:
        raise RuntimeError("Run training_hidden with capture_routing=True before requesting routing statistics.")
    valid = attention_mask.bool()
    result = {"target_tokens": (selected & valid).sum(), "input_tokens": valid.sum()}
    if token_kinds is not None:
        for kind, name in ((1, "reasoning"), (2, "answer")):
            # Attribute the route to each hidden position predicting the next supervised token.
            mask = token_kinds[..., 1:].eq(kind) & valid[..., :-1]
            result[f"target_{name}_tokens"] = (selected[..., :-1] & mask).sum()
            result[f"{name}_tokens"] = mask.sum()
    counts = torch.stack(tuple(result.values())).tolist()
    return dict(zip(result, counts, strict=True))


@contextmanager
def _adapters_disabled(model):
    adapters = [module for module in model.modules() if isinstance(module, (LoRALinear, SlicedLoRALinear, FusedExpertLoRA))]
    states = [module.enabled for module in adapters]
    try:
        for module in adapters:
            module.enabled = False
        yield
    finally:
        for module, enabled in zip(adapters, states, strict=True):
            module.enabled = enabled


@torch.no_grad()
def verify_initial_equivalence(model, input_ids, attention_mask):
    """Check initial adapter neutrality and agreement with the native hidden-state path."""
    was_training = model.training
    model.eval()
    try:
        with _adapters_disabled(model):
            base = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
        actual = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
        tolerance = 1e-2 if actual.dtype == torch.bfloat16 else 1e-6
        torch.testing.assert_close(actual, base, atol=tolerance, rtol=tolerance)
        hidden = training_hidden(model, input_ids, attention_mask, checkpointing=False, capture_routing=False)
        valid = attention_mask.bool()
        training_logits = model.get_output_embeddings()(hidden)[valid]
        native_logits = actual[valid]
        torch.testing.assert_close(training_logits, native_logits, atol=tolerance, rtol=tolerance)
        return {"initial_max_abs_logit_difference": (actual.float() - base.float()).abs().max().item(),
                "training_path_max_abs_logit_difference": (
                    training_logits.float() - native_logits.float()
                ).abs().max().item()}
    finally:
        model.train(was_training)


def save_adapter(model, tokenizer, config, destination):
    from safetensors.torch import save_file

    root = Path(destination)
    root.mkdir(parents=True, exist_ok=True)
    adapter_weights = {name: param.detach().cpu() for name, param in adapter_parameters(model)}
    report = architecture_report(model)
    metadata = {
        "format_version": 1,
        "base_model": model._snpo_base_source,
        "base_revision": model._snpo_base_revision,
        "config": config,
        "target": model._snpo_target,
        "trainable_parameters": report["trainable_groups"],
        "versions": {name: version(name) for name in ("torch", "transformers", "safetensors")},
    }
    tokenizer.save_pretrained(root / "tokenizer")
    save_file(adapter_weights, root / "adapter.safetensors")
    (root / "adapter_config.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def restore_adapter_weights(model, path):
    from safetensors.torch import load_file

    root = Path(path)
    metadata = json.loads((root / "adapter_config.json").read_text(encoding="utf-8"))
    if metadata["format_version"] != 1 or metadata["target"] != model._snpo_target:
        raise ValueError("Saved adapter format or architecture target differs from the loaded model.")
    weights = load_file(root / "adapter.safetensors")
    manifest = dict(adapter_parameters(model))
    if set(weights) != set(manifest):
        raise ValueError(f"Adapter parameter keys differ: {sorted(set(weights) ^ set(manifest))}.")
    for name, param in manifest.items():
        if weights[name].shape != param.shape or weights[name].dtype != param.dtype:
            raise ValueError(f"Saved adapter tensor shape or dtype differs for {name}.")
    with torch.no_grad():
        for name, param in manifest.items():
            param.copy_(weights[name])


def load_adapter(config, path, device):
    root = Path(path)
    metadata = json.loads((root / "adapter_config.json").read_text(encoding="utf-8"))
    if metadata["format_version"] != 1:
        raise ValueError("Unsupported SimNPO adapter format.")
    saved = metadata["config"]
    settings = config["model"]
    requested_source = settings.get("name_or_path")
    requested_revision = settings.get("revision")
    model_config = dict(saved["model"])
    model_config["name_or_path"] = requested_source or metadata["base_model"]
    if requested_revision is not None and requested_revision not in (
        metadata["base_revision"], saved["model"].get("revision")
    ):
        raise ValueError("Requested model revision differs from the saved adapter's base revision.")
    model_config["revision"] = metadata["base_revision"]
    for key in ("attn_implementation", "use_kernels"):
        if key in settings:
            model_config[key] = settings[key]
    options = {**saved, "model": model_config}
    model, tokenizer = load_model(options, device, tokenizer_path=root / "tokenizer")
    restore_adapter_weights(model, root)
    return model.eval(), tokenizer
