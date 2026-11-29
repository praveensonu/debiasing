"""SimNPO objectives for batches of independent, causally shifted samples."""

import math
from collections.abc import Callable, Iterable
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint

IGNORE_INDEX = -100


class SimNPOResult(NamedTuple):
    loss: Tensor
    sample_nll: Tensor
    supervised_counts: Tensor
    reasoning_nll: Tensor | None
    reasoning_counts: Tensor | None
    answer_nll: Tensor | None
    answer_counts: Tensor | None


def _shift(labels: Tensor, values: Tensor) -> tuple[Tensor, Tensor]:
    if labels.ndim != 2 or values.ndim != 3 or values.shape[:2] != labels.shape:
        raise ValueError("Expected [batch, sequence] labels and matching [batch, sequence, width] values")
    if labels.shape[0] == 0:
        raise ValueError("Expected at least one sample")

    shifted = labels[:, 1:]
    counts = shifted.ne(IGNORE_INDEX).sum(dim=-1)
    if (counts == 0).any():
        raise ValueError("Sample contains no supervised tokens after causal shifting")
    return shifted, counts


def _simnpo(
    token_nll: Tensor,
    counts: Tensor,
    beta: float,
    delta: float,
    token_kinds: Tensor | None,
) -> SimNPOResult:
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError("beta must be finite and positive")
    if not math.isfinite(delta):
        raise ValueError("delta must be finite")

    sample_nll = token_nll.sum(dim=-1)
    normalized_nll = sample_nll / counts.float()
    loss = (-2.0 / beta * F.logsigmoid(beta * (normalized_nll - delta))).mean()

    if token_kinds is None:
        return SimNPOResult(loss, sample_nll, counts, None, None, None, None)
    # Diagnostic values do not participate in the objective.
    reasoning = token_kinds.eq(1)
    answer = token_kinds.eq(2)
    with torch.no_grad():
        return SimNPOResult(
            loss,
            sample_nll,
            counts,
            token_nll.masked_fill(~reasoning, 0).sum(dim=-1),
            reasoning.sum(dim=-1),
            token_nll.masked_fill(~answer, 0).sum(dim=-1),
            answer.sum(dim=-1),
        )


def _shift_kinds(token_kinds: Tensor | None, labels: Tensor) -> Tensor | None:
    if token_kinds is None:
        return None
    if token_kinds.shape != labels.shape:
        raise ValueError("token_kinds must have the same shape as labels")
    # Tags on ignored labels (including padding) are never counted.
    return token_kinds[:, 1:].masked_fill(labels[:, 1:].eq(IGNORE_INDEX), 0)


def reference_simnpo(
    logits: Tensor,
    labels: Tensor,
    *,
    beta: float = 3.5,
    delta: float = 0.0,
    token_kinds: Tensor | None = None,
) -> SimNPOResult:
    """Full-logits reference. Evaluate cross-entropy and normalization in FP32."""
    shifted, counts = _shift(labels, logits)
    token_nll = F.cross_entropy(
        logits[:, :-1, :].float().transpose(1, 2),
        shifted,
        ignore_index=IGNORE_INDEX,
        reduction="none",
    )
    return _simnpo(token_nll, counts, beta, delta, _shift_kinds(token_kinds, labels))


def optimized_simnpo(
    hidden_states: Tensor,
    lm_head: Callable[[Tensor], Tensor],
    labels: Tensor,
    *,
    beta: float = 3.5,
    delta: float = 0.0,
    chunk_size: int = 128,
    token_kinds: Tensor | None = None,
) -> SimNPOResult:
    """Project supervised positions in chunks and rematerialize each chunk on backward.

    The frozen, position-wise LM head uses the model's dtype. Only a chunk of
    logits and the corresponding FP32 cross-entropy intermediates are live at
    any one time. The remaining buffers scale with hidden size or token count.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    shifted, counts = _shift(labels, hidden_states)
    shifted_kinds = _shift_kinds(token_kinds, labels)
    valid = shifted.ne(IGNORE_INDEX)
    rows, positions = valid.nonzero(as_tuple=True)
    selected_hidden = hidden_states[rows, positions]
    selected_labels = shifted[rows, positions]

    def linear_cross_entropy(chunk_hidden: Tensor, chunk_labels: Tensor) -> Tensor:
        logits = lm_head(chunk_hidden)
        return F.cross_entropy(logits.float(), chunk_labels, reduction="none")

    parts = []
    for chunk_hidden, chunk_labels in zip(
        selected_hidden.split(chunk_size),
        selected_labels.split(chunk_size),
        strict=True,
    ):
        if torch.is_grad_enabled() and chunk_hidden.requires_grad:
            part = checkpoint(
                linear_cross_entropy,
                chunk_hidden,
                chunk_labels,
                use_reentrant=False,
                preserve_rng_state=False,
            )
        else:
            part = linear_cross_entropy(chunk_hidden, chunk_labels)
        parts.append(part)

    token_nll = torch.cat(parts)
    token_nll = token_nll.new_zeros(shifted.shape).masked_scatter(valid, token_nll)
    return _simnpo(token_nll, counts, beta, delta, shifted_kinds)


def check_equivalence(
    hidden_states: Tensor,
    lm_head: Callable[[Tensor], Tensor],
    labels: Tensor,
    named_adapters: Iterable[tuple[str, Tensor]],
    *,
    beta: float = 3.5,
    delta: float = 0.0,
    chunk_size: int = 128,
    rtol: float = 0.03,
    max_reference_tokens: int = 256,
) -> dict:
    """Compare both objectives and adapter gradients on one short forward graph.

    The caller configures a deterministic forward (e.g. evaluation mode with
    grad enabled). Per-parameter relative L2 error is scaled by the larger
    gradient norm so even tiny, nonzero gradients are meaningfully checked.
    """
    if labels.numel() > max_reference_tokens:
        raise ValueError(f"Full-logits comparison is limited to {max_reference_tokens} tokens")
    if not hidden_states.requires_grad:
        raise ValueError("Equivalence check requires a differentiable hidden-state graph")
    if not math.isfinite(rtol) or rtol < 0:
        raise ValueError("rtol must be finite and nonnegative")
    adapters = list(named_adapters)
    if not adapters or not all(param.requires_grad for _, param in adapters):
        raise ValueError("Equivalence check requires named trainable adapter parameters")
    names, parameters = zip(*adapters, strict=True)
    if len(set(names)) != len(names):
        raise ValueError("Adapter names must be unique")

    optimized = optimized_simnpo(
        hidden_states, lm_head, labels, beta=beta, delta=delta, chunk_size=chunk_size
    )
    optimized_gradients = torch.autograd.grad(
        optimized.loss, parameters, allow_unused=True, retain_graph=True
    )
    reference = reference_simnpo(lm_head(hidden_states), labels, beta=beta, delta=delta)
    reference_gradients = torch.autograd.grad(reference.loss, parameters, allow_unused=True)

    torch.testing.assert_close(optimized.supervised_counts, reference.supervised_counts)
    torch.testing.assert_close(optimized.sample_nll, reference.sample_nll, rtol=rtol, atol=0)
    torch.testing.assert_close(optimized.loss, reference.loss, rtol=rtol, atol=0)
    gradient_checks = {}
    for name, actual, expected in zip(names, optimized_gradients, reference_gradients, strict=True):
        if actual is None and expected is None:
            gradient_checks[name] = {"status": "unused"}
            continue
        if actual is None or expected is None:
            raise AssertionError(f"Adapter gradient usage differs for {name}")
        actual = actual.double()
        expected = expected.double()
        actual_norm = actual.norm().item()
        expected_norm = expected.norm().item()
        scale = max(actual_norm, expected_norm)
        error = (actual - expected).norm().item()
        if not math.isfinite(error) or not math.isfinite(scale) or error > rtol * scale:
            raise AssertionError(f"Adapter gradient mismatch for {name}: L2 error {error}, scale {scale}")
        gradient_checks[name] = {
            "status": "matched" if scale else "zero",
            "reference_l2_norm": expected_norm,
            "relative_l2_error": error / scale if scale else 0.0,
        }

    return {
        "optimized_loss": optimized.loss.item(),
        "reference_loss": reference.loss.item(),
        "supervised_tokens": optimized.supervised_counts.tolist(),
        "gradients": gradient_checks,
    }
