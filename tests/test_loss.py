import math

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from snpo.loss import check_equivalence, optimized_simnpo, reference_simnpo


def test_reference_matches_per_sample_formula_and_forgets_target():
    logits = torch.tensor(
        [
            [[1.0, -1.0, 0.5], [0.5, 0.2, -0.6], [0.2, 0.8, 0.2], [0.0, 1.0, 0.8]],
            [[0.0, 0.5, -0.5], [0.8, 1.2, 0.2], [1.1, 0.0, 0.5], [0.0, 0.0, 0.0]],
        ],
        requires_grad=True,
    )
    labels = torch.tensor([[1, -100, 2, -100], [-100, 0, 1, 2]])
    tags = torch.tensor([[1, 1, 2, 2], [0, 1, 1, 2]])
    beta, delta = 3.5, 0.8

    def nll(sequence, position, token):
        row = logits[sequence, position].detach().tolist()
        return math.log(sum(math.exp(score) for score in row)) - row[token]

    sums = [nll(0, 1, 2), nll(1, 0, 0) + nll(1, 1, 1) + nll(1, 2, 2)]
    expected = sum(
        2 / beta * math.log1p(math.exp(-beta * (total / count - delta)))
        for total, count in zip(sums, [1, 3], strict=True)
    ) / 2

    result = reference_simnpo(logits, labels, beta=beta, delta=delta, token_kinds=tags)
    torch.testing.assert_close(result.loss, torch.tensor(expected))
    torch.testing.assert_close(result.sample_nll, torch.tensor(sums))
    assert result.supervised_counts.tolist() == [1, 3]
    assert result.reasoning_counts.tolist() == [0, 2]
    assert result.answer_counts.tolist() == [1, 1]
    torch.testing.assert_close(result.answer_nll, torch.tensor([nll(0, 1, 2), nll(1, 2, 2)]))
    torch.testing.assert_close(result.reasoning_nll, torch.tensor([0.0, nll(1, 0, 0) + nll(1, 1, 1)]))
    result.loss.backward()
    # Gradient descent on the SimNPO loss lowers the forget token's logit.
    assert logits.grad[0, 1, 2] > 0
    assert torch.count_nonzero(logits.grad[0, [0, 2, 3]]) == 0


def test_shifted_counts_and_chunk_size_are_validated():
    hidden = torch.zeros(1, 3, 4)
    labels = torch.tensor([[0, -100, -100]])
    with pytest.raises(ValueError, match="after causal shifting"):
        optimized_simnpo(hidden, nn.Linear(4, 5), labels)
    with pytest.raises(ValueError, match="chunk_size"):
        optimized_simnpo(hidden, nn.Linear(4, 5), labels, chunk_size=0)
    with pytest.raises(ValueError, match="beta"):
        reference_simnpo(torch.zeros(1, 3, 5), torch.tensor([[0, 1, -100]]), beta=0)


@pytest.mark.parametrize("delta", [-20.0, 0.0, 20.0])
def test_padding_invariance_and_stability(delta):
    torch.manual_seed(2)
    head = nn.Linear(8, 11, bias=False).requires_grad_(False)
    hidden = torch.randn(2, 5, 8, requires_grad=True)
    labels = torch.tensor([[-100, 1, 1, -100, 3], [-100, -100, 2, 1, 2]])
    extended_hidden = torch.cat((hidden, torch.randn(2, 8, 8)), dim=1)
    extended_labels = torch.cat((labels, torch.full((2, 8), -100)), dim=1)
    padded = optimized_simnpo(extended_hidden, head, extended_labels, delta=delta, chunk_size=2)
    baseline = reference_simnpo(head(hidden), labels, delta=delta)
    torch.testing.assert_close(padded.loss, baseline.loss, rtol=1e-5, atol=0)
    torch.testing.assert_close(padded.sample_nll, baseline.sample_nll)
    padded_grad = torch.autograd.grad(padded.loss, hidden)[0]
    reference_grad = torch.autograd.grad(baseline.loss, hidden)[0]
    assert padded.loss.isfinite()
    assert padded_grad.isfinite().all()
    torch.testing.assert_close(padded_grad, reference_grad, rtol=1e-5, atol=0)


def test_head_chunks_are_recomputed_during_backward():
    torch.manual_seed(3)
    head = nn.Linear(16, 113, bias=False).requires_grad_(False)
    hidden = torch.randn(2, 15, 16, requires_grad=True)
    labels = torch.randint(0, 113, (2, 15))
    labels[:, 0:2] = -100
    projected_shapes = []
    hook = head.register_forward_pre_hook(
        lambda _module, args: projected_shapes.append(args[0].shape)
    )
    result = optimized_simnpo(hidden, head, labels, chunk_size=4)
    forward_rows = [shape[0] for shape in projected_shapes]
    assert sum(forward_rows) == 26
    assert max(forward_rows) == 4

    projected_shapes.clear()
    result.loss.backward()
    hook.remove()
    assert sorted(shape[0] for shape in projected_shapes) == sorted(forward_rows)
    assert torch.count_nonzero(hidden.grad) > 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_loss_and_active_adapter_gradients_match_through_frozen_layers(dtype):
    from snpo.model import LoRALinear

    torch.manual_seed(7)
    width = 16

    def frozen_linear(out_features):
        return nn.Linear(width, out_features, bias=False, dtype=dtype).requires_grad_(False)

    prefix = frozen_linear(width)
    attention = LoRALinear(frozen_linear(width), rank=4, alpha=8.0, dropout=0.0)
    active_expert = LoRALinear(frozen_linear(width), rank=4, alpha=8.0, dropout=0.0)
    unused_expert = LoRALinear(frozen_linear(width), rank=4, alpha=8.0, dropout=0.0)
    suffix = frozen_linear(width)
    head = frozen_linear(31)
    groups = {"attention": attention, "active_expert": active_expert, "unused_expert": unused_expert}
    named_adapters = [
        (f"{group}.{name}", parameter)
        for group, adapter in groups.items()
        for name, parameter in adapter.named_parameters()
        if parameter.requires_grad
    ]
    with torch.no_grad():
        # Move away from zero-initialized B so both factors must match.
        for _, parameter in named_adapters:
            parameter.normal_(std=0.04)
        hidden = prefix(torch.randn(2, 17, width, dtype=dtype))

    active_positions = torch.tensor([0, 3, 4, 5, 9, 18, 21, 22, 30])
    attended = attention(hidden).reshape(-1, width)
    routed = attended.index_select(0, active_positions)
    residual = attended.index_add(0, active_positions, active_expert(routed))
    final = checkpoint(suffix, residual.reshape_as(hidden), use_reentrant=False)
    labels = torch.randint(0, 31, (2, 17))
    labels[0, :8] = -100
    labels[1, :3] = -100
    report = check_equivalence(
        final, head, labels, named_adapters,
        delta=2.0, chunk_size=4, rtol=0.03 if dtype == torch.bfloat16 else 1e-5,
    )
    assert report["supervised_tokens"] == [9, 14]
    assert report["optimized_loss"] > 0
    assert any(name.startswith("attention.") for name in report["gradients"])
    assert any(name.startswith("active_expert.") for name in report["gradients"])
    for name, check in report["gradients"].items():
        expected = "unused" if name.startswith("unused_expert.") else "matched"
        assert check["status"] == expected
    assert all(
        parameter.grad is None
        for module in (prefix, suffix, head)
        for parameter in module.parameters()
    )
