#!/usr/bin/env python
"""Unit tests for sync-free large-slab Fused Linear Cross-Entropy (``halo.kernels.fused_linear_ce``).

Verifies:
- Forward loss, ``d_hidden``, ``d_weight``, optional ``d_bias``, and ``token_accuracy`` parity against
  reference ``F.cross_entropy`` across shifted ``labels``, direct ``shift_labels``, ``num_items_in_batch``
  (Python ``int`` and 0-dim ``torch.Tensor``), non-unit ``grad_output`` (0.25 and 2.5), multi-chunk slabs
  with non-divisible tails, BF16/FP32 dtypes, and ``retain_graph=True``.
- Edge cases: all-ignored (``-100``) batch, ``T == 1`` empty shift, frozen head, ``torch.no_grad()``,
  and ``return_token_accuracy=False``.
- ``HALO_SYNC_FREE_FLCE`` kill switch and runtime activation counters (ON > 0, OFF == 0) plus
  ``can_use_sync_free_flce`` gating and ``choose_slab_rows`` fixed-cap sizing.
"""

from __future__ import annotations

import types

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.kernels import fused_linear_ce as flce
from halo.kernels.fused_linear_ce import (
    can_use_sync_free_flce,
    choose_slab_rows,
    get_sync_free_flce_counts,
    record_sync_free_flce_fallback,
    reset_sync_free_flce_counts,
    sync_free_causal_lm_loss,
    sync_free_flce_enabled,
)

_SEED = 2026


def _ref_causal_lm_loss(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor | None = None,
    *,
    shift_labels: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    ignore_index: int = -100,
    num_items_in_batch: int | float | torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    logits = F.linear(hidden, weight, bias).float()
    if shift_labels is None:
        assert labels is not None
        shift_logits = logits[..., :-1, :].reshape(-1, weight.shape[0])
        targets = labels[..., 1:].reshape(-1)
    else:
        shift_logits = logits.reshape(-1, weight.shape[0])
        targets = shift_labels.reshape(-1)

    valid = targets != ignore_index
    valid_count = valid.sum()
    if int(valid_count) == 0:
        loss = shift_logits.sum() * 0.0
        acc = torch.zeros((), dtype=torch.float32, device=hidden.device)
        return loss, acc

    if num_items_in_batch is not None:
        loss_sum = F.cross_entropy(shift_logits, targets, ignore_index=ignore_index, reduction="sum")
        denom = float(num_items_in_batch)
        loss = loss_sum / denom if denom > 0 else loss_sum * 0.0
    else:
        loss = F.cross_entropy(shift_logits, targets, ignore_index=ignore_index, reduction="mean")

    preds = shift_logits.detach().argmax(dim=-1)
    acc = (valid & (preds == targets)).sum().float() / valid_count.float()
    return loss, acc


@pytest.mark.parametrize("batch_size,seq_len", [(1, 19), (2, 13)])
@pytest.mark.parametrize("chunk_rows", [None, 7])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_shifted_labels_parity_with_masked_prompt_tokens(batch_size, seq_len, chunk_rows, dtype):
    torch.manual_seed(_SEED)
    hidden_size, vocab_size = 32, 97
    hidden = torch.randn(batch_size, seq_len, hidden_size, dtype=dtype, requires_grad=True)
    weight = torch.randn(vocab_size, hidden_size, dtype=dtype, requires_grad=True)
    labels = torch.randint(0, vocab_size, (batch_size, seq_len), dtype=torch.long)
    labels[:, :4] = -100
    labels[:, -2] = -100

    hidden_ref = hidden.detach().clone().requires_grad_(True)
    weight_ref = weight.detach().clone().requires_grad_(True)

    loss, acc = sync_free_causal_lm_loss(
        hidden, weight, labels=labels, return_token_accuracy=True, chunk_rows=chunk_rows
    )
    loss_ref, acc_ref = _ref_causal_lm_loss(hidden_ref, weight_ref, labels=labels)

    atol, rtol = (1e-5, 1e-5) if dtype == torch.float32 else (2e-2, 2e-2)
    assert loss.dtype == torch.float32
    assert acc is not None and acc.dtype == torch.float32 and not acc.requires_grad
    torch.testing.assert_close(loss, loss_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(acc, acc_ref, atol=1e-6, rtol=1e-6)

    loss.backward()
    loss_ref.backward()

    assert hidden.grad is not None and weight.grad is not None
    assert hidden.grad.dtype == dtype and weight.grad.dtype == dtype
    # Final position is excluded by causal shift -> zero gradient.
    torch.testing.assert_close(hidden.grad[:, -1, :], torch.zeros_like(hidden.grad[:, -1, :]), atol=0.0, rtol=0.0)
    torch.testing.assert_close(hidden.grad, hidden_ref.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(weight.grad, weight_ref.grad, atol=atol, rtol=rtol)


@pytest.mark.parametrize("flat_targets", [False, True])
def test_shift_labels_direct_parity(flat_targets):
    torch.manual_seed(_SEED + 1)
    B, T, H, V = 2, 11, 24, 61
    hidden = torch.randn(B, T, H, requires_grad=True)
    weight = torch.randn(V, H, requires_grad=True)
    bias = torch.randn(V, requires_grad=True)
    shift_labels = torch.randint(0, V, (B, T), dtype=torch.long)
    shift_labels[0, :3] = -100
    shift_labels[1, -2:] = -100
    passed_targets = shift_labels.reshape(-1) if flat_targets else shift_labels

    hidden_ref = hidden.detach().clone().requires_grad_(True)
    weight_ref = weight.detach().clone().requires_grad_(True)
    bias_ref = bias.detach().clone().requires_grad_(True)

    loss, acc = sync_free_causal_lm_loss(
        hidden,
        weight,
        shift_labels=passed_targets,
        bias=bias,
        return_token_accuracy=True,
        chunk_rows=5,
    )
    loss_ref, acc_ref = _ref_causal_lm_loss(hidden_ref, weight_ref, shift_labels=shift_labels, bias=bias_ref)

    torch.testing.assert_close(loss, loss_ref, atol=1e-5, rtol=1e-5)
    assert acc is not None
    torch.testing.assert_close(acc, acc_ref, atol=1e-6, rtol=1e-6)

    loss.backward()
    loss_ref.backward()
    torch.testing.assert_close(hidden.grad, hidden_ref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(weight.grad, weight_ref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(bias.grad, bias_ref.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("num_items_kind", ["int", "tensor_0d", "tensor_1d"])
def test_num_items_in_batch_int_and_tensor(num_items_kind):
    torch.manual_seed(_SEED + 2)
    B, T, H, V = 2, 10, 20, 53
    hidden = torch.randn(B, T, H, requires_grad=True)
    weight = torch.randn(V, H, requires_grad=True)
    labels = torch.randint(0, V, (B, T), dtype=torch.long)
    labels[:, :2] = -100

    # Deliberately different from local valid count (simulates multi-rank global token count).
    num_items: int | torch.Tensor
    if num_items_kind == "int":
        num_items = 37
    elif num_items_kind == "tensor_0d":
        num_items = torch.tensor(37, dtype=torch.long)
    else:
        num_items = torch.tensor([37], dtype=torch.long)

    hidden_ref = hidden.detach().clone().requires_grad_(True)
    weight_ref = weight.detach().clone().requires_grad_(True)

    loss, acc = sync_free_causal_lm_loss(
        hidden,
        weight,
        labels=labels,
        num_items_in_batch=num_items,
        return_token_accuracy=True,
        chunk_rows=6,
    )
    loss_ref, acc_ref = _ref_causal_lm_loss(hidden_ref, weight_ref, labels=labels, num_items_in_batch=37)

    assert loss.ndim == 0
    torch.testing.assert_close(loss, loss_ref, atol=1e-5, rtol=1e-5)
    assert acc is not None
    torch.testing.assert_close(acc, acc_ref, atol=1e-6, rtol=1e-6)

    loss.backward()
    loss_ref.backward()
    torch.testing.assert_close(hidden.grad, hidden_ref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(weight.grad, weight_ref.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("grad_output_val", [0.25, 2.5])
@pytest.mark.parametrize("num_items", [None, 23, torch.tensor(23, dtype=torch.long)])
def test_non_unit_grad_output_and_retain_graph(grad_output_val, num_items):
    torch.manual_seed(_SEED + 3)
    B, T, H, V = 1, 15, 16, 41
    hidden = torch.randn(B, T, H, requires_grad=True)
    weight = torch.randn(V, H, requires_grad=True)
    labels = torch.randint(0, V, (B, T), dtype=torch.long)
    labels[:, :3] = -100

    hidden_ref = hidden.detach().clone().requires_grad_(True)
    weight_ref = weight.detach().clone().requires_grad_(True)

    loss, _ = sync_free_causal_lm_loss(
        hidden, weight, labels=labels, num_items_in_batch=num_items, return_token_accuracy=False, chunk_rows=4
    )
    loss_ref, _ = _ref_causal_lm_loss(hidden_ref, weight_ref, labels=labels, num_items_in_batch=num_items)

    grad_out = torch.tensor(grad_output_val, dtype=torch.float32)
    # Call backward twice with retain_graph=True to verify saved grads are not mutated in-place.
    dh1, dw1 = torch.autograd.grad(loss, (hidden, weight), grad_outputs=grad_out, retain_graph=True)
    dh2, dw2 = torch.autograd.grad(loss, (hidden, weight), grad_outputs=grad_out)
    dh_ref, dw_ref = torch.autograd.grad(loss_ref, (hidden_ref, weight_ref), grad_outputs=grad_out)

    torch.testing.assert_close(dh1, dh_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(dw1, dw_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(dh2, dh_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(dw2, dw_ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("num_items", [None, 10, torch.tensor(0, dtype=torch.long)])
def test_all_ignored_batch_returns_zero_loss_and_zero_grads(num_items):
    torch.manual_seed(_SEED + 4)
    hidden = torch.randn(2, 8, 16, requires_grad=True)
    weight = torch.randn(32, 16, requires_grad=True)
    labels = torch.full((2, 8), -100, dtype=torch.long)

    loss, acc = sync_free_causal_lm_loss(
        hidden, weight, labels=labels, num_items_in_batch=num_items, return_token_accuracy=True, chunk_rows=5
    )
    assert float(loss.detach()) == 0.0
    assert acc is not None and float(acc.detach()) == 0.0
    assert torch.isfinite(loss) and torch.isfinite(acc)

    loss.backward(torch.tensor(2.5))
    assert hidden.grad is not None
    assert weight.grad is not None
    torch.testing.assert_close(hidden.grad, torch.zeros_like(hidden), atol=0.0, rtol=0.0)
    torch.testing.assert_close(weight.grad, torch.zeros_like(weight), atol=0.0, rtol=0.0)


def test_empty_shifted_sequence_and_optional_grads():
    torch.manual_seed(_SEED + 5)
    # T == 1 -> shifted hidden has 0 rows.
    hidden = torch.randn(2, 1, 16, requires_grad=True)
    weight = torch.randn(32, 16, requires_grad=True)
    labels = torch.randint(0, 32, (2, 1), dtype=torch.long)
    loss, acc = sync_free_causal_lm_loss(hidden, weight, labels=labels, return_token_accuracy=True)
    assert float(loss.detach()) == 0.0 and acc is not None and float(acc.detach()) == 0.0
    loss.backward()
    torch.testing.assert_close(hidden.grad, torch.zeros_like(hidden), atol=0.0, rtol=0.0)
    torch.testing.assert_close(weight.grad, torch.zeros_like(weight), atol=0.0, rtol=0.0)

    # Frozen head + return_token_accuracy=False.
    h2 = torch.randn(1, 9, 16, requires_grad=True)
    w_frozen = torch.randn(32, 16, requires_grad=False)
    l2 = torch.randint(0, 32, (1, 9), dtype=torch.long)
    loss2, acc2 = sync_free_causal_lm_loss(h2, w_frozen, labels=l2, return_token_accuracy=False)
    assert acc2 is None
    loss2.backward()
    assert h2.grad is not None and h2.grad.abs().sum() > 0
    assert w_frozen.grad is None

    # torch.no_grad() eval path even with requires_grad=True weights skips backward GEMMs.
    w_trainable = torch.randn(32, 16, requires_grad=True)
    with torch.no_grad():
        loss3, acc3 = sync_free_causal_lm_loss(h2, w_trainable, labels=l2, return_token_accuracy=True)
    assert not loss3.requires_grad
    assert acc3 is not None and not acc3.requires_grad


def test_env_flag_kill_switch_and_activation_counters(monkeypatch):
    class _FakeCudaTensor(torch.Tensor):
        is_cuda = True

    monkeypatch.delenv("HALO_SYNC_FREE_FLCE", raising=False)
    assert sync_free_flce_enabled() is True

    hidden = torch.randn(1, 8, 16).as_subclass(_FakeCudaTensor)
    weight = torch.randn(32, 16).as_subclass(_FakeCudaTensor)
    labels = torch.randint(0, 32, (1, 8))

    # Enabled by default: accepted by gate, and running increments calls > 0.
    reset_sync_free_flce_counts()
    assert can_use_sync_free_flce(hidden, weight, labels, None, {"return_token_accuracy": True}) is True
    sync_free_causal_lm_loss(torch.randn(1, 8, 16), torch.randn(32, 16), labels=labels, return_token_accuracy=True)
    counts_on = get_sync_free_flce_counts()
    assert counts_on["calls"] > 0
    assert counts_on["torch_chunks"] > 0
    assert counts_on["fallback_calls"] == 0

    # Kill switch HALO_SYNC_FREE_FLCE=0: rejected by gate, calls stays 0.
    monkeypatch.setenv("HALO_SYNC_FREE_FLCE", "0")
    assert sync_free_flce_enabled() is False
    reset_sync_free_flce_counts()
    assert can_use_sync_free_flce(hidden, weight, labels, None, {"return_token_accuracy": True}) is False
    record_sync_free_flce_fallback()
    counts_off = get_sync_free_flce_counts()
    assert counts_off["calls"] == 0
    assert counts_off["triton_chunks"] == 0
    assert counts_off["torch_chunks"] == 0
    assert counts_off["fallback_calls"] == 1

    # Re-enable and verify unsupported kwargs fall back cleanly.
    monkeypatch.setenv("HALO_SYNC_FREE_FLCE", "1")
    for unsupported in (
        {"use_token_scaling": True},
        {"softcap": 30.0},
        {"label_smoothing": 0.1},
        {"lse_square_scale": 1e-4},
        {"ce_weight": torch.ones(32)},
        {"return_z_loss": True},
        {"return_predicted_tokens": True},
        {"reduction": "sum"},
        {"accum_dtype": torch.bfloat16},
    ):
        assert can_use_sync_free_flce(hidden, weight, labels, None, unsupported) is False, unsupported

    # CPU tensors and DTensor stand-ins fall back cleanly.
    assert can_use_sync_free_flce(torch.randn(1, 8, 16), torch.randn(32, 16), labels, None, {}) is False
    dtensor_like = torch.randn(32, 16).as_subclass(_FakeCudaTensor)
    dtensor_like._local_tensor = torch.randn(32, 16)
    assert can_use_sync_free_flce(hidden, dtensor_like, labels, None, {}) is False


def test_choose_slab_rows_fixed_cap_policy(monkeypatch):
    monkeypatch.setattr(flce, "_device_total_vram_gib", lambda _dev: 141.0)
    cuda_dev = torch.device("cuda", 0)
    # 4096x1 and smaller lengths on H200 with V=131072 BF16 allocate the same fixed 4096-row cap slab.
    assert choose_slab_rows(4095, 131072, cuda_dev, elem_bytes=2) == (4095, 4096)
    assert choose_slab_rows(1023, 131072, cuda_dev, elem_bytes=2) == (1023, 4096)
    # 8192x1 -> fixed 4096 cap (2 slabs reusing one 4096-row buffer).
    assert choose_slab_rows(8191, 131072, cuda_dev, elem_bytes=2) == (4096, 4096)
    # Large vocab > 160k -> 2048 cap.
    assert choose_slab_rows(4095, 201088, cuda_dev, elem_bytes=2) == (2048, 2048)
    # Smaller GPU (< 75 GiB) -> 2048 cap.
    monkeypatch.setattr(flce, "_device_total_vram_gib", lambda _dev: 40.0)
    assert choose_slab_rows(4095, 131072, cuda_dev, elem_bytes=2) == (2048, 2048)
    # Explicit chunk_rows override.
    assert choose_slab_rows(19, 128, torch.device("cpu"), elem_bytes=4, chunk_rows=7) == (7, 7)


def test_fused_causal_lm_loss_wiring_kill_switch(monkeypatch):
    pytest.importorskip("liger_kernel")
    from halo.model_loading.liger import cross_entropy  # noqa: PLC0415
    from halo.models.head_transform import HeadTransform  # noqa: PLC0415

    class _FakeCudaTensor(torch.Tensor):
        is_cuda = True

    model = types.SimpleNamespace(lm_head=nn.Linear(16, 32, bias=False))
    model.lm_head.weight = nn.Parameter(model.lm_head.weight.detach().as_subclass(_FakeCudaTensor))
    hidden = torch.randn(1, 8, 16, requires_grad=True).as_subclass(_FakeCudaTensor)
    labels = torch.randint(0, 32, (1, 8))
    transform = HeadTransform()

    liger_calls = []

    def fake_liger(**kw):
        liger_calls.append(kw)
        return (torch.tensor(1.23), None, torch.tensor(0.5), None)

    monkeypatch.setattr(cross_entropy, "LigerForCausalLMLoss", fake_liger)
    monkeypatch.setattr(cross_entropy, "unpack_cross_entropy_result", lambda r: r)

    # ON -> takes sync-free path (calls > 0, liger_calls == 0).
    monkeypatch.setenv("HALO_SYNC_FREE_FLCE", "1")
    reset_sync_free_flce_counts()
    loss_on, acc_on = cross_entropy._fused_causal_lm_loss(
        model, transform, hidden, labels, None, {"return_token_accuracy": True}
    )
    assert loss_on.ndim == 0 and acc_on is not None
    assert get_sync_free_flce_counts()["calls"] == 1
    assert len(liger_calls) == 0

    # OFF -> takes Liger fallback (calls == 0, liger_calls == 1).
    monkeypatch.setenv("HALO_SYNC_FREE_FLCE", "0")
    reset_sync_free_flce_counts()
    loss_off, acc_off = cross_entropy._fused_causal_lm_loss(
        model, transform, hidden, labels, None, {"return_token_accuracy": True}
    )
    assert float(loss_off) == pytest.approx(1.23)
    assert acc_off is not None and float(acc_off) == pytest.approx(0.5)
    assert get_sync_free_flce_counts()["calls"] == 0
    assert get_sync_free_flce_counts()["fallback_calls"] == 1
    assert len(liger_calls) == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
