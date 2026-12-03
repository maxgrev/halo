"""Sync-free large-slab Fused Linear Cross-Entropy (FLCE) for causal LM training.

Replaces Liger's ``LigerForCausalLMLoss`` hot path on CUDA with a 100% device-resident forward/backward:
- Zero host-device synchronizations on forward or backward (no scalar readbacks, no tensor equality checks, no dynamic boolean indexing).
- Fixed-cap slab chunking (4096 rows on >=75 GiB GPUs for ``V <= 160_000`` in 16-bit), executing a full
  ``4096x1`` microbatch in a single cuBLAS GEMM + single Triton FP32 online-softmax CE launch with one reused
  slab buffer (zero variable-shape allocator staircases).
- Fused on-device ``token_accuracy`` computation with exact smallest-index argmax tie-breaking.
"""

from __future__ import annotations

from typing import Any

import torch

from halo.env import env_flag
from halo.kernels.logprobs import LABEL_IGNORE_INDEX

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


_sync_free_flce_counts: dict[str, int] = {
    "calls": 0,
    "triton_chunks": 0,
    "torch_chunks": 0,
    "fallback_calls": 0,
}

_device_vram_gib_cache: dict[int, float] = {}


def sync_free_flce_enabled() -> bool:
    """Read dynamically so shared-weights in-process A/B benchmarks can toggle without reloading."""
    return env_flag("HALO_SYNC_FREE_FLCE", True)


def get_sync_free_flce_counts() -> dict[str, int]:
    """Return a snapshot of runtime activation counters (ON > 0, OFF == 0)."""
    return dict(_sync_free_flce_counts)


def reset_sync_free_flce_counts() -> None:
    """Reset runtime activation counters to zero."""
    for key in _sync_free_flce_counts:
        _sync_free_flce_counts[key] = 0


def record_sync_free_flce_fallback() -> None:
    """Record a fallback to Liger's upstream FLCE path."""
    _sync_free_flce_counts["fallback_calls"] += 1


def _device_total_vram_gib(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    index = device.index if device.index is not None else torch.cuda.current_device()
    cached = _device_vram_gib_cache.get(index)
    if cached is None:
        total_bytes = torch.cuda.get_device_properties(index).total_memory
        cached = total_bytes / (1024.0**3)
        _device_vram_gib_cache[index] = cached
    return cached


def choose_slab_rows(
    n_rows: int,
    vocab_size: int,
    device: torch.device,
    elem_bytes: int = 2,
    chunk_rows: int | None = None,
) -> tuple[int, int]:
    """Return ``(step_rows, alloc_rows)`` for fixed-cap slab chunking.

    On CUDA without an explicit ``chunk_rows`` override, ``alloc_rows`` is pinned to the fixed cap (e.g. 4096
    on >=75 GiB GPUs for ``V <= 160_000`` in 16-bit) so varying sequence lengths always reuse the exact same
    caching-allocator block size (zero allocator staircases).
    """
    if n_rows <= 0:
        return 0, 0
    if chunk_rows is not None:
        if chunk_rows < 1:
            raise ValueError(f"chunk_rows must be >= 1, got {chunk_rows}")
        rows = min(n_rows, chunk_rows)
        return rows, rows
    vram_gib = _device_total_vram_gib(device)
    cap = 4096 if device.type == "cuda" and vocab_size <= 160_000 and elem_bytes <= 2 and vram_gib >= 75.0 else 2048
    max_bytes = int(1.5 * (1024**3)) if vram_gib >= 75.0 else int(0.75 * (1024**3))
    row_bytes = max(vocab_size, 1) * max(elem_bytes, 1)
    while cap > 128 and cap * row_bytes > max_bytes:
        cap //= 2
    step_rows = min(n_rows, cap)
    alloc_rows = cap if device.type == "cuda" else step_rows
    return step_rows, alloc_rows


def can_use_sync_free_flce(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    labels: torch.Tensor | None,
    shift_labels: torch.Tensor | None,
    kwargs: dict[str, Any],
) -> bool:
    """True when the sync-free CUDA FLCE path supports these inputs, kwargs, and env flag."""
    if not sync_free_flce_enabled():
        return False
    if not (hidden_states.is_cuda and lm_head_weight.is_cuda):
        return False
    if hasattr(hidden_states, "_local_tensor") or hasattr(lm_head_weight, "_local_tensor"):
        return False
    if hidden_states.ndim < 2 or lm_head_weight.ndim != 2:
        return False
    if hidden_states.shape[-1] != lm_head_weight.shape[-1]:
        return False
    if lm_head_weight.shape[0] <= 0:
        return False
    if shift_labels is None:
        if labels is None or hidden_states.shape[:-1] != labels.shape:
            return False
    elif shift_labels.numel() != hidden_states[..., 0].numel():
        return False
    if kwargs.get("ce_weight") is not None or kwargs.get("weight") is not None:
        return False
    if kwargs.get("label_smoothing", 0.0) != 0.0:
        return False
    if kwargs.get("lse_square_scale", 0.0) != 0.0:
        return False
    if kwargs.get("softcap") is not None:
        return False
    if kwargs.get("return_z_loss", False):
        return False
    if kwargs.get("use_token_scaling", False):
        return False
    if kwargs.get("return_predicted_tokens", False):
        return False
    if kwargs.get("reduction") not in (None, "mean"):
        return False
    return kwargs.get("accum_dtype") in (None, torch.float32)


if _HAS_TRITON:

    @triton.jit
    def _sync_free_ce_chunk_kernel(
        logits_ptr,
        targets_ptr,
        losses_ptr,
        valid_ptr,
        correct_ptr,
        stride_row,
        n_cols,
        ignore_index,
        BLOCK_SIZE: tl.constexpr,
        STORE_GRAD: tl.constexpr,
        COMPUTE_ACC: tl.constexpr,
    ):
        row_idx = tl.program_id(0).to(tl.int64)
        target = tl.load(targets_ptr + row_idx).to(tl.int64)
        row_ptr = logits_ptr + row_idx * stride_row

        if target == ignore_index:
            tl.store(losses_ptr + row_idx, 0.0)
            tl.store(valid_ptr + row_idx, 0.0)
            tl.store(correct_ptr + row_idx, 0.0)
            if STORE_GRAD:
                zeros = tl.zeros([BLOCK_SIZE], dtype=tl.float32).to(logits_ptr.dtype.element_ty)
                for col_start in range(0, n_cols, BLOCK_SIZE):
                    cols = col_start + tl.arange(0, BLOCK_SIZE)
                    mask = cols < n_cols
                    tl.store(row_ptr + cols, zeros, mask=mask)
        else:
            in_bounds = (target >= 0) & (target < n_cols)
            target_logit = tl.load(row_ptr + target, mask=in_bounds, other=0.0).to(tl.float32)
            m = tl.full((), -float("inf"), dtype=tl.float32)
            d = tl.full((), 0.0, dtype=tl.float32)
            beaten = tl.full((), 0, dtype=tl.int32)

            for col_start in range(0, n_cols, BLOCK_SIZE):
                cols = col_start + tl.arange(0, BLOCK_SIZE)
                mask = cols < n_cols
                x = tl.load(row_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32)
                block_max = tl.max(x, axis=0)
                new_m = tl.maximum(m, block_max)
                d = tl.where(m == -float("inf"), 0.0, d * tl.exp(m - new_m)) + tl.sum(tl.exp(x - new_m), axis=0)
                m = new_m
                if COMPUTE_ACC:
                    cols_i64 = cols.to(tl.int64)
                    beats = mask & (
                        ((cols_i64 < target) & (x >= target_logit)) | ((cols_i64 > target) & (x > target_logit))
                    )
                    beaten = beaten + tl.sum(tl.where(beats, 1, 0), axis=0)

            lse = m + tl.log(d)
            tl.store(losses_ptr + row_idx, lse - target_logit)
            tl.store(valid_ptr + row_idx, 1.0)
            if COMPUTE_ACC:
                tl.store(correct_ptr + row_idx, tl.where(beaten == 0, 1.0, 0.0))
            else:
                tl.store(correct_ptr + row_idx, 0.0)

            if STORE_GRAD:
                for col_start in range(0, n_cols, BLOCK_SIZE):
                    cols = col_start + tl.arange(0, BLOCK_SIZE)
                    mask = cols < n_cols
                    x = tl.load(row_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32)
                    p = tl.exp(x - lse)
                    p = tl.where(cols.to(tl.int64) == target, p - 1.0, p)
                    tl.store(row_ptr + cols, p.to(logits_ptr.dtype.element_ty), mask=mask)


def _ce_triton_launch_cfg(n_cols: int) -> tuple[int, int]:
    if n_cols <= 1024:
        return triton.next_power_of_2(max(n_cols, 16)), 4
    if n_cols <= 4096:
        return triton.next_power_of_2(n_cols), 8
    return 4096, 8


def _ce_chunk_triton(
    logits_chunk: torch.Tensor,
    targets_chunk: torch.Tensor,
    stats_chunk: torch.Tensor,
    ignore_index: int,
    store_grad: bool,
    compute_acc: bool,
) -> None:
    cur_rows, n_cols = logits_chunk.shape
    if cur_rows == 0:
        return
    block_size, num_warps = _ce_triton_launch_cfg(n_cols)
    _sync_free_ce_chunk_kernel[(cur_rows,)](
        logits_chunk,
        targets_chunk,
        stats_chunk[0],
        stats_chunk[1],
        stats_chunk[2],
        logits_chunk.stride(0),
        n_cols,
        ignore_index,
        BLOCK_SIZE=block_size,
        STORE_GRAD=store_grad,
        COMPUTE_ACC=compute_acc,
        num_warps=num_warps,
    )
    _sync_free_flce_counts["triton_chunks"] += 1


def _ce_chunk_torch(
    logits_chunk: torch.Tensor,
    targets_chunk: torch.Tensor,
    stats_chunk: torch.Tensor,
    ignore_index: int,
    store_grad: bool,
    compute_acc: bool,
) -> None:
    """Sync-free pure-PyTorch FP32 CE chunk used on CPU (and if Triton is unavailable)."""
    logits_f32 = logits_chunk.float()
    valid_mask = targets_chunk != ignore_index
    safe_targets = targets_chunk.masked_fill(~valid_mask, 0)
    lse = torch.logsumexp(logits_f32, dim=-1)
    target_logits = logits_f32.gather(-1, safe_targets.unsqueeze(-1)).squeeze(-1)
    row_losses = torch.where(valid_mask, lse - target_logits, torch.zeros_like(lse))
    stats_chunk[0].copy_(row_losses)
    stats_chunk[1].copy_(valid_mask.to(torch.float32))
    if compute_acc:
        preds = logits_f32.argmax(dim=-1)
        correct = valid_mask & (preds == safe_targets)
        stats_chunk[2].copy_(correct.to(torch.float32))
    else:
        stats_chunk[2].zero_()
    if store_grad:
        probs = torch.exp(logits_f32 - lse.unsqueeze(-1))
        probs.scatter_add_(
            -1,
            safe_targets.unsqueeze(-1),
            torch.where(valid_mask, -1.0, 0.0).to(torch.float32).unsqueeze(-1),
        )
        probs.mul_(valid_mask.to(torch.float32).unsqueeze(-1))
        logits_chunk.copy_(probs.to(logits_chunk.dtype))
    _sync_free_flce_counts["torch_chunks"] += 1


def _resolve_compute_dtype(hidden_2d: torch.Tensor, weight: torch.Tensor) -> torch.dtype:
    if hidden_2d.dtype == weight.dtype:
        return hidden_2d.dtype
    if torch.is_autocast_enabled(hidden_2d.device.type):
        return torch.get_autocast_dtype(hidden_2d.device.type)
    return hidden_2d.dtype


class _SyncFreeFusedLinearCE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_2d: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        targets_1d: torch.Tensor,
        ignore_index: int,
        num_items_in_batch: int | float | torch.Tensor | None,
        return_token_accuracy: bool,
        chunk_rows: int | None,
        grad_enabled: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = hidden_2d.device
        n_rows, hidden_size = hidden_2d.shape
        vocab_size = weight.shape[0]

        need_d_hidden = grad_enabled and ctx.needs_input_grad[0]
        need_d_weight = grad_enabled and ctx.needs_input_grad[1]
        need_d_bias = grad_enabled and bias is not None and ctx.needs_input_grad[2]
        need_any_grad = need_d_hidden or need_d_weight or need_d_bias

        ctx.hidden_dtype = hidden_2d.dtype
        ctx.weight_dtype = weight.dtype
        ctx.bias_dtype = bias.dtype if bias is not None else None
        ctx.inv_denom_scalar = 1.0

        if n_rows == 0:
            loss = torch.zeros((), device=device, dtype=torch.float32)
            token_accuracy = torch.zeros((), device=device, dtype=torch.float32)
            ctx.mark_non_differentiable(token_accuracy)
            d_hidden = torch.zeros_like(hidden_2d) if need_d_hidden else None
            d_weight = torch.zeros_like(weight) if need_d_weight else None
            d_bias = torch.zeros_like(bias) if need_d_bias else None
            ctx.inv_denom_scalar = 0.0
            ctx.save_for_backward(d_hidden, d_weight, d_bias, None)
            return loss, token_accuracy

        compute_dtype = _resolve_compute_dtype(hidden_2d, weight)
        h_proj = hidden_2d.to(dtype=compute_dtype).contiguous()
        w_proj = weight.to(dtype=compute_dtype).contiguous()
        w_t = w_proj.t()
        b_proj = bias.to(dtype=compute_dtype).contiguous() if bias is not None else None
        t_flat = targets_1d.to(device=device, dtype=torch.long).contiguous()

        slab_rows, alloc_rows = choose_slab_rows(
            n_rows, vocab_size, device, h_proj.element_size(), chunk_rows=chunk_rows
        )
        multi_chunk = n_rows > slab_rows
        use_fp32_dweight = compute_dtype == torch.float16 or (multi_chunk and compute_dtype == torch.bfloat16)
        use_triton = _HAS_TRITON and device.type == "cuda"

        stats = torch.empty((3, n_rows), device=device, dtype=torch.float32)
        d_hidden = torch.empty((n_rows, hidden_size), device=device, dtype=compute_dtype) if need_d_hidden else None
        if need_d_weight:
            d_weight: torch.Tensor | None = (
                torch.zeros((vocab_size, hidden_size), device=device, dtype=torch.float32)
                if use_fp32_dweight
                else None
            )
        else:
            d_weight = None
        d_bias = torch.zeros((vocab_size,), device=device, dtype=torch.float32) if need_d_bias else None

        # Single fixed-cap slab buffer reused across all chunks -> zero variable-shape allocations.
        logits_buf = torch.empty((alloc_rows, vocab_size), device=device, dtype=compute_dtype)

        for start in range(0, n_rows, slab_rows):
            end = min(start + slab_rows, n_rows)
            cur_rows = end - start
            h_chunk = h_proj[start:end]
            t_chunk = t_flat[start:end]
            logits_chunk = logits_buf[:cur_rows]
            stats_chunk = stats[:, start:end]

            torch.mm(h_chunk, w_t, out=logits_chunk)
            if b_proj is not None:
                logits_chunk.add_(b_proj)

            if use_triton:
                _ce_chunk_triton(
                    logits_chunk, t_chunk, stats_chunk, ignore_index, need_any_grad, return_token_accuracy
                )
            else:
                _ce_chunk_torch(logits_chunk, t_chunk, stats_chunk, ignore_index, need_any_grad, return_token_accuracy)

            if need_d_hidden and d_hidden is not None:
                torch.mm(logits_chunk, w_proj, out=d_hidden[start:end])

            if need_d_weight:
                if use_fp32_dweight and d_weight is not None:
                    d_weight.add_(torch.mm(logits_chunk.t(), h_chunk).float())
                elif d_weight is None:
                    d_weight = torch.mm(logits_chunk.t(), h_chunk)
                else:
                    torch.addmm(d_weight, logits_chunk.t(), h_chunk, out=d_weight)

            if need_d_bias and d_bias is not None:
                d_bias.add_(logits_chunk.sum(dim=0, dtype=torch.float32))

        del logits_buf

        totals = stats.sum(dim=1)
        loss_sum = totals[0]
        valid_count = totals[1]
        correct_count = totals[2]

        safe_valid = torch.where(valid_count > 0, valid_count, torch.ones_like(valid_count))
        if return_token_accuracy:
            token_accuracy = torch.where(valid_count > 0, correct_count / safe_valid, torch.zeros_like(valid_count))
        else:
            token_accuracy = torch.zeros((), device=device, dtype=torch.float32)
        ctx.mark_non_differentiable(token_accuracy)

        inv_denom_tensor: torch.Tensor | None = None
        if num_items_in_batch is None:
            inv_denom_tensor = torch.where(valid_count > 0, safe_valid.reciprocal(), torch.zeros_like(valid_count))
            loss = loss_sum * inv_denom_tensor
        elif torch.is_tensor(num_items_in_batch):
            denom = num_items_in_batch.reshape(()).to(device=device, dtype=torch.float32)
            safe_denom = torch.where(denom > 0, denom, torch.ones_like(denom))
            inv_denom_tensor = torch.where(denom > 0, safe_denom.reciprocal(), torch.zeros_like(denom))
            loss = loss_sum * inv_denom_tensor
        else:
            denom_val = float(num_items_in_batch)
            inv_val = (1.0 / denom_val) if denom_val > 0.0 else 0.0
            ctx.inv_denom_scalar = inv_val
            loss = loss_sum * inv_val

        ctx.save_for_backward(d_hidden, d_weight, d_bias, inv_denom_tensor)
        return loss, token_accuracy

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor, _grad_acc: torch.Tensor | None):
        d_hidden, d_weight, d_bias, inv_denom_tensor = ctx.saved_tensors
        grad_scale = grad_loss.reshape(()).to(torch.float32)
        if inv_denom_tensor is not None:
            grad_scale = grad_scale * inv_denom_tensor
        elif ctx.inv_denom_scalar != 1.0:
            grad_scale = grad_scale * ctx.inv_denom_scalar

        if d_hidden is not None:
            d_hidden = (d_hidden * grad_scale.to(d_hidden.dtype)).to(ctx.hidden_dtype)
        if d_weight is not None:
            if d_weight.dtype == torch.float32 and ctx.weight_dtype in (torch.float16, torch.bfloat16):
                d_weight = (d_weight * grad_scale).to(ctx.weight_dtype)
            else:
                d_weight = (d_weight * grad_scale.to(d_weight.dtype)).to(ctx.weight_dtype)
        if d_bias is not None:
            d_bias = (d_bias * grad_scale).to(ctx.bias_dtype)

        return d_hidden, d_weight, d_bias, None, None, None, None, None, None


def sync_free_causal_lm_loss(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    labels: torch.Tensor | None = None,
    *,
    shift_labels: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    num_items_in_batch: int | float | torch.Tensor | None = None,
    return_token_accuracy: bool = False,
    chunk_rows: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute causal-LM fused linear cross-entropy and optional token accuracy with zero host syncs.

    Matches ``LigerForCausalLMLoss`` / ``ForCausalLMLoss`` shift and ``num_items_in_batch`` semantics:
    - When ``shift_labels is None``, ``hidden_states[..., :-1, :]`` predicts ``labels[..., 1:]``.
    - When ``shift_labels is not None``, all positions of ``hidden_states`` predict ``shift_labels``.
    - When ``num_items_in_batch is not None``, divides the summed CE loss by ``num_items_in_batch``;
      otherwise averages over non-ignored tokens (returning ``0.0`` if all tokens are ignored).
    """
    if shift_labels is None:
        if labels is None:
            raise ValueError("sync_free_causal_lm_loss requires either labels or shift_labels")
        shift_hidden = hidden_states[..., :-1, :]
        shift_targets = labels[..., 1:]
    else:
        shift_hidden = hidden_states
        shift_targets = shift_labels

    hidden_size = lm_head_weight.shape[-1]
    hidden_2d = shift_hidden.reshape(-1, hidden_size)
    targets_1d = shift_targets.reshape(-1)
    if hidden_2d.shape[0] != targets_1d.shape[0]:
        raise ValueError(
            f"sync_free_causal_lm_loss row mismatch: hidden has {hidden_2d.shape[0]} rows, "
            f"targets has {targets_1d.shape[0]} entries"
        )

    _sync_free_flce_counts["calls"] += 1
    loss, token_accuracy = _SyncFreeFusedLinearCE.apply(
        hidden_2d,
        lm_head_weight,
        bias,
        targets_1d,
        ignore_index,
        num_items_in_batch,
        return_token_accuracy,
        chunk_rows,
        torch.is_grad_enabled(),
    )
    return loss, token_accuracy if return_token_accuracy else None
