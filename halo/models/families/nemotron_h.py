"""Toolkit patches for upstream Nemotron-H and its Radio vision tower: the Mamba scan rewritten per group and per
document, and the two values no serving engine reads the way upstream's trainer does. Idempotent; a moved upstream
signature fails loud. The composite's head accessors, which change no forward, are set at import."""

import functools
import logging
from types import ModuleType
from typing import NamedTuple

import peft.tuners.tuners_utils as peft_tuners_utils
import torch
import torch.nn.functional as F
import transformers.models.nemotron_h.modeling_nemotron_h as nemotron_modeling
import transformers.models.nemotron_h_omni.modeling_nemotron_h_omni as omni_modeling
import transformers.models.radio.modeling_radio as radio_modeling
from torch import nn
from transformers import masking_utils

import halo.models.gradient_checkpointing as _gc_mod
from halo.env import env_flag
from halo.kernels.fused_relu2 import (
    fused_relu2,
    fused_relu2_enabled,
    fused_relu2_op,
    is_relu2_activation,
)
from halo.kernels.fused_rmsnorm_residual import (
    fused_add_rmsnorm,
    fused_add_rmsnorm_with_rstd,
    fused_rmsnorm,
    fused_rmsnorm_enabled,
)
from halo.kernels.nemotron_mamba_memopt import (
    can_use_nemotron_mamba_memopt,
    nemotron_add_rmsnorm_mamba_memopt_forward,
    nemotron_mamba_memopt_enabled,
    nemotron_mamba_memopt_forward,
    resolve_mamba_memopt_mode,
)
from halo.kernels.nemotron_ssd import (
    can_use_nemotron_ssd,
    fast_split3_last_dim,
    nemotron_gated_norm_enabled,
    nemotron_mamba_zero_cat_enabled,
    nemotron_rms_norm_gated,
    nemotron_ssd_chunk_scan,
    nemotron_ssd_enabled,
    nemotron_ssd_split_and_scan,
)
from halo.models.attention.backend_setup import POSIDS_PACKED_MEMO_ATTR, flash_posids_memo_enabled
from halo.models.attention.tensor_memo import TensorMemo
from halo.models.gradient_checkpointing import (
    active_recompute_scope,
    in_backward_pass,
    patch_layer_forward,
)
from halo.models.row_documents import row_documents
from halo.models.upstream.conversion_overrides import NEMOTRON_H_COMPOSITE_CLASS
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_LOGGED_MAMBA_MEMOPT_HIT = False
_LOGGED_MAMBA_MEMOPT_MISS = False
_MAMBA_STATE_KWARGS = ("initial_states", "return_final_states", "final_states_out", "cache_params")
_CAUSAL_CONV1D_KWARGS = ("seq_idx", "initial_states", "return_final_states", "final_states_out")

# Documents share a scan while the padded batch they make costs at most this over their tokens. A short document's cost
# is mostly the scan's own, so a row of them gains from sharing, and a skewed row pays the longest for every member.
_MAX_PADDED_AREA = 1.25
# The upstream originals, read here before apply_nemotron_h_patches replaces them.
UPSTREAM_MAMBA2_CHUNK_SCAN = nemotron_modeling.mamba2_chunk_scan
UPSTREAM_MAMBA2_SPLIT_CONV1D_SCAN_COMBINED = nemotron_modeling.mamba2_split_conv1d_scan_combined
UPSTREAM_MAMBA2_MIXER_INIT = nemotron_modeling.NemotronHMamba2Mixer.__init__
UPSTREAM_MAMBA2_MIXER_FORWARD = nemotron_modeling.NemotronHMamba2Mixer.forward
UPSTREAM_RADIO_LAYER_SCALE_INIT = radio_modeling.RadioLayerScale.__init__
# None on a PEFT release without it, which apply_nemotron_h_patches refuses.
UPSTREAM_PEFT_MAMBA_TARGET_CHECK = getattr(peft_tuners_utils, "_check_lora_target_modules_mamba", None)


class _RowLayout(NamedTuple):
    """Every document in row-major order: each row's lengths, and the documents sharing a padded batch, longest
    first."""

    lengths_per_row: tuple[tuple[int, ...], ...]
    batches: tuple[tuple[int, ...], ...]


def _padded_batches(lengths: list[int]) -> tuple[tuple[int, ...], ...]:
    batches: list[list[int]] = []
    tokens = 0
    for index in sorted(range(len(lengths)), key=lengths.__getitem__, reverse=True):
        if batches and lengths[batches[-1][0]] * (len(batches[-1]) + 1) <= _MAX_PADDED_AREA * (
            tokens + lengths[index]
        ):
            batches[-1].append(index)
            tokens += lengths[index]
        else:
            batches.append([index])
            tokens = lengths[index]
    return tuple(tuple(batch) for batch in batches)


def _resolve_row_layout(seq_idx: torch.Tensor) -> _RowLayout:
    batch, length = seq_idx.shape
    per_row: list[list[int]] = [[] for _ in range(batch)]
    for document in row_documents(seq_idx, None, batch, length, seq_idx.device):
        per_row[document.row].append(document.stop - document.start)
    return _RowLayout(
        tuple(tuple(lengths) for lengths in per_row),
        _padded_batches([length for lengths in per_row for length in lengths]),
    )


# Every Mamba layer of a forward and its recompute read one host copy of the row's boundaries.
_row_layout = TensorMemo(_resolve_row_layout)


def _grouped_chunk_scan(hidden_states, dt, A, B, C, chunk_size, D, dt_bias, initial_states, dt_softplus, dt_limit):
    """Upstream's chunk scan, with the state contractions per group, as a group's heads share B and C and upstream
    copies them per head. Letters as upstream's: batch, chunk, l and s positions in a chunk, head, p head_dim, n state;
    g a group and q a head within it. Returns the output and the state past the last chunk."""
    batch, length, heads, head_dim = hidden_states.shape
    groups, state_size = B.shape[2:]
    heads_per_group = heads // groups

    dt = dt + dt_bias.to(dt.dtype)
    if dt_softplus:
        dt = F.softplus(dt)
    dt = torch.clamp(dt, min=dt_limit[0], max=dt_limit[1]).float()

    hidden_states = hidden_states.float()
    pad_size = (chunk_size - length % chunk_size) % chunk_size
    residual = D[..., None] * nemotron_modeling.pad_tensor_by_size(hidden_states, pad_size)

    x, A, B, C = (
        nemotron_modeling.reshape_into_chunks(tensor, pad_size, chunk_size)
        for tensor in (hidden_states * dt[..., None], A.to(hidden_states.dtype) * dt, B.float(), C.float())
    )
    chunks = x.shape[1]
    A = A.permute(0, 3, 1, 2)
    A_cumsum = torch.cumsum(A, dim=-1)

    L = torch.exp(nemotron_modeling.segment_sum(A))
    G = torch.einsum("bclgn,bcsgn->bclsg", C, B)
    M = G.repeat_interleave(heads_per_group, dim=-1) * L.permute(0, 2, 3, 4, 1)
    del G, L
    y_diag = torch.einsum("bclsh,bcshp->bclhp", M, x)
    del M

    decay = torch.exp(A_cumsum[:, :, :, -1:] - A_cumsum).permute(0, 2, 3, 1)[..., None]
    x_decay = (x * decay).reshape(batch, chunks, chunk_size, groups, heads_per_group, head_dim)
    states = torch.einsum("bclgn,bclgqp->bcgqpn", B, x_decay).reshape(batch, chunks, heads, head_dim, state_size)
    del x_decay

    previous = (
        torch.zeros_like(states[:, :1])
        if initial_states is None
        else initial_states[:, None].to(dtype=states.dtype, device=states.device)
    )
    decay_chunk = nemotron_modeling.segment_sum(F.pad(A_cumsum[:, :, :, -1], (1, 0)))
    joined = torch.cat([previous, states], dim=1)
    new_states = torch.einsum("bzch,bzhpn->bchpn", torch.exp(decay_chunk).transpose(1, 3), joined)
    states, final_state = new_states[:, :-1], new_states[:, -1]

    grouped_states = states.reshape(batch, chunks, groups, heads_per_group, head_dim, state_size)
    y_off = (
        torch.einsum("bclgn,bcgqpn->bclgqp", C, grouped_states).reshape(batch, chunks, chunk_size, heads, head_dim)
        * torch.exp(A_cumsum).permute(0, 2, 3, 1)[..., None]
    )

    output = (y_diag + y_off).reshape(batch, -1, heads, head_dim) + residual
    return (output[:, :length] if pad_size > 0 else output), final_state


def _split_documents(tensor: torch.Tensor, lengths_per_row: tuple[tuple[int, ...], ...]) -> list[torch.Tensor]:
    """One split per row, as one slice per document would zero-fill the whole row per document in the backward."""
    return [
        piece for row, lengths in zip(tensor.unbind(0), lengths_per_row, strict=True) for piece in row.split(lengths)
    ]


def _padded_stack(pieces: list[torch.Tensor]) -> torch.Tensor:
    longest = pieces[0].shape[0]
    return torch.stack(
        [
            piece
            if piece.shape[0] == longest
            else F.pad(piece, (0, 0) * (piece.dim() - 1) + (0, longest - piece.shape[0]))
            for piece in pieces
        ]
    )


def _scan_documents(layout: _RowLayout, hidden_states, dt, A, B, C, **scan_arguments) -> torch.Tensor:
    """Each document alone from a zero state, chunks counted from its first token, whichever row and batch it takes."""
    pieces = [_split_documents(tensor, layout.lengths_per_row) for tensor in (hidden_states, dt, B, C)]
    lengths = [length for row in layout.lengths_per_row for length in row]
    outputs: list[torch.Tensor | None] = [None] * len(lengths)
    for batch in layout.batches:
        hidden_batch, dt_batch, b_batch, c_batch = (_padded_stack([part[i] for i in batch]) for part in pieces)
        scanned, _ = _grouped_chunk_scan(hidden_batch, dt_batch, A, b_batch, c_batch, **scan_arguments)
        for index, row in zip(batch, scanned.unbind(0), strict=True):
            outputs[index] = row[: lengths[index]]
    return torch.cat(outputs).reshape(hidden_states.shape)


@functools.wraps(nemotron_modeling.mamba2_chunk_scan)
def _document_chunk_scan(
    hidden_states,
    dt,
    A,
    B,
    C,
    chunk_size,
    D,
    dt_bias,
    initial_states,
    dt_softplus,
    dt_limit,
    return_final_states,
    seq_idx=None,
    **_kwargs,
):
    """Autocast off on the fp32 fallback, as it would run the state contractions in bf16."""
    if can_use_nemotron_ssd(hidden_states, dt, A, B, C, D, dt_bias):
        if seq_idx is not None and (initial_states is not None or return_final_states):
            layout = _row_layout(seq_idx)
            if sum(map(len, layout.lengths_per_row)) > hidden_states.shape[0]:
                raise ValueError(
                    "A row holding several documents has no one state to carry through a cache; seq_idx marks "
                    "training rows, which take none."
                )
        return nemotron_ssd_chunk_scan(
            hidden_states,
            dt,
            A,
            B,
            C,
            D,
            dt_bias,
            initial_states,
            dt_softplus,
            dt_limit,
            return_final_states,
            seq_idx=seq_idx,
        )
    scan_arguments = {
        "chunk_size": chunk_size,
        "D": D,
        "dt_bias": dt_bias,
        "dt_softplus": dt_softplus,
        "dt_limit": dt_limit,
    }
    with torch.autocast(hidden_states.device.type, enabled=False):
        layout = None if seq_idx is None else _row_layout(seq_idx)
        if layout is not None and sum(map(len, layout.lengths_per_row)) > hidden_states.shape[0]:
            if initial_states is not None or return_final_states:
                raise ValueError(
                    "A row holding several documents has no one state to carry through a cache; seq_idx marks "
                    "training rows, which take none."
                )
            return _scan_documents(layout, hidden_states, dt, A, B, C, initial_states=None, **scan_arguments)
        output, final_state = _grouped_chunk_scan(
            hidden_states, dt, A, B, C, initial_states=initial_states, **scan_arguments
        )
    return (output, final_state) if return_final_states else output


def _no_fused_scan(*_args, **_kwargs) -> None:
    """The mixer's own path, so the fused kernel a later ``mamba-ssm`` install would select cannot read ``in_proj`` and
    ``out_proj`` past their adapters, or refuse ``seq_idx``."""
    return None


def _can_use_mamba_zero_cat(
    mixer: nn.Module,
    hidden_states: torch.Tensor,
    seq_idx: torch.Tensor | None,
) -> bool:
    if hidden_states.ndim != 3 or hidden_states.shape[1] < 1:
        return False
    if seq_idx is not None and not seq_idx.is_cuda:
        return False
    if nemotron_modeling.causal_conv1d_fn is None:
        return False
    static_ok = getattr(mixer, "_halo_mamba_zero_cat_static_ok", None)
    if static_ok is None:
        heads = mixer.num_heads
        head_dim = mixer.head_dim
        groups = mixer.n_groups
        state_size = mixer.ssm_state_size
        d_inner = heads * head_dim
        dt_bias = mixer.dt_bias
        static_ok = (
            getattr(mixer, "d_mlp", 0) == 0
            and mixer.activation in ("silu", "swish")
            and heads >= 1
            and groups >= 1
            and heads % groups == 0
            and head_dim >= 16
            and state_size >= 16
            and mixer.intermediate_size == d_inner
            and mixer.conv_dim == d_inner + 2 * groups * state_size
            and mixer.A_log.shape == (heads,)
            and mixer.D.shape == (heads,)
            and (dt_bias is None or dt_bias.shape == (heads,))
        )
        mixer._halo_mamba_zero_cat_static_ok = static_ok
    if not static_ok:
        return False
    if not mixer.A_log.is_cuda or not mixer.D.is_cuda:
        return False
    dt_bias = mixer.dt_bias
    return dt_bias is None or dt_bias.is_cuda


def _mamba_mixer_zero_cat_forward(mixer: nn.Module, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
    if (
        torch.is_grad_enabled()
        and active_recompute_scope() is None
        and env_flag("HALO_NEMOTRON_SSD_FUSE_A_LOG", True)
        and can_use_nemotron_mamba_memopt(mixer)
        and not any(kwargs.get(k) is not None for k in _MAMBA_STATE_KWARGS)
    ):
        return nemotron_mamba_memopt_forward(mixer, hidden_states, seq_idx=kwargs.get("seq_idx"))

    batch_size, seq_len, _ = hidden_states.shape
    dtype = hidden_states.dtype

    projected_states = mixer.in_proj(hidden_states)
    gate, hidden_states_B_C, dt = fast_split3_last_dim(
        projected_states,
        mixer.intermediate_size,
        mixer.conv_dim,
        mixer.num_heads,
    )

    conv_kwargs = {k: kwargs[k] for k in _CAUSAL_CONV1D_KWARGS if k in kwargs}
    conv_out = nemotron_modeling.causal_conv1d_fn(
        hidden_states_B_C.transpose(1, 2),
        mixer.conv1d.weight.squeeze(1),
        mixer.conv1d.bias,
        activation=mixer.activation,
        **conv_kwargs,
    ).transpose(1, 2)

    fuse_a_log = env_flag("HALO_NEMOTRON_SSD_FUSE_A_LOG", True)
    a_arg = mixer.A_log if fuse_a_log else -torch.exp(mixer.A_log.float())
    scan_output = nemotron_ssd_split_and_scan(
        conv_out,
        dt,
        a_arg,
        mixer.D,
        mixer.dt_bias,
        heads=mixer.num_heads,
        head_dim=mixer.head_dim,
        groups=mixer.n_groups,
        state_size=mixer.ssm_state_size,
        initial_states=None,
        dt_softplus=True,
        dt_limit=mixer.time_step_limit,
        return_final_states=False,
        seq_idx=kwargs.get("seq_idx"),
        a_is_log=fuse_a_log,
    )
    scan_output = scan_output.reshape(batch_size, seq_len, mixer.intermediate_size)
    scan_output = mixer.norm(scan_output, gate)
    if scan_output.dtype != dtype:
        scan_output = scan_output.to(dtype)
    return mixer.out_proj(scan_output)


def _patch_mamba_mixer() -> None:
    mixer_cls = nemotron_modeling.NemotronHMamba2Mixer
    original_init, original_forward = mixer_cls.__init__, mixer_cls.forward

    @functools.wraps(original_init)
    def __init__(self, config, *args, **kwargs):
        original_init(self, config, *args, **kwargs)
        # Upstream clamps at ``time_step_min``; both engines apply (0, inf) whether a release declares it or not.
        self.time_step_limit = tuple(config.time_step_limit)

    @functools.wraps(original_forward)
    def forward(self, *args, **kwargs):
        conv = self.conv1d
        if type(conv) is not nn.Conv1d and not isinstance(conv, nn.Conv1d):
            raise TypeError(
                f"Nemotron-H's Mamba mixer reads conv1d.weight directly, so the {type(conv).__name__} on it "
                f"would be bypassed. Leave conv1d out of lora_target_modules; in_proj and out_proj take adapters."
            )
        if nemotron_mamba_zero_cat_enabled() and nemotron_ssd_enabled():
            hidden_states = args[0] if len(args) >= 1 else kwargs.get("hidden_states")
            cache = args[1] if len(args) >= 2 else kwargs.get("cache")
            attention_mask = args[2] if len(args) >= 3 else kwargs.get("attention_mask")
            if (
                isinstance(hidden_states, torch.Tensor)
                and hidden_states.is_cuda
                and cache is None
                and attention_mask is None
                and "cache_params" not in kwargs
                and not hasattr(conv, "_hf_hook")
                and _can_use_mamba_zero_cat(self, hidden_states, kwargs.get("seq_idx"))
            ):
                extra_kwargs = {
                    k: v for k, v in kwargs.items() if k not in ("hidden_states", "cache", "attention_mask")
                }
                return _mamba_mixer_zero_cat_forward(self, hidden_states, **extra_kwargs)
        return original_forward(self, *args, **kwargs)

    mixer_cls.__init__ = __init__
    patch_layer_forward(mixer_cls, forward)


def _require_peft_mamba_target_check():
    check = getattr(peft_tuners_utils, "_check_lora_target_modules_mamba", None)
    if check is None:
        raise RuntimeError(
            "peft.tuners.tuners_utils defines no _check_lora_target_modules_mamba in this peft release, but the "
            "toolkit's replacement (apply_nemotron_h_patches) wraps it to let LoRA on Nemotron-H's out_proj past "
            "PEFT's Mamba target check: re-derive it on this release's target check."
        )
    return check


def _patch_peft_mamba_target_check(stock_check) -> None:
    """PEFT refuses LoRA on ``out_proj`` of every Mamba model type, as a fused scan reads its weight past the adapter;
    with that scan pinned off (:func:`_no_fused_scan`) the mixer calls it as a module. ``conv1d`` stays refused."""

    @functools.wraps(stock_check)
    def check(peft_config, model, target_name):
        if target_name == "out_proj" and getattr(getattr(model, "config", None), "model_type", None) == "nemotron_h":
            return
        stock_check(peft_config, model, target_name)

    peft_tuners_utils._check_lora_target_modules_mamba = check


def _patch_radio_layer_scale() -> None:
    """The release stores no ``lambda1`` and neither engine reads one, so a trained value would serve as 1.0. A buffer,
    since an eager load of a checkpoint carrying it would turn a frozen parameter trainable again."""
    scale_cls = radio_modeling.RadioLayerScale
    original_init = scale_cls.__init__

    @functools.wraps(original_init)
    def __init__(self, config):
        original_init(self, config)
        self.register_buffer("lambda1", self._parameters.pop("lambda1").data)

    scale_cls.__init__ = __init__


def _composite_output_embeddings(self) -> nn.Module:
    return self.language_model.get_output_embeddings()


def _set_composite_output_embeddings(self, new_embeddings: nn.Module) -> None:
    self.language_model.set_output_embeddings(new_embeddings)


def set_composite_head_accessors(module: ModuleType) -> None:
    """On the composite ``module`` defines, transformers' or the release's own file an export carries. Upstream's
    accessors look for ``lm_head`` on the composite, which holds it under ``language_model``: a reader would find no
    head, and a resize would grow the embedding alone."""
    composite = getattr(module, NEMOTRON_H_COMPOSITE_CLASS, None)
    if isinstance(composite, type):
        composite.get_output_embeddings = _composite_output_embeddings
        composite.set_output_embeddings = _set_composite_output_embeddings


# At import, as a tool resizing a checkpoint takes no family patch.
set_composite_head_accessors(omni_modeling)


_STOCK_RMS_NORM_CLS = nemotron_modeling.NemotronHRMSNorm
_STOCK_RMS_NORM_FORWARD = nemotron_modeling.NemotronHRMSNorm.forward
_STOCK_BLOCK_FORWARD = nemotron_modeling.NemotronHBlock.forward
_STOCK_GATED_NORM_FORWARD = nemotron_modeling.NemotronHRMSNormGated.forward
_STOCK_MLP_FORWARD = nemotron_modeling.NemotronHMLP.forward
_STOCK_MODEL_FORWARD = nemotron_modeling.NemotronHModel.forward

ALL_ONES_MASK_VERSION_ATTR = "_halo_all_ones_version"
_ALL_ONES_MASK_MEMO_ATTR = "_halo_all_ones_mask_memo"
_FAST_MASK_HITS = 0
_FAST_MASK_FLASH_IMPLS = frozenset(
    {
        "flash_attention_2",
        "flash_attention_3",
        "flash_attention_4",
        "kernels-community/flash-attn2",
        "kernels-community/flash-attn3",
    }
)


def nemotron_fast_mask_enabled() -> bool:
    """Fast-path mask mapping in ``NemotronHModel.forward`` to avoid redundant GPU-blocking host syncs."""
    return env_flag("HALO_NEMOTRON_FAST_MASK", True)


def get_nemotron_fast_mask_hits() -> int:
    return _FAST_MASK_HITS


def reset_nemotron_fast_mask_hits() -> None:
    global _FAST_MASK_HITS
    _FAST_MASK_HITS = 0


def nemotron_fused_residual_norm_enabled() -> bool:
    """Fuse residual-add + next-layer RMSNorm across consecutive direct Nemotron-H blocks and ``norm_f``."""
    return env_flag("HALO_NEMOTRON_FUSED_RESIDUAL_NORM", True) and fused_rmsnorm_enabled()


def _is_fused_residual_eligible_tensor(tensor: torch.Tensor) -> bool:
    """CUDA gate for fused residual-add + RMSNorm chaining; isolated so CPU tests can exercise the full loop."""
    return tensor.is_cuda


def _is_plain_nemotron_rms_norm(norm: object) -> bool:
    static_ok = getattr(norm, "_halo_plain_rms_static_ok", None)
    if static_ok is None:
        if not isinstance(norm, _STOCK_RMS_NORM_CLS):
            return False
        static_ok = (
            bool(getattr(norm, "with_scale", True))
            and getattr(norm, "offset", 0.0) == 0.0
            and getattr(norm, "native_rms_casting_mode", "gemma") == "gemma"
            and hasattr(norm, "weight")
            and hasattr(norm, "variance_epsilon")
        )
        norm._halo_plain_rms_static_ok = static_ok
    if not static_ok:
        return False
    if norm._forward_hooks or norm._forward_pre_hooks or norm._backward_hooks or norm._backward_pre_hooks:
        return False
    return not (
        nn.modules.module._global_forward_hooks
        or nn.modules.module._global_forward_pre_hooks
        or nn.modules.module._global_backward_hooks
        or nn.modules.module._global_backward_pre_hooks
    )


def _block_can_fuse_residual_norm(mixer_block: nn.Module) -> bool:
    return (
        isinstance(mixer_block, nemotron_modeling.NemotronHBlock)
        and getattr(type(mixer_block).forward, "_halo_nemotron_patched", False)
        and _is_plain_nemotron_rms_norm(getattr(mixer_block, "norm", None))
    )


def _block_direct_bucket(
    mixer_block: nn.Module,
    hidden_states: torch.Tensor,
    token_cache: dict[tuple[int, int] | None, int],
) -> str | None:
    """Return the direct-execution bucket name when ``mixer_block`` will run without ``CheckpointFunction``, else ``None``."""
    if not (
        mixer_block.training and getattr(mixer_block, "gradient_checkpointing", False) and torch.is_grad_enabled()
    ):
        return "no_gc"
    if in_backward_pass():
        return None
    if (
        not _gc_mod._is_direct_eligible_tensor(hidden_states)
        or hidden_states.ndim < 2
        or not hidden_states.is_floating_point()
        or hidden_states.shape[-1] <= 0
    ):
        return None
    gc_func = getattr(mixer_block, "_gradient_checkpointing_func", None)
    if gc_func is None or not getattr(gc_func, "_ep_scoped", False):
        return None
    direct_max = getattr(gc_func, "_direct_max_tokens", 0)
    selective_max = getattr(gc_func, "_selective_max_tokens", 0)
    high_max = getattr(gc_func, "_high_max_tokens", 0)
    if max(direct_max, selective_max, high_max) <= 0:
        return None
    token_sync_spec = getattr(gc_func, "_token_sync_spec", None)
    cache_key = (id(token_sync_spec[0]), token_sync_spec[1]) if token_sync_spec is not None else None
    num_tokens = token_cache.get(cache_key)
    if num_tokens is None:
        local_tokens = hidden_states.numel() // hidden_states.shape[-1]
        num_tokens = _gc_mod._resolve_rank_uniform_tokens(local_tokens, hidden_states.device, token_sync_spec)
        token_cache[cache_key] = num_tokens
    if direct_max > 0 and num_tokens <= direct_max:
        return "direct_hits"
    if selective_max > 0 and num_tokens <= selective_max:
        return "selective_direct_hits"
    if high_max > 0 and num_tokens <= high_max:
        return "high_direct_hits"
    return None


def _block_will_run_direct(
    mixer_block: nn.Module,
    hidden_states: torch.Tensor,
    token_cache: dict[tuple[int, int] | None, int],
) -> bool:
    """True when ``mixer_block`` will execute directly without wrapping in ``CheckpointFunction``."""
    return _block_direct_bucket(mixer_block, hidden_states, token_cache) is not None


def _patch_rms_norm() -> None:
    norm_cls = nemotron_modeling.NemotronHRMSNorm
    if getattr(norm_cls.forward, "_halo_nemotron_patched", False):
        return
    original_forward = _STOCK_RMS_NORM_FORWARD if norm_cls is _STOCK_RMS_NORM_CLS else norm_cls.forward

    @functools.wraps(original_forward)
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.is_cuda and fused_rmsnorm_enabled():
            return fused_rmsnorm(hidden_states, self.weight, self.variance_epsilon)
        return original_forward(self, hidden_states)

    forward._halo_nemotron_patched = True
    forward._halo_original = original_forward
    patch_layer_forward(norm_cls, forward)


def _patch_block_forward() -> None:
    block_cls = nemotron_modeling.NemotronHBlock
    if getattr(block_cls.forward, "_halo_nemotron_patched", False):
        return
    original_forward = _STOCK_BLOCK_FORWARD

    @functools.wraps(original_forward)
    def forward(
        self,
        hidden_states,
        cache=None,
        attention_mask=None,
        position_ids=None,
        use_cache=False,
        **kwargs,
    ):
        prev_residual = kwargs.pop("_halo_prev_residual", None)
        defer_residual = bool(kwargs.pop("_halo_defer_residual", False))

        if not (_is_fused_residual_eligible_tensor(hidden_states) and fused_rmsnorm_enabled()):
            if prev_residual is not None:
                hidden_states = prev_residual + hidden_states
            return original_forward(
                self,
                hidden_states,
                cache=cache,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=use_cache,
                **kwargs,
            )

        norm = self.norm
        in_recompute = active_recompute_scope() is not None
        plain_norm = _is_plain_nemotron_rms_norm(norm)

        global _LOGGED_MAMBA_MEMOPT_HIT, _LOGGED_MAMBA_MEMOPT_MISS
        if (
            self.block_type == "linear_attention"
            and not in_recompute
            and plain_norm
            and torch.is_grad_enabled()
            and cache is None
            and attention_mask is None
            and not any(kwargs.get(k) is not None for k in _MAMBA_STATE_KWARGS)
            and hidden_states.dtype == norm.weight.dtype
            and (
                prev_residual is None
                or (
                    _is_fused_residual_eligible_tensor(prev_residual)
                    and prev_residual.shape == hidden_states.shape
                    and prev_residual.dtype == hidden_states.dtype
                )
            )
            and env_flag("HALO_NEMOTRON_FUSED_ADD_RMSNORM_MAMBA", True)
            and nemotron_mamba_zero_cat_enabled()
            and nemotron_ssd_enabled()
            and env_flag("HALO_NEMOTRON_SSD_FUSE_A_LOG", True)
        ):
            mixer = self.mixer
            if (
                not (
                    mixer._forward_hooks
                    or mixer._forward_pre_hooks
                    or mixer._backward_hooks
                    or mixer._backward_pre_hooks
                )
                and not hasattr(getattr(mixer, "conv1d", None), "_hf_hook")
                and _can_use_mamba_zero_cat(mixer, hidden_states, kwargs.get("seq_idx"))
                and can_use_nemotron_mamba_memopt(mixer)
            ):
                if not _LOGGED_MAMBA_MEMOPT_HIT:
                    _LOGGED_MAMBA_MEMOPT_HIT = True
                    if is_global_main_process():
                        n_tok = hidden_states.shape[0] * hidden_states.shape[1]
                        resolved_mode = resolve_mamba_memopt_mode(
                            n_tok,
                            getattr(mixer, "_halo_mamba_rank_from_top", None),
                            hidden_states.device,
                        )
                        logger.info(
                            "NemotronH fused Add+RMSNorm+MemOptMamba2 active (mode=%s, tokens=%d, has_prev_res=%s)",
                            resolved_mode,
                            n_tok,
                            prev_residual is not None,
                        )
                residual, delta = nemotron_add_rmsnorm_mamba_memopt_forward(
                    mixer,
                    prev_residual,
                    hidden_states,
                    norm.weight,
                    norm.variance_epsilon,
                    seq_idx=kwargs.get("seq_idx"),
                )
                if defer_residual:
                    return (residual, delta)
                return residual + delta

        if (
            not _LOGGED_MAMBA_MEMOPT_MISS
            and self.block_type == "linear_attention"
            and not in_recompute
            and torch.is_grad_enabled()
            and nemotron_mamba_memopt_enabled()
        ):
            _LOGGED_MAMBA_MEMOPT_MISS = True
            if is_global_main_process():
                mixer = self.mixer
                failed: list[str] = []
                if not plain_norm:
                    failed.append("plain_norm")
                if cache is not None:
                    failed.append("cache")
                if attention_mask is not None:
                    failed.append("attention_mask")
                if any(kwargs.get(k) is not None for k in _MAMBA_STATE_KWARGS):
                    failed.append("state_kwargs")
                if hidden_states.dtype != norm.weight.dtype:
                    failed.append(f"dtype({hidden_states.dtype}!={norm.weight.dtype})")
                if prev_residual is not None and not (
                    _is_fused_residual_eligible_tensor(prev_residual)
                    and prev_residual.shape == hidden_states.shape
                    and prev_residual.dtype == hidden_states.dtype
                ):
                    failed.append("prev_residual")
                if not env_flag("HALO_NEMOTRON_FUSED_ADD_RMSNORM_MAMBA", True):
                    failed.append("fused_flag")
                if not nemotron_mamba_zero_cat_enabled():
                    failed.append("zero_cat_flag")
                if not nemotron_ssd_enabled():
                    failed.append("ssd_flag")
                if not env_flag("HALO_NEMOTRON_SSD_FUSE_A_LOG", True):
                    failed.append("fuse_a_log_flag")
                if (
                    mixer._forward_hooks
                    or mixer._forward_pre_hooks
                    or mixer._backward_hooks
                    or mixer._backward_pre_hooks
                ):
                    failed.append("mixer_hooks")
                if hasattr(getattr(mixer, "conv1d", None), "_hf_hook"):
                    failed.append("conv1d_hf_hook")
                if not _can_use_mamba_zero_cat(mixer, hidden_states, kwargs.get("seq_idx")):
                    failed.append("can_use_zero_cat")
                if not can_use_nemotron_mamba_memopt(mixer):
                    failed.append("can_use_memopt")
                logger.warning(
                    "NemotronH fused Add+RMSNorm+MemOptMamba2 bypassed (failed=%s, kwargs=%s)",
                    failed,
                    list(kwargs.keys()),
                )

        moe_norm_ctx: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        if prev_residual is not None:
            if (
                not in_recompute
                and plain_norm
                and _is_fused_residual_eligible_tensor(prev_residual)
                and prev_residual.shape == hidden_states.shape
                and prev_residual.dtype == hidden_states.dtype == norm.weight.dtype
            ):
                if (
                    self.block_type == "moe"
                    and hidden_states.numel() // hidden_states.shape[-1] > 32768
                    and getattr(self.mixer, "_supports_norm_recompute_flat", False)
                    and env_flag("HALO_NEMOTRON_MOE_RECOMPUTE_FLAT", True)
                ):
                    residual, hidden_states, norm_rstd = fused_add_rmsnorm_with_rstd(
                        prev_residual, hidden_states, norm.weight, norm.variance_epsilon
                    )
                    moe_norm_ctx = (residual.detach(), norm_rstd.detach(), norm.weight.detach())
                else:
                    residual, hidden_states = fused_add_rmsnorm(
                        prev_residual, hidden_states, norm.weight, norm.variance_epsilon
                    )
            else:
                residual = prev_residual + hidden_states
                norm_input = residual if residual.dtype == norm.weight.dtype else residual.to(dtype=norm.weight.dtype)
                if plain_norm:
                    hidden_states = fused_rmsnorm(norm_input, norm.weight, norm.variance_epsilon)
                else:
                    hidden_states = norm(norm_input)
        else:
            residual = hidden_states
            norm_input = (
                hidden_states
                if hidden_states.dtype == norm.weight.dtype
                else hidden_states.to(dtype=norm.weight.dtype)
            )
            if plain_norm:
                hidden_states = fused_rmsnorm(norm_input, norm.weight, norm.variance_epsilon)
            else:
                hidden_states = norm(norm_input)

        if self.block_type == "linear_attention":
            delta = self.mixer(hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)
        elif self.block_type == "full_attention":
            delta, _ = self.mixer(
                hidden_states=hidden_states,
                cache=cache,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=use_cache,
                **kwargs,
            )
        elif moe_norm_ctx is not None:
            self.mixer._halo_norm_ctx = moe_norm_ctx
            try:
                delta = self.mixer(hidden_states)
            finally:
                self.mixer._halo_norm_ctx = None
        else:
            delta = self.mixer(hidden_states)

        if defer_residual and not in_recompute and plain_norm:
            return (residual, delta)
        return residual + delta

    forward._halo_nemotron_patched = True
    forward._halo_original = original_forward
    patch_layer_forward(block_cls, forward)
    block_cls.forward._halo_nemotron_patched = True
    block_cls.forward._halo_original = original_forward


def _patch_gated_norm() -> None:
    norm_cls = nemotron_modeling.NemotronHRMSNormGated
    if getattr(norm_cls.forward, "_halo_nemotron_patched", False):
        return
    original_forward = _STOCK_GATED_NORM_FORWARD

    @functools.wraps(original_forward)
    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor | None = None):
        if hidden_states.is_cuda and nemotron_gated_norm_enabled():
            return nemotron_rms_norm_gated(hidden_states, self.weight, gate, self.group_size, self.variance_epsilon)
        return original_forward(self, hidden_states, gate=gate)

    forward._halo_nemotron_patched = True
    forward._halo_original = original_forward
    patch_layer_forward(norm_cls, forward)


_COMPILE_MLP_HITS = 0
_COMPILED_RELU2_MLP = None


def nemotron_compile_mlp_enabled() -> bool:
    """Opt-in ``dynamic=False`` regional ``torch.compile`` on ``NemotronHMLP`` (default False)."""
    return env_flag("HALO_NEMOTRON_COMPILE_MLP", False) and env_flag("HALO_NEMOTRON_KERNELS", True)


def get_nemotron_compile_mlp_hits() -> int:
    return _COMPILE_MLP_HITS


def reset_nemotron_compile_mlp_hits() -> None:
    global _COMPILE_MLP_HITS
    _COMPILE_MLP_HITS = 0


def _relu2_mlp_functional(
    x: torch.Tensor,
    up_weight: torch.Tensor,
    up_bias: torch.Tensor | None,
    down_weight: torch.Tensor,
    down_bias: torch.Tensor | None,
) -> torch.Tensor:
    return F.linear(fused_relu2_op(F.linear(x, up_weight, up_bias)), down_weight, down_bias)


def _get_compiled_relu2_mlp():
    global _COMPILED_RELU2_MLP
    if _COMPILED_RELU2_MLP is None:
        _COMPILED_RELU2_MLP = torch.compile(_relu2_mlp_functional, dynamic=False, fullgraph=True)
    return _COMPILED_RELU2_MLP


def _is_plain_cuda_linear(proj: object) -> bool:
    if type(proj) is not nn.Linear:
        return False
    if proj._forward_hooks or proj._forward_pre_hooks or proj._backward_hooks or proj._backward_pre_hooks:
        return False
    w = proj.weight
    if type(w) not in (torch.Tensor, nn.Parameter) or not w.is_cuda:
        return False
    b = proj.bias
    return b is None or (type(b) in (torch.Tensor, nn.Parameter) and b.is_cuda)


def _can_use_compiled_mlp(mlp: nn.Module) -> bool:
    return _is_plain_cuda_linear(getattr(mlp, "up_proj", None)) and _is_plain_cuda_linear(
        getattr(mlp, "down_proj", None)
    )


def _patch_mlp() -> None:
    mlp_cls = nemotron_modeling.NemotronHMLP
    if getattr(mlp_cls.forward, "_halo_nemotron_patched", False):
        return
    original_forward = _STOCK_MLP_FORWARD

    @functools.wraps(original_forward)
    def forward(self, x: torch.Tensor):
        if x.is_cuda and fused_relu2_enabled():
            uses_relu2 = getattr(self, "_halo_uses_relu2", None)
            if uses_relu2 is None or getattr(self, "_halo_latched_act_fn", None) is not self.act_fn:
                uses_relu2 = is_relu2_activation(self.act_fn)
                self._halo_uses_relu2 = uses_relu2
                self._halo_latched_act_fn = self.act_fn
            if uses_relu2:
                if (
                    not torch.compiler.is_compiling()
                    and nemotron_compile_mlp_enabled()
                    and type(x) in (torch.Tensor, nn.Parameter)
                    and _can_use_compiled_mlp(self)
                ):
                    global _COMPILE_MLP_HITS
                    _COMPILE_MLP_HITS += 1
                    return _get_compiled_relu2_mlp()(
                        x,
                        self.up_proj.weight,
                        self.up_proj.bias,
                        self.down_proj.weight,
                        self.down_proj.bias,
                    )
                return self.down_proj(fused_relu2(self.up_proj(x)))
        return original_forward(self, x)

    forward._halo_nemotron_patched = True
    forward._halo_original = original_forward
    patch_layer_forward(mlp_cls, forward)


class _FusedRelu2Module(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_relu2(x)


_FUSED_RELU2_MODULE = _FusedRelu2Module()


def _has_cuda_tensor(args: tuple, kwargs: dict) -> bool:
    return any(isinstance(arg, torch.Tensor) and arg.is_cuda for arg in args) or any(
        isinstance(arg, torch.Tensor) and arg.is_cuda for arg in kwargs.values()
    )


def _patch_moe_experts() -> None:
    experts_cls = getattr(nemotron_modeling, "NemotronHExperts", None)
    if experts_cls is None or getattr(experts_cls.forward, "_halo_nemotron_patched", False):
        return
    original_forward = experts_cls.forward

    @functools.wraps(original_forward)
    def forward(self, *args, **kwargs):
        act_fn = getattr(self, "act_fn", None)
        if (
            act_fn is not None
            and act_fn is not _FUSED_RELU2_MODULE
            and act_fn is not fused_relu2
            and fused_relu2_enabled()
            and _has_cuda_tensor(args, kwargs)
        ):
            uses_relu2 = getattr(self, "_halo_uses_relu2", None)
            if uses_relu2 is None or getattr(self, "_halo_latched_act_fn", None) is not act_fn:
                uses_relu2 = is_relu2_activation(act_fn)
                self._halo_uses_relu2 = uses_relu2
                self._halo_latched_act_fn = act_fn
            if uses_relu2:
                self.act_fn = _FUSED_RELU2_MODULE if isinstance(act_fn, nn.Module) else fused_relu2
                try:
                    return original_forward(self, *args, **kwargs)
                finally:
                    self.act_fn = act_fn
        return original_forward(self, *args, **kwargs)

    forward._halo_nemotron_patched = True
    forward._halo_original = original_forward
    patch_layer_forward(experts_cls, forward)


def _attn_impl_allows_none_causal_mask(config, position_ids, *, synthesized_posids: bool) -> bool:
    if getattr(config, "sliding_window", None) is not None:
        return False
    impl = getattr(config, "_attn_implementation", None)
    if impl in _FAST_MASK_FLASH_IMPLS:
        return True
    interfaces = masking_utils.ALL_MASK_ATTENTION_FUNCTIONS
    if impl in interfaces._global_mapping and interfaces[impl] is masking_utils.flash_attention_mask:
        return True
    return impl == "sdpa" and (position_ids is None or synthesized_posids)


def _maybe_fast_mask(
    config,
    hidden_source: torch.Tensor | None,
    attention_mask,
    position_ids,
    cache,
    use_cache,
    kwargs: dict,
    *,
    synthesized_posids: bool,
):
    """Build ``{"full_attention": None, "linear_attention": None}`` directly when provably equivalent to
    ``create_causal_mask`` + ``create_recurrent_attention_mask``, avoiding redundant GPU-blocking ``.all()`` syncs."""
    global _FAST_MASK_HITS
    if (
        not nemotron_fast_mask_enabled()
        or cache is not None
        or use_cache is True
        or "past_key_values" in kwargs
        or "cache_params" in kwargs
        or isinstance(attention_mask, dict)
        or not _attn_impl_allows_none_causal_mask(config, position_ids, synthesized_posids=synthesized_posids)
    ):
        return attention_mask

    if attention_mask is None:
        _FAST_MASK_HITS += 1
        return {"full_attention": None, "linear_attention": None}

    if not (isinstance(attention_mask, torch.Tensor) and attention_mask.ndim == 2):
        return attention_mask
    if hidden_source is None or attention_mask.shape != (hidden_source.shape[0], hidden_source.shape[1]):
        return attention_mask

    is_inference = attention_mask.is_inference()
    version = None if is_inference else attention_mask._version
    if not is_inference and getattr(attention_mask, ALL_ONES_MASK_VERSION_ATTR, None) == version:
        _FAST_MASK_HITS += 1
        return {"full_attention": None, "linear_attention": None}

    ptr = None if is_inference else attention_mask.data_ptr()
    memo = None if is_inference else getattr(attention_mask, _ALL_ONES_MASK_MEMO_ATTR, None)
    if memo is not None and memo[0] == ptr and memo[1] == version:
        is_all_ones = memo[2]
    else:
        is_all_ones = (
            bool(attention_mask.all()) if attention_mask.dtype == torch.bool else bool((attention_mask == 1).all())
        )
        if not is_inference:
            setattr(attention_mask, _ALL_ONES_MASK_MEMO_ATTR, (ptr, version, is_all_ones))
            if is_all_ones:
                setattr(attention_mask, ALL_ONES_MASK_VERSION_ATTR, version)

    if is_all_ones:
        _FAST_MASK_HITS += 1
        return {"full_attention": None, "linear_attention": None}
    return attention_mask


def _patch_model_forward() -> None:
    model_cls = nemotron_modeling.NemotronHModel
    if getattr(model_cls.forward, "_halo_nemotron_patched", False):
        return
    original_forward = _STOCK_MODEL_FORWARD

    @functools.wraps(original_forward)
    def forward(
        self,
        input_ids=None,
        inputs_embeds=None,
        position_ids=None,
        cache=None,
        use_cache=None,
        attention_mask=None,
        **kwargs,
    ):
        hidden_source = inputs_embeds if inputs_embeds is not None else input_ids
        synthesized_posids = False
        if (
            position_ids is None
            and "past_key_values" not in kwargs
            and flash_posids_memo_enabled()
            and ((input_ids is not None) ^ (inputs_embeds is not None))
        ):
            past_seen_tokens = cache.get_seq_length() if cache is not None else 0
            position_ids = torch.arange(hidden_source.shape[1], device=hidden_source.device) + past_seen_tokens
            position_ids = position_ids.unsqueeze(0)
            synthesized_posids = True
            if not position_ids.is_inference():
                setattr(
                    position_ids,
                    POSIDS_PACKED_MEMO_ATTR,
                    (position_ids.data_ptr(), position_ids._version, 1, False),
                )
        attention_mask = _maybe_fast_mask(
            self.config,
            hidden_source,
            attention_mask,
            position_ids,
            cache,
            use_cache,
            kwargs,
            synthesized_posids=synthesized_posids,
        )
        resolved_use_cache = getattr(self.config, "use_cache", False) if use_cache is None else bool(use_cache)
        if (
            nemotron_fused_residual_norm_enabled()
            and not torch.compiler.is_compiling()
            and hidden_source is not None
            and _is_fused_residual_eligible_tensor(hidden_source)
            and ((input_ids is not None) ^ (inputs_embeds is not None))
            and cache is None
            and not resolved_use_cache
            and "past_key_values" not in kwargs
            and "cache_params" not in kwargs
            and not kwargs.get("output_hidden_states", getattr(self.config, "output_hidden_states", False))
            and not kwargs.get("output_attentions", getattr(self.config, "output_attentions", False))
            and not kwargs.get("output_router_logits", getattr(self.config, "output_router_logits", False))
            and kwargs.get("return_dict", getattr(self.config, "use_return_dict", True)) is not False
            and hasattr(self, "layers")
            and hasattr(self, "norm_f")
            and hasattr(self, "embeddings")
        ):
            if inputs_embeds is None:
                inputs_embeds = self.embeddings(input_ids)
            hidden_states = inputs_embeds
            if position_ids is None:
                position_ids = torch.arange(hidden_states.shape[1], device=hidden_states.device).unsqueeze(0)
            if not isinstance(causal_mask_mapping := attention_mask, dict):
                mask_kwargs = {
                    "config": self.config,
                    "inputs_embeds": inputs_embeds,
                    "attention_mask": attention_mask,
                    "cache": None,
                    "position_ids": position_ids,
                }
                causal_mask_mapping = {
                    "full_attention": masking_utils.create_causal_mask(**mask_kwargs),
                    "linear_attention": masking_utils.create_recurrent_attention_mask(**mask_kwargs),
                }

            layer_kwargs = (
                {
                    k: v
                    for k, v in kwargs.items()
                    if k
                    not in (
                        "output_hidden_states",
                        "output_attentions",
                        "output_router_logits",
                        "return_dict",
                        "num_items_in_batch",
                        "use_return_dict",
                    )
                }
                if kwargs
                else kwargs
            )
            layers = self.layers
            n_layers = len(layers)
            if not getattr(self, "_halo_mamba_ranks_tagged", False):
                mamba_rank = 0
                for blk in reversed(layers):
                    if _gc_mod._is_heavy_checkpoint_layer(blk):
                        mixer = getattr(blk, "mixer", None)
                        if mixer is not None:
                            mixer._halo_mamba_rank_from_top = mamba_rank
                            mamba_rank += 1
                self._halo_mamba_ranks_tagged = True
            token_cache: dict[tuple[int, int] | None, int] = {}
            layer_direct_buckets = [_block_direct_bucket(blk, hidden_states, token_cache) for blk in layers]
            layer_fusable = [
                layer_direct_buckets[i] is not None and _block_can_fuse_residual_norm(blk)
                for i, blk in enumerate(layers)
            ]
            norm_f_fusable = _is_plain_nemotron_rms_norm(self.norm_f)
            direct_fast_call_enabled = env_flag("HALO_NEMOTRON_DIRECT_LAYER_FAST_CALL", True)

            pending_res: torch.Tensor | None = None
            pending_delta: torch.Tensor | None = None
            has_layer_kwargs = bool(layer_kwargs)
            for layer_idx, mixer_block in enumerate(layers):
                can_fuse_here = layer_fusable[layer_idx]
                direct_bucket = layer_direct_buckets[layer_idx]
                next_can_accept = layer_fusable[layer_idx + 1] if layer_idx + 1 < n_layers else norm_f_fusable
                prev_res_arg: torch.Tensor | None = None
                defer_res_arg = False
                if pending_res is not None:
                    if can_fuse_here:
                        block_input = pending_delta
                        prev_res_arg = pending_res
                        defer_res_arg = next_can_accept
                    else:
                        block_input = pending_res + pending_delta
                    pending_res = None
                    pending_delta = None
                else:
                    block_input = hidden_states
                    defer_res_arg = can_fuse_here and next_can_accept

                use_direct_fast_call = (
                    direct_fast_call_enabled
                    and can_fuse_here
                    and direct_bucket is not None
                    and direct_bucket != "no_gc"
                    and getattr(mixer_block, "gradient_checkpointing", False)
                )
                if use_direct_fast_call:
                    _gc_mod._GC_HITS[direct_bucket] += 1
                    mixer_block.gradient_checkpointing = False
                    try:
                        if prev_res_arg is not None or defer_res_arg:
                            if has_layer_kwargs:
                                out = nn.Module.__call__(
                                    mixer_block,
                                    block_input,
                                    attention_mask=causal_mask_mapping.get(mixer_block.block_type),
                                    position_ids=position_ids,
                                    cache=None,
                                    use_cache=False,
                                    _halo_prev_residual=prev_res_arg,
                                    _halo_defer_residual=defer_res_arg,
                                    **layer_kwargs,
                                )
                            else:
                                out = nn.Module.__call__(
                                    mixer_block,
                                    block_input,
                                    attention_mask=causal_mask_mapping.get(mixer_block.block_type),
                                    position_ids=position_ids,
                                    cache=None,
                                    use_cache=False,
                                    _halo_prev_residual=prev_res_arg,
                                    _halo_defer_residual=defer_res_arg,
                                )
                        elif has_layer_kwargs:
                            out = nn.Module.__call__(
                                mixer_block,
                                block_input,
                                attention_mask=causal_mask_mapping.get(mixer_block.block_type),
                                position_ids=position_ids,
                                cache=None,
                                use_cache=False,
                                **layer_kwargs,
                            )
                        else:
                            out = nn.Module.__call__(
                                mixer_block,
                                block_input,
                                attention_mask=causal_mask_mapping.get(mixer_block.block_type),
                                position_ids=position_ids,
                                cache=None,
                                use_cache=False,
                            )
                    finally:
                        mixer_block.gradient_checkpointing = True
                elif prev_res_arg is not None or defer_res_arg:
                    if has_layer_kwargs:
                        out = mixer_block(
                            block_input,
                            attention_mask=causal_mask_mapping.get(mixer_block.block_type),
                            position_ids=position_ids,
                            cache=None,
                            use_cache=False,
                            _halo_prev_residual=prev_res_arg,
                            _halo_defer_residual=defer_res_arg,
                            **layer_kwargs,
                        )
                    else:
                        out = mixer_block(
                            block_input,
                            attention_mask=causal_mask_mapping.get(mixer_block.block_type),
                            position_ids=position_ids,
                            cache=None,
                            use_cache=False,
                            _halo_prev_residual=prev_res_arg,
                            _halo_defer_residual=defer_res_arg,
                        )
                elif has_layer_kwargs:
                    out = mixer_block(
                        block_input,
                        attention_mask=causal_mask_mapping.get(mixer_block.block_type),
                        position_ids=position_ids,
                        cache=None,
                        use_cache=False,
                        **layer_kwargs,
                    )
                else:
                    out = mixer_block(
                        block_input,
                        attention_mask=causal_mask_mapping.get(mixer_block.block_type),
                        position_ids=position_ids,
                        cache=None,
                        use_cache=False,
                    )
                if isinstance(out, tuple) and len(out) == 2:
                    pending_res, pending_delta = out
                else:
                    hidden_states = out
                    pending_res = None
                    pending_delta = None

            if pending_res is not None:
                if (
                    norm_f_fusable
                    and _is_fused_residual_eligible_tensor(pending_res)
                    and pending_res.shape == pending_delta.shape
                    and pending_res.dtype == pending_delta.dtype == self.norm_f.weight.dtype
                ):
                    _, hidden_states = fused_add_rmsnorm(
                        pending_res, pending_delta, self.norm_f.weight, self.norm_f.variance_epsilon
                    )
                else:
                    hidden_states = self.norm_f(pending_res + pending_delta)
            else:
                hidden_states = self.norm_f(hidden_states)

            return nemotron_modeling.MoeModelOutputWithPast(
                last_hidden_state=hidden_states,
                cache=None,
            )

        return original_forward(
            self,
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            attention_mask=attention_mask,
            **kwargs,
        )

    forward._halo_nemotron_patched = True
    forward._halo_original = original_forward
    patch_layer_forward(model_cls, forward)


def apply_nemotron_h_patches() -> None:
    if nemotron_modeling.mamba2_chunk_scan is _document_chunk_scan:
        return
    patch = "apply_nemotron_h_patches"
    verify_upstream_parameters(
        nemotron_modeling.mamba2_chunk_scan,
        (
            "hidden_states",
            "dt",
            "A",
            "B",
            "C",
            "chunk_size",
            "D",
            "dt_bias",
            "initial_states",
            "dt_softplus",
            "dt_limit",
            "return_final_states",
            "kwargs",
        ),
        patch,
    )
    mixer_cls = nemotron_modeling.NemotronHMamba2Mixer
    verify_upstream_parameters(mixer_cls.__init__, ("self", "config", "layer_idx", "initialize_mixer_weights"), patch)
    verify_upstream_parameters(
        mixer_cls.forward, ("self", "hidden_states", "cache", "attention_mask", "kwargs"), patch
    )
    rms_norm_cls = nemotron_modeling.NemotronHRMSNorm
    verify_upstream_parameters(
        getattr(rms_norm_cls.forward, "_halo_original", rms_norm_cls.forward), ("self", "hidden_states"), patch
    )
    block_cls = nemotron_modeling.NemotronHBlock
    verify_upstream_parameters(
        getattr(block_cls.forward, "_halo_original", block_cls.forward),
        ("self", "hidden_states", "cache", "attention_mask", "position_ids", "use_cache", "kwargs"),
        patch,
    )
    norm_cls = nemotron_modeling.NemotronHRMSNormGated
    verify_upstream_parameters(
        getattr(norm_cls.forward, "_halo_original", norm_cls.forward), ("self", "hidden_states", "gate"), patch
    )
    mlp_cls = nemotron_modeling.NemotronHMLP
    verify_upstream_parameters(getattr(mlp_cls.forward, "_halo_original", mlp_cls.forward), ("self", "x"), patch)
    model_cls = nemotron_modeling.NemotronHModel
    verify_upstream_parameters(
        getattr(model_cls.forward, "_halo_original", model_cls.forward),
        ("self", "input_ids", "inputs_embeds", "position_ids", "cache", "use_cache", "attention_mask", "kwargs"),
        patch,
    )
    verify_upstream_parameters(radio_modeling.RadioLayerScale.__init__, ("self", "config"), patch)
    peft_mamba_check = _require_peft_mamba_target_check()
    verify_upstream_parameters(peft_mamba_check, ("peft_config", "model", "target_name"), patch)
    nemotron_modeling.mamba2_chunk_scan = _document_chunk_scan
    nemotron_modeling.mamba2_split_conv1d_scan_combined = _no_fused_scan
    _patch_mamba_mixer()
    _patch_rms_norm()
    _patch_block_forward()
    _patch_gated_norm()
    _patch_mlp()
    _patch_moe_experts()
    _patch_model_forward()
    _patch_radio_layer_scale()
    _patch_peft_mamba_target_check(peft_mamba_check)
    if is_global_main_process():
        logger.info(
            "Patched Nemotron-H's Mamba scan (SSD kernel + doc isolation), fused RMSNorm/block, gated RMSNorm, "
            "relu2 MLP/experts, fast mask/position_ids memo, time-step limit, Radio's lambda1, and PEFT's Mamba "
            "target check to admit out_proj"
        )
