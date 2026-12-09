"""AdamW with bf16 master weights and moments (6 B/param), stochastically rounded so a sub-ULP ``lr*step`` update
and the non-negative second moment stay unbiased. The fused step advances ``_version`` itself, as its Triton stores
are invisible to ATen and every reader of the counter, autograd's check on saved tensors among them, must see each
write."""

import array
import contextlib
import functools
import logging
import math
import threading
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from typing import Any, NamedTuple

import torch
import triton
import triton.language as tl
from torch import Tensor

from halo.optimizers.param_groups import decay_groups
from halo.optimizers.step_skip import DeviceStepSkipMixin, write_unless_skipped
from halo.optimizers.stochastic_rounding import (
    _SR_SEED_MASK,
    SR_BLOCK_SIZE,
    _splitmix64,
    require_param_names,
    sr_param_index,
    sr_round_to_bf16,
    sr_seed_pair,
    stochastic_round_to_bf16,
)
from halo.runtime.dtensor import to_local
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Key of this optimizer's rounding noise; Muon keys its own, so the two never share a stream.
_SR_KEY = 0xB165EED
# One thread per Philox lane of four elements, which beats Triton's default 4 warps on a memory-bound step.
_ADAM_NUM_WARPS = SR_BLOCK_SIZE // 4 // 32
# Rows of the int64 index table (_launch_tables): first program, element count, seed, each role's element offset.
_ROW_FIRST_PROGRAM = tl.constexpr(0)
_ROW_NUMEL = tl.constexpr(1)
_ROW_SEED = tl.constexpr(2)
_ROW_P = tl.constexpr(3)
_ROW_GRAD = tl.constexpr(4)
_ROW_EA = tl.constexpr(5)
_ROW_EASQ = tl.constexpr(6)
_ROLE_ROWS = tuple(row.value for row in (_ROW_P, _ROW_GRAD, _ROW_EA, _ROW_EASQ))
_INDEX_ROWS = _ROW_EASQ.value + 1
# Rows of the fp32 scalar table, in _FusedUpdate.hparams order.
_ROW_BETA1 = tl.constexpr(0)
_ROW_BETA2 = tl.constexpr(1)
_ROW_STEP_SIZE = tl.constexpr(2)
_ROW_BC2_SQRT = tl.constexpr(3)
_ROW_EPS = tl.constexpr(4)
_ROW_WD_FACTOR = tl.constexpr(5)
# 1 - beta from the float64 betas, as the eager step and the bias corrections take it: 1 minus the fp32-rounded beta
# is off by that rounding over 1 - beta (1.3e-5 relative at beta2 0.999), which the bias correction does not cancel.
_ROW_ONE_MINUS_BETA1 = tl.constexpr(6)
_ROW_ONE_MINUS_BETA2 = tl.constexpr(7)
_ROW_PRE_SCALE = tl.constexpr(8)
# Each program binary-searches its launch's first-program row, one probe per halving: 8 probes at this cap.
_MAX_TENSORS_PER_LAUNCH = 256
# Hopper (H100/H200) and Blackwell (B200/B300), where the multi-tensor launch is measured. Elsewhere each launch steps
# one tensor at TABLE_SIZE 1, which compiles to a lone tensor's per-element code.
_MULTI_TENSOR_LAUNCH_CAPABILITIES = frozenset({(9, 0), (10, 0), (10, 3)})
# A program's lookup and table reads run once for all its blocks (the two 1 - beta reads run per block), so a block
# costs about what a lone launch's program does; more would leave a launch of small tensors too few programs to fill
# the GPU. Override at launch time via HALO_ADAM_BLOCKS_PER_PROGRAM.
_BLOCKS_PER_PROGRAM = 16
# 64K registers over 2,048 threads, a lone tensor's launch's count. Kept at 32 so upstream TTGIR/PTX equivalence tests
# compile against the lone-tensor baseline; runtime launches default to _DEFAULT_ADAM_MAX_REGISTERS (0 = uncapped,
# fastest on H200 at 3.815 TB/s; override via HALO_ADAM_MAXNREG).
_ADAM_MAX_REGISTERS = 32
_DEFAULT_ADAM_MAX_REGISTERS = 0
# Triton's launcher specializes an integer argument as divisible when it is a multiple of this, and a pointer
# argument when its address is.
_DIVISIBILITY = tl.constexpr(16)
_DIVISIBILITY_FLAGS = ("NUMEL_DIVISIBLE", "P_ALIGNED", "GRAD_ALIGNED", "EA_ALIGNED", "EASQ_ALIGNED")


def _blocks_per_program() -> int:
    return _BLOCKS_PER_PROGRAM


def _adam_max_registers() -> int:
    return _DEFAULT_ADAM_MAX_REGISTERS


_FSDP_DONE_EVENTS: dict[int, torch.cuda.Event] = {}


@contextlib.contextmanager
def _noop_defer_prefetch_tail():
    yield []


def _noop_flush_prefetch_tail(_deferred, *, ready_event=None):
    return 0


_PREFETCH_TAIL_HELPERS = (_noop_defer_prefetch_tail, _noop_flush_prefetch_tail)


def register_fsdp_prefetch_tail_hooks(defer_fn, flush_fn) -> None:
    """Registered by ``halo.distributed.fsdp`` so ``optimizers`` never imports ``distributed`` upward."""
    global _PREFETCH_TAIL_HELPERS
    _PREFETCH_TAIL_HELPERS = (defer_fn, flush_fn)


def _fsdp_prefetch_tail_helpers():
    return _PREFETCH_TAIL_HELPERS


def _record_fsdp_done_event(device: torch.device) -> torch.cuda.Event | None:
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    idx = device.index if device.index is not None else torch.cuda.current_device()
    evt = _FSDP_DONE_EVENTS.get(idx)
    if evt is None:
        evt = torch.cuda.Event()
        _FSDP_DONE_EVENTS[idx] = evt
    evt.record(torch.cuda.current_stream(device))
    return evt


@triton.constexpr_function
def _halvings(size: int) -> int:
    return size.bit_length() - 1


@triton.jit
def _program_blocks(
    index_table,
    num_tensors,
    NUMEL_DIVISIBLE: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """The tensor slot this program steps, its element count and the range ``[first, end)`` of its blocks. The slot is
    binary-searched in the sorted first-program row; a probe past ``num_tensors`` reads the last tensor's entry."""
    pid = tl.program_id(0)
    tensor = 0
    for level in tl.static_range(_halvings(TABLE_SIZE)):
        probe = tl.minimum(tensor + (TABLE_SIZE >> (level + 1)), num_tensors - 1)
        tensor = tl.where(tl.load(index_table + probe) <= pid, probe, tensor)
    n_elements = tl.load(index_table + _ROW_NUMEL * num_tensors + tensor)
    # Hinted on the load, as Triton drops a hint applied to the value this call returns.
    if NUMEL_DIVISIBLE:
        n_elements = tl.multiple_of(n_elements, _DIVISIBILITY)
    first = (pid - tl.load(index_table + tensor)) * BLOCKS_PER_PROGRAM
    return tensor, n_elements, first, tl.minimum(first + BLOCKS_PER_PROGRAM, tl.cdiv(n_elements, BLOCK_SIZE))


@triton.jit(do_not_specialize=["num_tensors"])
def _adam_bf16_sr_kernel(
    p_base,
    grad_base,
    ea_base,
    easq_base,
    index_table,
    hparam_table,
    num_tensors,
    grad_scale_ptr,
    skip_ptr,
    HAS_GRAD_SCALE: tl.constexpr,
    HAS_SKIP: tl.constexpr,
    NUMEL_DIVISIBLE: tl.constexpr,
    P_ALIGNED: tl.constexpr,
    GRAD_ALIGNED: tl.constexpr,
    EA_ALIGNED: tl.constexpr,
    EASQ_ALIGNED: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Fused Adam step for a group of bf16 params: reads bf16, computes fp32, stochastically rounds the writes.
    A block's index within its tensor keys the noise exactly as a launch over that tensor alone would. The clip scale
    applies as CUDA's ``grad.mul_(scale)`` computes it, scale and product rounded to the gradient's dtype. The
    divisibility flags restore what the table loads hide from the compiler: the per-element code, each element's FMA
    association included, depends on them, so a tensor matches its lone launch bit for bit only under its own flags.
    ``num_tensors`` is unspecialized, so how many tensors a launch steps selects no variant."""
    # One Philox call per lane of four elements: 4 x 32 bits give each element two 16-bit draws (high half for the
    # second moment, low half for the weight). A call per element would make the Philox rounds the bound over memory.
    QUARTER: tl.constexpr = BLOCK_SIZE // 4
    tensor, n_elements, first_block, end_block = _program_blocks(
        index_table, num_tensors, NUMEL_DIVISIBLE, TABLE_SIZE, BLOCKS_PER_PROGRAM, BLOCK_SIZE
    )
    if HAS_SKIP:
        end_block = tl.where(tl.load(skip_ptr), first_block, end_block)
    seed = tl.load(index_table + _ROW_SEED * num_tensors + tensor)
    p_off = tl.load(index_table + _ROW_P * num_tensors + tensor)
    grad_off = tl.load(index_table + _ROW_GRAD * num_tensors + tensor)
    ea_off = tl.load(index_table + _ROW_EA * num_tensors + tensor)
    easq_off = tl.load(index_table + _ROW_EASQ * num_tensors + tensor)
    beta1 = tl.load(hparam_table + _ROW_BETA1 * num_tensors + tensor)
    beta2 = tl.load(hparam_table + _ROW_BETA2 * num_tensors + tensor)
    step_size = tl.load(hparam_table + _ROW_STEP_SIZE * num_tensors + tensor)
    bc2_sqrt = tl.load(hparam_table + _ROW_BC2_SQRT * num_tensors + tensor)
    eps = tl.load(hparam_table + _ROW_EPS * num_tensors + tensor)
    wd_factor = tl.load(hparam_table + _ROW_WD_FACTOR * num_tensors + tensor)
    if P_ALIGNED:
        p_off = tl.multiple_of(p_off, _DIVISIBILITY // p_base.dtype.element_ty.itemsize)
    if GRAD_ALIGNED:
        grad_off = tl.multiple_of(grad_off, _DIVISIBILITY // grad_base.dtype.element_ty.itemsize)
    if EA_ALIGNED:
        ea_off = tl.multiple_of(ea_off, _DIVISIBILITY // ea_base.dtype.element_ty.itemsize)
    if EASQ_ALIGNED:
        easq_off = tl.multiple_of(easq_off, _DIVISIBILITY // easq_base.dtype.element_ty.itemsize)

    for block in range(first_block, end_block):
        lane = tl.arange(0, QUARTER)
        offsets = block * BLOCK_SIZE + (lane[:, None] * 4 + tl.arange(0, 4)[None, :])
        mask = offsets < n_elements

        p = tl.load(p_base + p_off + offsets, mask=mask).to(tl.float32)
        grad_raw = tl.load(grad_base + grad_off + offsets, mask=mask)
        grad = grad_raw.to(tl.float32)
        if HAS_GRAD_SCALE:
            scale = tl.load(grad_scale_ptr).to(grad_raw.dtype).to(tl.float32)
            grad = (grad * scale).to(grad_raw.dtype).to(tl.float32)
        ea = tl.load(ea_base + ea_off + offsets, mask=mask).to(tl.float32)
        easq = tl.load(easq_base + easq_off + offsets, mask=mask).to(tl.float32)

        # Read here: hoisted, they change sm_100/sm_103's f32x2 pairing against the per-parameter kernel.
        one_minus_beta1 = tl.load(hparam_table + _ROW_ONE_MINUS_BETA1 * num_tensors + tensor)
        one_minus_beta2 = tl.load(hparam_table + _ROW_ONE_MINUS_BETA2 * num_tensors + tensor)
        ea = tl.fma(one_minus_beta1, grad, beta1 * ea)
        easq = tl.fma(one_minus_beta2 * grad, grad, beta2 * easq)

        # exp_avg is a signed ~zero-mean EMA, so nearest rounding is already unbiased.
        tl.store(ea_base + ea_off + offsets, ea.to(tl.bfloat16), mask=mask)

        r0, r1, r2, r3 = tl.randint4x(seed, block * QUARTER + lane)
        bits = tl.reshape(tl.join(tl.join(r0, r1), tl.join(r2, r3)), (QUARTER, 4)).to(tl.uint32, bitcast=True)
        easq_noise = (bits >> 16).to(tl.int32)
        rand_noise = (bits & 0xFFFF).to(tl.int32)

        # Near the bf16 underflow floor nearest rounding biases this accumulator, and the step, by tens of percent.
        tl.store(easq_base + easq_off + offsets, sr_round_to_bf16(easq, easq_noise), mask=mask)

        # The weight update reads the un-rounded second moment.
        p = p * wd_factor
        denom = tl.math.sqrt(easq) / bc2_sqrt + eps
        p = p - step_size * ea / denom
        tl.store(p_base + p_off + offsets, sr_round_to_bf16(p, rand_noise), mask=mask)


@triton.jit(do_not_specialize=["num_tensors"])
def _adam_bf16_sr_prescale_kernel(
    p_base,
    grad_base,
    ea_base,
    easq_base,
    index_table,
    hparam_table,
    num_tensors,
    grad_scale_ptr,
    skip_ptr,
    HAS_GRAD_SCALE: tl.constexpr,
    HAS_SKIP: tl.constexpr,
    NUMEL_DIVISIBLE: tl.constexpr,
    P_ALIGNED: tl.constexpr,
    GRAD_ALIGNED: tl.constexpr,
    EA_ALIGNED: tl.constexpr,
    EASQ_ALIGNED: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Sibling fused AdamWBF16 kernel with per-tensor ``_ROW_PRE_SCALE`` (deferred EP expert divide) and hoisted
    ``one_minus_beta1``/``one_minus_beta2``/``grad_scale`` loads, matching ``grad.mul_(pre_scale)`` followed by
    ``grad.mul_(clip_scale)`` bit for bit."""
    QUARTER: tl.constexpr = BLOCK_SIZE // 4
    tensor, n_elements, first_block, end_block = _program_blocks(
        index_table, num_tensors, NUMEL_DIVISIBLE, TABLE_SIZE, BLOCKS_PER_PROGRAM, BLOCK_SIZE
    )
    if HAS_SKIP:
        end_block = tl.where(tl.load(skip_ptr), first_block, end_block)
    seed = tl.load(index_table + _ROW_SEED * num_tensors + tensor)
    p_off = tl.load(index_table + _ROW_P * num_tensors + tensor)
    grad_off = tl.load(index_table + _ROW_GRAD * num_tensors + tensor)
    ea_off = tl.load(index_table + _ROW_EA * num_tensors + tensor)
    easq_off = tl.load(index_table + _ROW_EASQ * num_tensors + tensor)
    beta1 = tl.load(hparam_table + _ROW_BETA1 * num_tensors + tensor)
    beta2 = tl.load(hparam_table + _ROW_BETA2 * num_tensors + tensor)
    step_size = tl.load(hparam_table + _ROW_STEP_SIZE * num_tensors + tensor)
    bc2_sqrt = tl.load(hparam_table + _ROW_BC2_SQRT * num_tensors + tensor)
    eps = tl.load(hparam_table + _ROW_EPS * num_tensors + tensor)
    wd_factor = tl.load(hparam_table + _ROW_WD_FACTOR * num_tensors + tensor)
    one_minus_beta1 = tl.load(hparam_table + _ROW_ONE_MINUS_BETA1 * num_tensors + tensor)
    one_minus_beta2 = tl.load(hparam_table + _ROW_ONE_MINUS_BETA2 * num_tensors + tensor)
    pre_scale = tl.load(hparam_table + _ROW_PRE_SCALE * num_tensors + tensor)
    if HAS_GRAD_SCALE:
        scale = tl.load(grad_scale_ptr).to(grad_base.dtype.element_ty).to(tl.float32)
    if P_ALIGNED:
        p_off = tl.multiple_of(p_off, _DIVISIBILITY // p_base.dtype.element_ty.itemsize)
    if GRAD_ALIGNED:
        grad_off = tl.multiple_of(grad_off, _DIVISIBILITY // grad_base.dtype.element_ty.itemsize)
    if EA_ALIGNED:
        ea_off = tl.multiple_of(ea_off, _DIVISIBILITY // ea_base.dtype.element_ty.itemsize)
    if EASQ_ALIGNED:
        easq_off = tl.multiple_of(easq_off, _DIVISIBILITY // easq_base.dtype.element_ty.itemsize)

    for block in range(first_block, end_block):
        lane = tl.arange(0, QUARTER)
        offsets = block * BLOCK_SIZE + (lane[:, None] * 4 + tl.arange(0, 4)[None, :])
        mask = offsets < n_elements

        p = tl.load(p_base + p_off + offsets, mask=mask).to(tl.float32)
        grad_raw = tl.load(grad_base + grad_off + offsets, mask=mask)
        grad = (grad_raw.to(tl.float32) * pre_scale).to(grad_raw.dtype).to(tl.float32)
        if HAS_GRAD_SCALE:
            grad = (grad * scale).to(grad_raw.dtype).to(tl.float32)
        ea = tl.load(ea_base + ea_off + offsets, mask=mask).to(tl.float32)
        easq = tl.load(easq_base + easq_off + offsets, mask=mask).to(tl.float32)

        ea = tl.fma(one_minus_beta1, grad, beta1 * ea)
        easq = tl.fma(one_minus_beta2 * grad, grad, beta2 * easq)

        tl.store(ea_base + ea_off + offsets, ea.to(tl.bfloat16), mask=mask)

        r0, r1, r2, r3 = tl.randint4x(seed, block * QUARTER + lane)
        bits = tl.reshape(tl.join(tl.join(r0, r1), tl.join(r2, r3)), (QUARTER, 4)).to(tl.uint32, bitcast=True)
        easq_noise = (bits >> 16).to(tl.int32)
        rand_noise = (bits & 0xFFFF).to(tl.int32)

        tl.store(easq_base + easq_off + offsets, sr_round_to_bf16(easq, easq_noise), mask=mask)

        p = p * wd_factor
        denom = tl.math.sqrt(easq) / bc2_sqrt + eps
        p = p - step_size * ea / denom
        tl.store(p_base + p_off + offsets, sr_round_to_bf16(p, rand_noise), mask=mask)


class _FusedUpdate(NamedTuple):
    param: Tensor
    tensors: tuple[Tensor, Tensor, Tensor, Tensor]  # local p, grad, exp_avg, exp_avg_sq
    hparams: tuple[float, ...]  # _ROW_BETA1 .. _ROW_ONE_MINUS_BETA2[, _ROW_PRE_SCALE]
    seed: int
    divisible: tuple[bool, bool, bool, bool, bool]  # _divisibility(tensors)

    @property
    def group_key(self) -> tuple:
        """A launch specializes on each role's dtype and device and on the divisibility flags."""
        return (*((tensor.device, tensor.dtype) for tensor in self.tensors), self.divisible)


def _step_hparams(group: dict, step: int) -> tuple[float, float, float, float, float, float]:
    """In ``_ROW_BETA1 .. _ROW_WD_FACTOR`` order."""
    beta1, beta2 = group["betas"]
    lr = group["lr"]
    step_size = lr / (1.0 - beta1**step)
    bc2_sqrt = math.sqrt(1.0 - beta2**step)
    return beta1, beta2, step_size, bc2_sqrt, group["eps"], 1.0 - lr * group["weight_decay"]


def _flagged_fp32_operands(
    skip: Tensor, dtype: torch.dtype, beta1: float, beta2: float, wd_factor: float, eps: float
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """0-dim operands that let the skip flag ride the update's own ops: a -0.0 gradient, the moment decays, the weight
    decay factor and ``eps``. Unset, each holds its float's value, so the step writes the same bits. Set, the factors
    are one and ``eps`` is infinite: the moments keep their values and the weight update is a signed zero, which keeps
    every weight except a -0.0 one beside a negative (or -0.0) ``exp_avg``, which turns +0.0."""
    factors = tuple(
        torch.full((), value, dtype=dtype, device=skip.device).masked_fill_(skip, identity)
        for value, identity in ((beta1, 1.0), (beta2, 1.0), (wd_factor, 1.0), (eps, math.inf))
    )
    return torch.full((), -0.0, dtype=torch.float32, device=skip.device), *factors


def _divisibility(tensors: Sequence[Tensor]) -> tuple[bool, bool, bool, bool, bool]:
    """What Triton would mark divisible in a launch over ``tensors`` alone: the element count, each tensor's start."""
    divisor = _DIVISIBILITY.value
    return (tensors[0].numel() % divisor == 0, *(tensor.data_ptr() % divisor == 0 for tensor in tensors))


def _specialization(divisible: Iterable[tuple[bool, ...]]) -> dict[str, bool]:
    """The flags must agree, as flags other than a tensor's own compile other per-element code for it."""
    distinct = set(divisible)
    if len(distinct) != 1:
        raise ValueError(f"a fused AdamWBF16 launch takes one specialization, got {sorted(distinct)}")
    return dict(zip(_DIVISIBILITY_FLAGS, distinct.pop(), strict=True))


def _fused_update(
    p: Tensor,
    name: str,
    state: dict,
    group: dict,
    *,
    param_idx: int | None = None,
    hparams: tuple[float, ...] | None = None,
    pre_scale: float | None = None,
) -> _FusedUpdate:
    tensors = (to_local(p), to_local(p.grad), to_local(state["exp_avg"]), to_local(state["exp_avg_sq"]))
    step = state["step"]
    # The kernel derives both noise streams from the first seed.
    idx = sr_param_index(name) if param_idx is None else param_idx
    seed = sr_seed_pair(_SR_KEY, step, idx)[0]
    if hparams is None:
        beta1, beta2 = group["betas"]
        base = (*_step_hparams(group, step), 1.0 - beta1, 1.0 - beta2)
        hparams = (*base, pre_scale) if pre_scale is not None else base
    return _FusedUpdate(p, tensors, hparams, seed, _divisibility(tensors))


_CHUNK_TABLE_CACHE_CAP = 64


class _ChunkTableCacheEntry:
    __slots__ = ("numels", "num_programs", "grad_elem_size", "index_buf", "hparam_buf", "hparam_rows")

    def __init__(
        self,
        numels: tuple[int, ...],
        num_programs: int,
        grad_elem_size: int,
        index_buf: Tensor,
        hparam_buf: Tensor,
    ) -> None:
        self.numels = numels
        self.num_programs = num_programs
        self.grad_elem_size = grad_elem_size
        self.index_buf = index_buf
        self.hparam_buf = hparam_buf
        self.hparam_rows = hparam_buf.shape[0]


def _fill_hparams_buf(updates: Sequence[_FusedUpdate], hparam_buf: Tensor) -> None:
    h0 = updates[0].hparams
    hparam_rows = len(h0)
    n_u = len(updates)
    if all(update.hparams is h0 for update in updates) or all(update.hparams == h0 for update in updates):
        col = torch.frombuffer(array.array("f", h0), dtype=torch.float32).unsqueeze(1)
        hparam_buf.copy_(col)
    else:
        flat = array.array("f")
        for row_idx in range(hparam_rows):
            flat.extend(update.hparams[row_idx] for update in updates)
        hparam_buf.copy_(torch.frombuffer(flat, dtype=torch.float32).view(hparam_rows, n_u))


def _launch_tables(
    updates: Sequence[_FusedUpdate], *, blocks_per_program: int | None = None
) -> tuple[Tensor, Tensor, int]:
    """The int64 index table, the fp32 scalar table (rounded from Python floats as the launcher rounds a float
    argument) and the total program count. An empty update owns no program."""
    # One launch shares each role's dtype, so the first update's tensors give every role's base and element size.
    bases = [tensor.data_ptr() for tensor in updates[0].tensors]
    sizes = [tensor.element_size() for tensor in updates[0].tensors]
    bpp = _blocks_per_program() if blocks_per_program is None else blocks_per_program
    per_program = SR_BLOCK_SIZE * bpp
    n_u = len(updates)
    first_programs = array.array("q")
    numels = array.array("q")
    seeds = array.array("q")
    role_offs = [array.array("q") for _ in range(4)]
    num_programs = 0
    for update in updates:
        n = update.tensors[0].numel()
        first_programs.append(num_programs)
        numels.append(n)
        seeds.append(update.seed)
        for column, tensor, base, size in zip(role_offs, update.tensors, bases, sizes, strict=True):
            byte_offset = tensor.data_ptr() - base
            if tensor.numel() != n or not tensor.is_contiguous() or byte_offset % size:
                raise ValueError(
                    f"AdamWBF16 steps contiguous, element-aligned local shards: got a {tuple(tensor.shape)} "
                    f"tensor with strides {tensor.stride()} at byte offset {byte_offset} beside a "
                    f"{n}-element parameter"
                )
            column.append(byte_offset // size)
        num_programs += (n + per_program - 1) // per_program
    index = torch.empty((_INDEX_ROWS, n_u), dtype=torch.int64)
    index[_ROW_FIRST_PROGRAM.value].copy_(torch.frombuffer(first_programs, dtype=torch.int64))
    index[_ROW_NUMEL.value].copy_(torch.frombuffer(numels, dtype=torch.int64))
    index[_ROW_SEED.value].copy_(torch.frombuffer(seeds, dtype=torch.int64))
    for row_idx, col_arr in zip(_ROLE_ROWS, role_offs, strict=True):
        index[row_idx].copy_(torch.frombuffer(col_arr, dtype=torch.int64))
    hparam_rows = len(updates[0].hparams)
    hparams = torch.empty((hparam_rows, n_u), dtype=torch.float32)
    _fill_hparams_buf(updates, hparams)
    return index, hparams, num_programs


def _launch_tables_cached(
    updates: Sequence[_FusedUpdate],
    cache: dict[tuple, _ChunkTableCacheEntry],
    *,
    blocks_per_program: int | None = None,
) -> tuple[Tensor, Tensor, int]:
    """Build launch tables reusing cached static ``(first_program, numel, p, ea, easq)`` rows on pointer hits."""
    bpp = _blocks_per_program() if blocks_per_program is None else blocks_per_program
    t0 = updates[0].tensors
    grad_size = t0[1].element_size()
    p_ptrs: list[int] = []
    ea_ptrs: list[int] = []
    easq_ptrs: list[int] = []
    numels_list: list[int] = []
    for u in updates:
        ts = u.tensors
        p_t = ts[0]
        p_ptrs.append(p_t.data_ptr())
        ea_ptrs.append(ts[2].data_ptr())
        easq_ptrs.append(ts[3].data_ptr())
        numels_list.append(p_t.numel())
    numels_tuple = tuple(numels_list)
    cache_key = (
        tuple(p_ptrs),
        tuple(ea_ptrs),
        tuple(easq_ptrs),
        numels_tuple,
        t0[0].element_size(),
        grad_size,
        t0[2].element_size(),
        t0[3].element_size(),
        bpp,
    )
    entry = cache.get(cache_key)
    if entry is None:
        index, hparams, num_programs = _launch_tables(updates, blocks_per_program=bpp)
        if len(cache) >= _CHUNK_TABLE_CACHE_CAP:
            cache.clear()
        entry = _ChunkTableCacheEntry(numels_tuple, num_programs, grad_size, index, hparams)
        cache[cache_key] = entry
        return entry.index_buf, entry.hparam_buf, entry.num_programs

    grad_base = t0[1].data_ptr()
    seeds = array.array("q")
    grad_offs = array.array("q")
    seeds_append = seeds.append
    grad_offs_append = grad_offs.append
    for update, n in zip(updates, entry.numels, strict=True):
        grad = update.tensors[1]
        byte_offset = grad.data_ptr() - grad_base
        if grad.numel() != n or not grad.is_contiguous() or byte_offset % grad_size:
            raise ValueError(
                f"AdamWBF16 steps contiguous, element-aligned local shards: got a {tuple(grad.shape)} "
                f"tensor with strides {grad.stride()} at byte offset {byte_offset} beside a "
                f"{n}-element parameter"
            )
        grad_offs_append(byte_offset // grad_size)
        seeds_append(update.seed)
    entry.index_buf[_ROW_SEED.value].copy_(torch.frombuffer(seeds, dtype=torch.int64))
    entry.index_buf[_ROW_GRAD.value].copy_(torch.frombuffer(grad_offs, dtype=torch.int64))

    hparam_rows = len(updates[0].hparams)
    if hparam_rows != entry.hparam_rows:
        entry.hparam_buf = torch.empty((hparam_rows, len(updates)), dtype=torch.float32)
        entry.hparam_rows = hparam_rows
    _fill_hparams_buf(updates, entry.hparam_buf)
    return entry.index_buf, entry.hparam_buf, entry.num_programs


def _launch_fused(
    updates: Sequence[_FusedUpdate],
    index: Tensor,
    hparams: Tensor,
    num_programs: int,
    grad_scale: Tensor | None,
    skip: Tensor | None,
    table_size: int,
    *,
    blocks_per_program: int | None = None,
) -> None:
    if len(updates) > table_size or table_size & (table_size - 1):
        raise ValueError(
            f"a fused AdamWBF16 launch searches a power-of-two table no smaller than its tensors: got a table of "
            f"{table_size} for {len(updates)} tensors"
        )
    p, grad, exp_avg, exp_avg_sq = updates[0].tensors
    bpp = _blocks_per_program() if blocks_per_program is None else blocks_per_program
    maxnreg = _adam_max_registers()
    has_pre_scale = hparams.shape[0] > _ROW_PRE_SCALE.value
    launch_kwargs: dict[str, Any] = {
        "HAS_GRAD_SCALE": grad_scale is not None,
        "HAS_SKIP": skip is not None,
        "TABLE_SIZE": table_size,
        "BLOCKS_PER_PROGRAM": bpp,
        "BLOCK_SIZE": SR_BLOCK_SIZE,
        "num_warps": _ADAM_NUM_WARPS,
        **_specialization(update.divisible for update in updates),
    }
    if maxnreg > 0:
        launch_kwargs["maxnreg"] = maxnreg
    kernel = _adam_bf16_sr_prescale_kernel if has_pre_scale else _adam_bf16_sr_kernel
    kernel[(num_programs,)](
        p,
        grad,
        exp_avg,
        exp_avg_sq,
        index,
        hparams,
        len(updates),
        grad_scale if grad_scale is not None else grad,
        skip if skip is not None else grad,
        **launch_kwargs,
    )


_DEFAULT_LAUNCH_FUSED = _launch_fused


class _SteadyChunk:
    __slots__ = (
        "is_fsdp",
        "params",
        "states",
        "p_locals",
        "ea_origs",
        "easq_origs",
        "ea_locals",
        "easq_locals",
        "p_ptrs",
        "ea_ptrs",
        "easq_ptrs",
        "pidxs",
        "numels",
        "group_indices",
        "has_pre_scales",
        "uniform_group_idx",
        "uniform_pre_scale",
        "index_cpu",
        "hparam_buf",
        "num_programs",
        "table_size",
        "grad_size",
        "grad_dtype",
        "device",
        "has_pre_scale",
        "grad_aligned_expected",
        "spec_kwargs",
    )

    def __init__(
        self,
        *,
        is_fsdp: bool,
        params: tuple[Tensor, ...],
        states: tuple[dict, ...],
        p_locals: tuple[Tensor, ...],
        ea_origs: tuple[Tensor, ...],
        easq_origs: tuple[Tensor, ...],
        ea_locals: tuple[Tensor, ...],
        easq_locals: tuple[Tensor, ...],
        p_ptrs: tuple[int, ...],
        ea_ptrs: tuple[int, ...],
        easq_ptrs: tuple[int, ...],
        pidxs: tuple[int, ...],
        numels: tuple[int, ...],
        group_indices: tuple[int, ...],
        has_pre_scales: tuple[bool, ...],
        uniform_group_idx: int,
        uniform_pre_scale: bool,
        index_cpu: Tensor,
        hparam_buf: Tensor,
        num_programs: int,
        table_size: int,
        grad_size: int,
        grad_dtype: torch.dtype,
        device: torch.device,
        has_pre_scale: bool,
        grad_aligned_expected: bool,
        spec_kwargs: dict[str, bool],
    ) -> None:
        self.is_fsdp = is_fsdp
        self.params = params
        self.states = states
        self.p_locals = p_locals
        self.ea_origs = ea_origs
        self.easq_origs = easq_origs
        self.ea_locals = ea_locals
        self.easq_locals = easq_locals
        self.p_ptrs = p_ptrs
        self.ea_ptrs = ea_ptrs
        self.easq_ptrs = easq_ptrs
        self.pidxs = pidxs
        self.numels = numels
        self.group_indices = group_indices
        self.has_pre_scales = has_pre_scales
        self.uniform_group_idx = uniform_group_idx
        self.uniform_pre_scale = uniform_pre_scale
        self.index_cpu = index_cpu
        self.hparam_buf = hparam_buf
        self.num_programs = num_programs
        self.table_size = table_size
        self.grad_size = grad_size
        self.grad_dtype = grad_dtype
        self.device = device
        self.has_pre_scale = has_pre_scale
        self.grad_aligned_expected = grad_aligned_expected
        self.spec_kwargs = spec_kwargs


class _SteadyStepPlan:
    __slots__ = (
        "split_fsdp",
        "has_pre_scale",
        "pre_scale_ids",
        "bpp",
        "div_val",
        "group_sizes",
        "fsdp_chunks",
        "non_fsdp_chunks",
        "all_chunks",
        "fp32_records",
        "fused_params",
    )

    def __init__(
        self,
        *,
        split_fsdp: bool,
        has_pre_scale: bool,
        pre_scale_ids: frozenset[int] | None,
        bpp: int,
        div_val: int,
        group_sizes: tuple[int, ...],
        fsdp_chunks: tuple[_SteadyChunk, ...],
        non_fsdp_chunks: tuple[_SteadyChunk, ...],
        fp32_records: tuple[tuple[Tensor, dict, int, bool], ...],
        fused_params: list[Tensor],
    ) -> None:
        self.split_fsdp = split_fsdp
        self.has_pre_scale = has_pre_scale
        self.pre_scale_ids = pre_scale_ids
        self.bpp = bpp
        self.div_val = div_val
        self.group_sizes = group_sizes
        self.fsdp_chunks = fsdp_chunks
        self.non_fsdp_chunks = non_fsdp_chunks
        self.all_chunks = fsdp_chunks + non_fsdp_chunks
        self.fp32_records = fp32_records
        self.fused_params = fused_params


class _PinnedSlot:
    __slots__ = ("buf", "event", "used")

    def __init__(self, buf: Tensor) -> None:
        self.buf = buf
        self.event = torch.cuda.Event()
        self.used = False


_PINNED_POOL_CAP = 64
_PINNED_POOL_LOCK = threading.Lock()
_PINNED_POOL: dict[tuple[int | None, torch.dtype], list[_PinnedSlot]] = defaultdict(list)


def _stage_to_device(cpu_tensor: Tensor, device: torch.device) -> Tensor:
    """Copy a small host table tensor to ``device`` asynchronously using a stream-safe pinned staging ring."""
    if device.type != "cuda":
        return cpu_tensor.pin_memory().to(device, non_blocking=True).clone()
    numel = cpu_tensor.numel()
    min_cap = (_ROW_PRE_SCALE.value + 1) * _MAX_TENSORS_PER_LAUNCH
    if numel > min_cap:
        return cpu_tensor.pin_memory().to(device, non_blocking=True)
    key = (device.index, cpu_tensor.dtype)
    slot: _PinnedSlot | None = None
    with _PINNED_POOL_LOCK:
        pool = _PINNED_POOL[key]
        for i, candidate in enumerate(pool):
            if not candidate.used or candidate.event.query():
                slot = pool.pop(i)
                break
        if slot is None:
            if len(pool) < _PINNED_POOL_CAP:
                slot = _PinnedSlot(torch.empty(min_cap, dtype=cpu_tensor.dtype, pin_memory=True))
            else:
                slot = pool.pop(0)
    if slot.used and not slot.event.query():
        slot.event.synchronize()
    staging = slot.buf[:numel].view(cpu_tensor.shape)
    staging.copy_(cpu_tensor)
    gpu_tensor = staging.to(device, non_blocking=True)
    slot.event.record(torch.cuda.current_stream(device))
    slot.used = True
    with _PINNED_POOL_LOCK:
        _PINNED_POOL[key].append(slot)
    return gpu_tensor


@functools.cache
def _tensors_per_launch(device: torch.device) -> int:
    if torch.cuda.get_device_capability(device) in _MULTI_TENSOR_LAUNCH_CAPABILITIES:
        return _MAX_TENSORS_PER_LAUNCH
    return 1


def _fused_adam_bf16_step(updates: Sequence[_FusedUpdate], grad_scale: Tensor | None, skip: Tensor | None) -> None:
    """Step non-empty ``updates``, at most :func:`_tensors_per_launch` sharing a group key, in one kernel launch."""
    index, hparams, num_programs = _launch_tables(updates)
    device = updates[0].tensors[0].device
    # A pageable copy would synchronize the stream at the step's head.
    index = _stage_to_device(index, device)
    hparams = _stage_to_device(hparams, device)
    _launch_fused(updates, index, hparams, num_programs, grad_scale, skip, _tensors_per_launch(device))


def _scaled_grad(grad: Tensor, grad_scale: Tensor | None, pre_scale: float | None = None) -> Tensor:
    if pre_scale is not None:
        grad = grad * pre_scale
    return grad if grad_scale is None else grad * grad_scale


def _eager_adam_bf16_step(
    p: Tensor,
    grad: Tensor,
    exp_avg: Tensor,
    exp_avg_sq: Tensor,
    step_size: float,
    bc2_sqrt: float,
    eps: float,
    wd_factor: float,
    beta1: float,
    beta2: float,
    sr_seeds: tuple[int, int],
    grad_scale: Tensor | None = None,
    skip: Tensor | None = None,
    pre_scale: float | None = None,
):
    """Eager Adam step for one bf16 parameter, seeding its two SR writes with ``sr_seeds``."""
    easq_seed, weight_seed = sr_seeds
    p_data = to_local(p).detach()
    grad_fp32 = _scaled_grad(to_local(grad), grad_scale, pre_scale).float()
    exp_avg = to_local(exp_avg)
    exp_avg_sq = to_local(exp_avg_sq)

    # In fp32, as in the kernel, since in-place bf16 ops would lose small gradients.
    ea_fp32 = exp_avg.float()
    ea_fp32.mul_(beta1).add_(grad_fp32, alpha=1.0 - beta1)
    write_unless_skipped(exp_avg, ea_fp32.bfloat16(), skip)

    easq_fp32 = exp_avg_sq.float()
    easq_fp32.mul_(beta2).addcmul_(grad_fp32, grad_fp32, value=1.0 - beta2)

    # sqrt() stays out of place, as the SR store below reads the un-rounded second moment.
    p_fp32 = p_data.float() * wd_factor
    denom = easq_fp32.sqrt().div_(bc2_sqrt).add_(eps)
    p_fp32.addcdiv_(ea_fp32, denom, value=-step_size)
    del denom

    write_unless_skipped(exp_avg_sq, stochastic_round_to_bf16(easq_fp32, seed=easq_seed), skip)
    write_unless_skipped(p_data, stochastic_round_to_bf16(p_fp32, seed=weight_seed), skip)
    # A DTensor's copy_ bumps only the local shard's counter, not the wrapper's cached_fake_quant reads.
    torch.autograd.graph.increment_version(p)


class AdamWBF16(DeviceStepSkipMixin, torch.optim.Optimizer):
    """bf16 params take the fused Triton step (eager with ``use_triton=False`` or off CUDA), many per launch on
    sm_90/100/103 and one elsewhere; fp32 params (``fp32_router`` / ``fp32_experts``) take plain AdamW."""

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        use_triton: bool = True,
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta1: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta2: {betas[1]}")

        super().__init__(params, {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay})
        require_param_names(self.param_groups, type(self).__name__)
        self._use_triton = use_triton
        self._grad_scale: Tensor | None = None
        self._param_grad_scales: tuple[set[int], float] | None = None
        self._sr_idx_cache: dict[str, int] = {}
        self._chunk_table_cache: dict[tuple, _ChunkTableCacheEntry] = {}
        self._post_fsdp_step_hook: Callable[[], None] | None = None
        self._fast_param_meta: dict[int, tuple] = {}
        self._steady_plan: _SteadyStepPlan | None = None

    def set_post_fsdp_step_hook(self, hook: Callable[[], None] | None) -> None:
        """Register a hook fired immediately after all FSDP2 DTensor AdamW chunks launch and before non-FSDP
        (e.g. EP expert) chunks launch so next-step FSDP2 ``AllGather`` overlaps the remaining AdamW compute."""
        self._post_fsdp_step_hook = hook

    def defer_grad_scale(self, scale: Tensor) -> None:
        """Multiply every gradient by ``scale`` (a device fp32 scalar) once, inside the next :meth:`step`. Each is
        scaled exactly as ``grad.mul_(scale)`` would, product rounded to its dtype, so the step matches clip-then-step
        bit for bit and bf16 rounding absorbs the coefficient's last-bit run-to-run noise as the in-place clip does."""
        self._grad_scale = scale.detach().to(dtype=torch.float32).reshape(())

    def defer_param_grad_scale(self, param_ids: set[int] | frozenset[int], scale: float) -> None:
        """Multiply gradients of parameters whose ``id(p)`` is in ``param_ids`` by ``scale`` once, inside the next
        :meth:`step`, before any global clip ``grad_scale``. Each product rounds to the gradient's dtype so it matches
        an in-place ``param.grad.mul_(scale)`` bit for bit."""
        self._param_grad_scales = (set(param_ids), float(scale)) if param_ids else None

    def clear_deferred_param_grad_scale(self) -> None:
        """Discard any pending per-parameter gradient pre-scale."""
        self._param_grad_scales = None

    def zero_grad(self, set_to_none: bool = True) -> None:
        # A scale deferred for gradients that are being discarded must not reach the next step's.
        self._grad_scale = None
        self._param_grad_scales = None
        super().zero_grad(set_to_none=set_to_none)

    def _try_steady_step(
        self,
        plan: _SteadyStepPlan,
        grad_scale: Tensor | None,
        pre_scale_ids: set[int] | None,
        pre_scale_val: float,
        skip: Tensor | None,
        post_fsdp_hook: Callable[[], None] | None,
        split_fsdp: bool,
    ) -> bool:
        if _launch_fused is not _DEFAULT_LAUNCH_FUSED:
            return False
        if not (True):
            return False
        if plan.split_fsdp != split_fsdp:
            return False
        groups = self.param_groups
        if len(groups) != len(plan.group_sizes):
            return False
        for g, sz in zip(groups, plan.group_sizes, strict=True):
            if len(g["params"]) != sz:
                return False
        if plan.has_pre_scale != (pre_scale_ids is not None):
            return False
        if plan.pre_scale_ids is not None and pre_scale_ids != plan.pre_scale_ids:
            return False
        bpp = _blocks_per_program()
        if plan.bpp != bpp:
            return False
        div_val = plan.div_val

        # Pass 1: validate all pointers, grads, and contiguity BEFORE mutating any state["step"].
        chunk_grads: list[tuple[Tensor, array.array]] = []
        for chunk in plan.all_chunks:
            grad_offs = array.array("q")
            grad_offs_append = grad_offs.append
            grad_size = chunk.grad_size
            grad_dtype = chunk.grad_dtype
            grad_aligned_expected = chunk.grad_aligned_expected
            g0_loc: Tensor | None = None
            g0_ptr = 0
            for (
                p,
                st,
                p_loc,
                p_ptr,
                ea_o,
                ea_loc,
                ea_ptr,
                easq_o,
                easq_loc,
                easq_ptr,
                n_el,
            ) in zip(
                chunk.params,
                chunk.states,
                chunk.p_locals,
                chunk.p_ptrs,
                chunk.ea_origs,
                chunk.ea_locals,
                chunk.ea_ptrs,
                chunk.easq_origs,
                chunk.easq_locals,
                chunk.easq_ptrs,
                chunk.numels,
                strict=True,
            ):
                grad = p.grad
                if grad is None:
                    return False
                if (
                    p_loc.data_ptr() != p_ptr
                    or st.get("exp_avg") is not ea_o
                    or st.get("exp_avg_sq") is not easq_o
                    or ea_loc.data_ptr() != ea_ptr
                    or easq_loc.data_ptr() != easq_ptr
                ):
                    return False
                g_loc = grad if type(grad) is torch.Tensor else to_local(grad)
                if g_loc.dtype != grad_dtype or g_loc.numel() != n_el or not g_loc.is_contiguous():
                    return False
                g_ptr = g_loc.data_ptr()
                if (g_ptr % div_val == 0) != grad_aligned_expected:
                    return False
                if g0_loc is None:
                    g0_loc = g_loc
                    g0_ptr = g_ptr
                    grad_offs_append(0)
                else:
                    byte_off = g_ptr - g0_ptr
                    if byte_off % grad_size:
                        return False
                    grad_offs_append(byte_off // grad_size)
            assert g0_loc is not None
            chunk_grads.append((g0_loc, grad_offs))
        for p_fp, st_fp, _gi_fp, _hps_fp in plan.fp32_records:
            if p_fp.grad is None or "exp_avg" not in st_fp or "exp_avg_sq" not in st_fp:
                return False

        # Pass 2: validated — increment step counts, update dynamic table rows, and launch FSDP chunks first.
        step_mix_cache: dict[int, int] = {}
        group_base_hp_cache: dict[tuple[int, int], tuple[float, ...]] = {}
        group_full_hp_cache: dict[tuple[int, int, bool], tuple[float, ...]] = {}
        group_one_minus = [(1.0 - g["betas"][0], 1.0 - g["betas"][1]) for g in groups]
        maxnreg = _adam_max_registers()
        has_grad_scale = grad_scale is not None
        has_skip = skip is not None

        def _get_hp(gi: int, step_n: int, has_ps: bool, chunk_has_ps: bool) -> tuple[float, ...]:
            bk = (gi, step_n)
            base_hp = group_base_hp_cache.get(bk)
            if base_hp is None:
                om1, om2 = group_one_minus[gi]
                base_hp = (*_step_hparams(groups[gi], step_n), om1, om2)
                group_base_hp_cache[bk] = base_hp
            if not chunk_has_ps:
                return base_hp
            fk = (gi, step_n, has_ps)
            hp = group_full_hp_cache.get(fk)
            if hp is None:
                hp = (*base_hp, pre_scale_val if has_ps else 1.0)
                group_full_hp_cache[fk] = hp
            return hp

        def _stage_and_launch(chunk: _SteadyChunk, g0_loc: Tensor, grad_offs: array.array) -> None:
            seeds = array.array("q")
            seeds_append = seeds.append
            steps_list: list[int] = []
            step0 = -1
            uniform_steps = True
            for st, pidx in zip(chunk.states, chunk.pidxs, strict=True):
                step_n = st["step"] + 1
                st["step"] = step_n
                if step0 == -1:
                    step0 = step_n
                elif step_n != step0:
                    uniform_steps = False
                steps_list.append(step_n)
                step_mix = step_mix_cache.get(step_n)
                if step_mix is None:
                    step_mix = _splitmix64(_SR_KEY ^ step_n)
                    step_mix_cache[step_n] = step_mix
                seeds_append(_splitmix64(step_mix ^ pidx) & _SR_SEED_MASK)

            chunk.index_cpu[_ROW_SEED.value].copy_(torch.frombuffer(seeds, dtype=torch.int64))
            chunk.index_cpu[_ROW_GRAD.value].copy_(torch.frombuffer(grad_offs, dtype=torch.int64))

            if uniform_steps and chunk.uniform_group_idx >= 0:
                hp0 = _get_hp(chunk.uniform_group_idx, step0, chunk.uniform_pre_scale, chunk.has_pre_scale)
                col = torch.frombuffer(array.array("f", hp0), dtype=torch.float32).unsqueeze(1)
                chunk.hparam_buf.copy_(col)
            else:
                hps = [
                    _get_hp(gi, sn, hps_flag, chunk.has_pre_scale)
                    for gi, sn, hps_flag in zip(chunk.group_indices, steps_list, chunk.has_pre_scales, strict=True)
                ]
                hp0 = hps[0]
                if all(h is hp0 for h in hps):
                    col = torch.frombuffer(array.array("f", hp0), dtype=torch.float32).unsqueeze(1)
                    chunk.hparam_buf.copy_(col)
                else:
                    hparam_rows = len(hp0)
                    flat = array.array("f")
                    for row_idx in range(hparam_rows):
                        flat.extend(h[row_idx] for h in hps)
                    chunk.hparam_buf.copy_(torch.frombuffer(flat, dtype=torch.float32).view(hparam_rows, len(hps)))

            index_dev = _stage_to_device(chunk.index_cpu, chunk.device)
            hparams_dev = _stage_to_device(chunk.hparam_buf, chunk.device)
            launch_kwargs: dict[str, Any] = {
                "HAS_GRAD_SCALE": has_grad_scale,
                "HAS_SKIP": has_skip,
                "TABLE_SIZE": chunk.table_size,
                "BLOCKS_PER_PROGRAM": bpp,
                "BLOCK_SIZE": SR_BLOCK_SIZE,
                "num_warps": _ADAM_NUM_WARPS,
                **chunk.spec_kwargs,
            }
            if maxnreg > 0:
                launch_kwargs["maxnreg"] = maxnreg
            kernel = _adam_bf16_sr_prescale_kernel if chunk.has_pre_scale else _adam_bf16_sr_kernel
            kernel[(chunk.num_programs,)](
                chunk.p_locals[0],
                g0_loc,
                chunk.ea_locals[0],
                chunk.easq_locals[0],
                index_dev,
                hparams_dev,
                len(chunk.params),
                grad_scale if has_grad_scale else g0_loc,
                skip if has_skip else g0_loc,
                **launch_kwargs,
            )

        n_fsdp = len(plan.fsdp_chunks)
        for i in range(n_fsdp):
            _stage_and_launch(plan.fsdp_chunks[i], chunk_grads[i][0], chunk_grads[i][1])
        if plan.fp32_records:
            flagged_by_group: dict[tuple[int, torch.dtype], tuple[Tensor, ...]] = {}
            for p_fp, st_fp, gi_fp, hps_fp in plan.fp32_records:
                st_fp["step"] += 1
                group = groups[gi_fp]
                beta1, beta2, step_size, bc2_sqrt, eps, wd_factor = _step_hparams(group, st_fp["step"])
                p_data = to_local(p_fp).detach()
                exp_avg = to_local(st_fp["exp_avg"])
                exp_avg_sq = to_local(st_fp["exp_avg_sq"])
                p_pre_scale = pre_scale_val if hps_fp else None
                grad_fp32 = _scaled_grad(to_local(p_fp.grad), grad_scale, p_pre_scale).float()
                ea_decay, easq_decay, p_decay, denom_eps = beta1, beta2, wd_factor, eps
                if skip is not None:
                    fkey = (gi_fp, p_data.dtype)
                    if fkey not in flagged_by_group:
                        flagged_by_group[fkey] = _flagged_fp32_operands(
                            skip, p_data.dtype, beta1, beta2, wd_factor, eps
                        )
                    skipped_grad, ea_decay, easq_decay, p_decay, denom_eps = flagged_by_group[fkey]
                    grad_fp32 = torch.where(skip, skipped_grad, grad_fp32)
                exp_avg.mul_(ea_decay).add_(grad_fp32, alpha=1.0 - beta1)
                exp_avg_sq.mul_(easq_decay).addcmul_(grad_fp32, grad_fp32, value=1.0 - beta2)
                if group["weight_decay"] != 0.0:
                    p_data.mul_(p_decay)
                denom = (exp_avg_sq.sqrt() / bc2_sqrt).add_(denom_eps)
                p_data.addcdiv_(exp_avg, denom, value=-step_size)
        deferred_tail: list[Any] = []
        fsdp_done_evt: torch.cuda.Event | None = None
        flush_tail_fn = _noop_flush_prefetch_tail
        if split_fsdp and post_fsdp_hook is not None and n_fsdp > 0 and plan.non_fsdp_chunks:
            defer_ctx_fn, flush_tail_fn = _fsdp_prefetch_tail_helpers()
            fsdp_done_evt = _record_fsdp_done_event(plan.fsdp_chunks[0].device)
            with defer_ctx_fn() as deferred_tail:
                post_fsdp_hook()
        for j, chunk in enumerate(plan.non_fsdp_chunks):
            _stage_and_launch(chunk, chunk_grads[n_fsdp + j][0], chunk_grads[n_fsdp + j][1])
        if deferred_tail:
            flush_tail_fn(deferred_tail, ready_event=fsdp_done_evt)
        torch.autograd.graph.increment_version(plan.fused_params)
        return True

    def _build_steady_chunk(
        self,
        chunk: list[_FusedUpdate],
        index_cpu: Tensor,
        hparams_cpu: Tensor,
        num_programs: int,
        table_size: int,
        *,
        is_fsdp: bool,
        meta_by_pid: dict[int, tuple[dict, Tensor, Tensor, int, int, bool]],
    ) -> _SteadyChunk:
        params = tuple(u.param for u in chunk)
        metas = [meta_by_pid[id(u.param)] for u in chunk]
        states = tuple(m[0] for m in metas)
        ea_origs = tuple(m[1] for m in metas)
        easq_origs = tuple(m[2] for m in metas)
        pidxs = tuple(m[3] for m in metas)
        group_indices = tuple(m[4] for m in metas)
        has_pre_scales = tuple(m[5] for m in metas)
        p_locals = tuple(u.tensors[0] for u in chunk)
        ea_locals = tuple(u.tensors[2] for u in chunk)
        easq_locals = tuple(u.tensors[3] for u in chunk)
        p_ptrs = tuple(t.data_ptr() for t in p_locals)
        ea_ptrs = tuple(t.data_ptr() for t in ea_locals)
        easq_ptrs = tuple(t.data_ptr() for t in easq_locals)
        numels = tuple(t.numel() for t in p_locals)
        g0 = chunk[0].tensors[1]
        u_gi = group_indices[0] if all(gi == group_indices[0] for gi in group_indices) else -1
        u_ps = has_pre_scales[0] if (u_gi >= 0 and all(h == has_pre_scales[0] for h in has_pre_scales)) else False
        if u_gi >= 0 and not all(h == has_pre_scales[0] for h in has_pre_scales):
            u_gi = -1
        spec_kwargs = _specialization(u.divisible for u in chunk)
        return _SteadyChunk(
            is_fsdp=is_fsdp,
            params=params,
            states=states,
            p_locals=p_locals,
            ea_origs=ea_origs,
            easq_origs=easq_origs,
            ea_locals=ea_locals,
            easq_locals=easq_locals,
            p_ptrs=p_ptrs,
            ea_ptrs=ea_ptrs,
            easq_ptrs=easq_ptrs,
            pidxs=pidxs,
            numels=numels,
            group_indices=group_indices,
            has_pre_scales=has_pre_scales,
            uniform_group_idx=u_gi,
            uniform_pre_scale=u_ps,
            index_cpu=index_cpu.clone(),
            hparam_buf=torch.empty_like(hparams_cpu),
            num_programs=num_programs,
            table_size=table_size,
            grad_size=g0.element_size(),
            grad_dtype=g0.dtype,
            device=p_locals[0].device,
            has_pre_scale=hparams_cpu.shape[0] > _ROW_PRE_SCALE.value,
            grad_aligned_expected=bool(chunk[0].divisible[2]),
            spec_kwargs=spec_kwargs,
        )

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        grad_scale, self._grad_scale = self._grad_scale, None
        param_grad_scales, self._param_grad_scales = self._param_grad_scales, None
        pre_scale_ids, pre_scale_val = param_grad_scales if param_grad_scales is not None else (None, 1.0)
        skip = self._take_step_skip(self.param_groups)
        post_fsdp_hook = self._post_fsdp_step_hook
        split_fsdp = post_fsdp_hook is not None
        plan = self._steady_plan
        if plan is not None:
            if self._try_steady_step(plan, grad_scale, pre_scale_ids, pre_scale_val, skip, post_fsdp_hook, split_fsdp):
                return loss
            self._steady_plan = None

        # Collect all chunks first so every chunk's index/hparam table is built and staged before launching
        # kernels back-to-back with zero inter-chunk GPU bubbles.
        pending: dict[tuple, list[_FusedUpdate]] = defaultdict(list)
        ready_chunks: list[list[_FusedUpdate]] = []
        fsdp_ready_chunks: list[list[_FusedUpdate]] = []
        non_fsdp_ready_chunks: list[list[_FusedUpdate]] = []
        fused_params = []
        sr_idx_cache = self._sr_idx_cache
        fast_meta = self._fast_param_meta
        step_mix_cache: dict[int, int] = {}
        div_val = _DIVISIBILITY.value
        can_build_steady = (True) and _launch_fused is _DEFAULT_LAUNCH_FUSED
        steady_meta_by_pid: dict[int, tuple[dict, Tensor, Tensor, int, int, bool]] = {}
        steady_fp32_records: list[tuple[Tensor, dict, int, bool]] = []
        for group_idx, group in enumerate(self.param_groups):
            # They carry the group's hyperparameters, so they live per group (and dtype).
            flagged_operands: dict[torch.dtype, tuple[Tensor, ...]] = {}
            group_hparams_cache: dict[int, tuple[float, ...]] = {}
            group_prescale_hparams_cache: dict[tuple[int, bool], tuple[float, ...]] = {}
            beta1, beta2 = group["betas"]
            one_minus_b1, one_minus_b2 = 1.0 - beta1, 1.0 - beta2
            for p, name in zip(group["params"], group["param_names"], strict=True):
                # A param with no grad counts too, so replicas whose grad presence differs agree on its seed's step.
                state = self.state[p]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                state["step"] += 1
                grad = p.grad
                if grad is None:
                    can_build_steady = False
                    continue

                pid = id(p)
                has_pre_scale = pre_scale_ids is not None and pid in pre_scale_ids
                p_pre_scale = pre_scale_val if has_pre_scale else None

                if p.dtype == torch.bfloat16 and self._use_triton and p.is_cuda:
                    fused_params.append(p)
                    step_n = state["step"]
                    base_hp = group_hparams_cache.get(step_n)
                    if base_hp is None:
                        base_hp = (*_step_hparams(group, step_n), one_minus_b1, one_minus_b2)
                        group_hparams_cache[step_n] = base_hp
                    if pre_scale_ids is not None:
                        hp_key = (step_n, has_pre_scale)
                        hp = group_prescale_hparams_cache.get(hp_key)
                        if hp is None:
                            hp = (*base_hp, pre_scale_val if has_pre_scale else 1.0)
                            group_prescale_hparams_cache[hp_key] = hp
                    else:
                        hp = base_hp
                    ea = state["exp_avg"]
                    easq = state["exp_avg_sq"]
                    meta = fast_meta.get(pid)
                    if (
                        meta is not None
                        and meta[0] is p
                        and meta[1] is ea
                        and meta[2] is easq
                        and meta[3].data_ptr() == meta[6]
                    ):
                        p_local = meta[3]
                        ea_local = meta[4]
                        easq_local = meta[5]
                        pidx = meta[9]
                        n_el = meta[10]
                        p_aligned = meta[11]
                        ea_aligned = meta[12]
                        easq_aligned = meta[13]
                        is_dtensor = meta[14]
                    else:
                        pidx = sr_idx_cache.get(name)
                        if pidx is None:
                            pidx = sr_param_index(name)
                            sr_idx_cache[name] = pidx
                        p_local = to_local(p)
                        ea_local = to_local(ea)
                        easq_local = to_local(easq)
                        p_ptr = p_local.data_ptr()
                        ea_ptr = ea_local.data_ptr()
                        easq_ptr = easq_local.data_ptr()
                        n_el = p_local.numel()
                        p_aligned = p_ptr % div_val == 0
                        ea_aligned = ea_ptr % div_val == 0
                        easq_aligned = easq_ptr % div_val == 0
                        is_dtensor = hasattr(p, "_local_tensor")
                        fast_meta[pid] = (
                            p,
                            ea,
                            easq,
                            p_local,
                            ea_local,
                            easq_local,
                            p_ptr,
                            ea_ptr,
                            easq_ptr,
                            pidx,
                            n_el,
                            p_aligned,
                            ea_aligned,
                            easq_aligned,
                            is_dtensor,
                        )
                    if not n_el:
                        can_build_steady = False
                        continue
                    if can_build_steady:
                        steady_meta_by_pid[pid] = (state, ea, easq, pidx, group_idx, has_pre_scale)
                    step_mix = step_mix_cache.get(step_n)
                    if step_mix is None:
                        step_mix = _splitmix64(_SR_KEY ^ step_n)
                        step_mix_cache[step_n] = step_mix
                    seed = _splitmix64(step_mix ^ pidx) & _SR_SEED_MASK
                    g_local = grad if type(grad) is torch.Tensor else to_local(grad)
                    tensors = (p_local, g_local, ea_local, easq_local)
                    div = (
                        n_el % div_val == 0,
                        p_aligned,
                        g_local.data_ptr() % div_val == 0,
                        ea_aligned,
                        easq_aligned,
                    )
                    update = _FusedUpdate(p, tensors, hp, seed, div)
                    bucket_key = (is_dtensor, update.group_key) if split_fsdp else update.group_key
                    launch = pending[bucket_key]
                    launch.append(update)
                    if len(launch) == _tensors_per_launch(p_local.device):
                        if split_fsdp:
                            (fsdp_ready_chunks if is_dtensor else non_fsdp_ready_chunks).append(list(launch))
                        else:
                            ready_chunks.append(list(launch))
                        launch.clear()
                    continue
                beta1, beta2, step_size, bc2_sqrt, eps, wd_factor = _step_hparams(group, state["step"])
                if p.dtype == torch.bfloat16:
                    can_build_steady = False
                    _eager_adam_bf16_step(
                        p,
                        p.grad,
                        state["exp_avg"],
                        state["exp_avg_sq"],
                        step_size,
                        bc2_sqrt,
                        eps,
                        wd_factor,
                        beta1,
                        beta2,
                        sr_seed_pair(_SR_KEY, state["step"], sr_param_index(name)),
                        grad_scale,
                        skip,
                        pre_scale=p_pre_scale,
                    )
                    continue
                if can_build_steady:
                    steady_fp32_records.append((p, state, group_idx, has_pre_scale))

                # _foreach_* cannot mix FSDP2 DTensor params with plain tensors. All four tensors share one sharding,
                # so the pointwise update on local shards writes through.
                p_data = to_local(p).detach()
                exp_avg = to_local(state["exp_avg"])
                exp_avg_sq = to_local(state["exp_avg_sq"])
                grad_fp32 = _scaled_grad(to_local(p.grad), grad_scale, p_pre_scale).float()
                ea_decay, easq_decay, p_decay, denom_eps = beta1, beta2, wd_factor, eps
                if skip is not None:
                    if p_data.dtype not in flagged_operands:
                        flagged_operands[p_data.dtype] = _flagged_fp32_operands(
                            skip, p_data.dtype, beta1, beta2, wd_factor, eps
                        )
                    skipped_grad, ea_decay, easq_decay, p_decay, denom_eps = flagged_operands[p_data.dtype]
                    # A select, as a non-finite gradient survives multiplication by zero.
                    grad_fp32 = torch.where(skip, skipped_grad, grad_fp32)
                exp_avg.mul_(ea_decay).add_(grad_fp32, alpha=1.0 - beta1)
                exp_avg_sq.mul_(easq_decay).addcmul_(grad_fp32, grad_fp32, value=1.0 - beta2)
                if group["weight_decay"] != 0.0:
                    p_data.mul_(p_decay)
                denom = (exp_avg_sq.sqrt() / bc2_sqrt).add_(denom_eps)
                p_data.addcdiv_(exp_avg, denom, value=-step_size)

        if split_fsdp:
            for (chunk_is_dtensor, _gkey), launch in pending.items():
                if launch:
                    (fsdp_ready_chunks if chunk_is_dtensor else non_fsdp_ready_chunks).append(launch)
            if fsdp_ready_chunks or non_fsdp_ready_chunks:
                bpp = _blocks_per_program()

                def _stage_chunks(
                    chunks: list[list[_FusedUpdate]],
                ) -> list[tuple[list[_FusedUpdate], Tensor, Tensor, Tensor, Tensor, int, int]]:
                    out: list[tuple[list[_FusedUpdate], Tensor, Tensor, Tensor, Tensor, int, int]] = []
                    for chunk in chunks:
                        index_cpu, hparams_cpu, num_programs = _launch_tables_cached(
                            chunk, self._chunk_table_cache, blocks_per_program=bpp
                        )
                        device = chunk[0].tensors[0].device
                        index_dev = _stage_to_device(index_cpu, device)
                        hparams_dev = _stage_to_device(hparams_cpu, device)
                        out.append(
                            (
                                chunk,
                                index_cpu,
                                hparams_cpu,
                                index_dev,
                                hparams_dev,
                                num_programs,
                                _tensors_per_launch(device),
                            )
                        )
                    return out

                fsdp_staged = _stage_chunks(fsdp_ready_chunks)
                non_fsdp_staged = _stage_chunks(non_fsdp_ready_chunks)
                for chunk, _, _, index_dev, hparams_dev, num_programs, table_size in fsdp_staged:
                    _launch_fused(chunk, index_dev, hparams_dev, num_programs, grad_scale, skip, table_size)
                deferred_tail: list[Any] = []
                fsdp_done_evt: torch.cuda.Event | None = None
                flush_tail_fn = _noop_flush_prefetch_tail
                if fsdp_staged and non_fsdp_staged:
                    defer_ctx_fn, flush_tail_fn = _fsdp_prefetch_tail_helpers()
                    fsdp_done_evt = _record_fsdp_done_event(fsdp_staged[0][0][0].tensors[0].device)
                    with defer_ctx_fn() as deferred_tail:
                        post_fsdp_hook()
                for chunk, _, _, index_dev, hparams_dev, num_programs, table_size in non_fsdp_staged:
                    _launch_fused(chunk, index_dev, hparams_dev, num_programs, grad_scale, skip, table_size)
                if deferred_tail:
                    flush_tail_fn(deferred_tail, ready_event=fsdp_done_evt)
                if can_build_steady and fused_params:
                    fsdp_steady = tuple(
                        self._build_steady_chunk(
                            chunk,
                            index_cpu,
                            hparams_cpu,
                            num_programs,
                            table_size,
                            is_fsdp=True,
                            meta_by_pid=steady_meta_by_pid,
                        )
                        for chunk, index_cpu, hparams_cpu, _, _, num_programs, table_size in fsdp_staged
                    )
                    non_fsdp_steady = tuple(
                        self._build_steady_chunk(
                            chunk,
                            index_cpu,
                            hparams_cpu,
                            num_programs,
                            table_size,
                            is_fsdp=False,
                            meta_by_pid=steady_meta_by_pid,
                        )
                        for chunk, index_cpu, hparams_cpu, _, _, num_programs, table_size in non_fsdp_staged
                    )
                    self._steady_plan = _SteadyStepPlan(
                        split_fsdp=True,
                        has_pre_scale=pre_scale_ids is not None,
                        pre_scale_ids=frozenset(pre_scale_ids) if pre_scale_ids is not None else None,
                        bpp=bpp,
                        div_val=div_val,
                        group_sizes=tuple(len(g["params"]) for g in self.param_groups),
                        fsdp_chunks=fsdp_steady,
                        non_fsdp_chunks=non_fsdp_steady,
                        fp32_records=tuple(steady_fp32_records),
                        fused_params=list(fused_params),
                    )
        else:
            for launch in pending.values():
                if launch:
                    ready_chunks.append(launch)
            if ready_chunks:
                bpp = _blocks_per_program()
                staged: list[tuple[list[_FusedUpdate], Tensor, Tensor, Tensor, Tensor, int, int]] = []
                for chunk in ready_chunks:
                    index_cpu, hparams_cpu, num_programs = _launch_tables_cached(
                        chunk, self._chunk_table_cache, blocks_per_program=bpp
                    )
                    device = chunk[0].tensors[0].device
                    index_dev = _stage_to_device(index_cpu, device)
                    hparams_dev = _stage_to_device(hparams_cpu, device)
                    staged.append(
                        (
                            chunk,
                            index_cpu,
                            hparams_cpu,
                            index_dev,
                            hparams_dev,
                            num_programs,
                            _tensors_per_launch(device),
                        )
                    )
                for chunk, _, _, index_dev, hparams_dev, num_programs, table_size in staged:
                    _launch_fused(chunk, index_dev, hparams_dev, num_programs, grad_scale, skip, table_size)
                if can_build_steady and fused_params:
                    steady_chunks = tuple(
                        self._build_steady_chunk(
                            chunk,
                            index_cpu,
                            hparams_cpu,
                            num_programs,
                            table_size,
                            is_fsdp=False,
                            meta_by_pid=steady_meta_by_pid,
                        )
                        for chunk, index_cpu, hparams_cpu, _, _, num_programs, table_size in staged
                    )
                    self._steady_plan = _SteadyStepPlan(
                        split_fsdp=False,
                        has_pre_scale=pre_scale_ids is not None,
                        pre_scale_ids=frozenset(pre_scale_ids) if pre_scale_ids is not None else None,
                        bpp=bpp,
                        div_val=div_val,
                        group_sizes=tuple(len(g["params"]) for g in self.param_groups),
                        fsdp_chunks=(),
                        non_fsdp_chunks=steady_chunks,
                        fp32_records=tuple(steady_fp32_records),
                        fused_params=list(fused_params),
                    )
        if fused_params:
            torch.autograd.graph.increment_version(fused_params)
        return loss


def adamw_bf16_optimizer_from_args(model: torch.nn.Module, args: Any, decay_parameters: Sequence[str]):
    # Two groups even when one is empty, as the count defines the index space of a saved state dict.
    grouped = decay_groups(model.named_parameters(), decay_parameters, args.weight_decay, keep_empty=True)
    optimizer = AdamWBF16(
        grouped,
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        eps=args.adam_epsilon,
        weight_decay=args.weight_decay,
    )
    if is_global_main_process():
        bf16_params = [p for g in grouped for p in g["params"] if p.dtype == torch.bfloat16]
        bf16_count = sum(p.numel() for p in bf16_params)
        fp32_count = sum(p.numel() for g in grouped for p in g["params"] if p.dtype == torch.float32)
        launch_device = next((p.device for p in bf16_params if p.is_cuda), None)
        bf16_step = (
            "eager step"
            if launch_device is None
            else f"fused Triton step, up to {_tensors_per_launch(launch_device)} per launch"
        )
        logger.info(
            f"✓ AdamWBF16 optimizer: {bf16_count / 1e6:.1f}M bf16 params (SR, {bf16_step}), "
            f"{fp32_count / 1e6:.1f}M fp32 params (standard)"
        )
    return optimizer
