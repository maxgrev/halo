"""DeepEP buffer sizing: wire tables and alignments, transport ceilings, the per-forward capacity."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.distributed as dist

from halo.distributed.expert_parallel.deepep.settings import EP_CAPACITY_DEDUP
from halo.env import env_flag, env_non_negative_int

# DeepEP V1 (legacy) drives its CUDA-IPC buffer over at most this many NVLink peers; its NVSHMEM
# internode path is not wired up here, hence ``num_rdma_bytes=0``.
DEEPEP_V1_MAX_NVL_PEERS = 8
# Dispatch-group widths V1 ships a tuned ``Config`` for (its ``config_map`` keys);
# ``Buffer.get_dispatch_config`` asserts on any other width at the first dispatch.
DEEPEP_V1_CONFIG_RANKS = frozenset({2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 144, 160})
# DeepEP V2 sizes its per-rank arena in whole blocks of this many tokens.
EP_CAPACITY_ALIGN = 256
# The V2 combine kernel's TMA path requires a wire hidden width that is a multiple of this.
DEEPEP_HIDDEN_ALIGN = 256
# Cross-node (Gin) dispatch above this many tokens/rank wedges instead of erroring; 0 disables.
# Boundary and fault signatures: agent-docs/infrastructure/deepep.md#expert-parallelism-over-aws-efa.
GIN_MAX_TOKENS_PER_RANK = env_non_negative_int("HALO_DEEPEP_GIN_MAX_TOKENS_PER_RANK", 8192)
# A build or grow sizes the elastic arena to this multiple of the capacity needed, so a slowly rising high-water
# mark does not rebuild it mid-step. A constant, not a knob: the size feeds a collective every rank must agree on.
ARENA_HEADROOM = 1.5


class CapacityScope:
    """The capacity the first MoE layer of a forward all-reduced per EP group, reused by later layers. Every MoE layer
    sees the same tokens/rank and the generation advances once per forward on every rank, so a miss and its all-reduce
    land on all ranks of a group together."""

    def __init__(self):
        self.generation = 0
        # Hooked forwards entered and not yet left, and whether one of them has ended inside another still open:
        # the outermost opens a scope, and so does each one that follows another inside it.
        self.open_forwards = 0
        self.nested_forward_ended = False
        # id(group) -> (group, generation, top_k, capacity). The group is held because its id is the
        # key, which the allocator could otherwise recycle onto a rebuilt group.
        self._entries: dict[int, tuple[object, int, int, int]] = {}
        # id(group) -> (group, target_generation, top_k, local_tokens, work, buf, host_buf, done_evt) for async MAX.
        self._pending: dict[
            int,
            tuple[object, int, int, int, object, torch.Tensor, torch.Tensor | None, object | None],
        ] = {}
        self._scalar_bufs: dict[tuple[str, int | None], torch.Tensor] = {}
        self._cap_streams: dict[int, torch.cuda.Stream] = {}
        self._pinned_host_bufs: dict[int, torch.Tensor] = {}
        self._done_events: dict[int, torch.cuda.Event] = {}

    def _get_scalar_buf(self, device: torch.device) -> torch.Tensor:
        key = (device.type, device.index)
        buf = self._scalar_bufs.get(key)
        if buf is None:
            buf = torch.empty((1,), device=device, dtype=torch.int64)
            self._scalar_bufs[key] = buf
        return buf

    def _get_cuda_async_resources(
        self, device: torch.device
    ) -> tuple[torch.cuda.Stream, torch.Tensor, torch.cuda.Event]:
        idx = device.index if device.index is not None else torch.cuda.current_device()
        stream = self._cap_streams.get(idx)
        if stream is None:
            stream = torch.cuda.Stream(device=idx)
            self._cap_streams[idx] = stream
        host_buf = self._pinned_host_bufs.get(idx)
        if host_buf is None:
            host_buf = torch.empty((1,), dtype=torch.int64, pin_memory=True)
            self._pinned_host_bufs[idx] = host_buf
        evt = self._done_events.get(idx)
        if evt is None:
            evt = torch.cuda.Event()
            self._done_events[idx] = evt
        return stream, host_buf, evt

    def bump(self) -> None:
        self.generation += 1

    def prefetch_async(
        self,
        group,
        group_id: int,
        top_k: int,
        local_tokens: int,
        device: torch.device,
        *,
        generation: int | None = None,
    ) -> bool:
        """Launch a non-blocking ``MAX`` all-reduce for ``local_tokens`` on a dedicated side stream with pinned D2H
        readback so ``lookup()`` never synchronizes the main compute stream."""
        if not (EP_CAPACITY_DEDUP and env_flag("HALO_EP_ASYNC_CAPACITY_PREFETCH", True)):
            return False
        if group is None or top_k <= 0 or local_tokens <= 0 or not dist.is_initialized():
            return False
        if dist.get_world_size(group) <= 1:
            return False
        target_gen = self.generation if generation is None else int(generation)
        prev = self._pending.pop(group_id, None)
        if prev is not None:
            if prev[7] is not None:
                prev[7].synchronize()
            elif prev[4] is not None:
                prev[4].wait()
        buf = self._get_scalar_buf(device)
        if device.type == "cuda" and torch.cuda.is_available():
            cap_stream, host_buf, done_evt = self._get_cuda_async_resources(device)
            with torch.cuda.stream(cap_stream):
                buf.fill_(int(local_tokens))
                work = dist.all_reduce(buf, op=dist.ReduceOp.MAX, group=group, async_op=True)
                if work is not None:
                    work.wait()
                host_buf.copy_(buf, non_blocking=True)
                done_evt.record(cap_stream)
            self._pending[group_id] = (group, target_gen, int(top_k), int(local_tokens), None, buf, host_buf, done_evt)
            return True
        buf.fill_(int(local_tokens))
        work = dist.all_reduce(buf, op=dist.ReduceOp.MAX, group=group, async_op=True)
        self._pending[group_id] = (group, target_gen, int(top_k), int(local_tokens), work, buf, None, None)
        return True

    def lookup(self, group_id: int, top_k: int, *, expected_local_tokens: int | None = None) -> int | None:
        entry = self._entries.get(group_id)
        if entry is not None and entry[1] == self.generation and entry[2] == top_k:
            return entry[3]
        pending = self._pending.get(group_id)
        if pending is not None and pending[1] == self.generation and pending[2] == top_k:
            group, _gen, _tk, prefetched_local, work, buf, host_buf, done_evt = self._pending.pop(group_id)
            if done_evt is not None and host_buf is not None:
                done_evt.synchronize()
                val = int(host_buf[0].item())
            else:
                if work is not None:
                    work.wait()
                val = int(buf.item())
            if expected_local_tokens is None or prefetched_local == expected_local_tokens:
                needed = ep_dispatch_capacity(val)
                self._entries[group_id] = (group, self.generation, top_k, needed)
                return needed
        return None

    def store(self, group, group_id: int, top_k: int, capacity: int) -> None:
        self._entries[group_id] = (group, self.generation, top_k, capacity)

    def clear(self) -> None:
        """Drop every entry and the groups they hold (EP teardown)."""
        for pending in self._pending.values():
            if pending[7] is not None:
                pending[7].synchronize()
            elif pending[4] is not None:
                pending[4].wait()
        self._pending.clear()
        self._entries.clear()
        self._scalar_bufs.clear()
        self._cap_streams.clear()
        self._pinned_host_bufs.clear()
        self._done_events.clear()


capacity_scope = CapacityScope()


def layers_need_capacity_allreduce(ep_layers: Sequence[object]) -> bool:
    """Return ``True`` when at least one active EP layer's backend needs the per-forward capacity MAX all-reduce.

    DeepEP V2 (``_ElasticBackend``) sizes its grow-only arena from the group-wide max token count, so it returns
    ``True``. DeepEP V1 (``_LegacyBackend``) uses a fixed token-count-independent CUDA-IPC pipeline and declares
    ``needs_capacity_allreduce = False``. Backends without the attribute default to ``True`` for safety.
    """
    return any(
        getattr(getattr(getattr(layer, "dispatcher", None), "backend", None), "needs_capacity_allreduce", True)
        for layer in ep_layers
    )


def ep_dispatch_capacity(tokens_per_rank: int) -> int:
    """Round up to :data:`EP_CAPACITY_ALIGN`, so similar-sized batches reuse one buffer instead of rebuilding it every
    few tokens of growth."""
    return ((tokens_per_rank + EP_CAPACITY_ALIGN - 1) // EP_CAPACITY_ALIGN) * EP_CAPACITY_ALIGN


def padded_wire_hidden(hidden_dim: int) -> int:
    return ((hidden_dim + DEEPEP_HIDDEN_ALIGN - 1) // DEEPEP_HIDDEN_ALIGN) * DEEPEP_HIDDEN_ALIGN


def bump_forward_generation() -> None:
    """Open a new per-forward capacity scope; call once per backbone forward, on every rank. A caller that enters the
    backbone directly (TRL's chunked log-prob path peels ``base_model`` off the wrapper) calls it itself."""
    capacity_scope.bump()


def _enter_hooked_forward(*_hook_args) -> None:
    if not capacity_scope.open_forwards or capacity_scope.nested_forward_ended:
        capacity_scope.bump()
        capacity_scope.nested_forward_ended = False
    capacity_scope.open_forwards += 1


def _leave_hooked_forward(*_hook_args) -> None:
    # Floored: torch runs this hook for a forward whose earlier pre-hook raised before the entering one ran.
    capacity_scope.open_forwards = max(capacity_scope.open_forwards - 1, 0)
    capacity_scope.nested_forward_ended = capacity_scope.open_forwards > 0


def register_forward_generation_hook(model: torch.nn.Module) -> None:
    """Open a capacity scope at each ``model`` forward, except the first one entered inside another hooked forward,
    which shares that one's: a wrapper and the model it wraps can both be hooked, whether the wrapper calls the model
    as a module or through ``.forward()``, which runs no hook. The hooks are module-level functions, which a
    deepcopied model shares with the original. Idempotence is read off these hooks, since PEFT forwards a marker
    attribute to the wrapped model."""
    if not EP_CAPACITY_DEDUP or _enter_hooked_forward in model._forward_pre_hooks.values():
        return
    model.register_forward_pre_hook(_enter_hooked_forward)
    model.register_forward_hook(_leave_hooked_forward, always_call=True)


def reject_legacy_backend_topology(dispatch_size: int, *, is_cross_node: bool, gpus_per_node: int, scope: str) -> None:
    """Raise for a dispatch topology a V1 (``legacy``) buffer cannot drive. The gate is the dispatch group, which
    expert TP makes narrower than the EP group."""
    if is_cross_node:
        raise ValueError(
            f"ep_buffer_backend='legacy' cannot drive a CROSS-NODE EP group ({scope}): the V1 buffer "
            f"is built with num_rdma_bytes=0 and its NVSHMEM internode path is not wired up. Use the "
            f"default 'elastic' backend, or keep the EP group node-local."
        )
    if dispatch_size > DEEPEP_V1_MAX_NVL_PEERS or dispatch_size > gpus_per_node:
        raise ValueError(
            f"ep_buffer_backend='legacy' cannot drive a {dispatch_size}-rank dispatch group ({scope}): "
            f"the V1 buffer is intranode CUDA-IPC over at most {DEEPEP_V1_MAX_NVL_PEERS} NVLink peers "
            f"within one OS node ({gpus_per_node} GPUs here). Use the default 'elastic' backend."
        )
    if dispatch_size not in DEEPEP_V1_CONFIG_RANKS:
        usable = sorted(w for w in DEEPEP_V1_CONFIG_RANKS if w <= min(DEEPEP_V1_MAX_NVL_PEERS, gpus_per_node))
        raise ValueError(
            f"ep_buffer_backend='legacy' has no tuned Config for a {dispatch_size}-rank dispatch "
            f"group; DeepEP V1 asserts on anything outside its shipped tables at the first dispatch. "
            f"Usable widths here: {usable}. Or use the default 'elastic' backend."
        )


def max_dispatch_capacity(*, spans_domains: bool) -> int | None:
    """The most tokens/rank one dispatch may carry: the proxy-Gin ceiling on a group spanning NVLink domains, ``None``
    (no ceiling) within one domain or with the ceiling disabled."""
    return GIN_MAX_TOKENS_PER_RANK if spans_domains and GIN_MAX_TOKENS_PER_RANK else None


def aligned_dispatch_ceiling(*, spans_domains: bool) -> int | None:
    """:func:`max_dispatch_capacity` rounded down to :data:`EP_CAPACITY_ALIGN`, the largest capacity an arena or a
    token budget can take; ``None`` where there is no ceiling."""
    limit = max_dispatch_capacity(spans_domains=spans_domains)
    return None if limit is None else limit // EP_CAPACITY_ALIGN * EP_CAPACITY_ALIGN


def arena_capacity(needed: int, *, spans_domains: bool) -> int:
    """The tokens/rank to build or grow an elastic arena to: ``needed`` times :data:`ARENA_HEADROOM` rounded up to
    :data:`EP_CAPACITY_ALIGN`, held to :func:`aligned_dispatch_ceiling` where there is one and never below ``needed``.
    A function of group-uniform inputs, so every rank of the group builds the same size."""
    ceiling = aligned_dispatch_ceiling(spans_domains=spans_domains)
    headroom = ep_dispatch_capacity(math.ceil(needed * ARENA_HEADROOM))
    return max(needed, headroom if ceiling is None else min(headroom, ceiling))


def reject_oversized_dispatch(capacity: int, *, spans_domains: bool) -> None:
    """Raise on a group spanning NVLink domains past the proxy-Gin ceiling."""
    limit = max_dispatch_capacity(spans_domains=spans_domains)
    if limit is None or capacity <= limit:
        return
    raise ValueError(
        f"Cross-node DeepEP GIN dispatch: num_max_tokens_per_rank={capacity} exceeds the validated "
        f"EFA proxy-GIN ceiling ({GIN_MAX_TOKENS_PER_RANK}). A larger dispatch wedges in transit "
        f"instead of erroring — the receive counts never arrive ('Dispatch CPU wait ... received "
        f"count 0', or Xid 109 CTX SWITCH TIMEOUT cascading into Xid 43). Reduce the tokens in one "
        f"MoE forward (per_device_train_batch_size, max_length), or prefer node-local EP "
        f"(ep_scope=node) with DP across nodes — cross-node dispatch is also latency-bound and "
        f"several times slower. HALO_DEEPEP_GIN_MAX_TOKENS_PER_RANK overrides (0 disables) after "
        f"validating a larger dispatch end-to-end on your fabric."
    )
