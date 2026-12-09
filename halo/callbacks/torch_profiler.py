"""Schedule-based :mod:`torch.profiler` capture for the HF Trainer loop, writing per-rank artifacts over a bounded
window. Only global rank 0 profiles unless ``ranks`` says more."""

from __future__ import annotations

import json
import logging
import os
import time

import torch
from torch.profiler import ProfilerActivity, profile, schedule
from transformers import TrainerCallback

from halo.diagnostics.profiling import (
    build_profiler,
    dump_memory_snapshot,
    export_profiler_artifacts,
    should_profile_this_rank,
    start_memory_history,
    stop_memory_history,
)
from halo.env import torch_trace_dir
from halo.runtime.ranks import rank_tag

logger = logging.getLogger(__name__)


class TorchProfilerCallback(TrainerCallback):
    """``torch.profiler.profile`` over a step schedule. ``ranks`` is ``"0"``, ``"all"`` or a list like ``"0,8"``.
    ``with_stack`` is what flame graphs need, ``profile_memory`` the memory timeline; ``memory_snapshot`` also dumps
    CUDA allocation history over the window as a ``.pickle``."""

    def __init__(
        self,
        output_dir: str | None = None,
        *,
        wait: int = 5,
        warmup: int = 1,
        active: int = 3,
        repeat: int = 1,
        ranks: str | int | None = "0",
        record_shapes: bool = True,
        profile_memory: bool = True,
        with_stack: bool = True,
        export_memory_timeline: bool = True,
        memory_snapshot: bool = False,
        cpu_activity: bool = True,
        label: str = "trace",
    ) -> None:
        self.output_dir = output_dir or torch_trace_dir()
        self.wait = wait
        self.warmup = warmup
        self.active = active
        self.repeat = repeat
        # CPU op tracing is single-threaded and starves the GPUs on a large model; False = CUDA-only.
        self.cpu_activity = cpu_activity
        self.record_shapes = record_shapes
        self.profile_memory = profile_memory
        self.with_stack = with_stack
        self.export_memory_timeline = export_memory_timeline
        self.memory_snapshot = memory_snapshot
        self.label = label

        self._active_rank = should_profile_this_rank(ranks)
        self._prof = None
        self._step = 0
        self._cycle = 0
        self._mem_start = wait + warmup
        self._mem_stop = wait + warmup + active
        self._mem_recording = False
        self._mem_dumped = False

    def on_train_begin(self, args, state, control, **kwargs):
        if not self._active_rank:
            return

        self._prof = build_profiler(
            self.output_dir,
            cpu_activity=self.cpu_activity,
            record_shapes=self.record_shapes,
            profile_memory=self.profile_memory,
            with_stack=self.with_stack,
            schedule=schedule(wait=self.wait, warmup=self.warmup, active=self.active, repeat=self.repeat),
            on_trace_ready=self._on_trace_ready,
        )
        self._prof.__enter__()
        logger.info(
            "[profiler %s] torch.profiler active: wait=%d warmup=%d active=%d repeat=%d → %s",
            rank_tag(),
            self.wait,
            self.warmup,
            self.active,
            self.repeat,
            self.output_dir,
        )

    def on_step_end(self, args, state, control, **kwargs):
        if self._prof is None:
            return
        if self.memory_snapshot and not self._mem_dumped:
            if self._step == self._mem_start and not self._mem_recording:
                self._mem_recording = start_memory_history()
            elif self._step == self._mem_stop and self._mem_recording:
                self._dump_memory()

        self._prof.step()
        self._step += 1

    def on_train_end(self, args, state, control, **kwargs):
        if self._prof is None:
            return
        if self._mem_recording and not self._mem_dumped:
            self._dump_memory()
        try:
            self._prof.__exit__(None, None, None)
        finally:
            self._prof = None

    def _on_trace_ready(self, prof) -> None:
        """torch.profiler's hook at the end of each active window."""
        self._cycle += 1
        export_profiler_artifacts(
            prof,
            self.output_dir,
            label=f"{self.label}-cycle{self._cycle}",
            with_stack=self.with_stack,
            profile_memory=self.profile_memory,
            export_memory_timeline=self.export_memory_timeline,
        )

    def _dump_memory(self) -> None:
        path = os.path.join(self.output_dir, f"mem-{self.label}-{rank_tag()}.pickle")
        dump_memory_snapshot(path)
        stop_memory_history()
        self._mem_recording = False
        self._mem_dumped = True


def _parse_step_windows(spec: str) -> list[tuple[int, int]]:
    windows: list[tuple[int, int]] = []
    for raw in spec.split(","):
        tok = raw.strip()
        if not tok:
            continue
        if "-" in tok:
            lo_s, hi_s = tok.split("-", 1)
            lo, hi = int(lo_s.strip()), int(hi_s.strip())
        else:
            lo = hi = int(tok)
        if hi >= lo >= 0:
            windows.append((lo, hi))
    return sorted(windows)


class StepDiagAndWindowProfilerCallback(TrainerCallback):
    """Rank-0 per-step CUDA allocator diagnostic JSONL + multi-window lightweight ``torch.profiler`` capture.

    Zero overhead unless enabled via ``HALO_GRPO_DIAG_DIR``; captures ``with_stack=False, profile_memory=False,
    record_shapes=False`` Chrome traces so step timings remain uncorrupted for ``mahtan trace-audit``.
    """

    def __init__(self, output_dir: str, *, trace_steps: str = "20-22,50-52,59-61", ranks: str = "0") -> None:
        self.output_dir = output_dir
        self.windows = _parse_step_windows(trace_steps)
        self._active_rank = should_profile_this_rank(ranks)
        self._step = 0
        self._step_t0 = 0.0
        self._prof: profile | None = None
        self._prof_window: tuple[int, int] | None = None
        self._jsonl_path = os.path.join(output_dir, f"step_diag_{rank_tag()}.jsonl")

    def on_train_begin(self, args, state, control, **kwargs):
        if self._active_rank:
            os.makedirs(self.output_dir, exist_ok=True)

    def on_step_begin(self, args, state, control, **kwargs):
        if not self._active_rank:
            return
        self._step_t0 = time.perf_counter()
        if self._prof is None:
            for lo, hi in self.windows:
                if self._step == lo:
                    acts = [ProfilerActivity.CPU]
                    if torch.cuda.is_available():
                        acts.append(ProfilerActivity.CUDA)
                    self._prof = profile(
                        activities=acts,
                        record_shapes=False,
                        profile_memory=False,
                        with_stack=False,
                    )
                    self._prof.__enter__()
                    self._prof_window = (lo, hi)
                    break

    def on_step_end(self, args, state, control, **kwargs):
        if not self._active_rank:
            return
        step_idx = self._step
        self._step += 1
        dt_ms = (time.perf_counter() - self._step_t0) * 1000.0 if self._step_t0 else 0.0
        if self._prof is not None and self._prof_window is not None:
            lo, hi = self._prof_window
            self._prof.step()
            if step_idx >= hi:
                prof = self._prof
                self._prof = None
                self._prof_window = None
                try:
                    prof.__exit__(None, None, None)
                    out_path = os.path.join(self.output_dir, f"trace_steps_{lo}_{hi}-{rank_tag()}.json.gz")
                    prof.export_chrome_trace(out_path)
                    logger.info("[diag-prof %s] exported %s", rank_tag(), out_path)
                except Exception as exc:
                    logger.warning("[diag-prof %s] export failed: %s", rank_tag(), exc)

        rec: dict[str, object] = {"step": step_idx, "step_time_ms": round(dt_ms, 3)}
        if torch.cuda.is_available():
            st = torch.cuda.memory_stats()
            rec.update(
                {
                    "alloc_gib": round(torch.cuda.memory_allocated() / 2**30, 4),
                    "reserved_gib": round(torch.cuda.memory_reserved() / 2**30, 4),
                    "peak_alloc_gib": round(torch.cuda.max_memory_allocated() / 2**30, 4),
                    "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 4),
                    "num_alloc_retries": int(st.get("num_alloc_retries", 0)),
                    "num_ooms": int(st.get("num_ooms", 0)),
                    "segment_allocs": int(st.get("segment.all.allocated", 0)),
                    "segment_frees": int(st.get("segment.all.freed", 0)),
                }
            )
        try:
            from halo.distributed.expert_parallel.deepep.capacity import capacity_scope

            caps = [entry[3] for entry in capacity_scope._entries.values()]
            if caps:
                rec["max_per_rank_cap"] = max(caps)
        except Exception:
            pass
        try:
            from halo.distributed.expert_parallel.families.nemotron_h import _MEMOPT_HITS

            rec["memopt_hits"] = {
                k: int(_MEMOPT_HITS.get(k, 0))
                for k in ("moe_save_recv_x", "save_relu2_small", "async_dispatch_overlap")
            }
        except Exception:
            pass
        try:
            with open(self._jsonl_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
        except OSError as exc:
            logger.warning("[diag-prof %s] failed writing %s: %s", rank_tag(), self._jsonl_path, exc)

    def on_train_end(self, args, state, control, **kwargs):
        if self._prof is not None:
            prof = self._prof
            self._prof = None
            self._prof_window = None
            try:
                prof.__exit__(None, None, None)
            except Exception:
                pass
