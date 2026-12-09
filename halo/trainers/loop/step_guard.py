"""Non-finite optimizer steps are never applied, since one NaN or inf reaches every weight. The verdict comes off the
all-reduced global gradient norm, so every rank reaches the same one. Non-finite weights or too long a streak raise
everywhere."""

import functools
import gc
import logging
import math
import types
import weakref

import torch
import torch.distributed as dist
from accelerate.optimizer import AcceleratedOptimizer

from halo.configs.script_arguments import DEFAULT_MAX_CONSECUTIVE_NONFINITE_STEPS
from halo.distributed.fsdp import _get_world_gloo_group, reshard_fsdp2_modules
from halo.env import env_flag
from halo.log import KEY_PREVIEW_COUNT
from halo.optimizers.step_skip import DeviceStepSkipMixin
from halo.runtime.consensus import reject_across_ranks
from halo.runtime.dtensor import materialize_dtensor, to_local
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)


def _stepped_optimizer(optimizer):
    """The optimizer inside accelerate's ``AcceleratedOptimizer``, which steps it."""
    return getattr(optimizer, "optimizer", optimizer)


class NonFiniteStepGuardMixin:
    _max_consecutive_nonfinite_steps = DEFAULT_MAX_CONSECUTIVE_NONFINITE_STEPS
    # The verdict on the step about to be taken: a host skip, or (step, device flag) for a toolkit optimizer.
    _skip_next_optimizer_step = False
    _device_skip: tuple[int, torch.Tensor] | None = None
    # (step, optimizer) of the step an optimizer took under a device flag the host has not read yet.
    _unread_verdict: tuple[int, DeviceStepSkipMixin] | None = None
    # That step's norm in host memory (pinned on CUDA), and the event its copy completes at.
    _verdict_norm: torch.Tensor | None = None
    _verdict_copied: torch.cuda.Event | None = None
    _verdict_tr_loss: torch.Tensor | None = None
    _verdict_tr_loss_step: int = -1
    _verdict_norm_val: float = math.nan
    _verdict_norm_step: int = -1
    _fast_log_tr_loss_override: tuple[torch.Tensor, float] | None = None
    _nonfinite_streak = 0
    _nonfinite_steps_skipped = 0
    # Skipped steps of the training run and of its logging window: transformers divides the run's and a window's
    # loss by every step, while only the applied ones add to it.
    _run_steps_skipped = 0
    _window_steps_skipped = 0
    # What the logged window's loss is multiplied by to divide it by its applied steps alone.
    _window_loss_scale = 1.0

    def _install_nonfinite_step_skip(self) -> None:
        """Installed once, over whatever ``step`` is then: a method bound to the optimizer, the shape the LR scheduler
        re-wraps (it reads ``step.__func__``), or the step of a scheduler built ahead of ``create_optimizer``, keeping
        its marker."""
        optimizer = _stepped_optimizer(self.optimizer)
        if getattr(optimizer, "_nonfinite_step_skip_installed", False):
            return
        current = optimizer.step
        trainer_ref = weakref.ref(self)

        def skips(opt) -> bool:
            trainer = trainer_ref()
            return trainer is not None and trainer._hand_over_verdict(opt)

        if isinstance(current, types.MethodType):
            stock_step = current.__func__

            def step(opt, *args, **kwargs):
                return None if skips(opt) else stock_step(opt, *args, **kwargs)

            optimizer.step = types.MethodType(step, optimizer)
        else:
            optimizer_ref = weakref.ref(optimizer)

            @functools.wraps(current)
            def step(*args, **kwargs):
                opt = optimizer_ref()
                if not skips(opt):
                    return current(*args, **kwargs)
                # The scheduler's wrapper, bypassed here, marks the step taken; unmarked, its next step warns.
                opt._opt_called = True
                return None

            optimizer.step = step
        optimizer._nonfinite_step_skip_installed = True

    def _hand_over_verdict(self, optimizer) -> bool:
        """True when the host skips the step. A non-finite step returns HF's loss accumulator to its pre-step value; a
        host skip also drops state the optimizer deferred (AdamWBF16's clip scale). The zero-LR step that materializes
        state always steps."""
        if getattr(self, "_materializing_optimizer_state", False):
            return False
        if self._device_skip is not None:
            (step, flag), self._device_skip = self._device_skip, None
            optimizer.skip_next_step_if(flag)
            torch.where(flag, self._tr_loss_before_step, self._tr_loss, out=self._tr_loss)
            self._unread_verdict = (step, optimizer)
            return False
        if not self._skip_next_optimizer_step:
            return False
        self._skip_next_optimizer_step = False
        optimizer.zero_grad(set_to_none=True)
        self._tr_loss.copy_(self._tr_loss_before_step)
        return True

    def _get_grad_norm(self, model, grad_norm=None):
        """HF's pre-step gradient norm, plus the verdict the step reads. A loss scaler on accelerate's wrapper (fp16)
        owns overflow steps, skipping them and lowering its scale, so no verdict is taken."""
        grad_norm = super()._get_grad_norm(model, grad_norm=grad_norm)
        self._settle_device_verdict()
        if isinstance(self.optimizer, AcceleratedOptimizer) and self.optimizer.scaler is not None:
            return grad_norm
        step = self.state.global_step + 1
        if isinstance(grad_norm, torch.Tensor) and isinstance(_stepped_optimizer(self.optimizer), DeviceStepSkipMixin):
            self._device_skip = (step, self._copy_norm_to_host(grad_norm))
        else:
            norm = float(materialize_dtensor(grad_norm)) if isinstance(grad_norm, torch.Tensor) else float(grad_norm)
            self._skip_next_optimizer_step = not self._record_verdict(step, norm)
        return grad_norm

    def _copy_norm_to_host(self, grad_norm: torch.Tensor) -> torch.Tensor:
        """Start the non-blocking copy of ``grad_norm`` to host memory; return the device flag of a non-finite one."""
        norm = materialize_dtensor(grad_norm).detach().float()
        # torch's clip returns a CPU zero on a step where no parameter holds a gradient: a mixed image run's text batch.
        if not norm.is_cuda:
            norm = norm.to(self._tr_loss.device)
        if self._verdict_norm is None:
            self._verdict_norm = torch.empty((), dtype=torch.float32, pin_memory=norm.is_cuda)
            self._verdict_copied = torch.cuda.Event() if norm.is_cuda else None
        self._verdict_norm.copy_(norm, non_blocking=True)
        if (
            env_flag("HALO_ASYNC_TR_LOSS_LOG", True)
            and hasattr(self, "_tr_loss")
            and isinstance(self._tr_loss, torch.Tensor)
            and self._tr_loss.ndim == 0
        ):
            if self._verdict_tr_loss is None:
                self._verdict_tr_loss = torch.empty((), dtype=torch.float32, pin_memory=norm.is_cuda)
            self._verdict_tr_loss.copy_(self._tr_loss.detach().float(), non_blocking=True)
        if env_flag("HALO_ASYNC_TR_LOSS_LOG", True):
            for attr in ("_loss_metrics", "_sign_metrics"):
                metric_dict = getattr(self, attr, None)
                if isinstance(metric_dict, dict):
                    train_metrics = metric_dict.get("train")
                    if train_metrics is not None and hasattr(train_metrics, "stage_to_pinned_cpu"):
                        train_metrics.stage_to_pinned_cpu()
        if self._verdict_copied is not None:
            self._verdict_copied.record(torch.cuda.current_stream(norm.device))
        return torch.isfinite(norm).logical_not_()

    def _settle_device_verdict(self) -> None:
        """COLLECTIVE on a non-finite norm. The optimizer rolls back its bookkeeping where the flag skipped the step,
        then the guard counts, warns or raises."""
        if self._unread_verdict is None:
            return
        (step, optimizer), self._unread_verdict = self._unread_verdict, None
        if self._verdict_copied is not None:
            self._verdict_copied.synchronize()
        norm = float(self._verdict_norm)
        self._verdict_norm_val = norm
        self._verdict_norm_step = step
        self._verdict_tr_loss_step = step if (math.isfinite(norm) and self._verdict_tr_loss is not None) else -1
        for attr in ("_loss_metrics", "_sign_metrics"):
            metric_dict = getattr(self, attr, None)
            if isinstance(metric_dict, dict):
                train_metrics = metric_dict.get("train")
                if train_metrics is not None and hasattr(train_metrics, "mark_staged_ready"):
                    train_metrics.mark_staged_ready()
        optimizer.settle_step(skipped=not math.isfinite(norm))
        self._record_verdict(step, norm)

    def _record_verdict(self, step: int, norm: float) -> bool:
        """COLLECTIVE on a non-finite ``norm``. Whether ``step`` may be applied; counts, warns or raises on one that
        may not."""
        if math.isfinite(norm):
            self._nonfinite_streak = 0
            return True
        self._raise_on_nonfinite_weights(step)
        self._nonfinite_streak += 1
        self._nonfinite_steps_skipped += 1
        self._run_steps_skipped += 1
        self._window_steps_skipped += 1
        limit = self._max_consecutive_nonfinite_steps
        if self._nonfinite_streak > limit:
            first = step - self._nonfinite_streak + 1
            raise RuntimeError(
                f"Optimizer steps {first}-{step}: {self._nonfinite_streak} consecutive steps had a non-finite "
                f"global gradient norm (last: {norm}), past max_consecutive_nonfinite_steps={limit}. None was "
                f"applied, so the weights are those after step {first - 1}. Gradients that stay non-finite point "
                f"at the model or the data, not at one batch: find the cause and resume from the last checkpoint."
            )
        if is_global_main_process():
            logger.warning(
                f"Optimizer step {step}: the global gradient norm is {norm}; the update is skipped (weights and "
                f"optimizer moments unchanged, the step's gradients discarded). Non-finite steps: "
                f"{self._nonfinite_streak} in a row (limit {limit}), {self._nonfinite_steps_skipped} since launch."
            )
        return False

    def _raise_on_nonfinite_weights(self, step: int) -> None:
        """COLLECTIVE. Raise on every rank when any rank holds a non-finite parameter; runs only on a non-finite
        step."""
        reshard_fsdp2_modules(self.model)
        named = [(name, to_local(param.detach())) for name, param in self.model.named_parameters()]
        finite = torch.stack([torch.isfinite(shard).all() for _, shard in named]).tolist() if named else []
        bad = [name for (name, _), ok in zip(named, finite, strict=True) if not ok]
        reason = None
        if bad:
            shown = ", ".join(bad[:KEY_PREVIEW_COUNT])
            more = f" and {len(bad) - KEY_PREVIEW_COUNT} more" if len(bad) > KEY_PREVIEW_COUNT else ""
            reason = (
                f"{len(bad)} parameter(s) already hold NaN/inf before the update: {shown}{more}. Skipping the "
                f"step cannot repair them, since they went bad before this step's gradients. Resume from the last "
                f"checkpoint."
            )
        reject_across_ranks(reason, f"The finite-weights check at optimizer step {step}")

    def _init_training_state(self, *args, **kwargs):
        """Settle a verdict an earlier run left when it raised, ahead of any optimizer-state load, and count skipped
        steps from zero, as transformers restarts its accumulators."""
        self._settle_device_verdict()
        self._run_steps_skipped = self._window_steps_skipped = 0
        return super()._init_training_state(*args, **kwargs)

    def get_batch_samples(self, epoch_iterator, *args, **kwargs):
        """Fetched ahead of the step's micro-batches, so the loss accumulator here is the value a skip restores. Every
        trainer's train loop draws its window here, so the fetches are timed for the data-wait metric through
        ``TokenMetricsMixin.time_batch_fetches``, which the host class must also carry."""
        prev = getattr(self, "_tr_loss_before_step", None)
        if (
            isinstance(prev, torch.Tensor)
            and prev.shape == self._tr_loss.shape
            and prev.dtype == self._tr_loss.dtype
            and prev.device == self._tr_loss.device
        ):
            prev.copy_(self._tr_loss)
        else:
            self._tr_loss_before_step = self._tr_loss.clone()
        return super().get_batch_samples(self.time_batch_fetches(epoch_iterator), *args, **kwargs)

    def _nested_gather(self, tensors, name=None):
        override = getattr(self, "_fast_log_tr_loss_override", None)
        if override is not None and tensors is override[0]:
            return torch.tensor([override[1]], dtype=torch.float32)
        return super()._nested_gather(tensors, name=name)

    def _maybe_log_save_evaluate(self, tr_loss, *args, **kwargs):
        """Settle the unread verdict first, so a log reports it and a checkpoint's optimizer state counts applied steps
        only. A window's loss is over its applied steps, NaN at none."""
        control = self.control
        if control.should_log or control.should_evaluate or control.should_save:
            self._settle_device_verdict()
        window = self.state.global_step - self._globalstep_last_logged
        applied = window - self._window_steps_skipped
        self._window_loss_scale = window / applied if applied else math.nan
        self._fast_log_tr_loss_override = None
        if (
            env_flag("HALO_ASYNC_TR_LOSS_LOG", True)
            and control.should_log
            and not control.should_evaluate
            and not control.should_save
            and getattr(self, "_pp_runner", None) is None
            and self._verdict_tr_loss is not None
            and self._verdict_tr_loss_step == int(self.state.global_step)
            and tr_loss is getattr(self, "_tr_loss", None)
            and isinstance(tr_loss, torch.Tensor)
            and tr_loss.ndim == 0
        ):
            local_val = float(self._verdict_tr_loss)
            if dist.is_initialized() and dist.get_world_size() > 1:
                use_gloo = (not tr_loss.is_cuda) or env_flag("HALO_GLOO_SCALAR_COLLECTIVES", False)
                gloo_pg = _get_world_gloo_group() if use_gloo else None
                if gloo_pg is not None:
                    t_cpu = torch.tensor([local_val], dtype=torch.float32)
                    dist.all_reduce(t_cpu, op=dist.ReduceOp.SUM, group=gloo_pg)
                    mean_val = float(t_cpu.item()) / dist.get_world_size()
                    self._fast_log_tr_loss_override = (tr_loss, mean_val)
                elif tr_loss.is_cuda:
                    pinned = getattr(self, "_fast_log_tr_loss_pinned", None)
                    dev_buf = getattr(self, "_fast_log_tr_loss_dev", None)
                    if pinned is None or dev_buf is None or dev_buf.device != tr_loss.device:
                        pinned = torch.empty((1,), dtype=torch.float32, pin_memory=True)
                        dev_buf = torch.empty((1,), dtype=torch.float32, device=tr_loss.device)
                        self._fast_log_tr_loss_pinned = pinned
                        self._fast_log_tr_loss_dev = dev_buf
                    pinned[0] = local_val
                    dev_buf.copy_(pinned, non_blocking=True)
                    dist.all_reduce(dev_buf, op=dist.ReduceOp.SUM)
                    mean_val = float(dev_buf.item()) / dist.get_world_size()
                    self._fast_log_tr_loss_override = (tr_loss, mean_val)
            else:
                self._fast_log_tr_loss_override = (tr_loss, local_val)
        patched_trainer_mod = None
        orig_nested_gather = None
        if self._fast_log_tr_loss_override is not None:
            if self._verdict_norm_step == int(self.state.global_step):
                if args and isinstance(args[0], torch.Tensor):
                    args = (float(self._verdict_norm_val), *args[1:])
                elif "grad_norm" in kwargs and isinstance(kwargs["grad_norm"], torch.Tensor):
                    kwargs = dict(kwargs)
                    kwargs["grad_norm"] = float(self._verdict_norm_val)
            try:
                import transformers.trainer as _hf_trainer  # noqa: PLC0415
            except Exception:
                _hf_trainer = None
            if _hf_trainer is not None and hasattr(_hf_trainer, "nested_gather"):
                orig_nested_gather = _hf_trainer.nested_gather
                _target_loss, _mean_val = self._fast_log_tr_loss_override

                def _fast_nested_gather(tensors, *ng_args, **ng_kwargs):
                    if tensors is _target_loss:
                        return torch.tensor([_mean_val], dtype=torch.float32)
                    return orig_nested_gather(tensors, *ng_args, **ng_kwargs)

                _hf_trainer.nested_gather = _fast_nested_gather
                patched_trainer_mod = _hf_trainer
        try:
            super()._maybe_log_save_evaluate(tr_loss, *args, **kwargs)
        finally:
            if patched_trainer_mod is not None and orig_nested_gather is not None:
                patched_trainer_mod.nested_gather = orig_nested_gather
            self._fast_log_tr_loss_override = None
            self._verdict_tr_loss_step = -1
            self._verdict_norm_step = -1
        self._window_loss_scale = 1.0
        if self._globalstep_last_logged == self.state.global_step:
            self._window_steps_skipped = 0

    def log(self, logs: dict[str, float], start_time: float | None = None):
        if "loss" in logs:
            logs["loss"] *= self._window_loss_scale
            if self._nonfinite_steps_skipped:
                logs["nonfinite_steps_skipped"] = self._nonfinite_steps_skipped
        super().log(logs, start_time)

    def _finalize_training(self, *args, **kwargs):
        """Read the last step's verdict, so a final non-finite step is reported; ``train_loss`` is over applied steps,
        NaN at none."""
        if getattr(self, "_gc_paused_for_training", False):
            gc.enable()
            self._gc_paused_for_training = False
        self._settle_device_verdict()
        if self._run_steps_skipped:
            steps = self.state.global_step - self._initial_global_step
            applied = steps - self._run_steps_skipped
            scale = steps / applied if applied else math.nan
            self._tr_loss.mul_(scale)
            self._total_loss_scalar *= scale
        return super()._finalize_training(*args, **kwargs)
