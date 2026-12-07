#!/usr/bin/env python
"""CPU unit tests for auto-enabling ``loss_forward_importance_weights`` on Online GRPO when omitted and unblocked."""

from __future__ import annotations

import pytest

from halo.configs.grpo_online import OnlineGRPOScriptArguments
from halo.trainers.grpo.loss_forward_seam import LOSS_FORWARD_KNOB
from halo.trainers.grpo.online import DistributedOnlineGRPOTrainer
from scripts.training.grpo.online import _loss_forward_importance_weights_kwargs
from tests.common.length_deal import single_process_accelerator, tiny_llama
from tests.common.online_rounds import online_host

_VOCAB, _ROWS = 64, 8


def _online_host(*, requested=None, is_correction: bool = True, num_iterations: int = 1, balance_token_mass: bool = False):
    host = online_host(
        tiny_llama(_VOCAB, 0),
        slots=_ROWS,
        budget=40,
        accelerator=single_process_accelerator(),
        packed=False,
        loss_type="grpo",
    )
    host.beta = 0.0
    host.vllm_importance_sampling_correction = is_correction
    host.num_iterations = num_iterations
    host._balance_token_mass = balance_token_mass
    host._requests_loss_forward_weights = requested
    return host


def test_omitted_knob_auto_enables_when_unblocked(monkeypatch):
    monkeypatch.setenv("HALO_ONLINE_GRPO_AUTO_LOSS_FORWARD_WEIGHTS", "1")
    host = _online_host(requested=None)

    host._configure_loss_forward_weights()

    assert host._skips_logprob_pass is True
    assert host._loss_forward_metrics is not None


@pytest.mark.parametrize(
    "overrides",
    [
        {"vllm_importance_sampling_correction": False},
        {"num_iterations": 2},
        {"_balance_token_mass": True},
        {"misaligned": True},
    ],
    ids=["is_correction_off", "num_iterations_2", "balance_token_mass", "misaligned_accumulation"],
)
def test_omitted_knob_silently_stays_off_when_blocked(monkeypatch, overrides):
    monkeypatch.setenv("HALO_ONLINE_GRPO_AUTO_LOSS_FORWARD_WEIGHTS", "1")
    host = _online_host(requested=None)
    for key, value in overrides.items():
        if key == "misaligned":
            host.args.gradient_accumulation_steps = 6
            host.args.steps_per_generation = 4
        else:
            setattr(host, key, value)

    host._configure_loss_forward_weights()

    assert host._skips_logprob_pass is False
    assert host._loss_forward_metrics is None


def test_auto_enable_can_be_disabled_via_env_flag(monkeypatch):
    monkeypatch.setenv("HALO_ONLINE_GRPO_AUTO_LOSS_FORWARD_WEIGHTS", "0")
    host = _online_host(requested=None)

    host._configure_loss_forward_weights()

    assert host._skips_logprob_pass is False
    assert host._loss_forward_metrics is None


def test_explicit_false_opts_out_even_when_unblocked(monkeypatch):
    monkeypatch.setenv("HALO_ONLINE_GRPO_AUTO_LOSS_FORWARD_WEIGHTS", "1")
    host = _online_host(requested=False)

    host._configure_loss_forward_weights()

    assert host._skips_logprob_pass is False
    assert host._loss_forward_metrics is None


def test_explicit_true_still_refuses_when_blocked(monkeypatch):
    monkeypatch.setenv("HALO_ONLINE_GRPO_AUTO_LOSS_FORWARD_WEIGHTS", "1")
    host = _online_host(requested=True, num_iterations=2)

    with pytest.raises(ValueError, match="PPO ratio's denominator"):
        host._configure_loss_forward_weights()

    assert host._skips_logprob_pass is False


@pytest.mark.parametrize(
    ("extra_kwargs", "expected_request"),
    [
        ({}, None),
        ({LOSS_FORWARD_KNOB: None}, None),
        ({LOSS_FORWARD_KNOB: False}, False),
        ({LOSS_FORWARD_KNOB: True}, True),
    ],
    ids=["omitted", "explicit_none", "explicit_false", "explicit_true"],
)
def test_online_trainer_init_distinguishes_omitted_vs_explicit_false_vs_true(monkeypatch, extra_kwargs, expected_request):
    """Verify ``DistributedOnlineGRPOTrainer.__init__`` records ``None`` when omitted, ``False`` on explicit opt-out,
    and ``True`` on explicit opt-in."""

    class _StopInit(Exception):
        pass

    def stop_after_pop(self, args, kwargs):
        raise _StopInit

    monkeypatch.setattr(DistributedOnlineGRPOTrainer, "_begin_on_policy_init", stop_after_pop)
    trainer = object.__new__(DistributedOnlineGRPOTrainer)
    with pytest.raises(_StopInit):
        DistributedOnlineGRPOTrainer.__init__(trainer, **extra_kwargs)

    assert trainer._requests_loss_forward_weights is expected_request


def test_online_script_omits_loss_forward_kwarg_only_when_unset_at_default_false():
    """``scripts/training/grpo/online.py`` omits ``loss_forward_importance_weights`` when YAML/CLI did not set it,
    allowing ``DistributedOnlineGRPOTrainer`` auto-enable while respecting explicit False/True and legacy stubs."""
    # Omitted in CLI/YAML (default False) -> omitted so trainer receives _UNSET and auto-enables when unblocked.
    omitted_args = OnlineGRPOScriptArguments()
    object.__setattr__(omitted_args, "_explicit_keys", frozenset({"model_name_or_path"}))
    assert _loss_forward_importance_weights_kwargs(omitted_args) == {}

    # Explicitly set to False in CLI/YAML -> passed as False so trainer stays disabled.
    explicit_false = OnlineGRPOScriptArguments(loss_forward_importance_weights=False)
    object.__setattr__(explicit_false, "_explicit_keys", frozenset({LOSS_FORWARD_KNOB}))
    assert _loss_forward_importance_weights_kwargs(explicit_false) == {LOSS_FORWARD_KNOB: False}

    # Explicitly True -> passed as True.
    explicit_true = OnlineGRPOScriptArguments(loss_forward_importance_weights=True)
    object.__setattr__(explicit_true, "_explicit_keys", frozenset({LOSS_FORWARD_KNOB}))
    assert _loss_forward_importance_weights_kwargs(explicit_true) == {LOSS_FORWARD_KNOB: True}

    # Raw args without _explicit_keys (e.g. unit test double) -> preserves args.loss_forward_importance_weights.
    raw_args = OnlineGRPOScriptArguments()
    assert _loss_forward_importance_weights_kwargs(raw_args) == {LOSS_FORWARD_KNOB: False}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
