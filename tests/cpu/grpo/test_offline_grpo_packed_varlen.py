"""Unit tests for automatic document-isolated varlen microbatch packing and Hopper FA3 selection in OfflineGRPO."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from datasets import DatasetDict

import scripts.training.grpo.offline as offline_script
from halo.configs.grpo_offline import OfflineGRPOConfig
from halo.configs.script_arguments import ModelArguments
from halo.distributed.parallelism_config import ParallelismConfig
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from tests.common.offline_grpo import offline_grpo_dataset


class _CaptureModelLoad(Exception):
    def __init__(self, attn_default):
        super().__init__("captured")
        self.attn_default = attn_default


def _run_offline_attn_selection(
    monkeypatch,
    tmp_path,
    *,
    use_chunked: bool,
    preferred_flash: str | None,
    pinned_attn: str | None = None,
    is_cp: bool = False,
    env_flag_val: str | None = None,
):
    if env_flag_val is None:
        monkeypatch.delenv("HALO_OFFLINE_GRPO_FLASH_ATTN", raising=False)
    else:
        monkeypatch.setenv("HALO_OFFLINE_GRPO_FLASH_ATTN", env_flag_val)

    config = OfflineGRPOConfig(
        output_dir=str(tmp_path),
        use_chunked_grpo_logprobs=use_chunked,
        use_cpu=True,
        bf16=False,
        use_liger_kernel=False,
        report_to="none",
    )
    model_config = ModelArguments(model_name_or_path="local-policy", attn_implementation=pinned_attn)
    parsed = (
        SimpleNamespace(
            dataset="org/offline",
            reset_sinks=True,
            conversation_field=None,
            images_field=None,
            text_only_model=False,
            generate_eval_examples=False,
        ),
        config,
        model_config,
        SimpleNamespace(),
    )
    splits = DatasetDict(train=offline_grpo_dataset(2), test=offline_grpo_dataset(2, offset=2))
    par_cfg = ParallelismConfig(world_size=2, gpus_per_node=2, cp_size=2) if is_cp else ParallelismConfig()

    def _capture_load(*_args, **kwargs):
        raise _CaptureModelLoad(kwargs.get("attn_default"))

    monkeypatch.setattr(offline_script, "parse_script_args", lambda *_: parsed)
    monkeypatch.setattr(
        offline_script, "init_training_script", lambda *a, **k: SimpleNamespace(parallelism_config=par_cfg)
    )
    monkeypatch.setattr(offline_script, "load_script_datasets", lambda *a, **k: (splits, False))
    monkeypatch.setattr(
        offline_script,
        "default_padded_attn_implementation",
        lambda *a, **k: pinned_attn or (None if is_cp else "sdpa"),
    )
    monkeypatch.setattr(offline_script, "preferred_flash_impl", lambda: preferred_flash)
    monkeypatch.setattr(offline_script, "load_model_and_tokenizer", _capture_load)

    with pytest.raises(_CaptureModelLoad) as exc_info:
        offline_script.main()
    return exc_info.value.attn_default


def test_offline_script_upgrades_hopper_chunked_sdpa_to_loader_flash_pick(monkeypatch, tmp_path):
    assert (
        _run_offline_attn_selection(monkeypatch, tmp_path, use_chunked=True, preferred_flash="flash_attention_3")
        is None
    )
    assert (
        _run_offline_attn_selection(monkeypatch, tmp_path, use_chunked=False, preferred_flash="flash_attention_3")
        == "sdpa"
    )
    assert (
        _run_offline_attn_selection(monkeypatch, tmp_path, use_chunked=True, preferred_flash="flash_attention_2")
        == "sdpa"
    )
    assert (
        _run_offline_attn_selection(
            monkeypatch, tmp_path, use_chunked=True, preferred_flash="flash_attention_3", pinned_attn="sdpa"
        )
        == "sdpa"
    )


def _fake_trainer(*, use_chunked: bool = True, is_cp: bool = False, has_pp: bool = False):
    trainer = OfflineGRPOTrainer.__new__(OfflineGRPOTrainer)
    trainer._use_chunked_grpo_logprobs = use_chunked
    trainer.parallelism_config = (
        ParallelismConfig(world_size=2, gpus_per_node=2, cp_size=2) if is_cp else ParallelismConfig()
    )
    trainer._pp_runner = object() if has_pp else None
    return trainer


def _fake_model(model_type: str, attn_impl: str):
    cfg = SimpleNamespace(model_type=model_type, _attn_implementation=attn_impl)
    return SimpleNamespace(config=cfg, modules=lambda: [])


def _fake_composite_model(model_type: str, text_model_type: str, attn_impl: str):
    text_cfg = SimpleNamespace(model_type=text_model_type, _attn_implementation=attn_impl)
    cfg = SimpleNamespace(model_type=model_type, text_config=text_cfg, get_text_config=lambda: text_cfg)
    return SimpleNamespace(config=cfg, modules=lambda: [])


def test_can_pack_offline_microbatches_gating(monkeypatch):
    monkeypatch.delenv("HALO_OFFLINE_GRPO_PACK_MICROBATCHES", raising=False)
    trainer = _fake_trainer(use_chunked=True)

    # Document-isolating flash backends are enabled for nemotron_h and qwen3.
    assert trainer._can_pack_offline_microbatches(_fake_model("nemotron_h", "flash_attention_3")) is True
    assert trainer._can_pack_offline_microbatches(_fake_model("qwen3", "flash_attention_3")) is True
    assert trainer._can_pack_offline_microbatches(_fake_model("qwen3", "flash_attention_2")) is True

    # Non-document-isolating backends stay on the unpacked path (keeps CPU eager/sdpa tests untouched).
    assert trainer._can_pack_offline_microbatches(_fake_model("nemotron_h", "sdpa")) is False
    assert trainer._can_pack_offline_microbatches(_fake_model("nemotron_h", "eager")) is False

    # Multimodal composites (Muse-Glimmer / Muse-Spark) store _attn_implementation on text_config and
    # are safe for text-only Offline GRPO packed varlen when document isolation is measured + flash.
    assert (
        trainer._can_pack_offline_microbatches(
            _fake_composite_model("muse_glimmer", "muse_glimmer_text", "flash_attention_3")
        )
        is True
    )
    assert (
        trainer._can_pack_offline_microbatches(_fake_composite_model("muse_glimmer", "muse_glimmer_text", "sdpa"))
        is False
    )
    assert (
        trainer._can_pack_offline_microbatches(
            _fake_composite_model("muse_spark", "muse_spark_text", "flash_attention_3")
        )
        is True
    )
    assert (
        trainer._can_pack_offline_microbatches(
            _fake_composite_model("unknown_vlm", "unknown_text", "flash_attention_3")
        )
        is False
    )

    # Disabled when chunked logprobs are off, under CP/PP, or via env kill-switch.
    assert (
        _fake_trainer(use_chunked=False)._can_pack_offline_microbatches(_fake_model("nemotron_h", "flash_attention_3"))
        is False
    )
    assert (
        _fake_trainer(is_cp=True)._can_pack_offline_microbatches(_fake_model("nemotron_h", "flash_attention_3"))
        is False
    )
    assert (
        _fake_trainer(has_pp=True)._can_pack_offline_microbatches(_fake_model("nemotron_h", "flash_attention_3"))
        is False
    )

    monkeypatch.setenv("HALO_OFFLINE_GRPO_PACK_MICROBATCHES", "0")
    assert trainer._can_pack_offline_microbatches(_fake_model("nemotron_h", "flash_attention_3")) is False


def test_chunked_logps_impl_dispatches_offline_packed_path(monkeypatch):
    monkeypatch.delenv("HALO_OFFLINE_GRPO_PACK_MICROBATCHES", raising=False)
    trainer = _fake_trainer(use_chunked=True)
    trainer._packs_microbatches = False
    trainer._armed_completion_term = None
    trainer._given_row_spans = None
    trainer._armed_row_spans = None
    trainer.model = SimpleNamespace(training=True)
    trainer._head_projector = lambda _m: object()

    captured = {}

    def _fake_packed(
        unwrapped_model, input_ids, attention_mask, logits_to_keep, compute_entropy, head, *, precomputed_spans=None
    ):
        captured["precomputed_spans"] = precomputed_spans
        return torch.zeros(input_ids.size(0), logits_to_keep), None

    trainer._packed_logps = _fake_packed
    model = _fake_model("nemotron_h", "flash_attention_3")
    input_ids = torch.tensor([[0, 1, 2, 3, 4], [1, 2, 3, 4, 0]])
    attention_mask = torch.tensor([[0, 1, 1, 1, 1], [1, 1, 1, 1, 0]])

    logps, entropies, term = trainer._chunked_logps_impl(model, input_ids, attention_mask, 2, 2, False)
    assert logps.shape == (2, 2)
    assert entropies is None and term is None
    assert captured["precomputed_spans"] is not None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
