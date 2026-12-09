"""Offline GRPO batch collation to the layout ``OfflineGRPOTrainer.compute_loss`` expects."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F
from transformers import ProcessorMixin
from trl.trainer.utils import pad

from halo.data.chat_render import lacks_emitted_bos
from halo.data.vlm_detection import VLM_RAW_IMAGE_COLUMNS
from halo.data.vlm_render import SEQUENCE_ALIGNED_VISION_KEYS, run_vlm_processor
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.log import info_logger
from halo.runtime.ranks import is_global_main_process

logger = info_logger(__name__)

# Raw reference scores align with completion tokens, independent of the scoring parallelism.
REF_PER_TOKEN_LOGPS_COLUMN = "ref_per_token_logps"
# An image run's rows: the rendered prompt the collator expands again, and a hash of the group's images.
PROMPT_TEXT_COLUMN = "prompt_text"
IMAGE_DIGEST_COLUMN = "image_digest"
# The batch key holding an image run's processor tensors, which the forward passes to the model as they are.
VISION_INPUTS_KEY = "vision_inputs"
# Non-tensor host-side precomputed dense row spans; survives pin_memory, send_to_device, and digests untouched on CPU.
OFFLINE_ROW_SPANS_KEY = "_halo_offline_row_spans"


@dataclass(frozen=True)
class OfflineRowSpans:
    """Host-side dense row spans precomputed at collation so ``OfflineGRPOTrainer`` avoids per-step GPU
    ``row_spans_on_device(...).cpu()`` stream stalls. Stored as plain Python tuples/ints (not a ``torch.Tensor``) so
    DataLoader pinning, ``send_to_device``, ``Trainer._prepare_inputs``, and benchmark digests leave it on CPU."""

    spans: tuple[tuple[int, int], ...]
    completions: tuple[int, ...]
    prompt_width: int
    completion_width: int

    def as_dense_spans(self) -> tuple[list[tuple[int, int]], list[int]]:
        return list(self.spans), list(self.completions)


def offline_row_spans_table(
    prompt_lengths: Sequence[int],
    completion_lengths: Sequence[int],
    prompt_width: int,
    completion_width: int,
) -> torch.Tensor:
    """CPU ``[B, 4]`` int64 table ``(lo, hi, completion, malformed)`` matching ``row_spans_on_device`` bit-for-bit
    for left-padded prompts of width ``prompt_width`` concatenated with right-padded completions of width
    ``completion_width``."""
    width = prompt_width + completion_width
    rows: list[list[int]] = []
    for p_len, c_len in zip(prompt_lengths, completion_lengths, strict=True):
        if p_len == 0 and c_len == 0:
            lo, hi, malformed = width, 0, 1
        elif p_len > 0:
            lo, hi, malformed = prompt_width - p_len, prompt_width + c_len, 0
        else:
            lo, hi, malformed = prompt_width, prompt_width + c_len, 0
        if hi - lo < 2:
            if lo > 0:
                lo -= 1
            else:
                hi += 1
        comp_count = c_len if completion_width > 0 else 0
        rows.append([lo, hi, comp_count, malformed])
    if not rows:
        return torch.empty((0, 4), dtype=torch.int64)
    return torch.tensor(rows, dtype=torch.int64)


def compute_offline_row_spans(
    prompt_lengths: Sequence[int],
    completion_lengths: Sequence[int],
    prompt_width: int,
    completion_width: int,
) -> OfflineRowSpans | None:
    """Return :class:`OfflineRowSpans` when every row has a valid contiguous span, else ``None`` so the scorer falls
    back to ``dense_row_spans`` (which raises on malformed masks)."""
    if not prompt_lengths:
        return None
    spans: list[tuple[int, int]] = []
    completions: list[int] = []
    for p_len, c_len in zip(prompt_lengths, completion_lengths, strict=True):
        if p_len == 0 and c_len == 0:
            return None
        lo = (prompt_width - p_len) if p_len > 0 else prompt_width
        hi = prompt_width + c_len
        if hi - lo < 2:
            if lo > 0:
                lo -= 1
            else:
                hi += 1
        spans.append((lo, hi))
        completions.append(c_len if completion_width > 0 else 0)
    return OfflineRowSpans(
        spans=tuple(spans),
        completions=tuple(completions),
        prompt_width=prompt_width,
        completion_width=completion_width,
    )


def _group_tensors(features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    return {
        column: torch.tensor([row[column] for row in features]) for column in ("group_id", "group_size", "advantage")
    }


def _has_reference_rows(features: list[dict[str, Any]]) -> bool:
    """Both layouts require references to match the same raw completion tokens."""
    if not features:
        raise ValueError("Offline GRPO needs at least one row per batch")
    has_reference = REF_PER_TOKEN_LOGPS_COLUMN in features[0]
    for row in features:
        if (REF_PER_TOKEN_LOGPS_COLUMN in row) != has_reference:
            raise ValueError("Offline GRPO cannot mix rows with and without reference log-probs")
        if has_reference:
            values, tokens = row[REF_PER_TOKEN_LOGPS_COLUMN], row["completion_input_ids"]
            if len(values) != len(tokens):
                raise ValueError(
                    f"{REF_PER_TOKEN_LOGPS_COLUMN} holds {len(values)} values for a completion of "
                    f"{len(tokens)} tokens; the raw reference must match tokenization: scores must be "
                    "one per completion token under the run's own length caps."
                )
    return has_reference


@dataclass
class OfflineGRPODataCollatorWithPadding:
    """Pads to the batch's max length, prompts left-padded."""

    pad_token_id: int = 0

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        prompt_input_ids = []
        completion_input_ids = []
        substituted_completion: list[bool] = []
        ref_logps: list[torch.Tensor] = []
        has_ref_logps = _has_reference_rows(features)

        for example in features:
            # Never empty: the trainer's tokenize map refuses a prompt with no tokens.
            prompt_input_ids.append(torch.tensor(example["prompt_input_ids"], dtype=torch.long))

            comp_ids = example["completion_input_ids"]
            substituted_completion.append(not comp_ids)
            if has_ref_logps:
                values = example[REF_PER_TOKEN_LOGPS_COLUMN]
                ref_logps.append(torch.tensor(values or [0.0], dtype=torch.float32))
            if not comp_ids:
                if is_global_main_process():
                    logger.warning("Empty completion_input_ids found, using pad token")
                comp_ids = [self.pad_token_id]
            completion_input_ids.append(torch.tensor(comp_ids, dtype=torch.long))

        prompt_attention_mask = [torch.ones_like(input_ids) for input_ids in prompt_input_ids]
        # A substituted row is masked out: the pad token stands in for a completion the policy never
        # produced, so training it would reinforce that token at this row's advantage.
        completion_attention_mask = [
            torch.zeros_like(input_ids) if substituted else torch.ones_like(input_ids)
            for input_ids, substituted in zip(completion_input_ids, substituted_completion, strict=True)
        ]

        prompt_lengths = [int(t.numel()) for t in prompt_input_ids]
        completion_lengths = [
            0 if substituted else int(t.numel())
            for t, substituted in zip(completion_input_ids, substituted_completion, strict=True)
        ]

        output = {
            "prompt_input_ids": pad(prompt_input_ids, padding_value=self.pad_token_id, padding_side="left"),
            "prompt_attention_mask": pad(prompt_attention_mask, padding_value=0, padding_side="left"),
            "completion_input_ids": pad(completion_input_ids, padding_value=self.pad_token_id),
            "completion_attention_mask": pad(completion_attention_mask, padding_value=0),
            **_group_tensors(features),
        }
        row_spans = compute_offline_row_spans(
            prompt_lengths,
            completion_lengths,
            int(output["prompt_input_ids"].size(1)),
            int(output["completion_input_ids"].size(1)),
        )
        if row_spans is not None:
            output[OFFLINE_ROW_SPANS_KEY] = row_spans
        if has_ref_logps:
            output[REF_PER_TOKEN_LOGPS_COLUMN] = pad(ref_logps, padding_value=0)

        return output


@dataclass
class OfflineGRPOVLMDataCollatorWithPadding(OfflineGRPODataCollatorWithPadding):
    """An image run's rows, their prompts expanded again by the processor beside their pixels. The ids must match the
    ones the tokenize map stored, which its length budget and reference identity were read off. The processor's tensors
    go under :data:`VISION_INPUTS_KEY`, the per-token ones left-padded with the prompt and zero over the completion."""

    processor: ProcessorMixin = field(kw_only=True)

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        tokenizer = self.processor.tokenizer
        images = VLM_RAW_IMAGE_COLUMNS[0]
        # One call for the batch: a processor padding images to the batch's largest (Pixtral) cannot be concatenated
        # from per-row calls.
        encoded = run_vlm_processor(
            self.processor,
            [example[PROMPT_TEXT_COLUMN] for example in features],
            [example.get(images) or [] for example in features],
            padding=True,
        )
        real_tokens = encoded["attention_mask"].bool()
        aligned: dict[str, list[torch.Tensor]] = {}
        for row, example in enumerate(features):
            prompt_ids = encoded["input_ids"][row][real_tokens[row]].tolist()
            bos_prepended = lacks_emitted_bos(prompt_ids, tokenizer)
            if bos_prepended:
                prompt_ids = [tokenizer.bos_token_id, *prompt_ids]
            if prompt_ids != list(example["prompt_input_ids"]):
                raise ValueError(
                    f"Group {example['group_id']}'s prompt expands to {len(prompt_ids)} tokens at collation but was "
                    f"stored as {len(example['prompt_input_ids'])} at tokenization, so the stored ids no longer match "
                    "the processor's: its image geometry or template changed since the map ran. Clear the dataset "
                    "cache, or load the processor the map used."
                )
            for key in SEQUENCE_ALIGNED_VISION_KEYS & encoded.keys():
                values = encoded[key][row][real_tokens[row]]
                aligned.setdefault(key, []).append(F.pad(values, (1, 0)) if bos_prepended else values)

        output = super().__call__(features)
        completion_width = output["completion_input_ids"].size(1)
        vision_inputs = {
            key: value
            for key, value in encoded.items()
            if key not in ("input_ids", "attention_mask") and key not in SEQUENCE_ALIGNED_VISION_KEYS
        }
        for key, values in aligned.items():
            vision_inputs[key] = F.pad(pad(values, padding_value=0, padding_side="left"), (0, completion_width))
        output[VISION_INPUTS_KEY] = vision_inputs
        return output


@dataclass
class OfflineGRPOCPDataCollatorWithPadding:
    """Right-pad whole rows so CP attention never sees a pad before a real token; the labels and the optional
    reference grid are indexed by the target token's position in ``input_ids``."""

    pad_token_id: int = 0
    cp_size: int = 1

    def __post_init__(self):
        if self.cp_size < 1:
            raise ValueError(f"cp_size must be positive, got {self.cp_size}")

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        has_reference = _has_reference_rows(features)

        rows: list[list[int]] = []
        labels: list[list[int]] = []
        references: list[list[float]] = []
        for row in features:
            prompt = row["prompt_input_ids"]
            completion = row["completion_input_ids"]
            rows.append([*prompt, *(completion or [self.pad_token_id])])
            labels.append(
                [LABEL_IGNORE_INDEX] * len(prompt) + (list(completion) if completion else [LABEL_IGNORE_INDEX])
            )
            if has_reference:
                values = row[REF_PER_TOKEN_LOGPS_COLUMN]
                references.append([0.0] * len(prompt) + list(values or [0.0]))

        width = max(len(row) for row in rows)
        width = max(self.cp_size, ((width + self.cp_size - 1) // self.cp_size) * self.cp_size)
        token_rows = torch.full((len(rows), width), self.pad_token_id, dtype=torch.long)
        attention = torch.zeros_like(token_rows)
        target_rows = torch.full_like(token_rows, LABEL_IGNORE_INDEX)
        reference_rows = torch.zeros((len(rows), width), dtype=torch.float32) if has_reference else None
        for index, (tokens, targets) in enumerate(zip(rows, labels, strict=True)):
            token_rows[index, : len(tokens)] = torch.tensor(tokens, dtype=torch.long)
            target_rows[index, : len(targets)] = torch.tensor(targets, dtype=torch.long)
            attention[index, : len(tokens)] = 1
            if not features[index]["completion_input_ids"]:
                attention[index, len(features[index]["prompt_input_ids"])] = 0
            if reference_rows is not None:
                reference_rows[index, : len(references[index])] = torch.tensor(references[index], dtype=torch.float32)

        output = {
            "input_ids": token_rows,
            "attention_mask": attention,
            "labels": target_rows,
            **_group_tensors(features),
        }
        if reference_rows is not None:
            output[REF_PER_TOKEN_LOGPS_COLUMN] = reference_rows
        return output
