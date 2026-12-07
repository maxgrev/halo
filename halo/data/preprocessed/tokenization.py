"""Offline tokenization of a corpus: text and VLM rows to input_ids, attention_mask and baked labels."""

import array
import functools
import logging
import multiprocessing
import os
import struct
import tempfile
import traceback
import uuid
from collections.abc import Callable
from typing import Any

import numpy as np
import pyarrow as pa
import tokenizers
import torch
from datasets import Dataset, Features
from datasets.table import InMemoryTable
from jinja2 import TemplateError
from PIL import UnidentifiedImageError
from PIL.Image import DecompressionBombError
from transformers import AutoConfig, PreTrainedTokenizer, PreTrainedTokenizerFast

from halo.data.chat_render import warn_if_reply_misses_generation_prompt
from halo.data.completion_spans import (
    PACKED_SPAN_POLICY,
    PADDED_SPAN_POLICY,
    SpanBounds,
    build_training_labels,
    mask_batch_to_completion_spans,
    resolve_span_bounds,
)
from halo.data.conversation import TEMPLATE_COLUMN_KNOBS, reject_unsupported_media_parts, resolve_json_value
from halo.data.pipeline.coordinated_map import coordinated_filter, coordinated_map, resolve_map_num_proc
from halo.data.pipeline.rejected_rows import is_valid_example, report_rejected_rows
from halo.data.pipeline.text_rows import build_chat_row_processor, build_text_row_processor, text_render_kwargs
from halo.data.pipeline.vlm_rows import build_vlm_history
from halo.data.preprocessed._fast_bpe_native import try_tokenize_arrow_text_column, wait_for_warmup_threads
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.turn_markers import resolve_eos_token_ids, tokenize_response_template
from halo.data.vlm_render import (
    VLM_GRID_COLUMNS,
    VLM_OUTPUT_FEATURES,
    render_vlm_training_text,
    resolve_image_token_ids,
    run_vlm_processor,
)
from halo.env import env_flag
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.model_preparation import find_generation_config
from halo.model_loading.tokenizer_backend import install_processor_backend, resolve_tokenizer_backend
from halo.model_loading.tokenizer_setup import (
    record_special_token_id,
    reject_unrendered_reasoning_effort,
    resolve_tokenizer,
)
from halo.runtime.ranks import get_global_rank

logger = logging.getLogger(__name__)

# Per-row data failures, dropped with a warning. Image errors are named rather than ``OSError``, so a full disk aborts.
_VLM_ROW_DATA_ERRORS = (
    ValueError,
    TypeError,
    KeyError,
    IndexError,
    FileNotFoundError,
    UnidentifiedImageError,
    DecompressionBombError,
    TemplateError,
)

# Rows the fully-masked-labels refusal probes at each end of a baked split.
_LABEL_PROBE_ROWS = 64


def _completion_only_labels(
    input_ids: list[int],
    tokenizer: PreTrainedTokenizer,
    assistant_template: str,
    response_token_ids: list[int],
    eos_token_ids: frozenset[int],
    extra_ignore_token_ids: tuple[int, ...] = (),
    span_policy: dict[str, bool] = PADDED_SPAN_POLICY,
    span_bounds: SpanBounds | None = None,
) -> list[int]:
    """By the span rule every runtime collator labels through, so a baked row masks exactly like an untouched one;
    ``span_policy`` is that collator's, ``extra_ignore_token_ids`` (image tokens) are masked on top."""
    ids = torch.tensor(input_ids, dtype=torch.long).unsqueeze(0)
    batch = {"input_ids": ids, "labels": ids.clone()}
    batch = mask_batch_to_completion_spans(
        batch,
        response_token_ids,
        eos_token_ids,
        train_on_last_assistant_only=False,
        response_prompt_template=assistant_template,
        tokenizer=tokenizer,
        span_policy=span_policy,
        extra_ignore_token_ids=extra_ignore_token_ids,
        span_bounds=span_bounds,
    )
    return batch["labels"][0].tolist()


def resolve_label_eos_token_ids(config: PreprocessingConfig, tokenizer: PreTrainedTokenizer) -> frozenset[int]:
    """The bake's turn terminators, which close a row's last assistant turn and end a completion span: what
    :func:`~halo.data.turn_markers.resolve_eos_token_ids` reads off the checkpoint's model and generation configs, as
    a run reads them off its model once it has recorded an ``eos_token`` override on both. An unreadable model config
    raises: GLM-4's turn terminators are listed only there."""
    hf_config = AutoConfig.from_pretrained(config.model_name_or_path, trust_remote_code=config.trust_remote_code)
    generation_config = find_generation_config(config.model_name_or_path)
    if config.eos_token:
        for level in (hf_config, generation_config):
            if level is not None:
                record_special_token_id(level, "eos_token_id", tokenizer.eos_token_id)
    return resolve_eos_token_ids(tokenizer, hf_config, generation_config)


def _drop_rejected_rows(
    tokenized: Dataset,
    config: PreprocessingConfig,
    split_name: str,
    *,
    stage: str,
    cause: str,
    context: str,
) -> Dataset:
    """Refuses a split that lost every row: a config error, and ``cause`` names the ones that apply to ``stage``."""
    original_len = len(tokenized)
    tokenized = coordinated_filter(
        tokenized,
        is_valid_example,
        desc=f"filtering {split_name}",
        num_proc=resolve_map_num_proc(config.num_proc),
    )
    filtered_len = len(tokenized)

    if original_len > 0 and filtered_len == 0:
        raise ValueError(
            f"Every example in the '{split_name}' split was dropped during {stage} "
            f"({original_len} → 0). The usual cause is {cause}, not max_length={config.max_length}. "
            f"Inspect one raw example against the config."
        )

    report_rejected_rows(original_len, filtered_len, context)
    return tokenized


def _reject_fully_masked_labels(tokenized: Dataset, split_name: str) -> None:
    """A mistyped assistant template masks everything without tripping the ``input_ids`` filters. Head and tail are
    probed, since an ordered dataset may open with legitimately masked rows."""
    total = len(tokenized)
    if total == 0 or "labels" not in tokenized.column_names:
        return
    indices = list(range(min(total, _LABEL_PROBE_ROWS)))
    if total > _LABEL_PROBE_ROWS:
        indices += list(range(max(total - _LABEL_PROBE_ROWS, _LABEL_PROBE_ROWS), total))
    probe = tokenized.select(indices)
    if all(all(v == LABEL_IGNORE_INDEX for v in row) for row in probe["labels"]):
        raise ValueError(
            f"Every probed label in '{split_name}' ({len(probe)} rows from head and tail) is "
            f"the ignore index ({LABEL_IGNORE_INDEX}): the assistant_message_template never "
            f"matched a rendered assistant turn, so this dataset would train ZERO tokens. "
            f"Check the template against the tokenizer's chat template before re-preprocessing."
        )


def _row_processor(
    config: PreprocessingConfig, tokenizer: PreTrainedTokenizer, eos_token_ids: frozenset[int] | None
) -> Callable:
    """A packed raw-text artifact leaves the overflow to the strategy."""
    if config.mode == "text":
        return build_text_row_processor(
            tokenizer=tokenizer,
            max_length=config.max_length,
            text_field=config.text_field,
            append_eos=config.append_eos,
            truncate=not config.pack_sequences,
        )
    return build_chat_row_processor(
        tokenizer=tokenizer,
        max_length=config.max_length,
        add_generation_prompt=False,
        eos_token_ids=eos_token_ids,
        **text_render_kwargs(config),
    )


def _bake_labels(
    tokenized: Dataset,
    tokenizer: PreTrainedTokenizer,
    config: PreprocessingConfig,
    split_name: str,
    eos_token_ids: frozenset[int] | None,
) -> Dataset:
    """Baked for good (the artifact's collators only pad): completion-only under the span policy of the collator that
    would have masked them, else none. Stored at ``input_ids``' integer width, which inference would widen."""
    if not config.train_on_completions_only:
        return tokenized
    marker = config.assistant_message_template
    response_token_ids = tokenize_response_template(marker, tokenizer)
    span_bounds = resolve_span_bounds(tokenizer, marker, eos_token_ids)
    span_policy = PACKED_SPAN_POLICY if config.pack_sequences else PADDED_SPAN_POLICY
    return coordinated_map(
        tokenized,
        lambda x: {
            "labels": _completion_only_labels(
                x["input_ids"],
                tokenizer,
                marker,
                response_token_ids,
                eos_token_ids=eos_token_ids,
                span_bounds=span_bounds,
                span_policy=span_policy,
            )
        },
        desc=f"masking completions in {split_name}",
        num_proc=resolve_map_num_proc(config.num_proc),
        features=Features({**tokenized.features, "labels": tokenized.features["input_ids"]}),
        # Two artifacts of one corpus can differ by the span policy alone.
        cache_key_extras={
            "completion_only": True,
            "assistant_template": marker,
            "eos_token_ids": sorted(eos_token_ids),
            "span_policy": span_policy,
        },
    )


def _fast_tokenize_text_dataset(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizer,
    config: PreprocessingConfig,
    split_name: str,
    *,
    include_attention_mask: bool = True,
) -> Dataset | None:
    """Zero-pickle, zero-disk-IPC CoW ``os.fork`` + ``/dev/shm`` Rust tokenization for raw-text datasets with inline
    empty-row filtering.

    Forks ``resolve_map_num_proc(config.num_proc)`` workers sharing the input text list and Rust ``tokenizers`` model
    via Linux Copy-on-Write (16 independent GILs even when ``TOKENIZERS_PARALLELISM=false``), packs compact ``int32``
    token buffers in worker-local ``/dev/shm`` files, and constructs chunked PyArrow ``ListArray`` columns in memory.
    Returns ``None`` when the input or tokenizer is not eligible, falling back cleanly to ``coordinated_map``.
    """
    if not (
        env_flag("HALO_FAST_TEXT_TOKENIZE", True)
        and config.mode == "text"
        and not config.train_on_completions_only
        and config.tokenizer_backend == "hf"
        and isinstance(dataset, Dataset)
        and config.text_field in dataset.column_names
        and isinstance(tokenizer, PreTrainedTokenizerFast)
        and getattr(tokenizer, "backend_tokenizer", None) is not None
    ):
        return None

    op_name = f"map operation (tokenizing {split_name})"
    rank = get_global_rank()
    logger.info(f"[{op_name}] Main (rank {rank})...")

    n_rows = len(dataset)
    if n_rows == 0:
        cols: dict[str, pa.Array] = {"input_ids": pa.array([], type=pa.list_(pa.int64()))}
        if include_attention_mask:
            cols["attention_mask"] = pa.array([], type=pa.list_(pa.int64()))
        logger.info(f"[{op_name}] Main (rank {rank}) completed")
        return Dataset(InMemoryTable(pa.table(cols)))

    table = dataset.data.table if hasattr(dataset.data, "table") else dataset.data
    text_col = table.column(config.text_field)
    if dataset._indices is not None:
        idx_tbl = dataset._indices.table if hasattr(dataset._indices, "table") else dataset._indices
        text_col = text_col.take(idx_tbl.column(0))

    workers = max(1, resolve_map_num_proc(config.num_proc))
    eos_id = tokenizer.eos_token_id
    add_eos = bool(config.append_eos and eos_id is not None)
    truncate = not config.pack_sequences
    cap = (config.max_length - 1 if add_eos else config.max_length) if truncate else None

    if env_flag("HALO_FAST_NATIVE_BPE", True):
        native_result = try_tokenize_arrow_text_column(
            text_col,
            tokenizer.backend_tokenizer,
            eos_id=eos_id,
            add_eos=add_eos,
            cap=cap,
            workers=workers,
            include_attention_mask=include_attention_mask,
            tokenizer_json_path=getattr(tokenizer, "_halo_tokenizer_json_path", None),
        )
        if native_result is not None:
            native_ds, filtered_len = native_result
            logger.info(f"[{op_name}] Main (rank {rank}) completed")
            if n_rows > 0 and filtered_len == 0:
                raise ValueError(
                    f"Every example in the '{split_name}' split was dropped during tokenization "
                    f"({n_rows} → 0). The usual cause is a wrong field name (check conversation_field / text_field) "
                    f"or an assistant_message_template that does not match the rendered assistant turn, "
                    f"not max_length={config.max_length}. Inspect one raw example against the config."
                )
            report_rejected_rows(
                n_rows, filtered_len, f"tokenization of '{split_name}' (rows over max_length={config.max_length})"
            )
            return native_ds

    all_texts = text_col.to_pylist()
    use_i32 = len(tokenizer) < (1 << 31) and (eos_id is None or 0 <= eos_id < (1 << 31))
    arr_code = "i" if use_i32 else "q"
    elem_bytes = 4 if use_i32 else 8
    np_id_dtype = np.int32 if use_i32 else np.int64
    pa_id_type = pa.int32() if use_i32 else pa.int64()

    tok = tokenizers.Tokenizer.from_str(tokenizer.backend_tokenizer.to_str())
    tok.no_truncation()
    tok.no_padding()
    encode_fn = getattr(tok, "encode_batch_fast", tok.encode_batch)

    chunk_size = max(128, min(512, (n_rows + workers * 8 - 1) // (workers * 8)))
    chunks = [(start, min(start + chunk_size, n_rows)) for start in range(0, n_rows, chunk_size)]

    def _encode_chunk(start: int, end: int) -> tuple[array.array, array.array, int]:
        texts = [t for t in all_texts[start:end] if isinstance(t, str) and t]
        if not texts:
            return array.array("i"), array.array(arr_code), 0
        encs = encode_fn(texts, add_special_tokens=False)
        buf = array.array(arr_code)
        offsets = array.array("i", (0,))
        running = 0
        kept = 0
        for enc in encs:
            ids = enc.ids
            if cap is not None and len(ids) > cap:
                ids = ids[:cap]
            n = len(ids)
            if n == 0 and not add_eos:
                continue
            buf.extend(ids)
            if add_eos:
                buf.append(eos_id)
                n += 1
            running += n
            offsets.append(running)
            kept += 1
        return offsets, buf, kept

    def _arrays_to_chunk(offsets_np: np.ndarray, vals_np: np.ndarray) -> tuple[pa.Array, pa.Array | None]:
        offsets_arr = pa.array(offsets_np, type=pa.int32())
        id_arr = pa.ListArray.from_arrays(offsets_arr, pa.array(vals_np, type=pa_id_type))
        mask_arr = (
            pa.ListArray.from_arrays(offsets_arr, pa.array(np.ones(len(vals_np), dtype=np.int8), type=pa.int8()))
            if include_attention_mask
            else None
        )
        return id_arr, mask_arr

    chunk_outputs: list[tuple[pa.Array, pa.Array | None, int] | None] = [None] * len(chunks)
    if workers == 1 or len(chunks) == 1 or not hasattr(os, "fork"):
        for c_idx, (s, e) in enumerate(chunks):
            offsets, buf, kept = _encode_chunk(s, e)
            if kept:
                id_arr, mask_arr = _arrays_to_chunk(
                    np.frombuffer(offsets, dtype=np.int32).copy(),
                    np.frombuffer(buf, dtype=np_id_dtype).copy(),
                )
                chunk_outputs[c_idx] = (id_arr, mask_arr, kept)
    else:
        wait_for_warmup_threads()
        n_workers = min(workers, len(chunks))
        shm_dir = "/dev/shm" if os.path.isdir("/dev/shm") else tempfile.gettempdir()
        run_id = f"{os.getpid()}_{uuid.uuid4().hex[:8]}"
        worker_paths = [os.path.join(shm_dir, f"halo_tok_{run_id}_{w}.bin") for w in range(n_workers)]
        next_idx = multiprocessing.RawValue("i", 0)
        lock = multiprocessing.Lock()
        pids: list[int] = []
        try:
            for w in range(n_workers):
                pid = os.fork()
                if pid == 0:
                    try:
                        with open(worker_paths[w], "wb") as fh:
                            while True:
                                with lock:
                                    c_idx = next_idx.value
                                    if c_idx >= len(chunks):
                                        break
                                    next_idx.value = c_idx + 1
                                s, e = chunks[c_idx]
                                offsets, buf, kept = _encode_chunk(s, e)
                                if kept:
                                    fh.write(struct.pack("<III", c_idx, kept, len(buf)))
                                    fh.write(offsets.tobytes())
                                    fh.write(buf.tobytes())
                        os._exit(0)
                    except BaseException:
                        traceback.print_exc()
                        os._exit(1)
                pids.append(pid)

            failed = 0
            for pid in pids:
                _, status = os.waitpid(pid, 0)
                if not (os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0):
                    failed += 1
            if failed:
                raise RuntimeError(f"Fast text tokenization failed in {failed}/{n_workers} worker process(es)")

            for path in worker_paths:
                if not os.path.exists(path):
                    continue
                with open(path, "rb") as fh:
                    raw = memoryview(fh.read())
                pos = 0
                total_len = len(raw)
                while pos < total_len:
                    c_idx, kept, n_tok = struct.unpack_from("<III", raw, pos)
                    pos += 12
                    off_bytes = (kept + 1) * 4
                    val_bytes = n_tok * elem_bytes
                    offsets_np = np.frombuffer(raw[pos : pos + off_bytes], dtype=np.int32).copy()
                    pos += off_bytes
                    vals_np = np.frombuffer(raw[pos : pos + val_bytes], dtype=np_id_dtype).copy()
                    pos += val_bytes
                    id_arr, mask_arr = _arrays_to_chunk(offsets_np, vals_np)
                    chunk_outputs[c_idx] = (id_arr, mask_arr, kept)
        finally:
            for path in worker_paths:
                if os.path.exists(path):
                    os.unlink(path)

    id_chunks: list[pa.Array] = []
    mask_chunks: list[pa.Array] = []
    filtered_len = 0
    for item in chunk_outputs:
        if item is not None:
            id_arr, mask_arr, kept = item
            id_chunks.append(id_arr)
            if include_attention_mask and mask_arr is not None:
                mask_chunks.append(mask_arr)
            filtered_len += kept

    logger.info(f"[{op_name}] Main (rank {rank}) completed")

    if n_rows > 0 and filtered_len == 0:
        raise ValueError(
            f"Every example in the '{split_name}' split was dropped during tokenization "
            f"({n_rows} → 0). The usual cause is a wrong field name (check conversation_field / text_field) "
            f"or an assistant_message_template that does not match the rendered assistant turn, "
            f"not max_length={config.max_length}. Inspect one raw example against the config."
        )

    report_rejected_rows(n_rows, filtered_len, f"tokenization of '{split_name}' (rows over max_length={config.max_length})")

    out_cols: dict[str, pa.ChunkedArray] = {"input_ids": pa.chunked_array(id_chunks, type=pa.list_(pa_id_type))}
    if include_attention_mask:
        out_cols["attention_mask"] = pa.chunked_array(mask_chunks, type=pa.list_(pa.int8()))
    return Dataset(InMemoryTable(pa.table(out_cols)))


def tokenize_dataset(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizer,
    config: PreprocessingConfig,
    split_name: str = "train",
    *,
    eos_token_ids: frozenset[int] | None = None,
    include_attention_mask: bool = True,
) -> Dataset:
    """Input_ids and attention_mask, plus labels under ``train_on_completions_only``; resolves unset terminators.
    Refuses ``reasoning_effort_field`` under a template that renders no level, as run setup does, since a run training
    the baked rows renders none of them."""
    reject_unrendered_reasoning_effort(tokenizer, config.reasoning_effort_field)
    tokenizer = resolve_tokenizer_backend(tokenizer, config.tokenizer_backend)
    if config.mode != "text" and eos_token_ids is None:
        eos_token_ids = resolve_label_eos_token_ids(config, tokenizer)

    logger.info(f"Tokenizing {split_name} split ({len(dataset)} examples)...")
    fast_tokenized = _fast_tokenize_text_dataset(
        dataset, tokenizer, config, split_name, include_attention_mask=include_attention_mask
    )
    if fast_tokenized is not None:
        return fast_tokenized

    tokenized = coordinated_map(
        dataset,
        _row_processor(config, tokenizer, eos_token_ids),
        desc=f"tokenizing {split_name}",
        num_proc=resolve_map_num_proc(config.num_proc),
        # Every source column goes, as at runtime: a source `labels` column would otherwise be baked as targets.
        remove_columns=list(dataset.column_names),
    )
    tokenized = _drop_rejected_rows(
        tokenized,
        config,
        split_name,
        stage="tokenization",
        cause=(
            "a wrong field name (check conversation_field / text_field) or an "
            "assistant_message_template that does not match the rendered assistant turn"
        ),
        context=f"tokenization of '{split_name}' (rows over max_length={config.max_length})",
    )
    tokenized = _bake_labels(tokenized, tokenizer, config, split_name, eos_token_ids)
    _reject_fully_masked_labels(tokenized, split_name)
    return tokenized


def _vision_columns(result: Any) -> dict[str, Any]:
    """Stored form: float16 ``pixel_values`` bytes with their shape, the patch grid as a list."""
    columns = {}
    if "pixel_values" in result:
        pixel_values = result["pixel_values"]
        if hasattr(pixel_values, "numpy"):
            pixel_values = pixel_values.numpy()
        columns["pixel_values"] = pixel_values.astype("float16").tobytes()
        columns["pixel_values_shape"] = list(pixel_values.shape)
    for column in VLM_GRID_COLUMNS:
        if column in result:
            grid = result[column]
            if hasattr(grid, "numpy"):
                grid = grid.numpy()
            columns[column] = grid.tolist() if hasattr(grid, "tolist") else grid
    return columns


def _vlm_labels(
    input_ids: list[int],
    attention_mask: list[int],
    *,
    tokenizer: PreTrainedTokenizer,
    config: PreprocessingConfig,
    response_token_ids: list[int] | None,
    image_token_ids: tuple[int, ...],
    eos_token_ids: frozenset[int],
    span_bounds: SpanBounds | None,
) -> list[int]:
    if config.train_on_completions_only:
        return _completion_only_labels(
            input_ids,
            tokenizer,
            config.assistant_message_template,
            response_token_ids,
            extra_ignore_token_ids=image_token_ids,
            eos_token_ids=eos_token_ids,
            span_bounds=span_bounds,
        )
    # The runtime builder, given the row's all-ones mask so its pad-value fallback cannot erase a real EOS at pad==eos.
    return build_training_labels(
        torch.tensor(input_ids, dtype=torch.long),
        tokenizer,
        None,
        False,
        extra_ignore_token_ids=image_token_ids,
        attention_mask=torch.tensor(attention_mask, dtype=torch.long),
    ).tolist()


def tokenize_vlm_row(
    example: dict[str, Any],
    *,
    config: PreprocessingConfig,
    processor: Any,
    tokenizer: PreTrainedTokenizer,
    response_token_ids: list[int] | None,
    image_token_ids: tuple[int, ...],
    eos_token_ids: frozenset[int],
    span_bounds: SpanBounds | None,
) -> dict[str, Any]:
    """Through the runtime VLM path's own builder and renderer, so it tokenizes as an untouched run renders it, its
    last assistant turn closed against ``eos_token_ids`` alike. An empty, over-length or bad-data row becomes the
    all-None row, Arrow-safe because the map pins ``VLM_OUTPUT_FEATURES``. A media part no collator feeds raises
    instead: dropping it would leave an artifact looking whole with those rows gone."""
    reject_unsupported_media_parts(example.get(config.conversation_field), "A row of this VLM bake")
    try:
        raw_conversation = resolve_json_value(example.get(config.conversation_field))
        if not raw_conversation:
            return dict.fromkeys(VLM_OUTPUT_FEATURES)
        history, images = build_vlm_history(
            raw_conversation,
            example.get(config.images_field) if config.images_field else None,
            system_prompt=config.system_prompt,
            model_supports_system_role=config.model_supports_system_role,
        )
        # No truncation: cutting expanded image placeholders desyncs text from vision.
        text = render_vlm_training_text(processor, tokenizer, history, eos_token_ids)
        result = run_vlm_processor(
            processor, [text], [[image.pixels for image in images]], padding=False, truncation=False
        )
        # Text-only rows may drop such extras, being derivable from input_ids alone.
        unsupported = set(result) - set(VLM_OUTPUT_FEATURES)
        if unsupported and images:
            raise NotImplementedError(
                f"Processor emitted vision keys {sorted(unsupported)} the preprocessed VLM schema "
                "cannot store — train this model family through the runtime VLM path instead."
            )
        input_ids, attention_mask = result["input_ids"], result["attention_mask"]
        input_ids = input_ids[0] if input_ids.dim() == 2 else input_ids
        attention_mask = attention_mask[0] if attention_mask.dim() == 2 else attention_mask
        if input_ids.shape[0] > config.max_length:
            return dict.fromkeys(VLM_OUTPUT_FEATURES)
        output = {
            **dict.fromkeys(VLM_OUTPUT_FEATURES),
            **_vision_columns(result),
            "input_ids": input_ids.tolist(),
            "attention_mask": attention_mask.tolist(),
        }
        output["labels"] = _vlm_labels(
            output["input_ids"],
            output["attention_mask"],
            tokenizer=tokenizer,
            config=config,
            response_token_ids=response_token_ids,
            image_token_ids=image_token_ids,
            eos_token_ids=eos_token_ids,
            span_bounds=span_bounds,
        )
        return output
    except _VLM_ROW_DATA_ERRORS as e:
        logger.warning(f"Dropping VLM example ({type(e).__name__}: {e})")
        return dict.fromkeys(VLM_OUTPUT_FEATURES)


def tokenize_vlm_dataset(
    dataset: Dataset,
    processor: Any,
    config: PreprocessingConfig,
    split_name: str = "train",
    *,
    eos_token_ids: frozenset[int] | None = None,
) -> Dataset:
    """Input_ids with expanded placeholders, attention_mask, labels, fp16 ``pixel_values`` and their patch grid;
    resolves unset terminators."""
    unrendered = [knob for knob in (*TEMPLATE_COLUMN_KNOBS, "interleaved_thinking") if getattr(config, knob)]
    if unrendered:
        raise NotImplementedError(
            f"VLM offline preprocessing does not render {unrendered} — the preprocessed tokenization would silently "
            f"diverge from the runtime render. Train these datasets through the runtime VLM path instead."
        )
    logger.info(f"Tokenizing VLM {split_name} split ({len(dataset)} examples)...")

    processor = install_processor_backend(processor, config.tokenizer_backend)
    tokenizer = resolve_tokenizer(processor)
    warn_if_reply_misses_generation_prompt(processor)
    if eos_token_ids is None:
        eos_token_ids = resolve_label_eos_token_ids(config, tokenizer)
    tokenize_row = functools.partial(
        tokenize_vlm_row,
        config=config,
        processor=processor,
        tokenizer=tokenizer,
        response_token_ids=(
            tokenize_response_template(config.assistant_message_template, tokenizer)
            if config.train_on_completions_only
            else None
        ),
        # Read once from the full vocab; sorted so the key does not depend on set order.
        image_token_ids=tuple(sorted(resolve_image_token_ids(tokenizer, processor))),
        eos_token_ids=eos_token_ids,
        span_bounds=(
            resolve_span_bounds(tokenizer, config.assistant_message_template, eos_token_ids, template_owner=processor)
            if config.train_on_completions_only
            else None
        ),
    )
    tokenized = coordinated_map(
        dataset,
        tokenize_row,
        desc=f"tokenizing VLM {split_name}",
        num_proc=resolve_map_num_proc(config.num_proc),
        remove_columns=[col for col in dataset.column_names if col not in VLM_OUTPUT_FEATURES],
        features=VLM_OUTPUT_FEATURES,
        # The key reads ``config`` by type alone, so every field the row reads rides here; the pixel budget lives on
        # the image processor.
        cache_key_extras={
            "max_length": config.max_length,
            "conversation_field": config.conversation_field,
            "system_prompt": config.system_prompt,
            "model_supports_system_role": config.model_supports_system_role,
            "images_field": config.images_field,
            "train_on_completions_only": config.train_on_completions_only,
            "assistant_template": config.assistant_message_template,
            "eos_token_ids": sorted(eos_token_ids),
            "min_pixels": config.min_pixels,
            "max_pixels": config.max_pixels,
        },
    )
    tokenized = _drop_rejected_rows(
        tokenized,
        config,
        split_name,
        stage="VLM tokenization",
        cause=(
            "a wrong field name (check conversation_field), a processor that cannot render the "
            "conversations, or an assistant_message_template that does not match the rendered "
            "assistant turn"
        ),
        context=f"VLM tokenization of '{split_name}'",
    )
    _reject_fully_masked_labels(tokenized, split_name)
    return tokenized
