# Submission

## Track

- Track: `opt-gemma`
- Model: `google/gemma-4-26B-A4B-it`
- Category (optimization tracks): `data-processing`
- Reference row (optimization tracks): `gemma4-26b-a4b-data-processing-cpu16`
- Best-use tracks: `modal`, `lovable`
- Team lead: `@maxgrev`
- Branch of the public fork that holds the final code: `submit-gemma`

## What changed and why

Modular C11 + OpenMP + `libpcre2-8` preparation engine on base `d18283633f241412d888c2d9a3c3858698be38bd` (`4,761` runtime lines across `halo/data/preprocessed/_fast_bpe_native.py` and five `.c`/`.h` files under `halo/data/preprocessed/_csrc/`, `0` uncatalogued `HALO_*` flags, all 18 Halo convention suites passing). Compiles into a process-private temporary directory on first use; before accepting native output, `_fast_bpe_native.py` probes synthetic Unicode, whitespace, and special-token edge cases plus up to `16` sampled corpus rows against `tokenizer.backend_tokenizer` (falling back to Hugging Face `tokenizers` on any mismatch), while official `compare.py` whole-output SHA-256 `batch_digests` verify all `100,000` rows bit-for-bit.

- **Model-specific behavior (`opt-gemma`):** SentencePiece Metaspace (not ByteLevel-BPE): fork-based Rust tokenization over shared-memory buffers with inline filtering (`63.67 s` -> `30.89 s` median tokenize+filter from per-launch `compare.py` `recording.json` `stage_seconds` logs), plus parallel C11 Parquet extraction and zero-copy C11 BFD packing for `1.889x` end-to-end.
- **Shared implementation note:** Tracks `opt-gpt-oss`, `opt-mistral`, `opt-inkling`, `opt-hf`, and `opt-gemma` share this `_csrc/` engine on commit `a976e787` (uniqueness credit shared once across the five CPU tracks).

## Result

Official 3-repeat `compare.py` on 16 pinned CPUs (HF Jobs `cpu-xl`, commit `a976e787594f`, `kit_modified: false`, `run.hardware: ""` per Halo issue #449 / CPU-only FAQ, 100,000 pinned FineWeb-Edu rows):

- Whole sample: `1,292.5` -> `2,440.8 rows/s` (`1.889x`, `+88.85%`, launch wall `113.2` -> `76.9 s`); all 4 official checks passed (`inputs`, bit-exact `batch_digests`, `cold_launches`, `whole_launch`).
- Gemma 4 uses a SentencePiece Metaspace pre-tokenizer rather than ByteLevel-BPE; our fork-based Rust tokenization path over shared-memory buffers with inline filtering cut median tokenize+filter stage time from `63.67 s` to `30.89 s` (from per-launch `sample/{base,head}-{1,2,3}/recording.json` `stage_seconds` logs; `result.json` records only total and launch wall times), paired with parallel C11 Parquet reads and zero-copy C11 BFD packing.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-data-processing-cpu16
```

Needs 16 pinned CPUs inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`run.hardware: ""` per CPU-only FAQ); takes about 4 minutes cold (full 3-repeat certification via `compare.py run gemma4-26b-a4b-data-processing-cpu16 --base d18283633f241412d888c2d9a3c3858698be38bd --repeats 3`).

## What it builds on

Nothing beyond upstream Halo 1.3.0 (`builds_on: []`) and the PyArrow, Hugging Face `tokenizers`, and system `libpcre2-8` packages inside `hopper-1.3.0`. Campaign governed by our private Mahtan workbench across 247 jobs: Modal (`modal` partner track, 172 jobs / `33.79` GPU-hours across 86 recorded GPU leases, CPU-4/16 pytest gates; sanitized `modal_halo_runner.py` published with the writeup), Lovable (`lovable` partner track), and HuggingFace Jobs `cpu-xl` (34 HF Jobs total including the 12-row CPU-16 certification).

## Limits

Cold shared-library compilation adds `~0.8 s` per launch (included in measured wall time). Non-ByteLevel-BPE tokenizers or any startup probe mismatch fall back automatically to Hugging Face `tokenizers`.

## Acknowledgment

- Rules read and accepted by: `@maxgrev`, 2026-12-02
