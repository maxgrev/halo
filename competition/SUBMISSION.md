# Submission

## Track

- Track: `opt-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Category (optimization tracks): `data-processing`
- Reference row (optimization tracks): `qwen3-4b-data-processing-cpu16`
- Best-use tracks: `modal`, `lovable`
- Team lead: `@maxgrev`
- Branch of the public fork that holds the final code: `submit-hf`

## What changed and why

Modular C11 + OpenMP + `libpcre2-8` preparation engine on base `d18283633f241412d888c2d9a3c3858698be38bd` (`4,761` runtime lines across `halo/data/preprocessed/_fast_bpe_native.py` and five `.c`/`.h` files under `halo/data/preprocessed/_csrc/`, `0` uncatalogued `HALO_*` flags, all 18 Halo convention suites passing). Compiles into a process-private temporary directory on first use; before accepting native output, `_fast_bpe_native.py` probes synthetic Unicode, whitespace, and special-token edge cases plus up to `16` sampled corpus rows against `tokenizer.backend_tokenizer` (falling back to Hugging Face `tokenizers` on any mismatch), while official `compare.py` whole-output SHA-256 `batch_digests` verify all `100,000` rows bit-for-bit.

- **Model-specific behavior (`opt-hf`):** Qwen3-4B ByteLevel-BPE with Unicode NFC normalizer: custom C11 ASCII + NFC-invariant scan (`CCC == 0 && NFC_QC == Yes`) with Rust `backend_tokenizer.normalizer.normalize_str` fallback only on rows needing composition, lifting full data processing from `1.000x` to `7.769x` and tokenization from `1.396x` to `9.514x`.
- **Shared implementation note:** Tracks `opt-gpt-oss`, `opt-mistral`, `opt-inkling`, `opt-hf`, and `opt-gemma` share this `_csrc/` engine on commit `a976e787` (uniqueness credit shared once across the five CPU tracks).

## Result

Official 3-repeat `compare.py` on 16 pinned CPUs (HF Jobs `cpu-xl`, commit `a976e787594f`, `kit_modified: false`, `run.hardware: ""` per Halo issue #449 / CPU-only FAQ, 100,000 pinned FineWeb-Edu rows):

- Whole sample: `1,228.9` -> `9,547.5 rows/s` (`7.769x`, `+676.91%`, launch wall `113.9` -> `42.1 s`); all 4 official checks passed (`inputs`, bit-exact `batch_digests`, `cold_launches`, `whole_launch`).
- Companion certified 3-repeat `qwen3-4b-tokenization-cpu16` on identical commit `a976e787`: `1,253,362.9` -> `11,924,044.9 text-tokens/s` (`9.514x`, launch wall `115.5` -> `40.0 s`, `4/4` checks, committed under `competition/artifacts/qwen3-4b-tokenization-cpu16_result.json`).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
```

Needs 16 pinned CPUs inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`run.hardware: ""` per CPU-only FAQ); takes about 4 minutes cold (full 3-repeat certification via `compare.py run qwen3-4b-data-processing-cpu16 --base d18283633f241412d888c2d9a3c3858698be38bd --repeats 3`).

## What it builds on

Nothing beyond upstream Halo 1.3.0 (`builds_on: []`) and the PyArrow, Hugging Face `tokenizers`, and system `libpcre2-8` packages inside `hopper-1.3.0`. Campaign governed by our private Mahtan workbench across 247 jobs: Modal (`modal` partner track, 172 jobs / `33.79` GPU-hours across 86 recorded GPU leases, CPU-4/16 pytest gates; sanitized `modal_halo_runner.py` published with the writeup), Lovable (`lovable` partner track), and HuggingFace Jobs `cpu-xl` (34 HF Jobs total including the 12-row CPU-16 certification).

## Limits

Cold shared-library compilation adds `~0.8 s` per launch (included in measured wall time). Non-ByteLevel-BPE tokenizers or any startup probe mismatch fall back automatically to Hugging Face `tokenizers`.

## Acknowledgment

- Rules read and accepted by: `@maxgrev`, 2026-12-02
