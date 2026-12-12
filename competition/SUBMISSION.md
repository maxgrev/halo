# Submission

## Track

- Track: `opt-mistral` (`tokenization`, row `mistral-small-4-tokenization-cpu16`)
- Model: `mistralai/Mistral-Small-4-119B-2603`
- Partner tracks: `modal`, `lovable` | Team lead: `@maxgrev`
- Public fork branch: `submit-mistral` (base `d18283633f241412d888c2d9a3c3858698be38bd`)

## Result

Official 3-repeat `compare.py` on 16 pinned CPUs (HF Jobs `cpu-xl`, commit `a976e787594f`, `kit_modified: false`, `run.hardware: ""` per Halo issue #449 / CPU-only FAQ): throughput rose from 1,361,591.8 to 13,413,537.3 text-tokens/s (`9.851x`, launch wall `111.9 s` to `41.0 s`). All 4 official checks passed (`inputs`, bit-exact `batch_digests`, `cold_launches`, `whole_launch`). Companion certified 3-repeat `mistral-small-4-data-processing-cpu16` on identical commit `a976e787`: `1,548.4` to `11,443.0 rows/s` (`7.390x`, `4/4` checks, committed under `competition/artifacts/mistral-small-4-data-processing-cpu16_result.json`).

## What changed and why

Modular C11 + OpenMP + `libpcre2-8` engine (`4,761` runtime lines across `halo/data/preprocessed/_fast_bpe_native.py` and five `.c`/`.h` files under `halo/data/preprocessed/_csrc/`, `0` uncatalogued `HALO_*` flags, all 18 Halo convention suites passing). Compiles into a process-private temporary directory on first use and validates token IDs row-for-row against `tokenizer.backend_tokenizer` before accepting output.

- **Model-specific behavior (`opt-mistral`):** Tekken / o200k-family 131k-vocab ByteLevel-BPE (no normalizer): matched C11 pre-tokenizer DFA with per-row `libpcre2-8` JIT fallback for bytes `>= 0x80`, OpenMP BPE merge table, and exact C11 BFD packer.
- **Shared implementation note:** Tracks `opt-gpt-oss`, `opt-mistral`, `opt-inkling`, `opt-hf`, and `opt-gemma` share this `_csrc/` engine (uniqueness credit shared once across the five CPU tracks).

## Reproduce

Inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on 16 pinned CPUs:

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-tokenization-cpu16
python scripts/benchmarks/reference/compare.py run mistral-small-4-tokenization-cpu16 \
  --base d18283633f241412d888c2d9a3c3858698be38bd --repeats 3
```

## Platforms, attribution, and limits

- **Platforms:** Modal (`modal` partner track, 172 of 247 governed campaign jobs including CPU-4/16 pytest gates; sanitized `modal_halo_runner.py` published with the writeup), Lovable (`lovable` partner track, public writeup and tools), and HuggingFace Jobs `cpu-xl` (34 HF Jobs total including the 12-row CPU-16 certification).
- **Builds on:** Original Halo 1.3.0 C11/Python implementation (`builds_on: []`) using upstream `hopper-1.3.0` PyArrow, Hugging Face `tokenizers`, and system `libpcre2-8`.
- **Limits:** Cold shared-library compilation adds `~0.8 s` per launch (included in measured wall time). Non-ByteLevel-BPE tokenizers or any validation mismatch fall back automatically to Hugging Face `tokenizers`.

## Acknowledgment

- Rules read and accepted by: `@maxgrev`, 2026-12-02
