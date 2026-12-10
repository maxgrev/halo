# Submission

## Track

- Track: `opt-gemma`
- Model: `google/gemma-4-26B-A4B-it`
- Category: `data-processing`
- Reference row: `gemma4-26b-a4b-data-processing-cpu16`
- Partner tracks: `modal`, `lovable`
- Team lead: `@maxgrev`
- Branch of the public fork that holds the final code: `submit-gemma`

## Result

On 16 pinned CPUs running official 3-repeat `scripts/benchmarks/reference/compare.py` on commit `a976e787594f` against base commit `d18283633f241412d888c2d9a3c3858698be38bd`, median data-processing throughput on `gemma4-26b-a4b-data-processing-cpu16` rose from `1,292.5` to `2,440.8 rows/s`, a `1.889x` (`+88.9%`) speedup. Complete launch-to-exit wall time dropped from `113.2 s` to `76.9 s`. Every official check passed with `kit_modified: false`: `inputs`, bit-exact `batch_digests`, `cold_launches`, and `whole_launch`. All 18 Halo convention suites passed (`205 passed`, `4,055 subtests passed`, `0 failed`).

## What changed and why

Gemma 4 uses a SentencePiece-style Metaspace tokenizer rather than ByteLevel-BPE. Our validator in `halo/data/preprocessed/_fast_bpe_native.py` detects that schema automatically and keeps Hugging Face `tokenizers` for bit-exact Gemma token IDs, while replacing Halo's multiprocess `datasets.map` serialization and Python best-fit-decreasing packing with single-process parallel Parquet extraction, direct Arrow `InMemoryTable` output, and a zero-copy C11 exact BFD packer modularized under `halo/data/preprocessed/_csrc/`.

## How to reproduce

Run inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on 16 pinned CPUs:

```bash
python scripts/benchmarks/reference/compare.py run gemma4-26b-a4b-data-processing-cpu16 \
  --base d18283633f241412d888c2d9a3c3858698be38bd --repeats 3
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-data-processing-cpu16
```

## Platforms used

- Modal (`modal` partner track): CPU-4 verification gates; total campaign Modal GPU cost is `$230.84` in `.mahtan/state.db`.
- Lovable (`lovable` partner track): public zero-login writeup, Mahtan experiment explorer, and Halo `compare.py` `result.json` viewer.
- HuggingFace Jobs (`cpu-xl`): official 16-CPU 3-repeat 9-row certification (`$1.35` across 3 `cpu-xl` shards for `opt-prep-v2`, `$88.61` campaign HF Jobs cost across 31 billed jobs).

## What it builds on

Upstream Halo `1.3.0` at commit `d18283633f241412d888c2d9a3c3858698be38bd`, PyArrow, and Hugging Face `tokenizers` inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.

## Limits

- Tokenization stays on Hugging Face `tokenizers` for Gemma 4's Metaspace grammar, capping total speedup below the `7.6x` to `10.6x` ByteLevel-BPE tracks.
- Gemma 4 GPU training rows are not modified in this track.

## Acknowledgment

- Rules read and accepted by: `@maxgrev`, 2026-12-02
