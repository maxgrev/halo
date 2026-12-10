# Submission

## Track

- Track: `opt-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Category: `tokenization`
- Reference row: `qwen3-4b-tokenization-cpu16`
- Partner tracks: `modal`, `lovable`
- Team lead: `@maxgrev`
- Branch of the public fork that holds the final code: `submit-hf`

## Result

On 16 pinned CPUs running official 3-repeat `scripts/benchmarks/reference/compare.py` on commit `a976e787594f` against base commit `d18283633f241412d888c2d9a3c3858698be38bd`, median tokenization throughput on `qwen3-4b-tokenization-cpu16` rose from `1,253,362.9` to `11,924,044.9 text-tokens/s`, a `9.514x` (`+851.4%`) speedup. Complete launch-to-exit wall time dropped from `115.5 s` to `40.0 s`. Every official check passed with `kit_modified: false`: `inputs`, bit-exact `batch_digests`, `cold_launches`, and `whole_launch`. On the companion `qwen3-4b-data-processing-cpu16` row, throughput rose from `1,228.9` to `9,547.5 rows/s` (`7.769x`, launch wall `113.9 s` to `42.1 s`). All 18 Halo convention suites passed (`205 passed`, `4,055 subtests passed`, `0 failed`).

## What changed and why

Qwen3-4B uses standard ByteLevel-BPE with a Unicode `NFC` normalizer. Our C11 fast-path verifies ASCII and NFC-invariant rows (`CCC == 0 && NFC_QC == Yes`) directly inside our modular C11, OpenMP, and PCRE2-JIT engine (`halo/data/preprocessed/_fast_bpe_native.py` and five `.c` and `.h` files under `halo/data/preprocessed/_csrc/`). Remaining non-ASCII rows fall back strictly to `backend_tokenizer.normalizer.normalize_str(row_str)` in the Rust `tokenizers` crate so token IDs remain bit-exact with Hugging Face `tokenizers`.

## How to reproduce

Run inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on 16 pinned CPUs:

```bash
python scripts/benchmarks/reference/compare.py run qwen3-4b-tokenization-cpu16 \
  --base d18283633f241412d888c2d9a3c3858698be38bd --repeats 3
python scripts/benchmarks/reference/compare.py measure qwen3-4b-tokenization-cpu16
```

## Platforms used

- Modal (`modal` partner track): CPU-4 unit and parity verification gates; total campaign Modal GPU cost is `$230.84` in `.mahtan/state.db`.
- Lovable (`lovable` partner track): public zero-login writeup, Mahtan experiment explorer, and Halo `compare.py` `result.json` viewer.
- HuggingFace Jobs (`cpu-xl`): official 16-CPU 3-repeat 9-row certification (`$1.35` across 3 `cpu-xl` shards for `opt-prep-v2`, `$88.61` campaign HF Jobs cost across 31 billed jobs).

## What it builds on

Upstream Halo `1.3.0` at commit `d18283633f241412d888c2d9a3c3858698be38bd`, PyArrow, and system `libpcre2-8` inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.

## Limits

- Cold compilation into a process-private temporary directory adds about `0.8 s` per launch, included in the `40.0 s` wall time.
- Non-ASCII rows that are not NFC-invariant fall back strictly to `backend_tokenizer.normalizer.normalize_str(row_str)` in the Rust `tokenizers` crate before PCRE2-JIT pre-tokenization.

## Acknowledgment

- Rules read and accepted by: `@maxgrev`, 2026-12-02
