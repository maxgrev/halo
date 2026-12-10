# Submission

## Track

- Track: `opt-gpt-oss`
- Model: `openai/gpt-oss-20b`
- Category: `tokenization`
- Reference row: `gpt-oss-20b-tokenization-cpu16`
- Partner tracks: `modal`, `lovable`
- Team lead: `@maxgrev`
- Branch of the public fork that holds the final code: `submit-gpt-oss`

## Result

On 16 pinned CPUs running official 3-repeat `scripts/benchmarks/reference/compare.py` on commit `a976e787594f` against base commit `d18283633f241412d888c2d9a3c3858698be38bd`, median tokenization throughput on `gpt-oss-20b-tokenization-cpu16` rose from `1,342,187.6` to `13,711,380.7 text-tokens/s`, a `10.216x` (`+921.6%`) speedup. Complete launch-to-exit wall time dropped from `110.3 s` to `41.9 s`. Every official check passed with `kit_modified: false`: `inputs`, bit-exact `batch_digests`, `cold_launches`, and `whole_launch`. All 18 Halo convention suites passed (`205 passed`, `4,055 subtests passed`, `0 failed`) with 0 uncatalogued `HALO_*` switches.

## What changed and why

Stock Halo preparation runs Python multiprocess `datasets.map` workers around Rust `tokenizers` and serializes Arrow chunks across processes. Our modular engine in `halo/data/preprocessed/_fast_bpe_native.py` (`1,366` lines) plus five standalone `.c` and `.h` files under `halo/data/preprocessed/_csrc/` compiles a process-private C11 and OpenMP shared library on first use, extracts Parquet text columns directly into contiguous C byte buffers, runs an exact ASCII state machine with automatic per-row `libpcre2-8` JIT fallback for any byte `>= 0x80`, encodes BPE via a 16-byte direct-slot merge table and 4-tuple cache, and validates token IDs row-for-row against `tokenizer.backend_tokenizer`.

## How to reproduce

Run inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on 16 pinned CPUs:

```bash
python scripts/benchmarks/reference/compare.py run gpt-oss-20b-tokenization-cpu16 \
  --base d18283633f241412d888c2d9a3c3858698be38bd --repeats 3
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-tokenization-cpu16
```

## Platforms used

- Modal (`modal` partner track): CPU-4 unit and parity verification gates; total campaign Modal GPU cost is `$230.84` in `.mahtan/state.db`.
- Lovable (`lovable` partner track): public zero-login writeup, Mahtan experiment explorer, and Halo `compare.py` `result.json` viewer.
- HuggingFace Jobs (`cpu-xl`): official 16-CPU 3-repeat 9-row certification (`$1.35` across 3 `cpu-xl` shards for `opt-prep-v2`, `$88.61` campaign HF Jobs cost across 31 billed jobs).

## What it builds on

Upstream Halo `1.3.0` at commit `d18283633f241412d888c2d9a3c3858698be38bd`, PyArrow, and system `libpcre2-8` inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.

## Limits

- Cold compilation into a process-private temporary directory adds about `0.8 s` per launch, included in the `41.9 s` wall time.
- Tokenizers outside ByteLevel-BPE or failing the built-in edge-case validator fall back to Hugging Face `tokenizers`.

## Acknowledgment

- Rules read and accepted by: `@maxgrev`, 2026-12-02
