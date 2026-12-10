# Submission

## Track

- Track: `opt-inkling`
- Model: `thinkingmachines/Inkling-2-Small`
- Category: `tokenization`
- Reference row: `inkling2-small-tokenization-cpu16`
- Partner tracks: `modal`, `lovable`
- Team lead: `@maxgrev`
- Branch of the public fork that holds the final code: `submit-inkling`

## Result

On 16 pinned CPUs running official 3-repeat `scripts/benchmarks/reference/compare.py` on commit `a976e787594f` against base commit `d18283633f241412d888c2d9a3c3858698be38bd`, median tokenization throughput on `inkling2-small-tokenization-cpu16` rose from `1,330,587.6` to `12,729,367.4 text-tokens/s`, a `9.567x` (`+856.7%`) speedup. Complete launch-to-exit wall time dropped from `119.3 s` to `42.8 s`. Every official check passed with `kit_modified: false`: `inputs`, bit-exact `batch_digests`, `cold_launches`, and `whole_launch`. Because Inkling-2-Mini ships the identical tokenizer, the speedup applies to both models. All 18 Halo convention suites passed (`205 passed`, `4,055 subtests passed`, `0 failed`).

## What changed and why

Stock Halo preparation runs Python multiprocess `datasets.map` workers over Rust `tokenizers` and serializes Arrow batches across processes. Our modular engine in `halo/data/preprocessed/_fast_bpe_native.py` (`1,366` lines) plus five `.c` and `.h` files under `halo/data/preprocessed/_csrc/` compiles a process-private C11 and OpenMP shared library, extracts Parquet strings into contiguous C buffers, runs an exact ASCII state machine with `libpcre2-8` JIT routing for non-ASCII rows, encodes BPE through a 16-byte direct-slot merge table and 4-tuple cache, and verifies row-for-row token parity against `tokenizer.backend_tokenizer`.

## How to reproduce

Run inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on 16 pinned CPUs:

```bash
python scripts/benchmarks/reference/compare.py run inkling2-small-tokenization-cpu16 \
  --base d18283633f241412d888c2d9a3c3858698be38bd --repeats 3
python scripts/benchmarks/reference/compare.py measure inkling2-small-tokenization-cpu16
```

## Platforms used

- Modal (`modal` partner track): CPU-4 verification gates; total campaign Modal GPU cost is `$230.84` in `.mahtan/state.db`.
- Lovable (`lovable` partner track): public zero-login writeup, Mahtan experiment explorer, and Halo `compare.py` `result.json` viewer.
- HuggingFace Jobs (`cpu-xl`): official 16-CPU 3-repeat 9-row certification (`$1.35` across 3 `cpu-xl` shards for `opt-prep-v2`, `$88.61` campaign HF Jobs cost across 31 billed jobs).

## What it builds on

Upstream Halo `1.3.0` at commit `d18283633f241412d888c2d9a3c3858698be38bd`, PyArrow, and system `libpcre2-8` inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.

## Limits

- Cold compilation into a process-private temporary directory adds about `0.8 s` per launch, included in the `42.8 s` wall time.
- GPU training rows for Inkling-2-Mini and Inkling-2-Small are not modified in this track.

## Acknowledgment

- Rules read and accepted by: `@maxgrev`, 2026-12-02
