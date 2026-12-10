# Submission

## Track

- Track: `opt-meta`
- Model: `meta-models/Muse-Glimmer-30B`
- Category: `sft-step-time`
- Reference row: `muse-glimmer-30b-sft-lora-1gpu`
- Partner tracks: `modal`, `lovable`
- Team lead: `@maxgrev`
- Branch of the public fork that holds the final code: `submit-meta`

## Result

On 1 NVIDIA H200 GPU running official 3-repeat `scripts/benchmarks/reference/compare.py` on pruned commit `b98a6a99c9fd` against base commit `d18283633f241412d888c2d9a3c3858698be38bd`, geometric mean throughput across all 9 points that fit on baseline rose from `2,374.0` to `4,364.5 tokens/s/GPU`, a `1.8385x` gain. Single-batch speedups reach `2.929x` at `1k x 1`, `2.321x` at `2k x 1`, `2.135x` at `4k x 1`, `1.876x` at `8k x 1`, and `1.530x` at `16k x 1`. Every max-batch point improved by `1.497x` to `1.581x`, and every single point beat pre-prune `d03f7f86` head throughput (`4,364.5` vs `4,313.2 tok/s/GPU` geomean). At `32k x 1`, our build trained at `3,391.2 tok/s/GPU` in `126.6 GiB` allocated HBM where baseline failed with OOM.

All seven official checks passed on every repeat with `kit_modified: false` and `728/728` parameters stepped: `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, and `loss_mean`. When initial pruned commit `0bb3a60c` dropped to `1.6985x` on HF Jobs, auditing against Mahtan `state.db` traced the regression to `HALO_FUSED_LORA_WGRAD_STREAM_MAX_M=0`, which Mahtan had already killed in `E0050` at `-9.17%` on `16k x 1`. Restoring `_lora_wgrad_stream_max_m() = 4096` in `b98a6a99` recovered `+14.0` percentage points and prompted our new `mahtan gate killed-defaults` release check in `maxgrev/mahtan` commit `c7ba9d0`.

## What changed and why

Pruning reduced the branch diff to `+14,845` runtime lines across 32 files, down `55%` from `4d9adfbc`, and `+3,514` test lines across 9 files, down `79%`. The pruned branch passes `ruff@0.9.10`, all Halo convention suites, and live-H200 branch tests. Four pure BF16 changes drive the gain:

- Packed fused Triton LoRA projections (`QKVGate` and `GateUp`) with 4-wide Philox dropout and fused backward accumulation in `halo/kernels/fused_lora.py` and `halo/models/families/muse_glimmer.py`.
- Sync-free large-slab Fused Linear Cross-Entropy with exact `tanh` logit softcapping in `halo/kernels/fused_linear_ce.py`, removing the full-vocabulary logit buffer and unlocking `32k x 1`.
- Analytical memory-budgeted selective gradient checkpointing in `halo/models/gradient_checkpointing.py`, running all 52 layers direct-grad up to `4k x 1` and budgeting direct attention and MLP layers at `8k` to `32k` with `0.0 MiB` staircase variance.
- Fused sigmoid output gating, fused RMSNorm-residual updates, 1-launch multi-tensor L2 gradient norm, and Hopper `sm_90` multi-tensor `AdamWBF16`.

## How to reproduce

Run inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on 1 NVIDIA H200 GPU:

```bash
python scripts/benchmarks/reference/compare.py run muse-glimmer-30b-sft-lora-1gpu \
  --base d18283633f241412d888c2d9a3c3858698be38bd --repeats 3
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu \
  --point 4096x1
```

## Platforms used

- Modal (`modal` partner track): `1x H200` kernel A/B/B/A brackets, CPU-4 pytest gates, and cached canonical data; total campaign Modal GPU cost is `$230.84` in `.mahtan/state.db`.
- Lovable (`lovable` partner track): public zero-login technical writeup, Mahtan experiment explorer, and Halo `compare.py` `result.json` viewer.
- NVIDIA Brev (disclosed compute, outside `partner_tracks`): `1x H200 SXM` VM `mahtan-muse-h200-v4` at `$22.75` (`$25.77` total across 4 VMs) ran live-H200 tests, the `4096x5` probe, and final 3-repeat `b98a6a99` certification.
- HuggingFace Jobs: earlier `1x H200` `d03f7f86` certification, Sprint 1 probes, and pruned `0bb3a60c` certification at `$15.46` that exposed `E0050`; total campaign HF Jobs cost is `$88.61` across 31 billed jobs.

## What it builds on

Upstream Halo `1.3.0` at commit `d18283633f241412d888c2d9a3c3858698be38bd`, PyTorch `2.11.0+cu130`, Triton, and FlashAttention-3 inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.

## Limits

- Selective direct-grad execution uses up to `129.3 GiB` allocated HBM on a 140 GiB H200 GPU and automatically checkpoints more layers on smaller GPUs.
- Side-stream LoRA weight-gradient overlap at large M slowed `16k x 1` by `-9.17%` in Mahtan A/B testing (`E0050`) and stays capped at `_lora_wgrad_stream_max_m() = 4096`.
- Downstream evaluation quality beyond 25-step benchmark parity was not measured.

## Acknowledgment

- Rules read and accepted by: `@maxgrev`, 2026-12-02
