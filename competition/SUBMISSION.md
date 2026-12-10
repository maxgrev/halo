# Submission

## Track

- Track: `opt-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Category: `async-rl`
- Reference row: `nemotron-3.5-lightning-offline-grpo-ep8`
- Partner tracks: `modal`, `lovable`
- Team lead: `@maxgrev`
- Branch of the public fork that holds the final code: `submit-nemotron`

## Result

On 8 NVIDIA H200 GPUs running official 3-repeat `scripts/benchmarks/reference/compare.py` on pruned commit `f7169bbfb590` against base commit `d18283633f241412d888c2d9a3c3858698be38bd`, median steady-state throughput on `nemotron-3.5-lightning-offline-grpo-ep8` rose from `5.0048` to `30.2266 samples/s/GPU`. That is a `6.040x` (`+504.0%`, exact `6.0395x`) steady-state speedup, cutting median step time from `1,598.5 ms` to `264.7 ms`. Launch time to step 1 fell from `61.0 s` to `57.3 s`, time to window fell from `67.8 s` to `59.8 s`, and complete launch-to-exit wall time dropped from about `230 s` to about `96 s`, a `2.40x` end-to-end launch speedup. Peak allocated HBM moved from `44.2 GiB` to `100.1 GiB` (`107.2` to `107.4 GiB` reserved).

Point `6144x8` names the UltraFeedback completion-length cap over a 512-token prompt cap; real completions in the pinned 2,048-group rollout set have a median of 333 tokens and a maximum of 1,110 tokens. All four official checks passed with `kit_modified: false` and `378/378` parameters stepped: `finite_loss`, `batch_digests`, `step1_loss`, and `loss_mean`. Across all three head repeats, `step1_loss` was deterministic at `-0.1207382455` against baseline `-0.1206436455`, inside tolerance `[-0.121850, -0.119437]`. Mean loss was `-0.159753` against `-0.159305` at baseline. A 2x2 causality ablation on `f7169bbf` shows `1.897x` for packing alone, `2.742x` for the pruned EP8 stack alone, and `6.040x` combined (`+16.1%` superlinear synergy). Off-row batch stress passed up to `6144x32` with zero OOMs (`36.59` samples/s at `63.0 GiB` on `6144x16`, `36.17` at `86.1 GiB` on `6144x32`). Supplementary 4-point SFT on `f7169bbf` (`1k`, `4k`, `8k`, `32k`) reached a `2.573x` geometric mean.

## What changed and why

Pruning cut runtime additions 39% to `+20,238` lines across 49 files, cut test additions 55% to `+7,524` lines, collapsed 152 internal toggles to 5 catalogued `HALO_*` switches, passed `ruff@0.9.10` and all Halo convention suites with 0 failures, and raised throughput from `5.966x` to `6.040x`:

- Packed variable-length offline GRPO forward in `halo/trainers/grpo/packed_forward.py` and `logprob_scoring.py` strips padding before the 52-layer backbone, uses FlashAttention-3 `flash_attn_varlen_func`, and defers `head_projector` scoring.
- Fused Triton Nemotron-H kernels in `halo/kernels/nemotron_ssd.py`, `fused_relu2.py`, `nemotron_router.py`, and `fused_rmsnorm_residual.py` replace the Mamba-2 scan, gated RMSNorm, ReLU-squared, and sigmoid-biased top-k router while preserving packed boundaries via `seq_idx`.
- Adaptive direct-grad execution, fixed-capacity `save_recv_x`, single-pass Triton DeepEP wire padding, and MoE launch-ahead pacing at depth 4 cut recompute and host-ahead stalls (`E0053`, `+3.72%`).
- Rank-uniform `window=6` deferred expert weight-gradient flushing, a split FSDP2 backward prefetch tail that unblocks Hopper `sm_90` multi-tensor `AdamWBF16`, and NVLink NCCL scalar reductions deliver a further `+5.89%` while cutting peak HBM from `116.2` to `100.1 GiB` (`E0054`).

## How to reproduce

Run inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on 8 NVIDIA H200 GPUs:

```bash
python scripts/benchmarks/reference/compare.py run nemotron-3.5-lightning-offline-grpo-ep8 \
  --base d18283633f241412d888c2d9a3c3858698be38bd --repeats 3
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-offline-grpo-ep8 \
  --point 6144x8
```

## Platforms used

- Modal (`modal` partner track): persistent `mahtan-halo-cache` volume, CPU-4 pytest gates, 1x H200 verification, 8x H200 PyTorch profiler traces, and 8x H200 SFT certifications; total campaign Modal GPU cost is `$230.84` in `.mahtan/state.db`.
- Lovable (`lovable` partner track): public zero-login interactive writeup, Mahtan 54-experiment explorer, and drag-and-drop `compare.py` `result.json` viewer.
- Nebius AI Cloud VMs (disclosed compute, not Token Factory): 8x H200 Spot VMs for R1/R2c/R3 A/B/B/A brackets and pre-prune verification; cost is `$145.97` in `.mahtan/state.db`.
- HuggingFace Jobs (`h200x8`): final pruned `f7169bbf` official 3-repeat `6.040x` certification (`$15.47`) plus stress, 2x2 ablation, and 4-point SFT (`$19.25`). RunPod (`$32.80`) and Vast.ai (`$3.24`) ran early Phase 2 profiling.

## What it builds on

Upstream Halo `1.3.0` at commit `d18283633f241412d888c2d9a3c3858698be38bd`, PyTorch `2.11.0+cu130`, Triton, FlashAttention-3, and DeepEP inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.

## Limits

- Peak allocated HBM rises from `44.2 GiB` to `100.1 GiB` at `6144x8` on 140 GiB H200 GPUs; at larger batch sizes (`6144x16`, `6144x32`) or on 80 GiB H100 GPUs, the adaptive HBM guard automatically steps down direct-grad layers.
- Complete launch wall-time speedup is about `2.40x` against `6.040x` steady-state because startup and weight loading take `57` to `61 s`.
- Multi-node expert parallelism and downstream RL convergence beyond 100 steps were not tested.

## Acknowledgment

- Rules read and accepted by: `@maxgrev`, 2026-12-02
