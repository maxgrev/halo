# Submission

## Track

- Track: `opt-nemotron` (`async-rl`, row `nemotron-3.5-lightning-offline-grpo-ep8`)
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Partner tracks: `modal`, `lovable` | Team lead: `@maxgrev`
- Public fork branch: `submit-nemotron` (base `d18283633f241412d888c2d9a3c3858698be38bd`)

## Result

Official 3-repeat `compare.py` on 8x NVIDIA H200 (`f7169bbfb590`, `kit_modified: false`, pure BF16): steady-state throughput rose from `5.0048` to `30.2266 samples/s/GPU` (`6.040x`, exact `6.0395x`, median step `1,598.5` to `264.7 ms`). Whole launch-to-exit time dropped from about `230 s` to `96 s` (`~2.40x`; time to step 1 `61.0` to `57.3 s`). Peak allocated HBM moved from `44.2` to `100.1 GiB`. All 4 official checks passed (`finite_loss`, `batch_digests`, `step1_loss`, `loss_mean`) with `378/378` parameters stepped.

Point `6144x8` names the UltraFeedback completion-length cap (real rollout completions have median `333` tokens, max `1,110`). Supporting diagnostics on `f7169bbf` (committed under `competition/artifacts/`): a matched 2x2 ablation (single-repeat 100-step intermediate cells: `1.897x` packing only, `2.742x` EP8 stack only, `6.040x` combined = `+16.1%` synergy), 20-step head-only batch stress up to `6144x32` with zero OOMs (`63.0 GiB` at `6144x16`, `86.1 GiB` at `6144x32`), and 4 single-launch/side 25-step SFT points (`1k` to `32k`, `2.573x` geomean).

## What changed and why

Pruned diff is `+20,238` runtime lines across 49 files (`-39%`), 5 catalogued `HALO_*` flags, `0` ruff or convention failures:

- **Packed varlen offline GRPO** (`halo/trainers/grpo/packed_forward.py`, `logprob_scoring.py`) with FlashAttention-3 `flash_attn_varlen_func` and deferred `head_projector` scoring.
- **Fused Triton Nemotron-H kernels** (`halo/kernels/nemotron_ssd.py`, `fused_relu2.py`, `nemotron_router.py`, `fused_rmsnorm_residual.py`) replacing Mamba-2 SSD scan, gated RMSNorm, ReLU-squared, and top-k router while preserving packed boundaries via `seq_idx`.
- **Adaptive direct-grad, DeepEP transport, and overlap** (`E0053` `+3.72%`, `E0054` `+5.89%`): fixed-capacity `save_recv_x`, depth-4 MoE launch-ahead pacing, rank-uniform `window=6` deferred expert wgrad flush, split FSDP2 prefetch tail unblocking Hopper `sm_90` multi-tensor `AdamWBF16`, and NVLink NCCL scalar collectives.

## Reproduce

Inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on 8x NVIDIA H200:

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-offline-grpo-ep8 --point 6144x8
python scripts/benchmarks/reference/compare.py run nemotron-3.5-lightning-offline-grpo-ep8 \
  --base d18283633f241412d888c2d9a3c3858698be38bd --repeats 3
```

## Platforms, attribution, and limits

- **Platforms:** Modal (`modal` partner track, 172 of 247 governed campaign jobs, 64.4 GB cache volume; sanitized `modal_halo_runner.py` published with the writeup), Lovable (`lovable` partner track, public writeup and tools), plus disclosed raw compute on HF Jobs (34 jobs), RunPod (21), Nebius Spot VMs (13, not Token Factory), Brev (4), and Vast.ai (3).
- **Builds on:** Original Halo 1.3.0 implementations (`builds_on: []`) using upstream `hopper-1.3.0` PyTorch, Triton, FlashAttention-3, and DeepEP.
- **Limits:** Submitted GPU numbers establish NVIDIA H200 SXM (`sm_90`) behavior; 80 GiB H100 and Blackwell (`sm_100`) rely on the adaptive HBM guard and were not benchmarked end-to-end. Multi-node EP and RL convergence past 100 steps were not tested.

## Acknowledgment

- Rules read and accepted by: `@maxgrev`, 2026-12-02
