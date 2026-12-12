# Submission

## Track

- Track: `opt-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Category (optimization tracks): `async-rl`
- Reference row (optimization tracks): `nemotron-3.5-lightning-offline-grpo-ep8`
- Best-use tracks: `modal`, `lovable`
- Team lead: `@maxgrev`
- Branch of the public fork that holds the final code: `submit-nemotron`

## What changed and why

Pruned pure-BF16 optimization stack on base `d18283633f241412d888c2d9a3c3858698be38bd` (`+20,238` runtime lines across 49 files, 5 catalogued `HALO_*` flags, `0` ruff or convention failures):

- **Packed varlen offline GRPO** (`halo/trainers/grpo/packed_forward.py`, `logprob_scoring.py`) with FlashAttention-3 `flash_attn_varlen_func` and deferred `head_projector` scoring.
- **Fused Triton Nemotron-H kernels** (`halo/kernels/nemotron_ssd.py`, `fused_relu2.py`, `nemotron_router.py`, `fused_rmsnorm_residual.py`) replacing Mamba-2 SSD scan, gated RMSNorm, ReLU-squared, and top-k router while preserving packed document boundaries via `seq_idx`.
- **Adaptive direct-grad, DeepEP transport, and overlap** (`E0053` `+3.72%`, `E0054` `+5.89%`): fixed-capacity `save_recv_x`, depth-4 MoE launch-ahead pacing, rank-uniform `window=6` deferred expert wgrad flush, split FSDP2 prefetch tail unblocking Hopper `sm_90` multi-tensor `AdamWBF16`, and NVLink NCCL scalar collectives.

## Result

Official 3-repeat `compare.py` on 8x NVIDIA H200 (`f7169bbfb590`, `kit_modified: false`, pure BF16, 100 steps, seed 42):

- `6144x8`: `5.0048` -> `30.2266 samples/s/GPU` (`6.040x`, exact `6.0395x`; median step `1,598.5` -> `264.7 ms`; whole launch `~230 s` -> `~96 s`, `~2.40x`; time to step 1 `61.0` -> `57.3 s`; peak allocated HBM `44.2` -> `100.1 GiB`; all 4 checks pass with `378/378` parameters stepped).

Point `6144x8` names the UltraFeedback completion-length cap (median real completion `333` tokens, max `1,110`). Committed supporting diagnostics (`competition/artifacts/nemotron_stress_ablation_sft.json`): matched 2x2 ablation (single-repeat 100-step intermediate cells: `1.897x` packing only, `2.742x` EP8 stack only, `6.040x` combined = `+16.1%` synergy), 20-step head-only batch stress up to `6144x32` with zero OOMs (`63.0 GiB` at `6144x16`, `86.1 GiB` at `6144x32`), and 4 single-launch/side 25-step SFT points (`1k` to `32k`, `2.573x` geomean).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-offline-grpo-ep8 --point 6144x8
```

Needs 8x NVIDIA H200 GPUs inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`; takes about 12 minutes cold (full 3-repeat certification via `compare.py run nemotron-3.5-lightning-offline-grpo-ep8 --base d18283633f241412d888c2d9a3c3858698be38bd --repeats 3`).

## What it builds on

Nothing beyond upstream Halo 1.3.0 (`builds_on: []`) and the PyTorch, Triton, FlashAttention-3, and DeepEP packages inside `hopper-1.3.0`. Campaign governed by our private Mahtan workbench across 247 jobs: Modal (`modal` partner track, 172 jobs / `33.79` GPU-hours across 86 recorded GPU leases, 64.4 GB cache volume; sanitized `modal_halo_runner.py` published with the writeup), Lovable (`lovable` partner track), HF Jobs (34), RunPod (21), Nebius Spot VMs (13, not Token Factory), Brev (4), and Vast.ai (3).

## Limits

Submitted GPU numbers establish NVIDIA H200 SXM (`139.81 GiB` HBM, `sm_90`) behavior; 80 GiB H100 and Blackwell (`sm_100`) rely on the adaptive HBM guard and were not benchmarked end-to-end. Whole-launch speedup is `~2.40x` due to `57-61 s` startup and model load. Multi-node EP and RL reward convergence past 100 steps were not tested.

## Acknowledgment

- Rules read and accepted by: `@maxgrev`, 2026-12-02
