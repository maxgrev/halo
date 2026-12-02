# Submission

## Track

- Track: `opt-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Category: `sft-step-time`
- Reference row: `nemotron-3.5-lightning-sft-ep8`
- Best-use tracks: `modal`
- Team lead: `@maxgrev`
- Branch of the public fork that holds the final code: `work`

## Result

On Modal 8 NVIDIA H200 GPUs, median throughput on `nemotron-3.5-lightning-sft-ep8` at sequence length 4,096 and batch size 1 rose from 6,365.5 to 11,521.8 tokens/s/GPU (cluster throughput 92,174 tokens/s, step time 643.5 ms down to 355.5 ms). Median step throughput reached a 1.810x speedup, or +81.0%, well outside the 1.0% noise margin. The run used `scripts/benchmarks/reference/compare.py` with 3 alternating repeats per side after 2 warm-up launches, 25 steps per launch, seed 42 and `HuggingFaceH4/ultrachat_200k`. Peak allocated memory per GPU moved from 36.36 GiB to 51.73 GiB on 139.81 GiB H200 GPUs. Peak reserved memory moved from 46.77 GiB to 60.56 GiB, leaving 79.2 GiB of free HBM per GPU.

Every `compare.py` provenance and parity check passed with `kit_modified: false` and `head_changed_during_run: false`. Both sides stepped 378 parameters and matched batch digests and row ordering across all 8 ranks. Step-1 loss was 1.231664 at baseline and 1.230285 across all 3 head repeats, a 0.112% difference against the 1.0% band. Zero steps fell outside `loss_band`, and mean loss over steps 2 through 25 was 0.925922 at baseline versus 0.925713 with the change, a 0.023% difference against the 0.5% allowance. Median gradient norm over steps 2 through 25 was 1.0468 at baseline versus 1.0455 with the change.

Eleven points of `nemotron-3.5-lightning-sft-ep8` remain pending measurement: lengths 1,024, 2,048, 8,192, 16,384 and 32,768 at batch 1 and largest fitting batch, plus 4,096 at batch max. Their canonical datasets are pre-baked on the Modal cache volume. On 1 NVIDIA H200 with LoRA `r=32` and `lora_alpha=64` over 25 packed 4,096-token FineWeb-Edu steps, `sft.py` throughput rose from 7,248.6 to 11,850.0 tokens/s (1.6348x). In-process A/B/B/A reached 1.8127x at 4k and 1.8118x at 8k. Step-1 loss matched within 0.037% (2.728 versus 2.729) and mean loss differed by 0.121%.

| Benchmark | Baseline | With change | Speedup | Repeats per side |
|---|---:|---:|---:|---:|
| **Official `compare.py` `nemotron-3.5-lightning-sft-ep8`, 8x H200, seq 4k, batch 1** | **6,365.5 tok/s/GPU** (6,365.5 / 6,377.0 / 6,351.1) | **11,521.8 tok/s/GPU** (11,517.4 / 11,639.5 / 11,521.8) | **1.810x** | **3 launches (25 steps each)** |
| End-to-end 25-step `sft.py`, 1x H200 LoRA, seq 4k, batch 1 (Modal) | 7,248.6 tok/s | 11,850.0 tok/s | 1.6348x | 1 run (25 steps) |
| Interleaved A/B/B/A in-process, 1x H200, seq 4k, batch 1 (Modal) | 7,747.6 tok/s (528.683 ms) | 14,043.7 tok/s (291.660 ms) | 1.8127x | 10 steps (0 recompiles) |
| Interleaved A/B/B/A in-process, 1x H200, seq 8k, batch 1 (Modal) | 8,332.1 tok/s (983.182 ms) | 15,095.8 tok/s (542.667 ms) | 1.8118x | 8 steps (0 recompiles) |
| Null A vs A check, 1x H200, seq 4k, both enabled (Modal) | 293.682 ms | 293.431 ms | 1.0009x | 5 steps (0.09% spread) |
| 1-layer Mamba-2 scan fwd+bwd, 1x H200, seq 4k (Phase 2 RunPod) | 7.165 ms (164.81 ms x23) | 1.583 ms (36.42 ms x23) | 4.53x | 4 steps |
| 1-layer Mamba-2 scan fwd+bwd, 1x H200, seq 8k (Phase 2 RunPod) | 13.656 ms (314.09 ms x23) | 2.821 ms (64.89 ms x23) | 4.84x | 4 steps |
| 1-layer Mamba-2 scan fwd+bwd, 1x H200, seq 8k, 16 packed docs (Phase 2 RunPod) | 14.426 ms (331.80 ms x23) | 3.282 ms (75.49 ms x23) | 4.40x | 4 steps |

Sequential 5-step component ablation on Modal 1 NVIDIA H200 at 4,096 tokens and batch size 1:

| Ablation configuration (1x H200, 4,096 tokens, batch 1) | Median step time | Throughput |
|---|---:|---:|
| All new kernels disabled | 530.390 ms | 7,722.6 tok/s |
| Default stack without cuBLAS+Triton router | 301.575 ms | 13,582.0 tok/s |
| Full stack with cuBLAS+Triton router enabled | 298.512 ms | 13,721.4 tok/s |

Refactoring the router to run FP32 cuBLAS `F.linear` paired with a fused Triton sigmoid-biased top-k kernel cut 3.063 ms per step on 1x H200 while keeping exact FP32 cuBLAS router logits.

Memory-invariance staircase checks ran on both 1x H200 and 8x H200 `ep8` across lengths 1,024 through 16,384 in ascending, descending and shuffled arrival orders. On 8x H200 across both direct-grad and checkpointed lengths, peak reserved memory held fixed at 123,806.0 MiB across all three orders with 0.0 MiB swing. Max per-rank allocated memory across all 8 ranks was 113,037.79 MiB ascending, 112,980.11 MiB descending and 113,013.44 MiB shuffled, a 57.68 MiB routing spread. On 1x H200, allocated and reserved peaks both had 0.0 MiB swing at 89,631.22 MiB allocated and 95,262.0 MiB reserved.

Nine Nemotron-H, optimizer, parallelism and convention pytest suites passed on Modal (235 CPU tests and 30 CUDA kernel parity tests), alongside `ruff check` across all 17 edited files. Hopper `AdamWBF16` multi-tensor bitwise parity (`tensors_per_launch=256`, including resumed state) and all six `packed_flash_varlen` probes also passed on H200. Activation counters recorded 0 hits when disabled and 46 hits for `ssd`, 46 hits for `gated_norm`, 92 hits for `relu2` and 46 hits for `router` when enabled.

## What changed and why

Profiling 8x H200 `ep8` traces exposed two classes of overhead. The first sits in per-layer Nemotron-H Mamba-2, MoE and attention ops; the second sits in Hopper `AdamWBF16`, gradient checkpoint recomputation, router gradient hooks and DeepEP padding.

Eight targeted changes address those paths without altering training math or benchmark configs:

- Fused Triton Mamba-2 SSD V2 chunk scan in `halo/kernels/nemotron_ssd.py`, wired from `halo/models/families/nemotron_h.py`. Saves `dt_out`, `g_cs`, `h_starts` and group-shared `CB = C @ B^T` across forward and backward when grad is enabled (`batch * nt <= 512`), folds `dot_hh` into a single pass of `_ssd_dx_dg_bwd_kernel`, parallelizes `ik` in `_ssd_dBC_bwd_kernel` and isolates packed documents natively via `seq_idx`.
- Zero-copy strided grouped gated RMSNorm in `halo/kernels/nemotron_ssd.py` and fused Triton gateless ReLU-squared in `halo/kernels/fused_relu2.py`, removing intermediate copies and FP32 materializations across 23 Mamba-2 layers, 23 shared MLPs and 23 MoE blocks.
- Hybrid cuBLAS FP32 `F.linear` plus fused Triton sigmoid-biased top-k router in `halo/kernels/nemotron_router.py`, wired into `EPNemotronHMoELayer` in `halo/distributed/expert_parallel/families/nemotron_h.py`.
- FlashAttention `position_ids` packed-sequence memoization in `halo/models/attention/backend_setup.py`, installed in `halo/model_loading/model_preparation.py`, removing repeated host syncs across attention layers.
- Hopper `sm_90` multi-tensor `AdamWBF16` launch support (256 tensors per launch) plus per-step `hparams` and `sr_param_index` caching in `halo/optimizers/adamw_bf16.py`, cutting `optimizer_step` from 56.7 ms to 20.6 ms on 8x H200 while maintaining bitwise parity with the per-parameter kernel.
- Adaptive memory-aware direct-grad checkpoint bypass (`HALO_EP_DIRECT_GC_MAX_TOKENS=8192` on `>= 120 GiB` ZeRO-2 EP GPUs) in `halo/models/gradient_checkpointing.py` and `halo/trainers/parallelism/ep_layers.py`, paired with `RecomputeScope` replay (`_ReplayNemotronFFNAndUnpermute` and `_ReplayNemotronSharedMLP`) in `halo/distributed/expert_parallel/families/nemotron_h.py` for sequences above 8,192 tokens. Eliminates 52 Pass-2 checkpoint recomputes (84.0 ms CPU dispatch and 28.4 ms GPU recompute) when activations fit comfortably in HBM, while preserving full checkpointing at 16k, 32k and `batch max`.
- Per-layer coalesced `async_op=True` FP32 `all_reduce` over DP-averaged router and shared-expert parameters with outer-`GraphTask` end-of-backward flush in `halo/distributed/expert_parallel/moe_layer/grad_sync.py` and `halo/trainers/parallelism/grad_sync.py`, cutting blocking router hook stalls from 19.1 ms to 1.8 ms.
- Single-pass Triton `_pad_rows_to_width_kernel` accepting row-strided inputs directly in `halo/distributed/expert_parallel/deepep/backends.py` and `dispatcher.py`, cutting DeepEP wire copy overhead from 10.6 ms to 4.4 ms.

Every optimization stays gated by environment flags through `halo.env.env_flag`, so verification toggles each path cleanly without reloading weights.

## How to reproduce

Run the official 8-GPU reference comparison against base commit `db5cca3f2f529557a50dc9c76d116469dfbbdb32` inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`:

```bash
python scripts/benchmarks/reference/compare.py run nemotron-3.5-lightning-sft-ep8 \
  --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 \
  --repeats 3 \
  --points 4096x1
```

To reproduce the verified Modal runs on 1x H200 and 8x H200 using our cache volume and runner script:

```bash
/usr/bin/python3 .mahtan/scratch/modal_halo_runner.py cache-prep
/usr/bin/python3 .mahtan/scratch/modal_halo_runner.py refdata-prep
/usr/bin/python3 .mahtan/scratch/modal_halo_runner.py test-cpu
/usr/bin/python3 .mahtan/scratch/modal_halo_runner.py verify-1gpu
/usr/bin/python3 .mahtan/scratch/modal_halo_runner.py bench-ep8 --seq 4096 --batch 1 --repeats 3 --with-staircase
```

On Modal 8 NVIDIA H200 GPUs, `compare.py run` at `4096x1` with 3 repeats plus 2 warm-up launches took 1,070.9 s once canonical data and base `.git` metadata were pre-baked on CPU. The 8x H200 staircase took 110.27 s. Because Modal gVisor fixes `/proc/sys/net/ipv4/ip_local_port_range` at `16000 65535`, the Modal runner binds `torchrun` ports from `15000..15999` in memory without modifying `/workspace`.

## Platforms used

- Modal: hosts the persistent `mahtan-halo-cache` volume at 64.4 GB holding Nemotron-3.5-Lightning weights, FineWeb-Edu 4k, cached base `.git` metadata and all 6 canonical UltraChat lengths 1k through 32k. Modal ran CPU-only `ruff`/`pytest` jobs, 1x H200 verification and smoke parity gates ($1.48 across Phase 2.5 and Phase 3B/3C), 8x H200 step-level profiler traces ($3.88), and governed 8x H200 `ep8` `compare.py` `4096x1` plus staircase certifications ($11.90 Phase 2.5, $11.94 Phase 3C; $30.75 total Modal GPU usage recorded in `.mahtan/state.db`).
- RunPod: ran earlier 1-GPU NVIDIA H200 profiling and Phase 2 validation sessions inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` ($4.83 recorded in `.mahtan/state.db`).
- E2E Networks: queried through Mahtan for H200 spot inventory during capacity planning; no GPU instances were launched there.
- Mahtan: local orchestration workbench that enforces GPU and token budget caps, tracks live cloud leases, summarizes PyTorch profiler traces, runs cross-family code factchecks, records HMAC-signed evidence cells and enforces the 8-cell `training_step` promotion gate (`nemotron_phase3c` promoted 8/8 GREEN).

## What it builds on

Nothing beyond upstream Halo at commit `db5cca3f2f529557a50dc9c76d116469dfbbdb32`, Triton and the upstream `transformers` Nemotron-H modeling implementation inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.

## Limits

- Only the `4096x1` point of `nemotron-3.5-lightning-sft-ep8` has been certified via `compare.py` so far; the remaining 11 required points are pre-baked on cache and need to be measured before final submission.
- Adaptive direct-grad checkpoint bypass increases peak allocated memory at `4096x1` from 36.4 GiB to 51.7 GiB on 140 GiB H200 GPUs and automatically falls back to full `RecomputeScope` checkpointing above 8,192 tokens or on GPUs under 120 GiB.
- Multi-node expert parallelism is not tested.
- No run has trained to a downstream quality metric.
- The fused Triton SSD scan, ReLU-squared, router and DeepEP pad kernels target CUDA GPUs; CPU runs fall back to PyTorch.

## Acknowledgment

- Rules read and accepted by: `@maxgrev`, 2026-12-02
