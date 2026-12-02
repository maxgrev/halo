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

On Modal 8 NVIDIA H200 GPUs, median throughput on `nemotron-3.5-lightning-sft-ep8` at sequence length 4,096 and batch size 1 rose from 6,374.8 to 9,487.4 tokens/s/GPU. That is a 1.488x speedup, or +48.8%, well outside the 1.0% noise margin. The run used `scripts/benchmarks/reference/compare.py` with 3 alternating repeats per side after 2 warm-up launches, 25 steps per launch, seed 42 and `HuggingFaceH4/ultrachat_200k`. Peak memory per GPU dropped from 36.36 GiB to 35.96 GiB allocated and from 46.77 GiB to 44.33 GiB reserved.

Every `compare.py` provenance and parity check passed with `kit_modified: false` and `head_changed_during_run: false`. Both sides stepped 378 parameters and matched batch digests and row ordering across all 8 ranks. Step-1 loss was 1.231664 at baseline and 1.230951 across all 3 head repeats, a 0.058% difference against the 1.0% band. Zero steps fell outside `loss_band`, and mean loss over steps 2 through 25 was 0.925953 at baseline versus 0.925879 with the change, a 0.008% difference against the 0.5% allowance.

Eleven points of `nemotron-3.5-lightning-sft-ep8` remain pending measurement: lengths 1,024, 2,048, 8,192, 16,384 and 32,768 at batch 1 and largest fitting batch, plus 4,096 at batch max. Their canonical datasets are pre-baked on the Modal cache volume. On 1 NVIDIA H200 with LoRA `r=32` and `lora_alpha=64` on packed FineWeb-Edu 4,096-token rows over 25 steps, `sft.py` throughput rose from 7,230.0 to 11,835.0 tokens/s, a 1.6369x speedup. Step-1 loss matched at 2.728 and mean loss differed by 0.002%.

| Benchmark | Baseline | With change | Speedup | Repeats per side |
|---|---:|---:|---:|---:|
| **Official `compare.py` `nemotron-3.5-lightning-sft-ep8`, 8x H200, seq 4k, batch 1** | **6,374.8 tok/s/GPU** (6,374.8 / 6,343.5 / 6,387.6) | **9,487.4 tok/s/GPU** (9,487.4 / 9,495.1 / 9,474.0) | **1.488x** | **3 launches (25 steps each)** |
| End-to-end 25-step `sft.py`, 1x H200 LoRA, seq 4k, batch 1 (Modal) | 7,230.0 tok/s (0.57 s/step) | 11,835.0 tok/s (0.35 s/step) | 1.6369x | 1 run (25 steps) |
| Interleaved A/B/B/A in-process, 1x H200, seq 4k, batch 1 (Modal) | 7,785.1 tok/s (526.136 ms) | 13,460.3 tok/s (304.303 ms) | 1.7290x | 10 steps (0 recompiles) |
| Interleaved A/B/B/A in-process, 1x H200, seq 8k, batch 1 (Modal) | 8,258.3 tok/s (991.973 ms) | 14,136.6 tok/s (579.490 ms) | 1.7118x | 8 steps (0 recompiles) |
| Null A vs A check, 1x H200, seq 4k, both enabled (Modal) | 307.077 ms | 306.461 ms | 1.0020x | 5 steps (0.20% spread) |
| 1-layer Mamba-2 scan fwd+bwd, 1x H200, seq 4k (Phase 2 RunPod) | 7.165 ms (164.81 ms x23) | 1.583 ms (36.42 ms x23) | 4.53x | 4 steps |
| 1-layer Mamba-2 scan fwd+bwd, 1x H200, seq 8k (Phase 2 RunPod) | 13.656 ms (314.09 ms x23) | 2.821 ms (64.89 ms x23) | 4.84x | 4 steps |
| 1-layer Mamba-2 scan fwd+bwd, 1x H200, seq 8k, 16 packed docs (Phase 2 RunPod) | 14.426 ms (331.80 ms x23) | 3.282 ms (75.49 ms x23) | 4.40x | 4 steps |

Sequential 5-step component ablation on Modal 1 NVIDIA H200 at 4,096 tokens and batch size 1:

| Ablation configuration (1x H200, 4,096 tokens, batch 1) | Median step time | Throughput |
|---|---:|---:|
| All new kernels disabled | 535.352 ms | 7,651.0 tok/s |
| Default stack: SSD scan, gated norm, ReLU-squared MLP/experts, posids memo | 312.726 ms | 13,097.7 tok/s |
| Default stack plus opt-in `HALO_NEMOTRON_FUSED_ROUTER=1` | 316.540 ms | 12,939.9 tok/s |

The sequential ablation showed the fused Triton router ran 3.814 ms slower than cuBLAS routing at 4,096 tokens. We therefore defaulted `HALO_NEMOTRON_FUSED_ROUTER` to off before the 8x H200 `compare.py` run. That kept the faster default path and preserved exact FP32 cuBLAS router logits across all 8 EP ranks during full fine-tuning.

Memory-invariance staircase checks ran on both 1x H200 and 8x H200 `ep8` across lengths 1,024 through 16,384 in ascending, descending and shuffled arrival orders after a 16,384-token warm-up. On 8x H200, peak reserved memory held fixed at 92,080.0 MiB across all three orders with 0.0 MiB swing. Max per-rank allocated memory across all 8 ranks was 75,732.01 MiB ascending, 75,747.54 MiB descending and 76,066.10 MiB shuffled, a 0.44% routing-load variance. On 1x H200, allocated and reserved peaks both had 0.0 MiB swing at 89,631.22 MiB allocated and 94,922.0 MiB reserved.

All six Nemotron-H and convention pytest suites passed on Modal 1x H200 with 173 tests passing in 86.77 s. All six `packed_flash_varlen` probes passed for `nemotron_h` and `nemotron_h_omni`, and `ruff check` passed with zero issues on all 8 edited files. Activation counters recorded 0 hits when disabled and 46 hits for `ssd`, 46 hits for `gated_norm`, 92 hits for `relu2` across shared MLPs and MoE experts, and 46 hits for `router` when opt-in was enabled.

## What changed and why

Most of a Nemotron-3.5-Lightning training step runs inside 23 Mamba-2 mixer layers, 23 gateless ReLU-squared MoE and shared MLP blocks, and FlashAttention varlen setup under reentrant gradient checkpointing. Stock Halo ran the Mamba-2 scan in Python with `segment_sum` and `einsum`, split packed sequences on the host and copied strided gate slices before gated RMSNorm. It also materialized intermediate ReLU tensors in FP32 autocast and repeated host syncs on `position_ids` during FlashAttention unpadding.

Five targeted changes address those paths without altering model math or configuration keys:

- Fused Triton Mamba-2 SSD chunk scan in `halo/kernels/nemotron_ssd.py`, wired from `halo/models/families/nemotron_h.py`. The kernel runs forward and backward passes at chunk size 64 with native GPU `seq_idx` packed-document isolation, removing host document splits, pad copies and FP32 `segment_sum` traffic.
- Zero-copy strided grouped gated RMSNorm in `halo/kernels/nemotron_ssd.py`, wired from `halo/models/families/nemotron_h.py`. The kernel reads strided `gate` slices directly for `NemotronHRMSNormGated` with `norm_before_gate=False` and fuses forward and backward normalization with gating.
- Fused Triton gateless ReLU-squared kernel in `halo/kernels/fused_relu2.py`, wired into `EPNemotronHMoELayer` in `halo/distributed/expert_parallel/families/nemotron_h.py`, plus `NemotronHMLP` and stock `NemotronHExperts` in `halo/models/families/nemotron_h.py`. Squaring happens in FP32 registers and writes back in the input dtype without materializing an intermediate ReLU tensor.
- FlashAttention `position_ids` packed-sequence memoization in `halo/models/attention/backend_setup.py`, installed in `halo/model_loading/model_preparation.py`. Caching cumulative sequence lengths across attention layers and gradient checkpoint recomputation removes repeated host synchronization.
- Opt-in fused Triton MoE router in `halo/kernels/nemotron_router.py` behind `HALO_NEMOTRON_FUSED_ROUTER` and opt-in shared-expert stream overlap behind `HALO_NEMOTRON_SHARED_OVERLAP` in `halo/distributed/expert_parallel/families/nemotron_h.py`. Both default to off so they do not slow down 4k batch-1 steps.

Every optimization stays gated by environment flags through `halo.env.env_flag`, so verification toggles each kernel without reloading weights.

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
/usr/bin/python3 .mahtan/scratch/modal_halo_runner.py verify-1gpu
/usr/bin/python3 .mahtan/scratch/modal_halo_runner.py bench-ep8 --seq 4096 --batch 1 --repeats 3 --with-staircase
```

On Modal 8 NVIDIA H200 GPUs, `compare.py run` at `4096x1` with 3 repeats plus 2 warm-up launches took 1,075.6 s once canonical data was pre-baked on CPU. The 8x H200 staircase took 92.66 s. Because Modal gVisor fixes `/proc/sys/net/ipv4/ip_local_port_range` at `16000 65535`, the Modal runner binds `torchrun` ports from `15000..15999` in memory without modifying `/workspace`.

## Platforms used

- Modal: hosts the persistent `mahtan-halo-cache` volume at 64.4 GB holding Nemotron-3.5-Lightning weights, FineWeb-Edu 4k and all 6 canonical UltraChat lengths 1k through 32k. Modal ran the CPU prep jobs, the 1x H200 Phase 2.5 suite at 420.53 s for $0.57, and the 8x H200 `ep8` `compare.py` `4096x1` run plus staircase at 1,179.17 s for $11.90. Total Modal GPU usage is $14.02, including an initial 153.27 s gVisor-port check.
- RunPod: ran earlier 1-GPU NVIDIA H200 profiling and Phase 2 validation sessions inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Total recorded RunPod usage in `.mahtan/state.db` is $4.83 across short on-demand sessions terminated after artifact retrieval.
- E2E Networks: queried through Mahtan for H200 spot inventory during capacity planning; no GPU instances were launched there.
- Mahtan: local orchestration harness that enforces usage caps, tracks live GPU leases, runs cross-family code factchecks, records signed evidence cells and enforces the 8-cell `training_step` promotion gate.

## What it builds on

Nothing beyond upstream Halo at commit `db5cca3f2f529557a50dc9c76d116469dfbbdb32`, Triton and the upstream `transformers` Nemotron-H modeling implementation inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.

## Limits

- Only the `4096x1` point of `nemotron-3.5-lightning-sft-ep8` has been measured via `compare.py` so far; the remaining 11 required points are pre-baked on cache and still need to be run before final submission.
- Multi-node expert parallelism is not tested.
- No run has trained to a downstream quality metric.
- The fused Triton SSD scan, ReLU-squared and opt-in router kernels target CUDA GPUs; CPU runs fall back to the existing PyTorch path.
- `HALO_NEMOTRON_FUSED_ROUTER` defaults to off because it ran 3.814 ms slower than cuBLAS routing at 4,096 tokens on 1x H200.

## Acknowledgment

- Rules read and accepted by: `@maxgrev`, 2026-12-02
