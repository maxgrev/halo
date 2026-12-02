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

End-to-end Halo SFT throughput on Modal 1 NVIDIA H200 rose from 7,230.0 tokens/s to 11,835.0 tokens/s, a 1.6369x speedup. Median steady step time dropped from 0.57 s to 0.35 s, a 1.6286x speedup. Peak allocated memory dropped from 67.01 GB to 66.39 GB, and peak reserved memory dropped from 67.57 GB to 66.88 GB. Those numbers come from one 25-step run per side of `scripts/training/sft.py` on 1 NVIDIA H200 with 139.81 GB of HBM and PyTorch `2.11.0+cu130` inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. The run trained `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` at revision `a9904d24bcc1d289a1950fa9d2b978c47cf903b9` on packed 4,096-token rows from `HuggingFaceFW/fineweb-edu` (`sample/10BT/000_00000.parquet`). It used batch size 1, grouped GEMM, LoRA with `r=32` and `lora_alpha=64`, reentrant gradient checkpointing and seed 42.

Loss matched across all 25 steps of the `sft.py` run. Step 1 loss was 2.728 at baseline and 2.728 with the change, a relative difference of 0.000000. Over steps 2 through 25, the maximum per-step relative difference was 0.001579 and the mean relative difference was 0.000020. Mean loss over steps 2 through 25 was 2.033958 at baseline and 2.033917 with the change.

The 8-GPU `nemotron-3.5-lightning-sft-ep8` sweep through `scripts/benchmarks/reference/compare.py` across sequence lengths 1,024 through 32,768 at batch size 1 and largest fitting batch is pending and not run yet. Every Phase 2.5 point below comes from the Modal 1 NVIDIA H200 run recorded in `.mahtan/profiles/phase25_modal_h200_report.json` (and the Phase 2 1-layer scan microbenchmarks come from `.mahtan/profiles/phase2_report.json`).

| Benchmark (1x NVIDIA H200, batch 1) | Baseline | With change | Speedup | Repeats per side |
|---|---:|---:|---:|---:|
| End-to-end 25-step `sft.py`, 4,096 tokens, packed FineWeb-Edu (Modal) | 7,230.0 tok/s (0.57 s/step) | 11,835.0 tok/s (0.35 s/step) | 1.6369x | 1 run (25 steps) |
| Interleaved A/B/B/A in-process, 4,096 tokens (Modal) | 7,785.1 tok/s (526.136 ms) | 13,460.3 tok/s (304.303 ms) | 1.7290x | 10 steps (0 recompiles) |
| Interleaved A/B/B/A in-process, 8,192 tokens (Modal) | 8,258.3 tok/s (991.973 ms) | 14,136.6 tok/s (579.490 ms) | 1.7118x | 8 steps (0 recompiles) |
| Null A vs A check, 4,096 tokens, both enabled (Modal) | 307.077 ms | 306.461 ms | 1.0020x | 5 steps (0.20% spread) |
| 1-layer Mamba-2 scan fwd+bwd, 4,096 tokens (Phase 2 RunPod) | 7.165 ms (164.81 ms x23) | 1.583 ms (36.42 ms x23) | 4.53x | 4 steps |
| 1-layer Mamba-2 scan fwd+bwd, 8,192 tokens (Phase 2 RunPod) | 13.656 ms (314.09 ms x23) | 2.821 ms (64.89 ms x23) | 4.84x | 4 steps |
| 1-layer Mamba-2 scan fwd+bwd, 8,192 tokens, 16 packed docs (Phase 2 RunPod) | 14.426 ms (331.80 ms x23) | 3.282 ms (75.49 ms x23) | 4.40x | 4 steps |

Sequential 5-step component ablation on Modal 1 NVIDIA H200 at 4,096 tokens and batch size 1:

| Ablation configuration (4,096 tokens, batch 1) | Median step time | Throughput |
|---|---:|---:|
| All new kernels disabled | 535.352 ms | 7,651.0 tok/s |
| Phase 2 kernels plus patched MoE experts (router disabled) | 312.726 ms | 13,097.7 tok/s |
| All Phase 2.5 kernels enabled (with fused router) | 316.540 ms | 12,939.9 tok/s |

The sequential ablation shows the fused MoE router added 3.814 ms at batch 1 and 4,096 tokens compared with cuBLAS linear routing, while keeping `HALO_NEMOTRON_FUSED_ROUTER` gated for larger EP8 token counts where eliminating FP32 hidden-state copies matters more.

Memory-invariance staircase checks ran 5 steps at each length across 1,024, 2,048, 4,096, 8,192 and 16,384 tokens, then swept ascending, descending and shuffled arrival orders on the same model instance. Per-length allocated peaks rose linearly from 62,338.54 MiB at 1,024 tokens to 89,631.22 MiB at 16,384 tokens with 0.0 MiB step-to-step swing at every length. Arrival-order peaks matched at 89,631.22 MiB allocated and 94,922.0 MiB reserved across ascending, descending and shuffled sweeps (0.0 MiB swing).

All six Nemotron-H and convention pytest suites passed on the Modal 1 NVIDIA H200 run, with 173 tests passing in 86.77 s. All six `packed_flash_varlen` probes passed for `nemotron_h` and `nemotron_h_omni`, and `ruff check` passed with zero issues on all 8 modified and added files. Activation counters recorded 0 hits when disabled and 46 hits for `ssd`, 46 hits for `gated_norm`, 92 hits for `relu2` (shared MLPs and MoE experts) and 46 hits for `router` when enabled across one forward and reentrant checkpoint backward pass of the 23 Mamba and 23 MoE layers.

## What changed and why

Most of a Nemotron-3.5-Lightning training step runs inside 23 Mamba-2 mixer layers, 23 gateless ReLU-squared MoE and shared MLP blocks, and FlashAttention varlen setup under reentrant gradient checkpointing. Stock Halo ran the Mamba-2 scan in Python with `segment_sum` and `einsum`, split packed sequences on the host, copied strided gate slices before gated RMSNorm, materialized intermediate ReLU tensors in FP32 autocast, cast hidden states to FP32 for routing and repeated host syncs on `position_ids` during FlashAttention unpadding.

Five targeted changes address those paths without altering model math or configuration keys:

- Fused Triton Mamba-2 SSD chunk scan in `halo/kernels/nemotron_ssd.py`, wired from `halo/models/families/nemotron_h.py`. The kernel runs forward and backward passes at chunk size 64 with native GPU `seq_idx` packed-document isolation, removing host document splits, pad copies and FP32 `segment_sum` traffic.
- Zero-copy strided grouped gated RMSNorm in `halo/kernels/nemotron_ssd.py`, wired from `halo/models/families/nemotron_h.py`. The kernel reads strided `gate` slices directly for `NemotronHRMSNormGated` with `norm_before_gate=False` and fuses forward and backward normalization with gating.
- Fused Triton gateless ReLU-squared kernel in `halo/kernels/fused_relu2.py`, wired into `EPNemotronHMoELayer` in `halo/distributed/expert_parallel/families/nemotron_h.py`, plus `NemotronHMLP` and stock `NemotronHExperts` in `halo/models/families/nemotron_h.py`. Squaring happens in FP32 registers and writes back in the input dtype without materializing an intermediate ReLU tensor.
- Fused Triton MoE router in `halo/kernels/nemotron_router.py`, wired into `EPNemotronHMoELayer._route_hidden_states` in `halo/distributed/expert_parallel/families/nemotron_h.py`, alongside an opt-in shared-expert stream overlap flag (`HALO_NEMOTRON_SHARED_OVERLAP`, off by default). The router fuses BF16-to-FP32 linear projection and sigmoid biased top-k selection without allocating an FP32 copy of hidden states.
- FlashAttention `position_ids` packed-sequence memoization in `halo/models/attention/backend_setup.py`, installed in `halo/model_loading/model_preparation.py`. Caching cumulative sequence lengths across attention layers and gradient checkpoint recomputation removes repeated host synchronization.

Every optimization stays gated by environment flags (`HALO_NEMOTRON_KERNELS`, `HALO_NEMOTRON_SSD`, `HALO_NEMOTRON_GATED_NORM`, `HALO_FUSED_RELU2`, `HALO_NEMOTRON_FUSED_ROUTER`, `HALO_NEMOTRON_BF16_ROUTER`, `HALO_NEMOTRON_SHARED_OVERLAP` and `HALO_FLASH_POSIDS_MEMO`) through `halo.env.env_flag`, allowing zero-reload A/B toggling during verification.

## How to reproduce

Run the official 8-GPU reference comparison against base commit `db5cca3f2f529557a50dc9c76d116469dfbbdb32` inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`:

```bash
python scripts/benchmarks/reference/compare.py run nemotron-3.5-lightning-sft-ep8 \
  --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 \
  --repeats 3 \
  --points all
```

That full `ep8` reference command needs 8 NVIDIA H200 GPUs on one node and has not been timed yet. To reproduce the verified 1-GPU H200 suite through Modal, warm the shared `/scratch` cache volume once on CPU and run the 1-GPU verification job:

```bash
/usr/bin/python3 .mahtan/scratch/modal_halo_runner.py cache-prep
/usr/bin/python3 .mahtan/scratch/modal_halo_runner.py verify-1gpu
```

On 1 NVIDIA H200, the full verification script took 420.53 s once weights and the packed 4,096-token dataset were cached (63.43 GB on `mahtan-halo-cache`). It runs `ruff check`, all 173 unit and CUDA tests, `packed_flash_varlen` probes, 4-kernel activation proof, interleaved A/B/B/A benchmarks, component ablation, 1k through 16k memory staircase and 25-step base-vs-head `sft.py`.

## Platforms used

- Modal: hosts the persistent `mahtan-halo-cache` volume (63.43 GB holding Nemotron-3.5-Lightning weights and the packed FineWeb-Edu 4k dataset) and ran the CPU `cache-prep` job (63.38 s) plus the Mahtan-governed 1 NVIDIA H200 Phase 2.5 verification suite (420.53 s wall time, roughly $0.57 total including an initial 29.3 s overlay check). The 8x H200 `ep8` `compare.py` sweep is scripted in `.mahtan/scratch/modal_halo_runner.py` and ready to run next.
- RunPod: ran the earlier 1-GPU NVIDIA H200 profiling and Phase 2 validation sessions inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Total recorded RunPod usage in `.mahtan/state.db` is $4.83 across short on-demand sessions terminated after artifact retrieval.
- E2E Networks: queried through Mahtan for H200 spot inventory during capacity planning; no GPU instances were launched there.
- Mahtan: local orchestration harness that enforces spend caps, tracks live GPU leases, runs cross-family code factchecks, records signed evidence cells and gates verification runs.

## What it builds on

Nothing beyond upstream Halo (`whitecircle/halo` at `db5cca3f2f529557a50dc9c76d116469dfbbdb32`), Triton and the upstream `transformers` Nemotron-H modeling implementation inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.

## Limits

- The 8-GPU `nemotron-3.5-lightning-sft-ep8` sweep via `compare.py` across sequence lengths 1,024 through 32,768 at batch size 1 and largest fitting batch with 3 repeats per side is not run yet.
- Measured results so far cover 1 NVIDIA H200 with LoRA (`r=32`, `lora_alpha=64`) at sequence lengths 1,024 through 16,384 (memory staircase) and 4,096 and 8,192 (throughput) on FineWeb-Edu 10BT. Full-parameter 8-GPU training, multi-node expert parallelism and 32,768-token steps are not measured yet.
- In 5-step sequential 1-GPU ablation at 4,096 tokens, `HALO_NEMOTRON_FUSED_ROUTER=1` measured 3.814 ms slower than cuBLAS routing (`316.540 ms` vs `312.726 ms`); it needs EP8 multi-batch testing to decide whether it stays default-on or moves to opt-in before final review.
- The 25-step end-to-end `sft.py` comparison was a single run per side; multi-repeat variance on `sft.py` is not measured yet.
- No run has trained to a downstream quality metric.
- The fused Triton SSD scan, ReLU-squared and router kernels target CUDA GPUs; CPU runs fall back to the existing PyTorch path.

## Acknowledgment

- Rules read and accepted by: `@maxgrev`, 2026-12-02
