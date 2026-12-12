# Submission

## Track

- Track: `opt-meta` (`sft-step-time`, row `muse-glimmer-30b-sft-lora-1gpu`)
- Model: `meta-models/Muse-Glimmer-30B`
- Partner tracks: `modal`, `lovable` | Team lead: `@maxgrev`
- Public fork branch: `submit-meta` (base `d18283633f241412d888c2d9a3c3858698be38bd`)

## Result

Official 3-repeat `compare.py` on 1x NVIDIA H200 SXM (`b98a6a99c9fd`, `kit_modified: false`, pure BF16): geometric mean throughput across all 9 points that fit on stock rose from `2,374.0` to `4,364.5 tokens/s/GPU` (`1.8385x`, `+83.85%`; up to `2.929x` at `1k x 1` and `2.135x` at `4k x 1`). Every point beats our pre-prune head `d03f7f86` (`4,364.5` vs `4,313.2 tok/s/GPU`). At `32k x 1`, where stock runs out of memory, our build trains at `3,391.2 tok/s/GPU` in `126.6 GiB`. All 7 official checks passed on every repeat with `728/728` parameters stepped.

When initial pruned commit `0bb3a60c` dropped to `1.6985x`, checking against Mahtan `state.db` traced the regression to `HALO_FUSED_LORA_WGRAD_STREAM_MAX_M=0`, already killed in `E0050` (`-9.17%` at `16k x 1`). Restoring `_lora_wgrad_stream_max_m() = 4096` in `b98a6a99` recovered `+14.0` percentage points and led to our `mahtan gate killed-defaults` release check (`maxgrev/mahtan` commit `c7ba9d0`).

## What changed and why

Pruned diff is `+14,845` runtime lines across 32 files (`-55%`), `0` ruff, convention, or live-H200 branch test failures:

- **Packed fused Triton LoRA projections** (`QKVGate`, `GateUp`) with 4-wide Philox dropout and fused backward sums (`halo/kernels/fused_lora.py`, `halo/models/families/muse_glimmer.py`).
- **Sync-free large-slab fused linear cross-entropy** with exact `tanh` logit softcapping (`halo/kernels/fused_linear_ce.py`), removing the 202k-vocab logit buffer to unlock `32k x 1`.
- **Memory-budgeted selective gradient checkpointing** (`halo/models/gradient_checkpointing.py`) running all 52 layers direct-grad up to `4k x 1` and budgeting direct layers at `8k`–`32k` with `0.0 MiB` staircase variance.
- **Fused sigmoid output gating**, fused RMSNorm-residual updates, 1-launch multi-tensor L2 grad norm, and Hopper `sm_90` multi-tensor `AdamWBF16`.
- **Shared C11 data-preparation engine** (`halo/data/`, `4,761` runtime lines, ~32% of runtime diff) bundled so one branch also covers both Meta CPU-16 rows (`muse-spark-open` `10.096x`, `muse-glimmer-30b` `7.612x` on identical `halo/data/`).

## Reproduce

Inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on 1x NVIDIA H200:

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
python scripts/benchmarks/reference/compare.py run muse-glimmer-30b-sft-lora-1gpu \
  --base d18283633f241412d888c2d9a3c3858698be38bd --repeats 3
```

## Platforms, attribution, and limits

- **Platforms:** Modal (`modal` partner track, 172 of 247 governed campaign jobs, 64.4 GB cache volume; sanitized `modal_halo_runner.py` published with the writeup), Lovable (`lovable` partner track, public writeup and tools), plus disclosed raw compute on NVIDIA Brev (4 VMs; 210.6 min final `b98a6a99` cert), HF Jobs (34), RunPod (21), Nebius Spot VMs (13), and Vast.ai (3).
- **Builds on:** Original Halo 1.3.0 implementations (`builds_on: []`) using upstream `hopper-1.3.0` PyTorch, Triton, FlashAttention-3, and `libpcre2-8`.
- **Limits:** Submitted GPU numbers establish NVIDIA H200 SXM (`sm_90`) behavior (up to `129.3 GiB` allocated); 80 GiB H100 and Blackwell (`sm_100`) rely on the adaptive memory budget and were not benchmarked end-to-end.

## Acknowledgment

- Rules read and accepted by: `@maxgrev`, 2026-12-02
