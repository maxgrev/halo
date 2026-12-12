# Submission

## Track

- Track: `opt-meta`
- Model: `meta-models/Muse-Glimmer-30B`
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `muse-glimmer-30b-sft-lora-1gpu`
- Best-use tracks: `modal`, `lovable`
- Team lead: `@maxgrev`
- Branch of the public fork that holds the final code: `submit-meta`

## What changed and why

Pruned pure-BF16 LoRA (`r=64`) optimization stack on base `d18283633f241412d888c2d9a3c3858698be38bd` (`+14,845` runtime lines across 32 files, `0` ruff, convention, or live-H200 branch test failures):

- **Packed fused Triton LoRA projections** (`QKVGate`, `GateUp`) with 4-wide Philox dropout and fused backward sums (`halo/kernels/fused_lora.py`, `halo/models/families/muse_glimmer.py`).
- **Sync-free large-slab fused linear cross-entropy** with exact `tanh` logit softcapping (`halo/kernels/fused_linear_ce.py`), removing the 202k-vocab logit buffer to unlock `32k x 1`.
- **Memory-budgeted selective gradient checkpointing** (`halo/models/gradient_checkpointing.py`) running all 52 layers direct-grad up to `4k x 1` and budgeting direct layers at `8k`-`32k` with `0.0 MiB` staircase variance.
- **Fused sigmoid output gating**, fused RMSNorm-residual updates, 1-launch multi-tensor L2 grad norm, and Hopper `sm_90` multi-tensor `AdamWBF16`.
- **Shared C11 data-preparation engine** (`halo/data/`, `4,761` runtime lines, ~32% of runtime diff) bundled so one branch also accelerates both Meta CPU-16 rows (`muse-spark-open` `10.096x`, `muse-glimmer-30b` `7.612x`).

## Result

Official 3-repeat `compare.py` on 1x NVIDIA H200 SXM (`b98a6a99c9fd`, `kit_modified: false`, pure BF16, 25 steps, seed 42):

- 9-point common geometric mean: `2,374.0` -> `4,364.5 tokens/s/GPU` (`1.8385x`, `+83.85%`; up to `2.929x` at `1k x 1` and `2.135x` at `4k x 1`), beating our pre-prune Stage 2E container snapshot (`4,313.2 tok/s/GPU` geomean) on every point.
- Head-only unlock at `32k x 1` (stock OOM): `3,391.2 tok/s/GPU` in `126.6 GiB`. All 7 official checks passed on every repeat (`728/728` parameters stepped).
- Regression recovery: initial pruned commit `0bb3a60c` dropped to `1.6985x` because `HALO_FUSED_LORA_WGRAD_STREAM_MAX_M=0` (killed in `E0050`, `-9.17%` at `16k x 1`) had become default; restoring `_lora_wgrad_stream_max_m() = 4096` in `b98a6a99` recovered `+14.0` percentage points and led to our `mahtan gate killed-defaults` release check.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

Needs 1x NVIDIA H200 GPU inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`; takes about 10 minutes cold (full 3-repeat certification via `compare.py run muse-glimmer-30b-sft-lora-1gpu --base d18283633f241412d888c2d9a3c3858698be38bd --repeats 3`).

## What it builds on

Nothing beyond upstream Halo 1.3.0 (`builds_on: []`) and the PyTorch, Triton, FlashAttention-3, and `libpcre2-8` packages inside `hopper-1.3.0`. Campaign governed by our private Mahtan workbench across 247 jobs: Modal (`modal` partner track, 172 jobs / `33.79` GPU-hours across 86 recorded GPU leases, 64.4 GB cache volume; sanitized `modal_halo_runner.py` published with the writeup), Lovable (`lovable` partner track), NVIDIA Brev (4 VMs; `210.6 min` final `b98a6a99` cert), HF Jobs (34), RunPod (21), Nebius Spot VMs (13), and Vast.ai (3).

## Limits

Submitted GPU numbers establish NVIDIA H200 SXM (`sm_90`) behavior (up to `129.3 GiB` allocated); 80 GiB H100 and Blackwell (`sm_100`) rely on the memory-budgeted checkpointing guard and were not benchmarked end-to-end. At `16k x 1`, `compare.py` prints a lower step-1 gradient norm (`1.09` vs `4.28` stock); the official kit does not judge gradient norm, and all 7 parity checks pass on every repeat.

## Acknowledgment

- Rules read and accepted by: `@maxgrev`, 2026-12-02
