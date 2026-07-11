# Findings — validating axolotl #3818 + #3822 on workstation Blackwell (sm_120)

Run date: 2026-07-10. Hardware: 2× RTX PRO 6000 Blackwell (sm_120, 96GB) + RTX 5090 (sm_120). Stack: axolotl `validate-3818-3822` (PRs #3818 + #3822 merged), torch 2.12.0+cu130, transformers 5.9.0, torchao 0.18.0+gitc92676e, vLLM 0.1.dev (modelopt NVFP4). Task: English→Tigrinya (FLORES+ devtest, n=300), CER-primary + chrF/chrF++/spBLEU + teacher-forced NLL.

## Results (all four cells)

| arm | engine | CER ↓ | chrF ↑ | chrF++ ↑ | spBLEU ↑ | NLL ↓ |
|---|---|---|---|---|---|---|
| bf16_base | transformers | 1.710 | 4.36 | 3.71 | 0.67 | 2.116 |
| bf16_lora | transformers | 1.664 | **6.28** | **5.60** | **0.94** | **1.607** |
| nvfp4_base | vLLM | 1.667 | 4.30 | 3.55 | 0.55 | 2.333 |
| nvfp4_merge_aware ⚠️ | vLLM | 1.868 | 2.54 | 2.27 | 0.054 | 2.026 |

CER > 1 on the baselines is expected: Tigrinya is out-of-distribution for Qwen3, so the base rambles / over-generates relative to the short references. The comparison across cells is what matters.

## What each PR validation showed

### #3818 — external benchmark API plugin ✅ works
- Registers and loads cleanly; **fires during real training** (queued `save-863` + `train_end-863` jobs), async POST → poll `GET /eval/<job_id>` → completed, early-stopping-ready.
- Coexists with `KernelsPlugin` (both registered in the NVFP4 config).
- **Bug found & fixed** in *our* runner server (not the PR): concurrent `save`+`train_end` jobs each loaded the full base model → OOM. Fixed by serializing eval execution with a lock (`server/benchmark_server.py`).

### bf16 LoRA baseline ✅ clear improvement
- LoRA on Qwen3-30B-A3B (local bf16) improved every generation metric: **chrF 4.36 → 6.28 (+44%)**, spBLEU 0.67 → 0.94, and **NLL 2.116 → 1.607 (−24%)**. Training is doing the right thing; the harness measures it cleanly.

### NVFP4 inference on sm_120 ✅ works (via vLLM)
- Transformers 5.9 **cannot** load the modelopt NVFP4 checkpoint (`quant_method=modelopt` unsupported). vLLM can: `nvfp4_base` ran `modelopt_fp4` + flashinfer attention on sm_120 at ~6600 tok/s. NVFP4 base is slightly worse than bf16 base (NLL 2.333 vs 2.116) — the expected small quantization gap.

### #3822 — merge-aware NVFP4 LoRA *training* ⚠️ blocked on sm_120; forced through, produces degraded output
Two independent blocks, both hit on sm_120:

1. **Explicit gate.** `axolotl/integrations/kernels/plugin.py::_check_sonicmoe_gpu_compat` raises `RuntimeError: SonicMoE does not yet support sm_120. Supported: Hopper (sm_90) and Blackwell (sm_100 - sm_103).` → merge-aware training refuses workstation Blackwell outright. (NanoBit validated on B200 = sm_100.)

2. **torchao version incompatibility (past the gate).** With the gate bypassed, the merge-aware NVFP4 weight converter fails:
   `scattermoe_lora/nvfp4_weight_converter.py:374` builds `per_tensor_scale` as a rank-2 `(1,1)` view, but torchao 0.18's `NVFP4Tensor` asserts `len(per_tensor_scale.shape) in (0, 3)` (`nvfp4_tensor.py:112`) → `AssertionError: unsupported` on every attention projection. **This is a concrete, actionable version-compat bug for the maintainers** — a Linear's per-tensor scale should be rank-0 scalar (the converter itself later does `pts.reshape(())`).

**Forcing it through (both patches applied, experimental):** with `SONICMOE_ALLOW_SM120=1` + the scalar-scale fix, the full pipeline **completed** — trained, ran the merge-aware merge (`dequant → fuse → fold delta → unfuse → requant`, bitwise-fresh grid), and vLLM loaded the merged NVFP4 checkpoint (MARLIN NVFP4 MoE backend) and generated. **But the merged model regressed:** chrF 4.30 → 2.54 and spBLEU 0.55 → 0.054 vs the NVFP4 base, while NLL *improved* (2.333 → 2.026).

That split — teacher-forced NLL better but free-running generation collapsed — together with the need to bypass a protective gate, indicates the **sm_120 merge path is numerically unsound** (no native QUACK/CUTLASS W4A4 kernels; training fake-quant and merge requant likely diverge). In other words, **the SonicMoE sm_120 gate is protective, not merely conservative.**

## Bottom line for the maintainers

- **#3818**: ready; works during training; one server-side concurrency lesson (serialize heavy evals).
- **Merge-aware #3822 cannot be *trustworthily* validated on sm_120.** A trustworthy merge-aware quality number requires **datacenter Blackwell (sm_100 / B200)** or Hopper — the hardware NanoBit already used. The harness runs unchanged there (drop `SONICMOE_ALLOW_SM120`).
- **Two concrete asks surfaced for the PR:** (1) the torchao-0.18 `per_tensor_scale` rank incompatibility in `nvfp4_weight_converter.py` (rank-2 vs required 0/3); (2) if sm_120 support is intended, the W4A16-fallback numerics need to be made correct through the merge path (vLLM proves NVFP4 *inference* is fine on sm_120 — it's the training/merge fake-quant that isn't).

## Reproducibility / caveats

- The `nvfp4_merge_aware` row was produced with two **experimental local patches** to the axolotl checkout (documented above and in `docs/HANDOFF.md`), both off by default (`SONICMOE_ALLOW_SM120` env-gated; the converter fix is a genuine compat fix). Treat that row as "the pipeline mechanically completes on sm_120 but the output is numerically degraded," **not** as a valid merge-aware quality measurement.
- n=300 FLORES devtest sentences (raise `EVAL_N` for a final-grade number). Single epoch, LoRA r=16, 863 train pairs (`google/smol`). This is a validation signal, not a research benchmark.
- Generation used greedy decoding with Qwen3 thinking disabled (`enable_thinking=False`) + think-block stripping, identical prompts across all cells.
