# Handoff — for the axolotl maintainers

Written for NanoBit / thad0ctor (and anyone adapting the harness). The goal: let you re-run this validation on your own hardware, or lift pieces of it into your own testing, with no guessing about what it actually exercises. The binding contract is [`SPEC.md`](SPEC.md); this document is the "why and how to adapt" layer on top of it.

## What the two PRs contribute, and exactly what this harness exercises

### #3822 — merge-aware NVFP4 LoRA for SonicMoE

Trains a LoRA with fake-quant in the forward pass so the adapter merges **losslessly** back into an NVFP4 checkpoint. The NVFP4 config (`configs/nvfp4_merge_aware_lora.yaml`) drives these keys:

- `use_sonicmoe: true` — routes the MoE experts through the SonicMoE path.
- `nvfp4_merge_aware: true` — the merge-aware fake-quant training mode.
- `plugins: [ ... KernelsPlugin ]` — required for the NVFP4/SonicMoE kernels.
- `adapter: lora`, `lora_target_modules: [q_proj, k_proj, v_proj, o_proj]`.
- `lora_target_parameters: [experts.gate_up_proj, experts.down_proj]` — the parameter-level LoRA targets on the fused expert weights (this is the key that distinguishes MoE-expert LoRA from plain module LoRA).
- `strict: false`.

The **merge** step (`axolotl merge-lora`) is exercised at eval time: the merge-aware adapter is merged into the NVFP4 checkpoint and the merged checkpoint is loaded for generation. Merge-aware adapters **cannot be dequant-merged** — `--dequant` is rejected by #3822 — so the harness merges into NVFP4 and evaluates the NVFP4-merged checkpoint directly.

### #3818 — external benchmark API plugin

Hooks `save` / `eval` / `train_end` and calls an external HTTP runner that returns scalar metrics, with optional early stopping. Both real configs include:

```yaml
plugins:
  - axolotl.integrations.benchmark_api.BenchmarkAPIPlugin
benchmark_api:
  endpoint: http://127.0.0.1:8765/eval
  execution_mode: async          # sync also supported; see below
  poll_interval_steps: 10
  run_on: [ ... ]                 # nvfp4: [train_end]; bf16: [save, train_end]
  timeout_sec: 3600
  fail_training_on_error: false
  early_stopping:
    enabled: true
    metric: eval/tir/cer_mean
    mode: lower
    patience: 3
    min_delta: 0.002
```

- **`run_on`** differs by cell on purpose: BF16 evals on every `save` (cheap enough), NVFP4 only at `train_end` (merge + NVFP4 generation is expensive).
- **`execution_mode: async`** — the plugin POSTs, gets `{"status":"queued","job_id":...}`, then polls `GET /eval/<job_id>`. Sync mode (`{"status":"completed","metrics":{...}}` in the POST response) is also handled by the server via an `execution_mode` hint but defaults to async.
- **`early_stopping`** watches the server-returned `eval/tir/cer_mean`.

## Reproducing on B200 / SM100 vs sm_120

**The configs do not need to change to move between cards.** The difference is entirely in which kernel path engages at runtime:

- **B200 / SM100:** native NVFP4 **W4A4** CUTLASS GEMM compiles and runs. This is the path you (NanoBit) already validated.
- **Workstation Blackwell / sm_120** (RTX PRO 6000): native W4A4 does **not** compile; a **W4A16 fallback** engages. Preflight records `compute_cap` and the run logs record whether the fallback was taken. Treat the sm_120 numbers as the fallback path — a first-class, previously-unmeasured result, but *not* directly comparable to W4A4 throughput/quality on B200.

To reproduce your original B200 result, run the same `make baseline / bf16 / nvfp4 / compare` sequence on an SM100 node; the harness will simply not log the fallback. Confirm native W4A4 by checking the preflight/compute-cap line and the SonicMoE kernel-selection log.

### Swapping to the 80B config or a different NVFP4 checkpoint

- **Different NVFP4 checkpoint:** change the `nvfp4_base` / `nvfp4_merge_aware` base model in the config and in `.env` (`ARM` base resolution), keeping the ModelOpt NVFP4 format. The eval CLI takes `--base`, so baselines follow automatically.
- **80B (or any larger MoE):** point the config at the larger base + its NVFP4 checkpoint and keep the same `lora_target_parameters` (the fused-expert parameter names are what matter). Expect to revisit `EVAL_N`, `EVAL_BATCH_SIZE`, and the single-node memory budget; the two-GPU split (train on GPU 0, eval on GPU 1) still applies but headroom shrinks.

## The specific open question this answers, and what a good result looks like

**Question:** on a task the base model is bad at, how much of the native-NVFP4 quality gap does merge-aware LoRA close relative to a plain BF16 LoRA baseline — on output quality, not just likelihood?

A good result:

- **`nvfp4_merge_aware` CER approaches `bf16_lora` CER.** The gap-closed line in `results/comparison.md` (fraction of the `nvfp4_base → bf16_lora` distance recovered) is high on CER and the chrF/spBLEU family.
- **NLL closeness corroborates ~0.990.** The teacher-forced `eval/tir/nll` on the merge-aware cell tracks the BF16 LoRA cell closely, matching the closeness figure already reported.
- **Generation quality tracks NLL.** The important thing this adds over the existing NLL number: merge-aware *output* quality (CER/chrF), not only reference likelihood, stays near the BF16 LoRA. If NLL closeness holds but generation quality diverges, that is itself a finding worth logging.

All result numbers in this repo are **to be filled by the run** — the harness ships no baked-in numbers.

## Known limitations / things to double-check when adapting

- **Merge-aware adapters cannot be loaded on top for inference.** You must merge (`EVAL_MODE=merge`); loading base + adapter for a merge-aware NVFP4 run is not valid. `--dequant` is rejected by #3822.
- **Single-node, FSDP-incompatible.** Merge-aware training does not run under FSDP; keep it single-node.
- **~1.3× step overhead** from the fake-quant forward pass — budget training time accordingly.
- **Generation eval of a merged NVFP4 checkpoint depends on the runtime's NVFP4 inference support.** On sm_120 this rides the W4A16 fallback; if NVFP4 inference fails on your card, the server logs it and the run should surface the failure rather than silently degrade. Double-check this path first on any new hardware.
- **Gated eval data.** FLORES+ needs `HF_TOKEN` and a one-time agreement; a missing/unaccepted token fails at `make preflight`, not mid-run.

## Validation assertions the harness effectively makes

Running the full sequence asserts, end to end:

1. **Config validators fire correctly** — `nvfp4_merge_aware`, `use_sonicmoe`, `lora_target_parameters`, and the `benchmark_api` block parse and validate in both real configs; incompatible combinations are rejected.
2. **The #3818 plugin registers** — `BenchmarkAPIPlugin` loads from the `plugins:` list.
3. **The server handshake works** — `POST /eval` → `{"status":"queued","job_id"}` → `GET /eval/<job_id>` → `completed` with a flat, finite, non-bool metrics dict (verified fast by `make smoke` on `tiny-random/qwen3-moe`).
4. **Metrics are logged** under the exact `eval/tir/*` keys and written to `results/<arm>/step-<step>.json`.
5. **Early stopping can trigger** on `eval/tir/cer_mean` (mode `lower`, patience 3, min_delta 0.002).
6. **Merge produces a loadable checkpoint** — `axolotl merge-lora` on the merge-aware adapter yields an NVFP4 checkpoint that loads and generates (or logs a clear NVFP4-inference failure on sm_120).

## How to extend

- **Other language pairs:** swap the `google/smol` config and the two FLORES+ language configs. `INSTRUCTION`/`build_messages` in `eval/prompts.py` are shared by both the dataset builder and the eval path, so train-time and eval-time prompt wording stay byte-identical — change wording in one place.
- **Other metrics:** add to `eval/metrics.py` (`all_generation_metrics`) and to the server's returned dict; keep values finite and non-bool so the plugin accepts them.
- **Sync vs async:** flip `execution_mode` in the config; the server already handles the sync response shape. Useful for debugging the plugin without the polling loop.
- **NVFP4 full-weights (#3767) "storage mode":** the merge-aware logic here targets the merge-back-into-NVFP4 flow. To adapt it to the author's full-weights plugin's storage mode (as discussed in the thread), the eval-time merge step (`server/runner.py`, `EVAL_MODE=merge`) is the seam — replace "merge adapter into NVFP4 checkpoint" with the storage-mode equivalent and keep the rest of the harness (data, metrics, server, comparison) unchanged.
