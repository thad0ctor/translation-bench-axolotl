# translation-bench-axolotl

A reproducible harness to validate two axolotl PRs — **#3822** (merge-aware NVFP4 LoRA for SonicMoE) and **#3818** (external benchmark API plugin) — by fine-tuning a small MoE (`Qwen/Qwen3-30B-A3B`) on **English → Tigrinya** translation and measuring before/after quality across a BF16 LoRA baseline versus an NVFP4 merge-aware LoRA. It exists to answer the open question from the maintainer Discord thread: **how much of the native-NVFP4 quality gap does merge-aware LoRA close, measured against a plain BF16 LoRA baseline, on a task the base model is genuinely bad at?** The harness reports both generation metrics (CER-primary, plus chrF/chrF++/spBLEU) and teacher-forced NLL of the reference — the same closeness metric NanoBit already reported at 0.990 — so the NVFP4 quality claim is checked on output quality, not just likelihood.

The full design contract lives in [`docs/SPEC.md`](docs/SPEC.md); a maintainer-facing writeup lives in [`docs/HANDOFF.md`](docs/HANDOFF.md). This README is the operator's guide.

## Experiment design

Four cells are measured. The two `*_base` cells are pre-training baselines (no adapter); the two adapter cells are the same LoRA recipe trained on the same data, differing only in precision and the merge-aware path.

| id                  | base model                    | adapter                          | eval loaded as |
|---------------------|-------------------------------|----------------------------------|----------------|
| `bf16_base`         | `Qwen/Qwen3-30B-A3B`          | none (pre-training baseline)     | bf16           |
| `bf16_lora`         | `Qwen/Qwen3-30B-A3B`          | standard BF16 LoRA               | base + adapter |
| `nvfp4_base`        | `nvidia/Qwen3-30B-A3B-NVFP4`  | none (pre-training baseline)     | nvfp4          |
| `nvfp4_merge_aware` | `nvidia/Qwen3-30B-A3B-NVFP4`  | merge-aware LoRA, **merged in**  | merged nvfp4   |

**Why English → Tigrinya.** Tigrinya (`tir_Ethi`) is not in Qwen3's declared language list, so the base model starts with very high error and there is a lot of headroom for a small LoRA to move the metrics — exactly the regime where a precision-vs-quality question is legible. `Qwen3-30B-A3B` is the smallest MoE with an official NVFP4 (ModelOpt) checkpoint, so it is the smallest realistic vehicle for this validation.

**Datasets.**

| role  | dataset                             | config / split                     | size | notes |
|-------|-------------------------------------|------------------------------------|------|-------|
| train | `google/smol`                       | `smolsent__en_ti`                  | 863 pairs | CC-BY-4.0; fields `src`/`trg` |
| eval  | `openlanguagedata/flores_plus`      | `eng_Latn` + `tir_Ethi`, `devtest` | 1012 | field `text`, joined on shared `id` |

FLORES+ is **gated**: it requires `HF_TOKEN` and a one-time "Agree" on the dataset page. The eval set is never trained on.

## Hardware notes (read this)

The target machine is an **RTX PRO 6000 Blackwell**, which is compute capability **sm_120**. SonicMoE's native NVFP4 **W4A4** CUTLASS GEMM does **not** compile on sm_120 — that kernel targets datacenter **SM100 / B200**, which is what the PR author (NanoBit) tested on. On sm_120 a **W4A16 fallback** is expected to engage instead. Preflight and the run logs record the GPU name, compute capability, and whether the fallback path was taken.

State this plainly in any writeup: **validating these PRs on workstation Blackwell (sm_120) is itself a useful, previously-unmeasured signal for the maintainers.** NanoBit validated on B200; this harness validates on the workstation card that a lot of people actually have.

The harness pins **training to GPU 0** (`TRAIN_GPU=0`) and the **eval server to GPU 1** (`SERVER_GPU=1`) — both 96 GB cards — so generation during in-loop evals does not contend with the trainer.

## Prerequisites

1. An **existing axolotl venv with BOTH PRs installed** (#3822 and #3818). Point the harness at it via `AXOLOTL_VENV` (and optionally `AXOLOTL_PYTHON`, which defaults to `$AXOLOTL_VENV/bin/python`). The eval server and metrics code run under that same Python so they reuse its torch / transformers / peft.
2. An **`HF_TOKEN`** with FLORES+ access (accept the dataset agreement once) and permission to pull the models.
3. The **light harness dependencies** installed into that venv — `make setup` installs `requirements-harness.txt` (jiwer, sacrebleu, the small HTTP server deps). These are deliberately light; the heavy stack comes from the axolotl venv.

## Quickstart

```bash
cp .env.example .env      # then edit: AXOLOTL_VENV, HF_TOKEN, GPU indices, ports
make setup                # install requirements-harness.txt into $AXOLOTL_VENV
make preflight            # verify venv, both PRs importable, HF_TOKEN, GPUs, compute cap
make data                 # build data/train.jsonl from google/smol smolsent__en_ti
make baseline             # eval bf16_base and nvfp4_base (no training) -> results/*.json
make bf16                 # train BF16 LoRA (GPU 0) + eval -> results/bf16_lora.json
make nvfp4                # train merge-aware NVFP4 LoRA, merge, eval -> results/nvfp4_merge_aware.json
make compare              # build results/comparison.md (4-cell table + gap-closed lines)
```

Each stage writes a per-cell `results/<arm>.json` (`{arm, base, adapter, n, metrics:{eval/tir/*}, meta:{gpu_name, compute_cap, ...}}`). `make compare` reads every `results/*.json` and emits `results/comparison.md`.

For a fast dry run that exercises config parsing and the #3818 plugin↔server handshake **without** the heavy NVFP4 path:

```bash
make smoke                # tiny-random/qwen3-moe: config validates, plugin registers,
                          # POST /eval -> job_id -> GET /eval/<job_id> round-trips
```

`make smoke` is what you run first to confirm plumbing before committing GPU-hours.

## How the #3818 plugin talks to the server

The benchmark API plugin runs on rank 0 and calls the eval server over HTTP in **async** mode (translation eval is too slow to block a training step):

1. Plugin `POST`s `{event, step, checkpoint_dir, output_dir}` to `BENCH_ENDPOINT` (`/eval`).
2. Server responds immediately `{"status":"queued","job_id":"<event>-<step>"}` and runs the job on a background thread (GPU 1).
3. Plugin polls `GET /eval/<job_id>` → `{"status":"running"}` until `{"status":"completed","metrics":{...}}`.
4. **Early stopping** watches `eval/tir/cer_mean` (mode `lower`, patience 3, min_delta 0.002).

The full wire contract — accepted pending statuses, the flat finite-number metrics dict, the deliberate omission of `poll_url` so the plugin's same-origin SSRF check passes, sync vs async — is in [`server/README.md`](server/README.md) and codified in `docs/SPEC.md`.

## Repo layout

```
.
├── configs/     # bf16_lora.yaml, nvfp4_merge_aware_lora.yaml (+ smoke config)
├── data/        # build_dataset.py -> data/train.jsonl
├── eval/        # prompts, flores loader, metrics, translate, run_eval CLI, compare
├── server/      # benchmark_server.py (#3818 wire contract) + runner.py, README.md
├── scripts/     # env.sh + stage scripts invoked by the Makefile
├── docs/        # SPEC.md (contract), HANDOFF.md (for maintainers)
├── results/     # per-cell *.json + comparison.md
└── outputs/     # axolotl training outputs / checkpoints per ARM
```

## Interpreting results

The headline is **gap closed**: of the quality distance between `nvfp4_base` and `bf16_lora` on a given metric, how much does `nvfp4_merge_aware` recover? A merge-aware CER that approaches the `bf16_lora` CER — while the NLL closeness corroborates the ~0.990 figure — is the good outcome, and it says the merge-aware path preserves *output* quality, not just likelihood.

Caveats, stated up front so the numbers are not over-read:

- **Single-node, LoRA-only.** No FSDP; merge-aware training is single-node (see HANDOFF).
- **sm_120 W4A16 fallback.** Native W4A4 does not run here; measured NVFP4 behavior is the fallback path, which is the point of validating on this card but is *different* from B200.
- **Small train set (863 pairs).** This is a **validation signal** that the PRs work end-to-end and roughly where they land — not a research-grade translation benchmark.

## Handing this off to maintainers

If you are NanoBit or thad0ctor (or anyone adapting this): [`docs/HANDOFF.md`](docs/HANDOFF.md) explains exactly which config keys each PR exercises, how to reproduce on B200/SM100 vs sm_120, how to swap in the 80B config or another NVFP4 checkpoint, the validation assertions the harness makes, and how to extend it.
