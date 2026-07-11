# Internal build spec — translation-bench-axolotl

This is the shared contract every module in this repo conforms to. It exists so the
before/after numbers are apples-to-apples and so the benchmark server speaks the exact
wire protocol that axolotl PR #3818 expects. Read this before touching any file.

## What we are validating

Two axolotl PRs, on **workstation Blackwell (sm_120)** hardware:

- **#3822** — merge-aware NVFP4 LoRA for SonicMoE (`nvfp4_merge_aware: true`). Trains a LoRA
  with fake-quant in the forward pass so it merges losslessly back into an NVFP4 checkpoint.
- **#3818** — external benchmark API plugin (`benchmark_api:` block). Hooks
  save / eval / train_end and calls an external HTTP runner that returns scalar metrics;
  supports early stopping on a returned metric.

The experiment answers the open question from the maintainer Discord thread: **how much of the
native-NVFP4 quality gap does merge-aware LoRA close, measured against a plain BF16 LoRA
baseline, on a translation task the base model is bad at?**

### The four measured cells

| id                | base model                     | adapter                         | eval loaded as |
|-------------------|--------------------------------|---------------------------------|----------------|
| `bf16_base`       | `Qwen/Qwen3-30B-A3B`           | none (pre-training baseline)    | bf16           |
| `bf16_lora`       | `Qwen/Qwen3-30B-A3B`           | standard BF16 LoRA              | base + adapter |
| `nvfp4_base`      | `nvidia/Qwen3-30B-A3B-NVFP4`   | none (pre-training baseline)    | nvfp4          |
| `nvfp4_merge_aware` | `nvidia/Qwen3-30B-A3B-NVFP4` | merge-aware LoRA, **merged in** | merged nvfp4   |

`Qwen3-30B-A3B` is the smallest MoE with an official NVFP4 (ModelOpt) checkpoint. There is no
smaller NVFP4 MoE; `tiny-random/qwen3-moe` is used only for the config/handshake smoke test.

### Hardware reality (must be documented in output)

RTX PRO 6000 Blackwell is **sm_120**. SonicMoE's native W4A4 CUTLASS GEMM does not compile on
sm_120 (datacenter SM100/B200 only); a **W4A16 fallback** is expected to engage. Preflight and
the run logs must record compute capability and whether the fallback path was taken. This is a
first-class result, not a footnote — NanoBit validated on B200; we validate on workstation Blackwell.

## Task & metrics

- **Direction:** English → Tigrinya (`eng_Latn` → `tir_Ethi`). Genuinely low-resource for Qwen3
  (Tigrinya not in Qwen3's declared language list) → high baseline error, lots of headroom.
- **Train set:** `google/smol`, config `smolsent__en_ti` (863 pairs, CC-BY-4.0). Fields `src`, `trg`.
- **Eval set:** `openlanguagedata/flores_plus`, configs `eng_Latn` and `tir_Ethi`, split `devtest`
  (1012 sentences). Field `text`. Join source↔reference on shared `id`. **Gated** — needs `HF_TOKEN`
  and one-time "Agree" on the dataset page. Never train on this set.
- **Primary metric:** CER (jiwer). **Secondary:** chrF, chrF++, spBLEU (sacrebleu, `tokenize="flores200"`).
  **Also:** teacher-forced NLL of the reference (cheap, no generation; directly comparable to the
  0.990 closeness NanoBit reported).

Metric keys returned by the server / written to results (these exact strings):

```
eval/tir/cer_mean      # primary, lower is better
eval/tir/chrf
eval/tir/chrfpp
eval/tir/spbleu
eval/tir/nll
eval/tir/n             # how many sentences scored
```

## Environment variables (single source of truth: scripts/env.sh + .env)

| var                 | default                          | meaning |
|---------------------|----------------------------------|---------|
| `AXOLOTL_VENV`      | (required)                       | path to the venv dir that has axolotl + both PRs installed |
| `AXOLOTL_PYTHON`    | `$AXOLOTL_VENV/bin/python`       | python that runs axolotl AND the eval/server (reuses its torch/transformers/peft) |
| `HF_TOKEN`          | (required)                       | HF auth for FLORES+ (gated) and model pulls |
| `BENCH_HOST`        | `127.0.0.1`                      | server bind host |
| `BENCH_PORT`        | `8765`                           | server bind port |
| `BENCH_ENDPOINT`    | `http://127.0.0.1:8765/eval`     | what the axolotl config points at; POST here |
| `TRAIN_GPU`         | `0`                              | CUDA index axolotl trains on |
| `SERVER_GPU`        | `1`                              | CUDA index the eval server generates on (separate 96GB card) |
| `EVAL_N`            | `200`                            | # FLORES devtest sentences per in-loop eval; `0` = all 1012 |
| `EVAL_MAX_NEW_TOKENS` | `256`                          | generation cap |
| `EVAL_BATCH_SIZE`   | `16`                             | generation batch size |
| `RESULTS_DIR`       | `./results`                      | where metric json lands |
| `ARM`               | (set per run)                    | one of the four cell ids above; namespaces outputs/results |
| `EVAL_MODE`         | `adapter`                        | `adapter` (load base+PEFT) or `merge` (run merge-lora then load merged) |

The eval/server code reads config from env only (no argparse coupling to the server). Scripts export these.

## Module contracts (freeze these signatures)

### `eval/prompts.py`
```python
INSTRUCTION = "Translate the following English text to Tigrinya."
def build_messages(src_text: str) -> list[dict]      # [{"role":"user","content": ...}]
def build_prompt_text(src_text: str, tokenizer) -> str  # applies chat template, add_generation_prompt=True
```
Both `data/build_dataset.py` and `eval/translate.py` import `INSTRUCTION`/`build_messages` so the
train-time and eval-time prompt wording are byte-identical.

### `eval/flores.py`
```python
def load_flores_eng_tir(split: str = "devtest", n: int | None = None
    ) -> tuple[list[str], list[str]]   # (src_eng, ref_tir), aligned on id, truncated to n
```

### `eval/metrics.py`
```python
def cer(refs: list[str], hyps: list[str]) -> float          # jiwer.cer, micro-averaged
def chrf(refs: list[str], hyps: list[str]) -> float
def chrfpp(refs: list[str], hyps: list[str]) -> float       # word_order=2
def spbleu(refs: list[str], hyps: list[str]) -> float       # sacrebleu tokenize="flores200"
def all_generation_metrics(refs, hyps) -> dict[str, float]  # {cer_mean, chrf, chrfpp, spbleu}
```
sacrebleu wants references as a list-of-lists internally; wrap inside these fns. Order for jiwer is
(reference, hypothesis).

### `eval/translate.py`
```python
def load_model(base_model: str, adapter_dir: str | None, device: str, dtype: str = "auto"): ...
    # returns (model, tokenizer). If adapter_dir given, attach PEFT adapter. Caches base model
    # by base_model id at module level so repeated evals in the server don't reload 30B each time.
def generate(model, tokenizer, srcs: list[str], max_new_tokens: int, batch_size: int) -> list[str]
def reference_nll(model, tokenizer, srcs: list[str], refs: list[str]) -> float
    # teacher-forced mean NLL of the reference continuation only (mask the prompt tokens)
def evaluate(base_model, adapter_dir, srcs, refs, *, device, ...) -> dict[str, float]
    # returns the eval/tir/* metric dict (keys WITHOUT the "eval/tir/" prefix; server adds it)
```

### `eval/run_eval.py` (standalone CLI, used for baselines + final numbers)
```
python -m eval.run_eval --arm nvfp4_base --base nvidia/Qwen3-30B-A3B-NVFP4 \
    --n 0 --out results/nvfp4_base.json [--adapter DIR] [--merged-dir DIR] [--device cuda:1]
```
Writes `{arm, base, adapter, n, metrics:{eval/tir/*}, meta:{gpu_name, compute_cap, ...}}`.

### `eval/compare.py`
Reads every `results/*.json`, prints a markdown table (rows = the 4 cells, cols = the metrics),
plus two derived lines: **gap closed** = how much of the `nvfp4_base → bf16_lora` quality gap the
`nvfp4_merge_aware` cell recovers, per metric. Writes `results/comparison.md`.

### `server/runner.py`
```python
def run_eval_job(payload: dict) -> dict   # payload = {event, step, checkpoint_dir, output_dir}
    # 1. resolve target: EVAL_MODE=adapter -> (base=$ARM base, adapter=checkpoint_dir)
    #                     EVAL_MODE=merge   -> run `axolotl merge-lora <MERGE_CONFIG>` into a temp
    #                       merged dir (merge-aware adapters CANNOT be loaded on top), load merged.
    # 2. load_model, load_flores(EVAL_N), evaluate()
    # 3. write results/$ARM/step-<step>.json ; return {"eval/tir/cer_mean": ..., ...}
```
Merge-aware adapters cannot be dequant-merged (`--dequant` is rejected by #3822), so merge mode
loads the NVFP4-merged checkpoint directly and logs if NVFP4 inference fails on sm_120.

### `server/benchmark_server.py` — the #3818 wire contract (get this exactly right)

- **`POST /eval`** body `{"event","step","checkpoint_dir","output_dir"}`. Respond HTTP 2xx, JSON **object**.
- **Async mode** (we use async; translation eval is slow): respond immediately
  `{"status":"queued","job_id":"<event>-<step>"}` and run the job in a background thread.
  **Do NOT return `poll_url`** — let the plugin GET `{endpoint}/{job_id}`, i.e. `/eval/<job_id>`
  (guaranteed same-origin, passes the plugin's SSRF check).
- **`GET /eval/<job_id>`**: `{"status":"running"}` while pending; `{"status":"completed","metrics":{...}}`
  when done; `{"status":"failed","error":...}` on failure. Recognized pending statuses the plugin
  accepts: `queued|running|accepted|pending`. Completed requires `status=="completed"`.
- Metrics must be a flat dict of **finite, non-bool numbers**; the plugin drops anything else.
- Rank-0-only is handled by the plugin; the server just serves HTTP. Bind `BENCH_HOST:BENCH_PORT`.
- Server runs under `CUDA_VISIBLE_DEVICES=$SERVER_GPU` so generation uses the second 96GB card.

Sync mode is also supported by the plugin (`{"status":"completed","metrics":{...}}` in the POST
response); the server should handle an `execution_mode` hint but default to async behavior.

## axolotl config invariants

Both real configs include:
```yaml
plugins:
  - axolotl.integrations.benchmark_api.BenchmarkAPIPlugin
benchmark_api:
  endpoint: http://127.0.0.1:8765/eval
  execution_mode: async
  poll_interval_steps: 10
  run_on: [ ... ]          # nvfp4: [train_end]; bf16: [save, train_end]
  timeout_sec: 3600
  fail_training_on_error: false
  early_stopping:
    enabled: true
    metric: eval/tir/cer_mean
    mode: lower
    patience: 3
    min_delta: 0.002
```
NVFP4 config additionally: `KernelsPlugin`, `use_sonicmoe: true`, `nvfp4_merge_aware: true`,
`adapter: lora`, `lora_target_modules: [q_proj,k_proj,v_proj,o_proj]`,
`lora_target_parameters: [experts.gate_up_proj, experts.down_proj]`, `strict: false`.
BF16 config: `adapter: lora`, standard MoE LoRA targets, no KernelsPlugin/nvfp4 keys.
Dataset for both: `data/train.jsonl`, `type: chat_template`, `chat_template: qwen3`.
```
