# `server/` — external benchmark runner for axolotl #3818

A zero-dependency (Python stdlib) HTTP server that speaks the exact wire protocol of axolotl PR #3818's `benchmark_api` plugin. The training job (running the `#3818` plugin) POSTs on save / eval / train_end; this server runs the slow English→Tigrinya translation eval on a **separate GPU** and returns scalar metrics the plugin can early-stop on.

It is intentionally decoupled from the eval logic: `runner.py` imports `eval.flores.load_flores_eng_tir` and `eval.translate.evaluate` (owned by the `eval/` package, signatures frozen in `docs/SPEC.md`) and never reimplements them.

## Files

| file | role |
|------|------|
| `benchmark_server.py` | stdlib `ThreadingHTTPServer`; routes, job registry, async/sync dispatch |
| `runner.py` | `run_eval_job(payload)` — resolves the eval target from env + payload, runs the eval, writes results, returns the `eval/tir/*` dict |
| `__init__.py` | package marker |

## Running

The server must run under `CUDA_VISIBLE_DEVICES=$SERVER_GPU` so generation uses the second card (index `0` inside the process — `runner` always uses `device="cuda:0"`). Use the same Python that has axolotl + torch installed (`$AXOLOTL_PYTHON`), because it imports the `eval` package at job time.

```bash
CUDA_VISIBLE_DEVICES=$SERVER_GPU \
  ARM=bf16_lora EVAL_MODE=adapter EVAL_N=200 \
  BENCH_HOST=127.0.0.1 BENCH_PORT=8765 \
  "$AXOLOTL_PYTHON" -m server.benchmark_server
```

Every request is logged to stderr with a timestamp.

## Endpoints

### `POST /eval`

The plugin POSTs to the **exact** configured endpoint (no path rewriting). No auth headers.

Request body (JSON object):

```json
{
  "event": "save",
  "step": 100,
  "checkpoint_dir": "/abs/output_dir/checkpoint-100",
  "output_dir": "/abs/output_dir"
}
```

`event` is one of `save | eval | train_end`. `checkpoint_dir` is `output_dir/checkpoint-<step>` when that dir exists, else `output_dir`.

**Async response (default):**

```json
{"status": "queued", "job_id": "save-100"}
```

`job_id` is always `"<event>-<step>"`. No `poll_url` is returned — by design. The plugin then polls `GET {endpoint}/{job_id}`, i.e. `GET /eval/save-100`, which is same-origin and passes the plugin's SSRF check. `status` is one of the accepted pending values (`queued|running|accepted|pending`).

**Sync response** (see execution mode below): the POST blocks until the eval finishes and returns the completed/failed body directly (same shape as the GET responses below).

### `GET /eval/<job_id>`

Poll a job. Responses:

```json
{"status": "running"}
```
```json
{"status": "completed", "metrics": {
  "eval/tir/cer_mean": 0.71,
  "eval/tir/chrf": 18.4,
  "eval/tir/chrfpp": 17.9,
  "eval/tir/spbleu": 2.3,
  "eval/tir/nll": 4.82,
  "eval/tir/n": 200
}}
```
```json
{"status": "failed", "error": "…traceback string…"}
```

Unknown `job_id` → HTTP `404` with `{"status":"error","error":"unknown job_id '…'"}`.

`metrics` is always a **flat dict of finite, non-bool numbers** — `runner` filters exactly like the plugin does, so what you see is what the plugin keeps. Metric keys are the six exact strings above.

### `GET /health`

```json
{"status": "ok"}
```

## Execution mode

`async` (default) or `sync`, resolved in this order:

1. `execution_mode` field in the POST body (`"async"`/`"sync"`), if present — the SPEC "hint".
2. env `BENCH_EXECUTION_MODE`, else `EXECUTION_MODE`.
3. default `async`.

Both modes call the **same** `runner.run_eval_job`. Async runs it on a daemon thread and returns `queued` immediately; sync runs it inline and returns `completed`/`failed` in the POST response. The plugin drains any outstanding async jobs at `train_end`.

## Job lifecycle (async)

1. `POST /eval` → `job_id = "<event>-<step>"`; registry entry set to `{"status":"running"}`; daemon thread spawned; respond `{"status":"queued","job_id":…}`.
2. Worker calls `runner.run_eval_job(payload)`. On success the entry becomes `{"status":"completed","metrics":{…}}`; on any exception `{"status":"failed","error":str(exc)}`.
3. Plugin polls `GET /eval/<job_id>` every `poll_interval_steps` until it is no longer pending.

The registry is an in-memory dict guarded by a lock; it is not persisted across restarts. Re-POSTing the same `event`+`step` overwrites the prior entry.

## Environment variables

Read by the **server**:

| var | default | meaning |
|-----|---------|---------|
| `BENCH_HOST` | `127.0.0.1` | bind host |
| `BENCH_PORT` | `8765` | bind port |
| `BENCH_EXECUTION_MODE` / `EXECUTION_MODE` | `async` | `async` or `sync` |

Read by the **runner** (per `docs/SPEC.md`):

| var | default | meaning |
|-----|---------|---------|
| `ARM` | (required) | one of `bf16_base bf16_lora nvfp4_base nvfp4_merge_aware`; namespaces results and picks the base model |
| `EVAL_MODE` | `adapter` | `adapter` (base + PEFT) or `merge` (run `merge-lora`, load merged dir) |
| `BASE_MODEL` | (from ARM) | overrides the ARM→base-model mapping |
| `MERGE_CONFIG` | — | path to the axolotl yaml; **required** for `EVAL_MODE=merge` |
| `MERGED_DIR` | `<output_dir>/merged` | where `merge-lora` wrote the merged checkpoint |
| `AXOLOTL_PYTHON` | — | if set, merge uses `$AXOLOTL_PYTHON -m axolotl.cli.merge_lora`; else `axolotl merge-lora` |
| `EVAL_N` | `200` | FLORES devtest sentences (`0` = all 1012) |
| `EVAL_MAX_NEW_TOKENS` | `256` | generation cap (forwarded to `evaluate` if it accepts it) |
| `EVAL_BATCH_SIZE` | `16` | generation batch size (forwarded if accepted) |
| `RESULTS_DIR` | `./results` | results are written to `$RESULTS_DIR/$ARM/step-<step>.json` |
| `HF_TOKEN` | (required) | HF auth for gated FLORES+ and model pulls (used by `eval`) |

ARM → base model mapping (BASE_MODEL overrides):

- `bf16_base`, `bf16_lora` → `Qwen/Qwen3-30B-A3B`
- `nvfp4_base`, `nvfp4_merge_aware` → `nvidia/Qwen3-30B-A3B-NVFP4`

### `EVAL_MODE=merge` notes

Merge-aware NVFP4 adapters **cannot** be loaded on top of the base (#3822 rejects `--dequant`). So merge mode:

1. runs `merge-lora` on `MERGE_CONFIG` via subprocess,
2. detects the merged dir (`MERGED_DIR` or `<output_dir>/merged`),
3. evaluates that merged dir as a **plain base** (no adapter).

If NVFP4 inference fails on sm_120 (native W4A4 CUTLASS GEMM does not compile there), the full traceback is captured and the job is marked `failed` with that string — a first-class result, not a silent drop.

## How this maps to #3818

- The plugin POSTs the exact `{event,step,checkpoint_dir,output_dir}` payload to the configured `endpoint` and calls `raise_for_status()`; we always return HTTP 2xx with a JSON **object**.
- We return `job_id` and **no** `poll_url`, so the plugin polls `GET {endpoint}/{job_id}` (same-origin, SSRF-safe).
- Accepted pending statuses (`queued|running|accepted|pending`) and the terminal `completed`/`failed` shapes match what the plugin checks.
- Metrics are pre-filtered to finite non-bool numbers, matching the plugin's own drop rule, so early stopping on `eval/tir/cer_mean` (mode `lower`) sees clean values.

## Curl-test without axolotl

Start the server (async). For a smoke test without a GPU you can point it at a fake eval by stubbing — but the simplest end-to-end curl check, assuming the `eval` package and a checkpoint are present:

```bash
# 1. health
curl -s http://127.0.0.1:8765/health
# {"status":"ok"}

# 2. kick off an async eval
curl -s -X POST http://127.0.0.1:8765/eval \
  -H 'Content-Type: application/json' \
  -d '{"event":"save","step":100,"checkpoint_dir":"/abs/out/checkpoint-100","output_dir":"/abs/out"}'
# {"status":"queued","job_id":"save-100"}

# 3. poll until it leaves "running"
curl -s http://127.0.0.1:8765/eval/save-100
# {"status":"running"}          … then …
# {"status":"completed","metrics":{"eval/tir/cer_mean":0.71, …}}
```

Sync smoke test (POST blocks and returns metrics directly):

```bash
BENCH_EXECUTION_MODE=sync "$AXOLOTL_PYTHON" -m server.benchmark_server &
curl -s -X POST http://127.0.0.1:8765/eval \
  -H 'Content-Type: application/json' \
  -d '{"event":"train_end","step":863,"checkpoint_dir":"/abs/out","output_dir":"/abs/out"}'
# {"status":"completed","metrics":{ … }}
```

You can also force a single request into sync mode without restarting by adding `"execution_mode":"sync"` to the POST body.
