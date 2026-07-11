"""External benchmark runner HTTP server for axolotl PR #3818's benchmark_api plugin.

Wire contract (verified against the PR):

* ``POST <endpoint>`` (the exact configured URL, e.g. ``http://127.0.0.1:8765/eval``)
  with JSON body ``{"event","step","checkpoint_dir","output_dir"}``. The plugin
  calls ``response.raise_for_status()`` and requires a JSON **object** back.
* **Async** (default here — translation eval is slow): respond immediately with
  ``{"status":"queued","job_id":"<event>-<step>"}`` and run the job on a daemon
  thread. We deliberately do NOT return ``poll_url``; the plugin then polls
  ``GET {endpoint}/{job_id}`` (i.e. ``GET /eval/<job_id>``), which is same-origin
  and passes its SSRF check.
* ``GET /eval/<job_id>`` returns ``{"status":"running"}`` while pending,
  ``{"status":"completed","metrics":{...}}`` when done, or
  ``{"status":"failed","error":"..."}`` on failure.
* **Sync** (``BENCH_EXECUTION_MODE=sync`` or an ``execution_mode:"sync"`` hint in
  the body): the POST itself blocks and returns
  ``{"status":"completed","metrics":{...}}``.

Both modes funnel through the single ``server.runner.run_eval_job`` codepath.
Metrics are a flat dict of finite, non-bool numbers (the plugin drops the rest).

Run it:  ``CUDA_VISIBLE_DEVICES=$SERVER_GPU python -m server.benchmark_server``
"""

from __future__ import annotations

import json
import math
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from server import runner

# Recognized pending statuses (must be one of these for the plugin to keep polling).
PENDING_STATUS = "running"
QUEUED_STATUS = "queued"

# job_id -> {"status": running|completed|failed, "metrics": dict|None, "error": str|None}
_JOBS: dict[str, dict] = {}
_JOBS_LOCK = threading.Lock()
# Serializes actual eval execution (heavy model load) across concurrent async jobs.
_EVAL_LOCK = threading.Lock()


def _json_sanitize(obj):
    """Recursively replace non-finite floats (NaN/Infinity) with None so the body
    is valid JSON. Bools and finite numbers pass through unchanged."""
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, dict):
        return {k: _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    return obj


def _log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] [server] {msg}", file=sys.stderr, flush=True)


def _execution_mode(body: dict) -> str:
    """Resolve async|sync. Body hint wins, then env, default async.

    Env precedence: ``BENCH_EXECUTION_MODE`` then ``EXECUTION_MODE``.
    """
    hint = str(body.get("execution_mode") or "").lower()
    if hint in ("async", "sync"):
        return hint
    env = (
        os.environ.get("BENCH_EXECUTION_MODE")
        or os.environ.get("EXECUTION_MODE")
        or "async"
    ).lower()
    return "sync" if env == "sync" else "async"


def _run_job(job_id: str, payload: dict) -> dict:
    """Execute the job, record its outcome in ``_JOBS``, and return the state dict."""
    with _JOBS_LOCK:
        _JOBS[job_id] = {"status": PENDING_STATUS, "metrics": None, "error": None}
    try:
        # Serialize eval execution: a single event (e.g. save + train_end at the last
        # step) fires overlapping jobs, and each eval loads the full base model. Running
        # them concurrently double-loads and OOMs a single GPU, so only one runs at a time.
        # The job is already registered as 'running' above, so the plugin keeps polling
        # while it waits its turn.
        with _EVAL_LOCK:
            metrics = runner.run_eval_job(payload)
        state = {"status": "completed", "metrics": metrics, "error": None}
        _log(f"job {job_id} completed: {metrics}")
    except Exception as exc:  # noqa: BLE001 - report any failure to the plugin
        state = {"status": "failed", "metrics": None, "error": str(exc)}
        _log(f"job {job_id} FAILED: {exc}")
    with _JOBS_LOCK:
        _JOBS[job_id] = state
    return state


class BenchmarkHandler(BaseHTTPRequestHandler):
    server_version = "TranslationBenchServer/1.0"
    protocol_version = "HTTP/1.1"

    # ---- response helpers -------------------------------------------------

    def _send_json(self, status_code: int, obj: dict) -> None:
        # The runner already drops non-finite metrics, but guard here too: NaN/Infinity
        # are not valid JSON. Sanitize non-finite floats to null, then allow_nan=False
        # asserts the body is standards-compliant for any HTTP client (not just requests).
        body = json.dumps(_json_sanitize(obj), allow_nan=False).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt: str, *args) -> None:  # noqa: A003 - stdlib override
        # Route stdlib access logging through our timestamped stderr logger.
        _log(f"{self.address_string()} {fmt % args}")

    # ---- routing ----------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802 - stdlib naming
        path = urlparse(self.path).path.rstrip("/")

        if path == "/health":
            self._send_json(200, {"status": "ok"})
            return

        # GET /eval/<job_id>
        if path.startswith("/eval/"):
            job_id = path[len("/eval/"):]
            with _JOBS_LOCK:
                state = _JOBS.get(job_id)
            if state is None:
                self._send_json(404, {"status": "error", "error": f"unknown job_id {job_id!r}"})
                return
            self._send_json(200, self._job_response(state))
            return

        self._send_json(404, {"status": "error", "error": f"no route for GET {self.path!r}"})

    def do_POST(self) -> None:  # noqa: N802 - stdlib naming
        path = urlparse(self.path).path.rstrip("/")
        if path != "/eval":
            self._send_json(404, {"status": "error", "error": f"no route for POST {self.path!r}"})
            return

        body = self._read_json_body()
        if body is None:
            return  # error already sent

        event = body.get("event", "eval")
        step = body.get("step", 0)
        job_id = f"{event}-{step}"
        mode = _execution_mode(body)
        _log(f"POST /eval job_id={job_id} mode={mode} payload={body}")

        if mode == "sync":
            state = _run_job(job_id, body)
            self._send_json(200, self._job_response(state))
            return

        # async: register as pending, run on a daemon thread, respond queued.
        with _JOBS_LOCK:
            _JOBS[job_id] = {"status": PENDING_STATUS, "metrics": None, "error": None}
        thread = threading.Thread(
            target=_run_job, args=(job_id, body), name=f"job-{job_id}", daemon=True
        )
        thread.start()
        self._send_json(200, {"status": QUEUED_STATUS, "job_id": job_id})

    # ---- helpers ----------------------------------------------------------

    def _read_json_body(self) -> dict | None:
        """Parse the request body as a JSON object; send an error and return None on failure."""
        try:
            length = int(self.headers.get("Content-Length", 0))
        except (TypeError, ValueError):
            length = 0
        raw = self.rfile.read(length) if length > 0 else b""
        if not raw:
            self._send_json(400, {"status": "error", "error": "empty request body"})
            return None
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            self._send_json(400, {"status": "error", "error": f"invalid JSON: {exc}"})
            return None
        if not isinstance(parsed, dict):
            self._send_json(400, {"status": "error", "error": "request body must be a JSON object"})
            return None
        return parsed

    @staticmethod
    def _job_response(state: dict) -> dict:
        """Shape a stored job state into the plugin-facing response object."""
        status = state.get("status")
        if status == "completed":
            return {"status": "completed", "metrics": state.get("metrics") or {}}
        if status == "failed":
            return {"status": "failed", "error": state.get("error") or "unknown error"}
        # pending
        return {"status": PENDING_STATUS}


def main() -> None:
    host = os.environ.get("BENCH_HOST", "127.0.0.1")
    try:
        port = int(os.environ.get("BENCH_PORT", "8765"))
    except ValueError:
        port = 8765
    mode = (
        os.environ.get("BENCH_EXECUTION_MODE")
        or os.environ.get("EXECUTION_MODE")
        or "async"
    )
    httpd = ThreadingHTTPServer((host, port), BenchmarkHandler)
    _log(
        f"listening on http://{host}:{port}  (POST /eval, GET /eval/<job_id>, GET /health) "
        f"default_mode={mode} CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}"
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        _log("shutting down (KeyboardInterrupt)")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
