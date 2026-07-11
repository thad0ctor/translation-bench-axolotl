"""Eval-job runner for the translation benchmark server.

``run_eval_job(payload)`` is the single codepath both the async worker thread and
the sync request handler call. It resolves an evaluation target from the incoming
axolotl-plugin payload plus the process environment, runs the (slow) translation
eval from the ``eval`` package, writes a per-step results file, and returns the
flat ``eval/tir/*`` metric dict the #3818 plugin expects.

Configuration is read from the environment only (see ``docs/SPEC.md``), so the
server stays decoupled from argparse. Heavy imports (torch / transformers / the
``eval`` package) are deferred into ``run_eval_job`` so the HTTP server can boot
on a machine where those runtime deps are not importable yet.

Errors are not swallowed: on failure ``run_eval_job`` raises, and the caller
(server) records the job as ``failed`` with the exception string.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

# Metric keys the server returns, already namespaced. The eval package produces
# the same short keys without the "eval/tir/" prefix; we add it here.
METRIC_PREFIX = "eval/tir/"

# ARM id -> base model. The four measured cells from SPEC.md. BASE_MODEL env
# always wins over this mapping.
ARM_BASE_MODELS = {
    "bf16_base": "Qwen/Qwen3-30B-A3B",
    "bf16_lora": "Qwen/Qwen3-30B-A3B",
    "nvfp4_base": "nvidia/Qwen3-30B-A3B-NVFP4",
    "nvfp4_merge_aware": "nvidia/Qwen3-30B-A3B-NVFP4",
}


def _log(msg: str) -> None:
    """Timestamped log line to stderr (shares the server's log stream)."""
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] [runner] {msg}", file=sys.stderr, flush=True)


def _env(name: str, default: str | None = None) -> str | None:
    val = os.environ.get(name)
    if val is None or val == "":
        return default
    return val


def _resolve_base_model(arm: str) -> str:
    """Base model id for ``arm``; ``BASE_MODEL`` env overrides the mapping."""
    override = _env("BASE_MODEL")
    if override:
        return override
    if arm in ARM_BASE_MODELS:
        return ARM_BASE_MODELS[arm]
    raise ValueError(
        f"Cannot resolve base model: ARM={arm!r} is not a known arm "
        f"({', '.join(sorted(ARM_BASE_MODELS))}) and BASE_MODEL is not set."
    )


def _eval_n() -> int | None:
    """Number of FLORES sentences; ``0`` (or unset->200) means the loader default.

    Returns ``None`` for "all rows" so it can be passed straight to
    ``load_flores_eng_tir(n=...)``.
    """
    raw = _env("EVAL_N", "200")
    try:
        n = int(raw)
    except (TypeError, ValueError):
        _log(f"EVAL_N={raw!r} is not an int; falling back to 200")
        return 200
    return None if n <= 0 else n


def _has_adapter(directory: str) -> bool:
    return bool(directory) and (Path(directory) / "adapter_config.json").is_file()


def _resolve_adapter_target(payload: dict) -> tuple[str, str | None]:
    """(base_model, adapter_dir) for EVAL_MODE=adapter.

    Prefer ``checkpoint_dir``; if it has no ``adapter_config.json`` fall back to
    ``output_dir`` (the plugin points ``checkpoint_dir`` at the latest
    ``checkpoint-<step>`` when one exists, else at ``output_dir`` already).
    """
    arm = _env("ARM", "")
    base = _resolve_base_model(arm)

    checkpoint_dir = payload.get("checkpoint_dir") or ""
    output_dir = payload.get("output_dir") or ""

    if _has_adapter(checkpoint_dir):
        adapter_dir = checkpoint_dir
    elif _has_adapter(output_dir):
        _log(
            f"no adapter_config.json in checkpoint_dir={checkpoint_dir!r}; "
            f"falling back to output_dir={output_dir!r}"
        )
        adapter_dir = output_dir
    else:
        # No adapter anywhere: evaluate the plain base (e.g. *_base cells).
        _log(
            f"no adapter_config.json found in checkpoint_dir={checkpoint_dir!r} "
            f"or output_dir={output_dir!r}; evaluating base model with no adapter"
        )
        adapter_dir = None

    return base, adapter_dir


def _run_merge_lora(merge_config: str) -> None:
    """Invoke axolotl's merge-lora CLI as a subprocess.

    Uses ``$AXOLOTL_PYTHON -m axolotl.cli.merge_lora`` when ``AXOLOTL_PYTHON`` is
    set, otherwise the ``axolotl merge-lora`` console script. Raises
    ``RuntimeError`` on non-zero exit with captured output.
    """
    axolotl_python = _env("AXOLOTL_PYTHON")
    if axolotl_python:
        cmd = [axolotl_python, "-m", "axolotl.cli.merge_lora", merge_config]
    else:
        cmd = ["axolotl", "merge-lora", merge_config]

    _log(f"running merge-lora: {' '.join(cmd)}")
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if proc.stdout:
        for line in proc.stdout.rstrip().splitlines():
            _log(f"  merge-lora | {line}")
    if proc.returncode != 0:
        raise RuntimeError(
            f"merge-lora exited {proc.returncode} for config {merge_config!r}"
        )


def _detect_merged_dir(payload: dict) -> str:
    """Locate the merged checkpoint dir written by merge-lora.

    Order: ``MERGED_DIR`` env, then ``<output_dir>/merged`` (axolotl's default).
    """
    override = _env("MERGED_DIR")
    if override:
        if not Path(override).is_dir():
            raise FileNotFoundError(f"MERGED_DIR={override!r} does not exist")
        return override

    output_dir = payload.get("output_dir") or ""
    candidate = str(Path(output_dir) / "merged")
    if Path(candidate).is_dir():
        return candidate

    raise FileNotFoundError(
        f"could not find merged dir (looked at MERGED_DIR env and {candidate!r}); "
        "set MERGED_DIR to the merge-lora output directory"
    )


def _resolve_merge_target(payload: dict) -> tuple[str, str | None]:
    """(base_model, adapter_dir) for EVAL_MODE=merge.

    Merge-aware NVFP4 adapters cannot be loaded on top of the base (#3822 rejects
    ``--dequant``), so we run ``merge-lora`` to bake the adapter into an NVFP4
    checkpoint and then evaluate that merged dir as a *plain base* (no adapter).
    """
    merge_config = _env("MERGE_CONFIG")
    if not merge_config:
        raise ValueError("EVAL_MODE=merge requires MERGE_CONFIG (path to axolotl yaml)")
    if not Path(merge_config).is_file():
        raise FileNotFoundError(f"MERGE_CONFIG={merge_config!r} does not exist")

    _run_merge_lora(merge_config)
    merged_dir = _detect_merged_dir(payload)
    _log(f"merged checkpoint ready at {merged_dir!r}; evaluating as plain base")
    # Treat the merged dir as the base model; no adapter attached on top.
    return merged_dir, None


def _filtered_kwargs(func, candidate: dict) -> dict:
    """Keep only kwargs ``func`` actually accepts.

    ``eval.translate.evaluate`` has a frozen ``(base_model, adapter_dir, srcs,
    refs, *, device, ...)`` signature; the ``...`` extras (generation caps, dtype)
    are owned by the other agent. Filtering by the real signature keeps this
    server compatible whatever the exact extra parameter names are, while still
    forwarding the ones that match. If the function takes ``**kwargs`` we forward
    everything.
    """
    import inspect

    try:
        sig = inspect.signature(func)
    except (TypeError, ValueError):
        return dict(candidate)

    if any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values()):
        return dict(candidate)

    accepted = set(sig.parameters)
    return {k: v for k, v in candidate.items() if k in accepted}


def _write_results(arm: str, step, metrics: dict, extra: dict) -> Path:
    """Write ``$RESULTS_DIR/$ARM/step-<step>.json`` and return its path."""
    results_dir = Path(_env("RESULTS_DIR", "./results")) / (arm or "unknown_arm")
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / f"step-{step}.json"
    doc = {"arm": arm, "step": step, "metrics": metrics, **extra}
    out_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False))
    _log(f"wrote results to {out_path}")
    return out_path


def _namespace_and_clean(raw: dict) -> dict:
    """Prefix metric keys with ``eval/tir/`` and keep only finite, non-bool numbers.

    Mirrors the plugin's own filter so what we return is exactly what it keeps.
    Booleans are excluded (``bool`` is an ``int`` subclass but not a metric).
    """
    out: dict[str, float] = {}
    for key, value in raw.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            _log(f"dropping non-numeric metric {key!r}={value!r}")
            continue
        if not math.isfinite(value):
            _log(f"dropping non-finite metric {key!r}={value!r}")
            continue
        name = key if key.startswith(METRIC_PREFIX) else METRIC_PREFIX + key
        out[name] = float(value)
    return out


def run_eval_job(payload: dict) -> dict:
    """Run one evaluation described by ``payload`` and return ``eval/tir/*`` metrics.

    ``payload`` is the axolotl-plugin body:
    ``{"event", "step", "checkpoint_dir", "output_dir"}``.

    Returns a flat ``dict[str, float]`` of finite metrics
    (``eval/tir/cer_mean``, ``chrf``, ``chrfpp``, ``spbleu``, ``nll``, ``n``).
    Raises on any failure so the server marks the job ``failed``.
    """
    arm = _env("ARM", "")
    eval_mode = (_env("EVAL_MODE", "adapter") or "adapter").lower()
    step = payload.get("step")
    event = payload.get("event")

    _log(
        f"start job event={event!r} step={step!r} ARM={arm!r} "
        f"EVAL_MODE={eval_mode!r} checkpoint_dir={payload.get('checkpoint_dir')!r}"
    )

    if eval_mode == "merge":
        base_model, adapter_dir = _resolve_merge_target(payload)
    elif eval_mode == "adapter":
        base_model, adapter_dir = _resolve_adapter_target(payload)
    else:
        raise ValueError(f"unknown EVAL_MODE={eval_mode!r} (expected adapter|merge)")

    n = _eval_n()
    max_new_tokens = int(_env("EVAL_MAX_NEW_TOKENS", "256"))
    batch_size = int(_env("EVAL_BATCH_SIZE", "16"))

    # Deferred heavy imports: keep the HTTP server bootable without torch.
    from eval.flores import load_flores_eng_tir
    from eval import translate

    _log(f"loading FLORES devtest (n={n if n is not None else 'all'}) …")
    srcs, refs = load_flores_eng_tir(split="devtest", n=n)
    _log(f"loaded {len(srcs)} eng/tir pairs; base_model={base_model!r} "
         f"adapter_dir={adapter_dir!r}")

    # The server process runs under CUDA_VISIBLE_DEVICES=$SERVER_GPU, so the only
    # visible GPU is index 0 inside this process.
    candidate_kwargs = {
        "device": "cuda:0",
        "max_new_tokens": max_new_tokens,
        "batch_size": batch_size,
    }
    kwargs = _filtered_kwargs(translate.evaluate, candidate_kwargs)

    _log(f"calling evaluate() with kwargs={sorted(kwargs)} …")
    try:
        raw_metrics = translate.evaluate(base_model, adapter_dir, srcs, refs, **kwargs)
    except Exception:
        # NVFP4 W4A4 does not compile on sm_120; merge-mode inference may fail
        # here. Surface the full traceback so the server records it verbatim.
        tb = traceback.format_exc()
        _log(f"evaluate() failed (EVAL_MODE={eval_mode}):\n{tb}")
        raise RuntimeError(
            f"evaluation failed for ARM={arm} EVAL_MODE={eval_mode} "
            f"base_model={base_model}: {tb}"
        )

    metrics = _namespace_and_clean(dict(raw_metrics))
    _log(f"metrics: {metrics}")

    _write_results(
        arm,
        step,
        metrics,
        extra={
            "event": event,
            "eval_mode": eval_mode,
            "base_model": base_model,
            "adapter_dir": adapter_dir,
            "n": len(srcs),
        },
    )
    return metrics
