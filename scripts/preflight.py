#!/usr/bin/env python3
"""Preflight environment check for translation-bench-axolotl.

Run with the system python3 OR the axolotl python:

    python3 scripts/preflight.py
    "$AXOLOTL_PYTHON" scripts/preflight.py

Prints a PASS/WARN/FAIL summary of GPUs, CUDA/nvcc, torch/transformers, whether axolotl
and both PR plugins import, and a LOUD warning that on sm_120 (workstation Blackwell) the
native NVFP4 W4A4 CUTLASS GEMM does not compile and a W4A16 fallback is expected. Every
optional import is guarded; this script always exits 0 so it never blocks a run.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

PASS = "PASS"
WARN = "WARN"
FAIL = "FAIL"

_rows: list[tuple[str, str, str]] = []


def record(status: str, name: str, detail: str = "") -> None:
    _rows.append((status, name, detail))
    marker = {PASS: "[ OK ]", WARN: "[WARN]", FAIL: "[FAIL]"}[status]
    line = f"{marker} {name}"
    if detail:
        line += f": {detail}"
    print(line)


def hr(title: str) -> None:
    print("\n" + "-" * 72)
    print(title)
    print("-" * 72)


# --------------------------------------------------------------------------------------
# GPUs
# --------------------------------------------------------------------------------------
def check_gpus() -> list[tuple[int, str]]:
    """Return list of (compute_major, name) via torch if available, else nvidia-smi."""
    hr("GPUs")
    caps: list[tuple[int, str]] = []

    torch = None
    try:
        import torch as _torch

        torch = _torch
    except Exception as exc:  # noqa: BLE001
        record(WARN, "import torch", f"unavailable ({exc.__class__.__name__}); using nvidia-smi")

    if torch is not None:
        try:
            if not torch.cuda.is_available():
                record(WARN, "torch.cuda", "CUDA not available to torch")
            else:
                for i in range(torch.cuda.device_count()):
                    name = torch.cuda.get_device_name(i)
                    major, minor = torch.cuda.get_device_capability(i)
                    try:
                        total = torch.cuda.get_device_properties(i).total_memory / (1024**3)
                        mem = f"{total:.0f}GB"
                    except Exception:  # noqa: BLE001
                        mem = "?GB"
                    record(PASS, f"cuda:{i}", f"{name}  sm_{major}{minor}  {mem}")
                    caps.append((major * 10 + minor, name))
                return caps
        except Exception as exc:  # noqa: BLE001
            record(WARN, "torch GPU enumeration", str(exc))

    # Fallback: nvidia-smi
    smi = shutil.which("nvidia-smi")
    if not smi:
        record(FAIL, "nvidia-smi", "not found and torch could not enumerate GPUs")
        return caps
    try:
        out = subprocess.run(
            [smi, "--query-gpu=name,compute_cap,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        ).stdout.strip()
        for idx, ln in enumerate(l for l in out.splitlines() if l.strip()):
            parts = [p.strip() for p in ln.split(",")]
            name = parts[0] if parts else "?"
            cc = parts[1] if len(parts) > 1 else "?"
            mem = parts[2] if len(parts) > 2 else "?"
            record(PASS, f"gpu:{idx}", f"{name}  cc {cc}  {mem}")
            try:
                major = int(str(cc).split(".")[0])
                caps.append((major * 10, name))
            except Exception:  # noqa: BLE001
                pass
    except Exception as exc:  # noqa: BLE001
        record(FAIL, "nvidia-smi query", str(exc))
    return caps


# --------------------------------------------------------------------------------------
# CUDA / nvcc
# --------------------------------------------------------------------------------------
def check_cuda_toolchain() -> None:
    hr("CUDA toolchain")
    nvcc = shutil.which("nvcc")
    if not nvcc:
        record(WARN, "nvcc", "not on PATH (fine if you only run prebuilt wheels)")
    else:
        try:
            out = subprocess.run([nvcc, "--version"], capture_output=True, text=True, timeout=30).stdout
            ver = next((l.strip() for l in out.splitlines() if "release" in l.lower()), out.strip().splitlines()[-1])
            record(PASS, "nvcc", ver)
        except Exception as exc:  # noqa: BLE001
            record(WARN, "nvcc --version", str(exc))
    try:
        import torch

        record(PASS, "torch CUDA runtime", f"torch.version.cuda={torch.version.cuda}")
    except Exception:  # noqa: BLE001
        pass


# --------------------------------------------------------------------------------------
# Python libs
# --------------------------------------------------------------------------------------
def check_libs() -> None:
    hr("Python libraries (in THIS interpreter)")
    print(f"       interpreter = {sys.executable}")

    def _ver(mod: str, attr: str = "__version__"):
        try:
            m = __import__(mod)
            return getattr(m, attr, "?")
        except Exception as exc:  # noqa: BLE001
            return None if isinstance(exc, ImportError) else f"ERR:{exc.__class__.__name__}"

    for mod in ("torch", "transformers", "peft", "accelerate"):
        v = _ver(mod)
        if v is None:
            record(WARN, f"import {mod}", "not installed in this interpreter")
        elif isinstance(v, str) and v.startswith("ERR:"):
            record(WARN, f"import {mod}", v)
        else:
            record(PASS, f"import {mod}", str(v))

    # Harness deps (eval/server) — must be importable in AXOLOTL_PYTHON env.
    for mod in ("jiwer", "sacrebleu", "datasets", "requests"):
        v = _ver(mod)
        if v is None:
            record(WARN, f"import {mod}", "MISSING — run `make setup` (uv pip install -r requirements-harness.txt)")
        elif isinstance(v, str) and v.startswith("ERR:"):
            record(WARN, f"import {mod}", v)
        else:
            record(PASS, f"import {mod}", str(v))


# --------------------------------------------------------------------------------------
# axolotl + PR plugins
# --------------------------------------------------------------------------------------
def check_axolotl() -> None:
    hr("axolotl + PR plugins")
    try:
        import axolotl  # noqa: F401

        record(PASS, "import axolotl", getattr(axolotl, "__version__", "installed"))
    except Exception as exc:  # noqa: BLE001
        record(FAIL, "import axolotl", f"{exc.__class__.__name__}: {exc}")
        return

    # PR #3818 — benchmark_api plugin
    try:
        import importlib

        importlib.import_module("axolotl.integrations.benchmark_api")
        record(PASS, "benchmark_api plugin (#3818)", "importable")
    except Exception as exc:  # noqa: BLE001
        record(FAIL, "benchmark_api plugin (#3818)", f"{exc.__class__.__name__}: {exc}")

    # PR #3822 — KernelsPlugin / SonicMoE
    try:
        import importlib

        importlib.import_module("axolotl.integrations.kernels")
        record(PASS, "KernelsPlugin (#3822)", "importable")
    except Exception as exc:  # noqa: BLE001
        record(WARN, "KernelsPlugin (#3822)", f"{exc.__class__.__name__}: {exc}")

    for cand in ("sonicmoe", "sonic_moe"):
        try:
            import importlib

            importlib.import_module(cand)
            record(PASS, f"import {cand}", "importable")
            break
        except Exception:  # noqa: BLE001
            continue
    else:
        record(WARN, "sonicmoe", "not importable as a top-level module (may live inside axolotl)")


# --------------------------------------------------------------------------------------
# sm_120 NVFP4 warning
# --------------------------------------------------------------------------------------
def check_sm120(caps: list[tuple[int, str]]) -> None:
    hr("NVFP4 / sm_120 fallback check")
    train_gpu = os.environ.get("TRAIN_GPU", "0")
    try:
        idx = int(train_gpu)
    except ValueError:
        idx = 0

    train_cap = caps[idx][0] if 0 <= idx < len(caps) else (caps[0][0] if caps else None)

    if train_cap is None:
        record(WARN, "train GPU compute cap", "unknown — could not enumerate GPUs")
        return

    if train_cap == 120:
        record(
            WARN,
            f"TRAIN_GPU={train_gpu} is sm_120",
            "native NVFP4 W4A4 CUTLASS GEMM will NOT compile; W4A16 fallback expected",
        )
        print()
        print("  " + "!" * 66)
        print("  !!  sm_120 (workstation Blackwell): SonicMoE native W4A4 CUTLASS      !!")
        print("  !!  GEMM does not compile (datacenter SM100/B200 only). A W4A16       !!")
        print("  !!  fallback is EXPECTED to engage. This is a first-class result —    !!")
        print("  !!  record it in the run logs, it is not a failure.                   !!")
        print("  " + "!" * 66)
        print()
    else:
        record(PASS, f"TRAIN_GPU={train_gpu} compute cap", f"sm_{train_cap} (not sm_120)")


# --------------------------------------------------------------------------------------
# HF token / FLORES access
# --------------------------------------------------------------------------------------
def check_hf() -> None:
    hr("Hugging Face / FLORES+ access")
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        record(WARN, "HF_TOKEN", "not set — FLORES+ is GATED and model pulls may fail")
        return
    record(PASS, "HF_TOKEN", "set")
    # Best-effort reachability check for the gated eval dataset.
    try:
        import requests

        r = requests.get(
            "https://huggingface.co/api/datasets/openlanguagedata/flores_plus",
            headers={"Authorization": f"Bearer {token}"},
            timeout=15,
        )
        if r.status_code == 200:
            gated = ""
            try:
                gated = f" (gated={r.json().get('gated')})"
            except Exception:  # noqa: BLE001
                pass
            record(PASS, "FLORES+ metadata", f"reachable{gated}")
        elif r.status_code in (401, 403):
            record(WARN, "FLORES+ access", f"HTTP {r.status_code} — accept terms on the dataset page")
        else:
            record(WARN, "FLORES+ metadata", f"HTTP {r.status_code}")
    except Exception as exc:  # noqa: BLE001
        record(WARN, "FLORES+ reachability", f"could not check ({exc.__class__.__name__})")


# --------------------------------------------------------------------------------------
def main() -> int:
    print("=" * 72)
    print("translation-bench-axolotl :: preflight")
    print("=" * 72)

    caps = check_gpus()
    check_cuda_toolchain()
    check_libs()
    check_axolotl()
    check_sm120(caps)
    check_hf()

    hr("Summary")
    n_pass = sum(1 for s, _, _ in _rows if s == PASS)
    n_warn = sum(1 for s, _, _ in _rows if s == WARN)
    n_fail = sum(1 for s, _, _ in _rows if s == FAIL)
    for s, name, detail in _rows:
        if s in (WARN, FAIL):
            print(f"  {s}  {name}" + (f" — {detail}" if detail else ""))
    print(f"\n  {n_pass} PASS   {n_warn} WARN   {n_fail} FAIL")
    if n_fail:
        print("  -> FAIL items above are likely to block a real run. Fix before `make all`.")
    elif n_warn:
        print("  -> WARN items are expected on sm_120 / gated-data setups. Review, then proceed.")
    else:
        print("  -> All green.")
    print("=" * 72)
    return 0  # always succeed; this is advisory


if __name__ == "__main__":
    sys.exit(main())
