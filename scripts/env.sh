#!/usr/bin/env bash
# scripts/env.sh — single source of truth for environment, meant to be `source`d.
#
#   source scripts/env.sh
#
# Loads repo/.env if present, resolves the axolotl python, and exports every env var the
# eval/server/scripts read (see docs/SPEC.md). Fails loudly if the axolotl venv is missing.

# --- locate repo root (works regardless of where this is sourced from) --------------
if [[ -n "${BASH_SOURCE[0]:-}" ]]; then
  _ENV_SH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
else
  _ENV_SH_DIR="$(cd "$(dirname "$0")" && pwd)"
fi
REPO_ROOT="$(cd "${_ENV_SH_DIR}/.." && pwd)"
export REPO_ROOT

# --- load .env (export each non-comment KEY=VAL) ------------------------------------
if [[ -f "${REPO_ROOT}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${REPO_ROOT}/.env"
  set +a
fi

# --- resolve axolotl python ----------------------------------------------------------
if [[ -z "${AXOLOTL_PYTHON:-}" ]]; then
  if [[ -n "${AXOLOTL_VENV:-}" ]]; then
    AXOLOTL_PYTHON="${AXOLOTL_VENV}/bin/python"
  fi
fi

if [[ -z "${AXOLOTL_VENV:-}" && -z "${AXOLOTL_PYTHON:-}" ]]; then
  echo "ERROR: AXOLOTL_VENV is unset and AXOLOTL_PYTHON not provided." >&2
  echo "       Set AXOLOTL_VENV=/path/to/axolotl/.venv (see .env.example)." >&2
  return 1 2>/dev/null || exit 1
fi

if [[ ! -x "${AXOLOTL_PYTHON:-/nonexistent}" ]]; then
  echo "ERROR: AXOLOTL_PYTHON does not exist or is not executable: ${AXOLOTL_PYTHON:-<unset>}" >&2
  echo "       Check AXOLOTL_VENV=${AXOLOTL_VENV:-<unset>} points at a venv with axolotl installed." >&2
  return 1 2>/dev/null || exit 1
fi
export AXOLOTL_VENV AXOLOTL_PYTHON

# --- defaults for every SPEC env var (do not clobber values from .env) --------------
export BENCH_HOST="${BENCH_HOST:-127.0.0.1}"
export BENCH_PORT="${BENCH_PORT:-8765}"
export BENCH_ENDPOINT="${BENCH_ENDPOINT:-http://${BENCH_HOST}:${BENCH_PORT}/eval}"
export TRAIN_GPU="${TRAIN_GPU:-0}"
export SERVER_GPU="${SERVER_GPU:-1}"
export EVAL_N="${EVAL_N:-200}"
export EVAL_MAX_NEW_TOKENS="${EVAL_MAX_NEW_TOKENS:-256}"
export EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-16}"
export RESULTS_DIR="${RESULTS_DIR:-./results}"
# ARM / EVAL_MODE are set per-run by the run_*.sh scripts; provide a sane EVAL_MODE default.
export EVAL_MODE="${EVAL_MODE:-adapter}"
# bf16 arm base model: HF id by default; point at a local copy to skip the ~61GB download.
export BF16_BASE_MODEL="${BF16_BASE_MODEL:-Qwen/Qwen3-30B-A3B}"
# HF_TOKEN is required for gated FLORES+; pass through if set (warn only, don't fail here).

# --- helper: run the axolotl python ------------------------------------------------
axolotl_py() { "$AXOLOTL_PYTHON" "$@"; }

# --- echo resolved config ------------------------------------------------------------
echo "== translation-bench env =="
echo "  REPO_ROOT       = ${REPO_ROOT}"
echo "  AXOLOTL_VENV    = ${AXOLOTL_VENV:-<unset>}"
echo "  AXOLOTL_PYTHON  = ${AXOLOTL_PYTHON}"
echo "  BENCH_ENDPOINT  = ${BENCH_ENDPOINT}"
echo "  TRAIN_GPU       = ${TRAIN_GPU}    SERVER_GPU = ${SERVER_GPU}"
echo "  EVAL_N          = ${EVAL_N}    MAX_NEW_TOKENS = ${EVAL_MAX_NEW_TOKENS}    BATCH = ${EVAL_BATCH_SIZE}"
echo "  RESULTS_DIR     = ${RESULTS_DIR}    EVAL_MODE = ${EVAL_MODE}"
echo "  HF_TOKEN        = $([[ -n "${HF_TOKEN:-}" ]] && echo 'set' || echo 'NOT set (FLORES+ is gated!)')"
echo "==========================="
