#!/usr/bin/env bash
# scripts/run_bf16.sh — Arm A: standard BF16 LoRA (Qwen/Qwen3-30B-A3B).
#
# 1. start the eval server in the background on SERVER_GPU (base+adapter, EVAL_MODE=adapter)
# 2. train configs/bf16_lora.yaml on TRAIN_GPU (plugin evals at save + train_end)
# 3. final full standalone eval of base+adapter -> results/bf16_lora.json
# 4. always kill the server (trap on EXIT)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/env.sh
source "${SCRIPT_DIR}/env.sh"

# --- arm wiring (read by the eval server via env) -----------------------------------
export ARM="bf16_lora"
export EVAL_MODE="adapter"
export BASE_MODEL="${BF16_BASE_MODEL}"
export MERGE_CONFIG="configs/bf16_lora.yaml"

CONFIG="${REPO_ROOT}/configs/bf16_lora.yaml"
OUTPUT_DIR="${REPO_ROOT}/outputs/bf16_lora"
HEALTH_URL="http://${BENCH_HOST}:${BENCH_PORT}/health"
SERVER_PID=""

cleanup() {
  if [[ -n "${SERVER_PID}" ]] && kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo ">> stopping eval server (pid ${SERVER_PID})"
    kill "${SERVER_PID}" 2>/dev/null || true
    for _ in $(seq 1 10); do kill -0 "${SERVER_PID}" 2>/dev/null || break; sleep 1; done
    kill -9 "${SERVER_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

mkdir -p "${RESULTS_DIR}"

echo ">> [1/3] starting eval server on SERVER_GPU=${SERVER_GPU} (ARM=${ARM}, EVAL_MODE=${EVAL_MODE})"
CUDA_VISIBLE_DEVICES="${SERVER_GPU}" nohup "${AXOLOTL_PYTHON}" -m server.benchmark_server \
  >"${REPO_ROOT}/.server.log" 2>&1 &
SERVER_PID=$!
echo "${SERVER_PID}" >"${REPO_ROOT}/.server.pid"

for _ in $(seq 1 90); do
  if curl -fsS -o /dev/null --max-time 2 "${HEALTH_URL}" 2>/dev/null; then break; fi
  sleep 1
done
if ! curl -fsS -o /dev/null --max-time 2 "${HEALTH_URL}" 2>/dev/null; then
  echo "!! eval server did not become healthy; see ${REPO_ROOT}/.server.log" >&2
  exit 1
fi
echo ">> server healthy at ${HEALTH_URL} (pid ${SERVER_PID})"

echo ">> [2/3] training ${CONFIG} on TRAIN_GPU=${TRAIN_GPU}"
CUDA_VISIBLE_DEVICES="${TRAIN_GPU}" "${AXOLOTL_PYTHON}" -m axolotl.cli.train "${CONFIG}"

echo ">> [3/3] final standalone eval (base + adapter) -> ${RESULTS_DIR}/${ARM}.json"
CUDA_VISIBLE_DEVICES="${SERVER_GPU}" "${AXOLOTL_PYTHON}" -m eval.run_eval \
  --arm "${ARM}" \
  --base "${BASE_MODEL}" \
  --adapter "${OUTPUT_DIR}" \
  --n "${EVAL_N}" \
  --out "${RESULTS_DIR}/${ARM}.json" \
  --device cuda:0

echo ">> ${ARM} complete -> ${RESULTS_DIR}/${ARM}.json"
