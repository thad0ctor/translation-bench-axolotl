#!/usr/bin/env bash
# scripts/run_nvfp4.sh — Arm B: merge-aware NVFP4 LoRA (nvidia/Qwen3-30B-A3B-NVFP4).
#
# 1. start the eval server in the background on SERVER_GPU (EVAL_MODE=merge)
# 2. train configs/nvfp4_merge_aware_lora.yaml on TRAIN_GPU (plugin evals at train_end)
# 3. merge the adapter into the NVFP4 checkpoint (merge-aware adapters CANNOT be loaded
#    on top — they must be merged, and --dequant is rejected by #3822)
# 4. final full standalone eval of the MERGED dir -> results/nvfp4_merge_aware.json
# 5. always kill the server (trap on EXIT)
#
# Expected on sm_120: native W4A4 does not compile; W4A16 fallback engages (see preflight).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/env.sh
source "${SCRIPT_DIR}/env.sh"

# --- arm wiring (read by the eval server via env) -----------------------------------
export ARM="nvfp4_merge_aware"
export EVAL_MODE="merge"
export BASE_MODEL="nvidia/Qwen3-30B-A3B-NVFP4"
export MERGE_CONFIG="configs/nvfp4_merge_aware_lora.yaml"

CONFIG="${REPO_ROOT}/configs/nvfp4_merge_aware_lora.yaml"
OUTPUT_DIR="${REPO_ROOT}/outputs/nvfp4_merge_aware"
MERGED_DIR="${OUTPUT_DIR}/merged"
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

echo ">> [1/4] starting eval server on SERVER_GPU=${SERVER_GPU} (ARM=${ARM}, EVAL_MODE=${EVAL_MODE})"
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

echo ">> [2/4] training ${CONFIG} on TRAIN_GPU=${TRAIN_GPU}"
CUDA_VISIBLE_DEVICES="${TRAIN_GPU}" "${AXOLOTL_PYTHON}" -m axolotl.cli.train "${CONFIG}"

echo ">> [3/4] merging LoRA into NVFP4 checkpoint -> ${MERGED_DIR}"
CUDA_VISIBLE_DEVICES="${TRAIN_GPU}" "${AXOLOTL_PYTHON}" -m axolotl.cli.merge_lora "${CONFIG}"

echo ">> [4/4] final standalone eval (merged dir) -> ${RESULTS_DIR}/${ARM}.json"
CUDA_VISIBLE_DEVICES="${SERVER_GPU}" "${AXOLOTL_PYTHON}" -m eval.run_eval \
  --arm "${ARM}" \
  --base "${BASE_MODEL}" \
  --merged-dir "${MERGED_DIR}" \
  --engine vllm \
  --n "${EVAL_N}" \
  --out "${RESULTS_DIR}/${ARM}.json" \
  --device cuda:0

echo ">> ${ARM} complete -> ${RESULTS_DIR}/${ARM}.json"
