#!/usr/bin/env bash
# scripts/eval_base.sh — pre-training baselines (the two `*_base` cells).
#
# Runs the standalone eval on SERVER_GPU for the untrained bases:
#   nvfp4_base -> nvidia/Qwen3-30B-A3B-NVFP4
#   bf16_base  -> Qwen/Qwen3-30B-A3B
# Full FLORES devtest (--n 0 = all 1012). Results land in results/<id>.json.
#
#   scripts/eval_base.sh              # both baselines
#   scripts/eval_base.sh nvfp4_base   # just one
#   scripts/eval_base.sh bf16_base
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/env.sh
source "${SCRIPT_DIR}/env.sh"

mkdir -p "${RESULTS_DIR}"

run_one() {
  local arm="$1" base="$2"
  # NVFP4 (modelopt) checkpoints can't be loaded by transformers -> use vLLM.
  local engine="transformers"
  case "${arm}" in nvfp4_*) engine="vllm" ;; esac
  echo ">> baseline eval: ${arm} (${base}) via ${engine} on SERVER_GPU=${SERVER_GPU}"
  CUDA_VISIBLE_DEVICES="${SERVER_GPU}" "${AXOLOTL_PYTHON}" -m eval.run_eval \
    --arm "${arm}" \
    --base "${base}" \
    --engine "${engine}" \
    --n "${EVAL_N}" \
    --out "${RESULTS_DIR}/${arm}.json" \
    --device cuda:0
  echo ">> wrote ${RESULTS_DIR}/${arm}.json"
}

which="${1:-both}"
case "${which}" in
  nvfp4_base) run_one nvfp4_base "nvidia/Qwen3-30B-A3B-NVFP4" ;;
  bf16_base)  run_one bf16_base  "${BF16_BASE_MODEL}" ;;
  both)
    run_one nvfp4_base "nvidia/Qwen3-30B-A3B-NVFP4"
    run_one bf16_base  "${BF16_BASE_MODEL}"
    ;;
  *)
    echo "usage: $0 [both|nvfp4_base|bf16_base]" >&2
    exit 2
    ;;
esac
