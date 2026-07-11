#!/usr/bin/env bash
# scripts/run_fullseq.sh — resilient full sequence for a first validation pass.
#
# Same stages as run_all.sh (baselines -> bf16 arm -> nvfp4 arm -> compare) but each heavy
# stage is GUARDED: a failure (e.g. NVFP4 inference/training not working on sm_120) is
# recorded and the sequence continues, so the surviving cells still produce a comparison.
# Each run_*.sh cleans up its own server via trap, so a failed stage never leaks a GPU proc.
set -uo pipefail   # NOTE: no -e; we handle errors per-stage.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/env.sh
source "${SCRIPT_DIR}/env.sh"

declare -A STATUS
stage() {
  local name="$1"; shift
  echo
  echo "############################################################################"
  echo "## $(date '+%F %T')  STAGE: ${name}"
  echo "############################################################################"
  if "$@"; then STATUS[$name]="OK"; echo ">> STAGE ${name}: OK"
  else local rc=$?; STATUS[$name]="FAILED(rc=${rc})"; echo ">> STAGE ${name}: FAILED (rc=${rc}) — continuing"; fi
}

stage "data"          bash "${SCRIPT_DIR}/build_data.sh"
stage "bf16_base"     bash "${SCRIPT_DIR}/eval_base.sh" bf16_base
stage "nvfp4_base"    bash "${SCRIPT_DIR}/eval_base.sh" nvfp4_base
stage "bf16_lora"     bash "${SCRIPT_DIR}/run_bf16.sh"
stage "nvfp4_merge"   bash "${SCRIPT_DIR}/run_nvfp4.sh"
stage "compare"       "${AXOLOTL_PYTHON}" -m eval.compare

echo
echo "############################################################################"
echo "## FULL SEQUENCE SUMMARY  ($(date '+%F %T'))"
echo "############################################################################"
for k in data bf16_base nvfp4_base bf16_lora nvfp4_merge compare; do
  printf "  %-14s %s\n" "$k" "${STATUS[$k]:-skipped}"
done
echo
echo ">> Results: ${RESULTS_DIR}/*.json ; table: ${RESULTS_DIR}/comparison.md"
