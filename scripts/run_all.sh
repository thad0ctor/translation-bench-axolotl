#!/usr/bin/env bash
# scripts/run_all.sh — full benchmark: preflight -> data -> baselines -> both arms -> compare.
#
# Produces all four result cells and the comparison table. Stops on the first hard error;
# each run_*.sh cleans up its own server via trap, so a failure never leaks a GPU process.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/env.sh
source "${SCRIPT_DIR}/env.sh"

section() {
  echo
  echo "############################################################################"
  echo "## $*"
  echo "############################################################################"
}

section "PREFLIGHT"
"${AXOLOTL_PYTHON}" "${SCRIPT_DIR}/preflight.py"

section "BUILD DATA"
bash "${SCRIPT_DIR}/build_data.sh"

section "BASELINES (bf16_base, nvfp4_base)"
bash "${SCRIPT_DIR}/eval_base.sh" both

section "ARM A — bf16_lora"
bash "${SCRIPT_DIR}/run_bf16.sh"

section "ARM B — nvfp4_merge_aware"
bash "${SCRIPT_DIR}/run_nvfp4.sh"

section "COMPARE"
"${AXOLOTL_PYTHON}" -m eval.compare

echo
echo ">> run_all complete. Results in ${RESULTS_DIR}/ ; table in ${RESULTS_DIR}/comparison.md"
