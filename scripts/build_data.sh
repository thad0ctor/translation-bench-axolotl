#!/usr/bin/env bash
# scripts/build_data.sh — build the training set data/train.jsonl from google/smol
# (smolsent__en_ti). Delegates to data/build_dataset.py, which shares INSTRUCTION /
# build_messages with eval so train-time and eval-time prompt wording are byte-identical.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/env.sh
source "${SCRIPT_DIR}/env.sh"

echo ">> building data/train.jsonl"
"${AXOLOTL_PYTHON}" "${REPO_ROOT}/data/build_dataset.py" --out "${REPO_ROOT}/data/train.jsonl" "$@"
echo ">> done: ${REPO_ROOT}/data/train.jsonl"
