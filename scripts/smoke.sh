#!/usr/bin/env bash
# scripts/smoke.sh — end-to-end wiring smoke test (NO GPU-heavy / NVFP4 path).
#
# Proves config parsing + benchmark_api plugin load + eval-server handshake work, using a
# tiny random Qwen3-MoE and an 8-row mini train set. The numbers are meaningless; this only
# validates the plumbing before committing a 30B run. See configs/smoke_tiny_moe.yaml.
#
# 1. write an 8-row data/train.jsonl (backing up any real one first)
# 2. start the eval server in the background
# 3. train configs/smoke_tiny_moe.yaml (max_steps 2)
# 4. always restore data/train.jsonl and kill the server
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/env.sh
source "${SCRIPT_DIR}/env.sh"

# For the smoke test we do not want to hit gated data or a real arm.
export ARM="smoke"
export EVAL_MODE="adapter"
export BASE_MODEL="tiny-random/qwen3-moe"
export MERGE_CONFIG="configs/smoke_tiny_moe.yaml"
export EVAL_N="4"   # tiny eval if the server tries FLORES; keep it minimal

CONFIG="${REPO_ROOT}/configs/smoke_tiny_moe.yaml"
TRAIN_JSONL="${REPO_ROOT}/data/train.jsonl"
BACKUP=""
HEALTH_URL="http://${BENCH_HOST}:${BENCH_PORT}/health"
SERVER_PID=""

cleanup() {
  if [[ -n "${SERVER_PID}" ]] && kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo ">> stopping eval server (pid ${SERVER_PID})"
    kill "${SERVER_PID}" 2>/dev/null || true
    for _ in $(seq 1 10); do kill -0 "${SERVER_PID}" 2>/dev/null || break; sleep 1; done
    kill -9 "${SERVER_PID}" 2>/dev/null || true
  fi
  # restore any real train.jsonl we shadowed
  if [[ -n "${BACKUP}" && -f "${BACKUP}" ]]; then
    mv -f "${BACKUP}" "${TRAIN_JSONL}"
    echo ">> restored original ${TRAIN_JSONL}"
  fi
}
trap cleanup EXIT INT TERM

mkdir -p "${REPO_ROOT}/data"
if [[ -f "${TRAIN_JSONL}" ]]; then
  BACKUP="${TRAIN_JSONL}.smoke-bak.$$"
  mv -f "${TRAIN_JSONL}" "${BACKUP}"
  echo ">> shadowed existing ${TRAIN_JSONL} -> ${BACKUP}"
fi

echo ">> writing 8-row mini train set to ${TRAIN_JSONL}"
"${AXOLOTL_PYTHON}" - "${TRAIN_JSONL}" <<'PY'
import json, sys
INSTRUCTION = "Translate the following English text to Tigrinya."
pairs = [
    ("Hello, how are you?", "ሰላም፣ ከመሉ2"),
    ("Good morning.", "ከምዓልቶ፡"),
    ("Thank you very much.", "በጣዕሚ የቀንየለክ።"),
    ("What is your name?", "መን እዩ ስምካ2"),
    ("I am learning a new language.", "ሓድሽ ቀባንዋ እመሃረዕዩ።"),
    ("The weather is nice today.", "ኩነታ ፅበቅ ዕዩ።"),
    ("Please help me.", "በጀኺም ላገዑ።"),
    ("See you tomorrow.", "ጸባሕ እሓነመ።"),
]
out = sys.argv[1]
with open(out, "w", encoding="utf-8") as fh:
    for src, trg in pairs:
        rec = {"messages": [
            {"role": "user", "content": f"{INSTRUCTION}\n\n{src}"},
            {"role": "assistant", "content": trg},
        ]}
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
print(f"wrote 8 rows -> {out}")
PY

echo ">> starting eval server on SERVER_GPU=${SERVER_GPU}"
CUDA_VISIBLE_DEVICES="${SERVER_GPU}" nohup "${AXOLOTL_PYTHON}" -m server.benchmark_server \
  >"${REPO_ROOT}/.server.log" 2>&1 &
SERVER_PID=$!
echo "${SERVER_PID}" >"${REPO_ROOT}/.server.pid"

for _ in $(seq 1 60); do
  if curl -fsS -o /dev/null --max-time 2 "${HEALTH_URL}" 2>/dev/null; then break; fi
  sleep 1
done
if ! curl -fsS -o /dev/null --max-time 2 "${HEALTH_URL}" 2>/dev/null; then
  echo "!! eval server did not become healthy; see ${REPO_ROOT}/.server.log" >&2
  exit 1
fi
echo ">> server healthy at ${HEALTH_URL} (pid ${SERVER_PID})"

echo ">> training ${CONFIG} (smoke, max_steps 2)"
CUDA_VISIBLE_DEVICES="${TRAIN_GPU}" "${AXOLOTL_PYTHON}" -m axolotl.cli.train "${CONFIG}"

echo ">> SMOKE PASSED: config parsed, plugin loaded, server handshake OK."
