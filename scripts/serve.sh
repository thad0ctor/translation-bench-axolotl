#!/usr/bin/env bash
# scripts/serve.sh — run the benchmark eval server (server/benchmark_server.py).
#
# The server binds BENCH_HOST:BENCH_PORT and generates on SERVER_GPU (the second 96GB card),
# kept separate from the training GPU. Usage:
#
#   scripts/serve.sh            # foreground (Ctrl-C to stop) — default
#   scripts/serve.sh start      # background, writes .server.pid, waits for /health
#   scripts/serve.sh stop       # kill the pid in .server.pid
#   scripts/serve.sh status     # report whether it is up
#
# The run_*.sh scripts start/stop the server themselves; this wrapper is for manual use.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/env.sh
source "${SCRIPT_DIR}/env.sh"

PID_FILE="${REPO_ROOT}/.server.pid"
HEALTH_URL="http://${BENCH_HOST}:${BENCH_PORT}/health"

_is_up() {
  curl -fsS -o /dev/null --max-time 2 "${HEALTH_URL}" 2>/dev/null
}

_wait_for_health() {
  local tries="${1:-60}"
  for _ in $(seq 1 "${tries}"); do
    if _is_up; then return 0; fi
    sleep 1
  done
  return 1
}

cmd="${1:-foreground}"
case "${cmd}" in
  foreground|fg)
    echo ">> serving on ${BENCH_HOST}:${BENCH_PORT} (SERVER_GPU=${SERVER_GPU}), foreground"
    exec env CUDA_VISIBLE_DEVICES="${SERVER_GPU}" "${AXOLOTL_PYTHON}" -m server.benchmark_server
    ;;
  start)
    if [[ -f "${PID_FILE}" ]] && kill -0 "$(cat "${PID_FILE}")" 2>/dev/null; then
      echo ">> server already running (pid $(cat "${PID_FILE}"))"
      exit 0
    fi
    echo ">> starting server in background on ${BENCH_HOST}:${BENCH_PORT} (SERVER_GPU=${SERVER_GPU})"
    CUDA_VISIBLE_DEVICES="${SERVER_GPU}" nohup "${AXOLOTL_PYTHON}" -m server.benchmark_server \
      >"${REPO_ROOT}/.server.log" 2>&1 &
    echo $! >"${PID_FILE}"
    echo ">> pid $(cat "${PID_FILE}"), log ${REPO_ROOT}/.server.log"
    if _wait_for_health 60; then
      echo ">> server healthy at ${HEALTH_URL}"
    else
      echo "!! server did not become healthy in time; see ${REPO_ROOT}/.server.log" >&2
      exit 1
    fi
    ;;
  stop)
    if [[ -f "${PID_FILE}" ]]; then
      pid="$(cat "${PID_FILE}")"
      if kill -0 "${pid}" 2>/dev/null; then
        echo ">> stopping server (pid ${pid})"
        kill "${pid}" 2>/dev/null || true
        for _ in $(seq 1 10); do kill -0 "${pid}" 2>/dev/null || break; sleep 1; done
        kill -9 "${pid}" 2>/dev/null || true
      fi
      rm -f "${PID_FILE}"
    else
      echo ">> no ${PID_FILE}; nothing to stop"
    fi
    ;;
  status)
    if _is_up; then
      echo ">> UP at ${HEALTH_URL}"
    else
      echo ">> DOWN (no response at ${HEALTH_URL})"
    fi
    ;;
  *)
    echo "usage: $0 [foreground|start|stop|status]" >&2
    exit 2
    ;;
esac
