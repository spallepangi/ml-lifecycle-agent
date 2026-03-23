#!/usr/bin/env bash
# =============================================================================
# start_dashboard.sh — Start FastAPI (:8080) + React dev server (:3000)
#
# Usage:
#   bash scripts/start_dashboard.sh
#   BUNDLE_PATH=models/serving bash scripts/start_dashboard.sh
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

BUNDLE_PATH="${BUNDLE_PATH:-models/serving}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8080}"
LOG_LEVEL="${LOG_LEVEL:-info}"

VENV="${REPO_ROOT}/.venv"
DASHBOARD_DIR="${REPO_ROOT}/dashboard"

# ----------- Validate prerequisites -----------------------------------------
if [[ ! -d "${VENV}" ]]; then
  echo "[start_dashboard.sh] ERROR: .venv not found. Run: python -m venv .venv && pip install -r requirements.txt"
  exit 1
fi

if [[ ! -f "${REPO_ROOT}/${BUNDLE_PATH}/model.pkl" ]]; then
  echo "[start_dashboard.sh] ERROR: model.pkl not found in ${BUNDLE_PATH}"
  echo "                     Run the pipeline first: dvc repro deploy"
  exit 1
fi

if ! command -v node &>/dev/null; then
  echo "[start_dashboard.sh] ERROR: Node.js not found. Install from https://nodejs.org"
  exit 1
fi

# ----------- Install dashboard deps if needed --------------------------------
if [[ ! -d "${DASHBOARD_DIR}/node_modules" ]]; then
  echo "[start_dashboard.sh] Installing dashboard dependencies..."
  cd "${DASHBOARD_DIR}" && npm install --silent
  cd "${REPO_ROOT}"
fi

# ----------- Cleanup on exit ------------------------------------------------
PIDS=()
cleanup() {
  echo ""
  echo "[start_dashboard.sh] Shutting down..."
  for pid in "${PIDS[@]}"; do
    kill "${pid}" 2>/dev/null || true
  done
}
trap cleanup EXIT INT TERM

# ----------- Start FastAPI --------------------------------------------------
source "${VENV}/bin/activate"
export BUNDLE_PATH="${BUNDLE_PATH}"
export LOG_LEVEL="$(echo "${LOG_LEVEL}" | tr '[:lower:]' '[:upper:]')"

echo "[start_dashboard.sh] Starting FastAPI on :${PORT}..."
cd "${REPO_ROOT}"
uvicorn src.deployment.server:app \
  --host "${HOST}" \
  --port "${PORT}" \
  --log-level "$(echo "${LOG_LEVEL}" | tr '[:upper:]' '[:lower:]')" \
  --no-access-log &
PIDS+=($!)

# Wait for FastAPI to be ready
echo "[start_dashboard.sh] Waiting for API..."
for i in $(seq 1 20); do
  if curl -sf "http://localhost:${PORT}/health" &>/dev/null; then
    echo "[start_dashboard.sh] API ready"
    break
  fi
  sleep 0.5
done

# ----------- Start React dev server ----------------------------------------
echo "[start_dashboard.sh] Starting React on :3000..."
cd "${DASHBOARD_DIR}"
npm run dev -- --host &
PIDS+=($!)
cd "${REPO_ROOT}"

echo ""
echo "  FastAPI  -> http://localhost:${PORT}"
echo "  Dashboard -> http://localhost:3000"
echo ""
echo "Press Ctrl+C to stop both servers."
echo ""

wait
