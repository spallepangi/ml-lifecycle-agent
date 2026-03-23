#!/usr/bin/env bash
# =============================================================================
# serve.sh — Start the FastAPI model server
#
# Usage:
#   bash scripts/serve.sh                          # defaults
#   bash scripts/serve.sh --bundle models/serving  # custom bundle path
#   bash scripts/serve.sh --port 8080 --host 0.0.0.0
#   LOG_LEVEL=DEBUG bash scripts/serve.sh
#
# Environment variables (override defaults):
#   BUNDLE_PATH   — path to the packaged model bundle directory
#   HOST          — bind address (default: 0.0.0.0)
#   PORT          — bind port    (default: 8080)
#   LOG_LEVEL     — uvicorn/app log level (default: info)
#   WORKERS       — number of uvicorn worker processes (default: 1)
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# ----------- Defaults ---------------------------------------------------------
BUNDLE_PATH="${BUNDLE_PATH:-models/serving}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8080}"
LOG_LEVEL="${LOG_LEVEL:-info}"
WORKERS="${WORKERS:-1}"

# ----------- Parse CLI args ---------------------------------------------------
while [[ $# -gt 0 ]]; do
  case "$1" in
    --bundle)  BUNDLE_PATH="$2"; shift 2 ;;
    --host)    HOST="$2";        shift 2 ;;
    --port)    PORT="$2";        shift 2 ;;
    --workers) WORKERS="$2";     shift 2 ;;
    --help|-h)
      sed -n '2,20p' "$0"
      exit 0
      ;;
    *) echo "Unknown argument: $1"; exit 1 ;;
  esac
done

# ----------- Activate virtual environment -------------------------------------
VENV="${REPO_ROOT}/.venv"
if [[ -d "${VENV}" ]]; then
  # shellcheck source=/dev/null
  source "${VENV}/bin/activate"
  echo "[serve.sh] Activated venv: ${VENV}"
else
  echo "[serve.sh] WARNING: .venv not found at ${VENV}, using system Python"
fi

# ----------- Validate bundle --------------------------------------------------
BUNDLE_ABS="${REPO_ROOT}/${BUNDLE_PATH}"
if [[ ! -f "${BUNDLE_ABS}/model.pkl" ]]; then
  echo "[serve.sh] ERROR: model.pkl not found in bundle: ${BUNDLE_ABS}"
  echo "           Run the pipeline first: dvc repro deploy"
  exit 1
fi

# ----------- Export env vars for the app -------------------------------------
export BUNDLE_PATH="${BUNDLE_PATH}"
export LOG_LEVEL="$(echo "${LOG_LEVEL}" | tr '[:lower:]' '[:upper:]')"    # uppercase for loguru

# ----------- Start server -----------------------------------------------------
echo "[serve.sh] Starting ML Lifecycle Agent server"
echo "[serve.sh]   Bundle : ${BUNDLE_PATH}"
echo "[serve.sh]   Host   : ${HOST}:${PORT}"
echo "[serve.sh]   Workers: ${WORKERS}"
echo "[serve.sh]   Log    : ${LOG_LEVEL}"
echo ""

cd "${REPO_ROOT}"
exec uvicorn src.deployment.server:app \
  --host "${HOST}" \
  --port "${PORT}" \
  --workers "${WORKERS}" \
  --log-level "$(echo "${LOG_LEVEL}" | tr '[:upper:]' '[:lower:]')" \
  --no-access-log
