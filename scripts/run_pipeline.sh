#!/usr/bin/env bash
# =============================================================================
# run_pipeline.sh — Execute the full DVC pipeline
# Usage: bash scripts/run_pipeline.sh [--stage ingest|preprocess|train|evaluate]
# =============================================================================
set -euo pipefail

STAGE=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage) STAGE="$2"; shift 2 ;;
    *) echo "Unknown argument: $1"; exit 1 ;;
  esac
done

# Load environment variables
if [[ -f .env ]]; then
  # shellcheck source=/dev/null
  set -a; source .env; set +a
fi

echo "==> Starting MLflow tracking server (background)..."
# TODO: mlflow server --backend-store-uri sqlite:///experiments/mlflow.db \
#         --default-artifact-root ./experiments --host 0.0.0.0 --port 5000 &

if [[ -z "$STAGE" ]]; then
  echo "==> Running full DVC pipeline..."
  dvc repro
else
  echo "==> Running DVC stage: $STAGE"
  dvc repro "$STAGE"
fi

echo "==> Pipeline complete. View results:"
echo "    dvc metrics show"
echo "    dvc plots show"
echo "    mlflow ui --port 5000"
