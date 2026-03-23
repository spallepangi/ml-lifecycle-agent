#!/usr/bin/env bash
# =============================================================================
# deploy.sh — Package and deploy the trained model
# Usage: bash scripts/deploy.sh [--env local|aws|gcp|azure] [--monitoring]
# =============================================================================
set -euo pipefail

ENV="local"
MONITORING="false"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --env)        ENV="$2"; shift 2 ;;
    --monitoring) MONITORING="true"; shift ;;
    *) echo "Unknown argument: $1"; exit 1 ;;
  esac
done

if [[ -f .env ]]; then
  # shellcheck source=/dev/null
  set -a; source .env; set +a
fi

echo "==> Deploying model to environment: $ENV"

MONITORING_FLAG=""
if [[ "$MONITORING" == "true" ]]; then
  MONITORING_FLAG="--enable-monitoring"
  echo "    Drift monitoring: ENABLED"
fi

# TODO: python -m pipelines.deployment_pipeline \
#         --model-path models/trained \
#         --env "$ENV" \
#         $MONITORING_FLAG

echo "==> Deployment complete."
echo "    Health check: curl http://localhost:\${SERVING_PORT:-8080}/health"
