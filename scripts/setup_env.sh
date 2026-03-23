#!/usr/bin/env bash
# =============================================================================
# setup_env.sh — Bootstrap the local development environment
# Usage: bash scripts/setup_env.sh [--cloud aws|gcp|azure]
# =============================================================================
set -euo pipefail

CLOUD=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --cloud) CLOUD="$2"; shift 2 ;;
    *) echo "Unknown argument: $1"; exit 1 ;;
  esac
done

echo "==> Creating Python virtual environment..."
python3 -m venv .venv
# shellcheck source=/dev/null
source .venv/bin/activate

echo "==> Installing dependencies..."
pip install --upgrade pip
pip install -r requirements-dev.txt

echo "==> Setting up pre-commit hooks..."
pre-commit install

echo "==> Initialising DVC..."
# TODO: dvc init (if not already initialised)
# dvc init --no-scm   # use --no-scm if git is already initialised

if [[ -n "$CLOUD" ]]; then
  echo "==> Configuring DVC remote for: $CLOUD"
  case "$CLOUD" in
    aws)
      # TODO: dvc remote add -d myremote s3://$AWS_S3_BUCKET/dvc-store
      echo "   Set AWS_S3_BUCKET in .env, then run: dvc remote add -d myremote s3://\$AWS_S3_BUCKET/dvc-store"
      ;;
    gcp)
      # TODO: dvc remote add -d myremote gs://$GCS_BUCKET/dvc-store
      echo "   Set GCS_BUCKET in .env, then run: dvc remote add -d myremote gs://\$GCS_BUCKET/dvc-store"
      ;;
    azure)
      # TODO: dvc remote add -d myremote azure://$AZURE_CONTAINER_NAME/dvc-store
      echo "   Set AZURE_CONTAINER_NAME in .env, then run the dvc remote add command"
      ;;
    *)
      echo "Unknown cloud: $CLOUD. Choose aws | gcp | azure."; exit 1 ;;
  esac
fi

echo "==> Copying .env.example -> .env (if missing)..."
if [[ ! -f .env ]]; then
  cp .env.example .env
  echo "   Edit .env and fill in your credentials."
fi

echo ""
echo "Done! Activate your environment with: source .venv/bin/activate"
