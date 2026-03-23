"""MLflow experiments and runs endpoints."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import mlflow
import mlflow.tracking
from fastapi import APIRouter, HTTPException

from src.utils.logging import get_logger

logger = get_logger(__name__)
router = APIRouter(prefix="/experiments", tags=["experiments"])

ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_URI = f"sqlite:///{ROOT}/experiments/mlflow/tracking.db"


def _client() -> mlflow.tracking.MlflowClient:
    uri = os.environ.get("MLFLOW_TRACKING_URI", _DEFAULT_URI)
    mlflow.set_tracking_uri(uri)
    return mlflow.tracking.MlflowClient()


def _clean_metrics(d: dict[str, Any]) -> dict[str, Any]:
    return {k: round(v, 6) if isinstance(v, float) else v for k, v in d.items()}


@router.get("")
async def list_experiments() -> list[dict[str, Any]]:
    client = _client()
    try:
        exps = client.search_experiments()
    except Exception as exc:
        raise HTTPException(500, detail=f"MLflow error: {exc}") from exc

    result = []
    for exp in exps:
        try:
            runs = client.search_runs(experiment_ids=[exp.experiment_id], max_results=1000)
            run_count = len(runs)
        except Exception:
            run_count = 0
        result.append({
            "experiment_id": exp.experiment_id,
            "name": exp.name,
            "lifecycle_stage": exp.lifecycle_stage,
            "run_count": run_count,
        })
    return result


@router.get("/runs")
async def list_runs(experiment_name: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
    client = _client()
    uri = os.environ.get("MLFLOW_TRACKING_URI", _DEFAULT_URI)
    mlflow.set_tracking_uri(uri)

    try:
        if experiment_name:
            exp = client.get_experiment_by_name(experiment_name)
            exp_ids = [exp.experiment_id] if exp else []
        else:
            exp_ids = [e.experiment_id for e in client.search_experiments()]

        if not exp_ids:
            return []

        df = mlflow.search_runs(
            experiment_ids=exp_ids,
            max_results=limit,
            order_by=["start_time DESC"],
        )
    except Exception as exc:
        raise HTTPException(500, detail=f"MLflow error: {exc}") from exc

    if df.empty:
        return []

    result = []
    for _, row in df.iterrows():
        metrics = {k.removeprefix("metrics."): v for k, v in row.items() if k.startswith("metrics.")}
        params = {k.removeprefix("params."): v for k, v in row.items() if k.startswith("params.")}
        tags = {k.removeprefix("tags."): v for k, v in row.items() if k.startswith("tags.")}
        result.append({
            "run_id": row.get("run_id"),
            "experiment_id": row.get("experiment_id"),
            "status": row.get("status"),
            "start_time": str(row.get("start_time", "")),
            "end_time": str(row.get("end_time", "")),
            "metrics": _clean_metrics({k: v for k, v in metrics.items() if v == v}),  # drop NaN
            "params": {k: v for k, v in params.items() if v is not None},
            "tags": {k: v for k, v in tags.items() if v is not None},
        })
    return result


@router.get("/runs/{run_id}")
async def get_run(run_id: str) -> dict[str, Any]:
    client = _client()
    try:
        run = client.get_run(run_id)
    except Exception as exc:
        raise HTTPException(404, detail=f"Run '{run_id}' not found: {exc}") from exc

    info = run.info
    data = run.data
    return {
        "run_id": info.run_id,
        "experiment_id": info.experiment_id,
        "status": info.status,
        "start_time": info.start_time,
        "end_time": info.end_time,
        "artifact_uri": info.artifact_uri,
        "metrics": _clean_metrics(dict(data.metrics)),
        "params": dict(data.params),
        "tags": dict(data.tags),
    }
