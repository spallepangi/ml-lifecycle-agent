"""
MLflow helper utilities — context managers and convenience wrappers.

Reduces boilerplate when logging to MLflow across pipeline stages.

Usage::

    from src.utils.mlflow_utils import start_run, log_model, get_best_run

    with start_run("my-experiment", run_name="train-v1") as run:
        mlflow.log_param("lr", 0.01)
        uri = log_model(fitted_model, artifact_path="model")
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Any, Generator

import mlflow
import mlflow.lightgbm
import mlflow.sklearn
import mlflow.xgboost

from src.utils.logging import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Context manager
# ---------------------------------------------------------------------------

@contextmanager
def start_run(
    experiment_name: str,
    run_name: str | None = None,
    tags: dict[str, str] | None = None,
    tracking_uri: str | None = None,
) -> Generator[mlflow.ActiveRun, None, None]:
    """Set the MLflow experiment, start a run, yield it, then end it.

    Args:
        experiment_name: MLflow experiment name (created if absent).
        run_name:        Optional human-readable name for the run.
        tags:            Dict of string tags to attach to the run.
        tracking_uri:    Override tracking URI (defaults to env var or SQLite).

    Usage::

        with start_run("my-exp", run_name="train-v1") as run:
            mlflow.log_param("lr", 0.01)
            print(run.info.run_id)
    """
    uri = tracking_uri or os.environ.get(
        "MLFLOW_TRACKING_URI", "sqlite:///experiments/mlflow/tracking.db"
    )
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment_name)

    logger.info("Starting MLflow run", experiment=experiment_name, run_name=run_name)
    with mlflow.start_run(run_name=run_name, tags=tags or {}) as run:
        yield run
    logger.info("MLflow run ended", run_id=run.info.run_id)


# ---------------------------------------------------------------------------
# Model logging
# ---------------------------------------------------------------------------

def log_model(
    model: Any,
    artifact_path: str,
    input_example: Any | None = None,
    registered_name: str | None = None,
) -> str:
    """Log a BaseModel's inner estimator to the active MLflow run.

    Dispatches to the correct MLflow flavor (sklearn / xgboost / lightgbm).

    Args:
        model:           A fitted BaseModel adapter (has a ``_model`` attribute).
        artifact_path:   Sub-directory inside the run artifact store.
        input_example:   Optional sample input for schema inference.
        registered_name: If set, also register the model in the Model Registry.

    Returns:
        The MLflow model URI (``runs:/<run_id>/<artifact_path>``).
    """
    inner = getattr(model, "_model", model)
    class_name = type(inner).__name__

    try:
        if "XGB" in class_name:
            info = mlflow.xgboost.log_model(
                inner,
                artifact_path,
                input_example=input_example,
                registered_model_name=registered_name,
            )
        elif "LGBM" in class_name or "LGB" in class_name:
            info = mlflow.lightgbm.log_model(
                inner,
                artifact_path,
                input_example=input_example,
                registered_model_name=registered_name,
            )
        else:
            info = mlflow.sklearn.log_model(
                inner,
                artifact_path,
                input_example=input_example,
                registered_model_name=registered_name,
            )
        uri = info.model_uri
        logger.info("Model logged to MLflow", artifact_path=artifact_path, uri=uri)
        return uri
    except Exception as exc:
        logger.warning("MLflow model logging failed, falling back to sklearn flavor", error=str(exc))
        info = mlflow.sklearn.log_model(inner, artifact_path, input_example=input_example)
        return info.model_uri


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(model_uri: str) -> Any:
    """Load a model from an MLflow URI.

    Args:
        model_uri: Any valid MLflow URI — ``runs:/<id>/model``,
                   ``models:/<name>/Production``, ``s3://...`` etc.

    Returns:
        A ``mlflow.pyfunc.PyFuncModel`` wrapping the underlying estimator.
    """
    logger.info("Loading model from MLflow", uri=model_uri)
    return mlflow.pyfunc.load_model(model_uri)


# ---------------------------------------------------------------------------
# Registry helpers
# ---------------------------------------------------------------------------

def get_best_run(
    experiment_name: str,
    metric: str,
    ascending: bool = False,
) -> dict[str, Any]:
    """Return params and metrics for the best run in an experiment.

    Args:
        experiment_name: MLflow experiment name.
        metric:          Metric column to sort by (e.g. ``test_f1_weighted``).
        ascending:       If True, the run with the *lowest* metric is returned.

    Returns:
        Dict with ``run_id``, ``params``, ``metrics``.  Empty dict if no runs.
    """
    try:
        experiment = mlflow.get_experiment_by_name(experiment_name)
        if experiment is None:
            return {}
        runs = mlflow.search_runs(
            experiment_ids=[experiment.experiment_id],
            filter_string="",
            order_by=[f"metrics.{metric} {'ASC' if ascending else 'DESC'}"],
            max_results=1,
        )
        if runs.empty:
            return {}
        row = runs.iloc[0]
        return {
            "run_id": row["run_id"],
            "params": {k.removeprefix("params."): v for k, v in row.items() if k.startswith("params.")},
            "metrics": {k.removeprefix("metrics."): v for k, v in row.items() if k.startswith("metrics.")},
        }
    except Exception as exc:  # noqa: BLE001
        logger.warning("get_best_run failed", error=str(exc))
        return {}


def register_model(
    model_uri: str,
    registry_name: str,
    stage: str = "Staging",
) -> str | None:
    """Register a logged model in the MLflow Model Registry.

    Args:
        model_uri:     MLflow model URI from ``log_model()``.
        registry_name: Registered model name.
        stage:         Target stage — 'Staging' | 'Production' | 'Archived'.

    Returns:
        The model version string, or None if registration failed.
    """
    try:
        result = mlflow.register_model(model_uri=model_uri, name=registry_name)
        version = result.version
        logger.info(
            "Model registered",
            name=registry_name,
            version=version,
        )

        # Attempt stage transition (may not be supported in all MLflow setups)
        try:
            client = mlflow.tracking.MlflowClient()
            client.transition_model_version_stage(
                name=registry_name,
                version=version,
                stage=stage,
                archive_existing_versions=False,
            )
            logger.info("Model stage set", stage=stage, version=version)
        except Exception as stage_exc:  # noqa: BLE001
            logger.warning(
                "Stage transition failed — model registered without stage",
                stage=stage,
                error=str(stage_exc),
            )

        return str(version)

    except Exception as exc:  # noqa: BLE001
        logger.warning("Model registration failed", error=str(exc))
        return None
