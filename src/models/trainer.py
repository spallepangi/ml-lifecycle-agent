"""
Model trainer — fit a BaseModel adapter with optional cross-validation.

The caller is responsible for starting an MLflow run before calling train().
Trainer logs params and validation metrics to the currently active run.

Usage::

    trainer = ModelTrainer(config=params["training"], target_column="target")
    model = trainer.train(X_train, y_train, X_val, y_val)
    cv_scores = trainer.cross_validate(X_train, y_train)
"""

from __future__ import annotations

from typing import Any

import mlflow
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate as sk_cross_validate
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    make_scorer,
    mean_absolute_error,
    r2_score,
)

from src.models._adapters import ADAPTER_REGISTRY, build_adapter
from src.models.base import BaseModel, ModelError
from src.utils.logging import get_logger

logger = get_logger(__name__)

# Mapping from params.yaml scoring_metric to sklearn scorer name
_SKLEARN_SCORERS: dict[str, str] = {
    "accuracy": "accuracy",
    "f1_weighted": "f1_weighted",
    "roc_auc": "roc_auc",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2",
}

# Metrics where a lower DVC/sklearn value is better (sklearn negates them)
_NEGATE_FOR_DISPLAY: frozenset[str] = frozenset({"rmse"})


def _infer_task(y: pd.Series) -> str:
    """Return 'classification' or 'regression' based on target dtype."""
    if (
        y.dtype == object
        or y.dtype.name == "category"
        or y.dtype == bool
        or y.nunique() <= 20
    ):
        return "classification"
    return "regression"


class ModelTrainer:
    """Fit and evaluate a model, logging to the active MLflow run.

    Args:
        config:        Training config dict from params.yaml (training section).
        target_column: Label column name (used to split X / y).
    """

    def __init__(self, config: dict[str, Any], target_column: str) -> None:
        self.config = config
        self.target_column = target_column

        self._model_type: str = config.get("model_type", "random_forest")
        self._cv_folds: int = int(config.get("cv_folds", 5))
        self._scoring_metric: str = config.get("scoring_metric", "f1_weighted")
        self._random_state: int = int(config.get("random_state", 42))
        self._n_jobs: int = int(config.get("n_jobs", -1))

        if self._model_type not in ADAPTER_REGISTRY:
            raise ModelError(
                f"Unknown model_type {self._model_type!r}. "
                f"Choose from: {sorted(ADAPTER_REGISTRY)}"
            )

        logger.info(
            "ModelTrainer initialised",
            model_type=self._model_type,
            scoring_metric=self._scoring_metric,
            cv_folds=self._cv_folds,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build_model(
        self,
        params: dict[str, Any] | None = None,
        task: str | None = None,
    ) -> BaseModel:
        """Instantiate a fresh (unfitted) model adapter.

        Args:
            params: Hyperparameters to override defaults (optional).
            task:   'classification' or 'regression'. Auto-detected if None.
        """
        merged = {**self.config.get("hyperparameters", {}), **(params or {})}
        merged.setdefault("n_jobs", self._n_jobs)
        resolved_task = task or self.config.get("task", "classification")
        return build_adapter(
            model_type=self._model_type,
            params=merged,
            random_state=self._random_state,
            task=resolved_task,
        )

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        params: dict[str, Any] | None = None,
        log_to_mlflow: bool = True,
    ) -> BaseModel:
        """Fit the model on train, evaluate on val, log to active MLflow run.

        Args:
            X_train, y_train: Training features and labels.
            X_val,   y_val:   Validation features and labels.
            params:           Override hyperparameters (e.g. from tuner).
            log_to_mlflow:    Whether to log params/metrics to MLflow.

        Returns:
            Fitted BaseModel adapter.
        """
        task = _infer_task(y_train)
        model = self.build_model(params=params, task=task)

        logger.info(
            "Training model",
            model_type=self._model_type,
            task=task,
            train_rows=len(X_train),
            val_rows=len(X_val),
        )

        if log_to_mlflow:
            mlflow.log_param("model_type", self._model_type)
            mlflow.log_param("task", task)
            for k, v in model.params.items():
                mlflow.log_param(k, v)

        model.fit(X_train, y_train)

        val_metrics = model.evaluate(X_val, y_val)

        logger.info(
            "Validation metrics",
            **{k: round(v, 4) for k, v in val_metrics.items()},
        )

        if log_to_mlflow:
            for metric_name, value in val_metrics.items():
                mlflow.log_metric(f"val_{metric_name}", value)

        return model

    def cross_validate(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        params: dict[str, Any] | None = None,
        log_to_mlflow: bool = True,
    ) -> dict[str, float]:
        """Run k-fold CV and return mean ± std of the scoring metric.

        Returns dict with keys: ``mean``, ``std``, ``cv_scores`` (list).
        """
        task = _infer_task(y)
        model = self.build_model(params=params, task=task)

        # We use the inner sklearn estimator for cross_validate
        inner = model._build()  # type: ignore[attr-defined]

        sklearn_scorer = _SKLEARN_SCORERS.get(self._scoring_metric, "f1_weighted")
        cv = (
            StratifiedKFold(n_splits=self._cv_folds, shuffle=True, random_state=self._random_state)
            if task == "classification"
            else KFold(n_splits=self._cv_folds, shuffle=True, random_state=self._random_state)
        )

        logger.info(
            "Running cross-validation",
            folds=self._cv_folds,
            scorer=sklearn_scorer,
            samples=len(X),
        )

        try:
            results = sk_cross_validate(
                inner,
                X.values,
                y.values,
                cv=cv,
                scoring=sklearn_scorer,
                n_jobs=self._n_jobs,
                return_train_score=True,
            )
            scores = results["test_score"]
            # sklearn negates loss metrics; flip back for display
            if self._scoring_metric in _NEGATE_FOR_DISPLAY:
                scores = -scores
        except Exception as exc:  # noqa: BLE001
            logger.warning("Cross-validation failed, returning empty", error=str(exc))
            return {"mean": float("nan"), "std": float("nan"), "cv_scores": []}

        mean_score = float(np.mean(scores))
        std_score = float(np.std(scores))

        logger.info(
            "Cross-validation complete",
            metric=self._scoring_metric,
            mean=round(mean_score, 4),
            std=round(std_score, 4),
        )

        if log_to_mlflow:
            mlflow.log_metric(f"cv_mean_{self._scoring_metric}", mean_score)
            mlflow.log_metric(f"cv_std_{self._scoring_metric}", std_score)

        return {
            "mean": mean_score,
            "std": std_score,
            "cv_scores": scores.tolist(),
        }
