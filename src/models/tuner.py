"""
Hyperparameter tuner — Optuna-based search over per-algorithm search spaces.

Each trial is logged as a nested MLflow run under the caller's parent run.
The best params are returned so the caller can re-train a final model.

Usage::

    tuner = HyperparameterTuner(
        model_type="random_forest",
        config=params["tuning"],
        training_config=params["training"],
        target_column="target",
    )
    best_params, best_score = tuner.tune(X_train, y_train, X_val, y_val)
"""

from __future__ import annotations

import warnings
from typing import Any

import mlflow
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
)

from src.models._adapters import ADAPTER_REGISTRY, build_adapter
from src.models.base import ModelError
from src.utils.logging import get_logger

logger = get_logger(__name__)

# Suppress Optuna's verbose output
optuna.logging.set_verbosity(optuna.logging.WARNING)


# ---------------------------------------------------------------------------
# Search spaces
# ---------------------------------------------------------------------------

SEARCH_SPACES: dict[str, dict[str, tuple]] = {
    "random_forest": {
        "n_estimators": ("int", 50, 500),
        "max_depth": ("int_or_none", 3, 20),
        "min_samples_split": ("int", 2, 20),
        "min_samples_leaf": ("int", 1, 10),
    },
    "xgboost": {
        "n_estimators": ("int", 50, 500),
        "max_depth": ("int", 3, 12),
        "learning_rate": ("float_log", 1e-4, 0.3),
        "subsample": ("float", 0.5, 1.0),
        "colsample_bytree": ("float", 0.5, 1.0),
    },
    "lightgbm": {
        "n_estimators": ("int", 50, 500),
        "max_depth": ("int", 3, 12),
        "learning_rate": ("float_log", 1e-4, 0.3),
        "num_leaves": ("int", 20, 300),
    },
    "logistic_regression": {
        "C": ("float_log", 1e-4, 100.0),
        "max_iter": ("int", 100, 1000),
    },
    "linear_regression": {
        "alpha": ("float_log", 1e-4, 100.0),
    },
}


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------

def _compute_score(
    model: Any,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    scoring_metric: str,
    task: str,
) -> float:
    """Compute a single validation score from a fitted BaseModel."""
    preds = model.predict(X_val)
    y_arr = y_val.values

    if scoring_metric == "accuracy":
        return float(accuracy_score(y_arr, preds))
    elif scoring_metric == "f1_weighted":
        return float(f1_score(y_arr, preds, average="weighted", zero_division=0))
    elif scoring_metric == "roc_auc":
        try:
            proba = model.predict_proba(X_val)
            n_cls = proba.shape[1] if proba.ndim > 1 else 2
            if n_cls == 2:
                return float(roc_auc_score(y_arr, proba[:, 1]))
            return float(roc_auc_score(y_arr, proba, multi_class="ovr", average="weighted"))
        except Exception:  # noqa: BLE001
            return float(accuracy_score(y_arr, preds))
    elif scoring_metric == "rmse":
        return float(np.sqrt(np.mean((y_arr - preds.astype(float)) ** 2)))
    elif scoring_metric == "r2":
        return float(r2_score(y_arr, preds))
    elif scoring_metric == "mae":
        return float(mean_absolute_error(y_arr, preds))
    else:
        logger.warning("Unknown scoring metric, falling back to f1_weighted", metric=scoring_metric)
        return float(f1_score(y_arr, preds, average="weighted", zero_division=0))


def _sample_params(trial: optuna.Trial, model_type: str) -> dict[str, Any]:
    """Sample hyperparameters for *model_type* from its search space."""
    space = SEARCH_SPACES.get(model_type, {})
    params: dict[str, Any] = {}
    for name, spec in space.items():
        kind = spec[0]
        if kind == "int":
            params[name] = trial.suggest_int(name, spec[1], spec[2])
        elif kind == "int_or_none":
            # Suggest None (unlimited) or an integer depth
            use_none = trial.suggest_categorical(f"{name}_is_none", [True, False])
            params[name] = None if use_none else trial.suggest_int(name, spec[1], spec[2])
        elif kind == "float":
            params[name] = trial.suggest_float(name, spec[1], spec[2])
        elif kind == "float_log":
            params[name] = trial.suggest_float(name, spec[1], spec[2], log=True)
        elif kind == "categorical":
            params[name] = trial.suggest_categorical(name, list(spec[1:]))
    return params


def _infer_task(y: pd.Series) -> str:
    if (
        y.dtype == object
        or y.dtype.name == "category"
        or y.dtype == bool
        or y.nunique() <= 20
    ):
        return "classification"
    return "regression"


# ---------------------------------------------------------------------------
# HyperparameterTuner
# ---------------------------------------------------------------------------

class HyperparameterTuner:
    """Search for optimal hyperparameters using Optuna.

    Args:
        model_type:      Algorithm name matching ADAPTER_REGISTRY.
        config:          Tuning config dict from params.yaml (tuning section).
        training_config: Training config dict (for n_jobs, random_state).
        target_column:   Label column name.
    """

    def __init__(
        self,
        model_type: str,
        config: dict[str, Any],
        training_config: dict[str, Any],
        target_column: str,
    ) -> None:
        self.model_type = model_type
        self.config = config
        self.training_config = training_config
        self.target_column = target_column

        self._n_trials: int = int(config.get("n_trials", 20))
        self._timeout: int | None = int(t) if (t := config.get("timeout_seconds")) else None
        self._direction: str = config.get("direction", "maximize")
        self._scoring_metric: str = training_config.get("scoring_metric", "f1_weighted")
        self._random_state: int = int(training_config.get("random_state", 42))
        self._n_jobs: int = int(training_config.get("n_jobs", -1))

        if model_type not in ADAPTER_REGISTRY:
            raise ModelError(
                f"Unknown model_type {model_type!r}. Choose from: {sorted(ADAPTER_REGISTRY)}"
            )

        # For metrics where lower is better but we want to maximise the study,
        # we negate them in the objective and set direction=minimize.
        self._negate_score = self._scoring_metric in {"rmse", "mae"}
        if self._negate_score and self._direction == "maximize":
            self._direction = "minimize"
            logger.debug("Direction set to minimize for loss metric", metric=self._scoring_metric)

        logger.info(
            "HyperparameterTuner initialised",
            model_type=model_type,
            n_trials=self._n_trials,
            direction=self._direction,
            scoring_metric=self._scoring_metric,
        )

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def tune(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
    ) -> tuple[dict[str, Any], float]:
        """Run Optuna study and return (best_params, best_score).

        Each trial is logged as a nested MLflow run.
        """
        task = _infer_task(y_train)
        parent_run = mlflow.active_run()

        sampler = optuna.samplers.TPESampler(seed=self._random_state)
        study = optuna.create_study(direction=self._direction, sampler=sampler)

        def objective(trial: optuna.Trial) -> float:
            return self._objective(trial, X_train, y_train, X_val, y_val, task, parent_run)

        logger.info(
            "Starting Optuna study",
            n_trials=self._n_trials,
            timeout_s=self._timeout,
        )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            study.optimize(
                objective,
                n_trials=self._n_trials,
                timeout=self._timeout,
                show_progress_bar=False,
            )

        best_params = study.best_params
        best_score = study.best_value
        # Un-negate if we negated internally
        display_score = -best_score if self._negate_score else best_score

        logger.info(
            "Optuna study complete",
            best_score=round(display_score, 4),
            n_trials_completed=len(study.trials),
            best_params=best_params,
        )

        # Log best params to the parent MLflow run
        if parent_run is not None:
            mlflow.log_metric(f"best_{self._scoring_metric}", display_score)
            for k, v in best_params.items():
                if v is not None:
                    mlflow.log_param(f"best_{k}", v)

        return best_params, display_score

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _objective(
        self,
        trial: optuna.Trial,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        task: str,
        parent_run: Any,
    ) -> float:
        sampled = _sample_params(trial, self.model_type)
        # Merge n_jobs from training config
        sampled.setdefault("n_jobs", self._n_jobs)

        run_name = f"trial_{trial.number}"
        try:
            with mlflow.start_run(run_name=run_name, nested=True) as child_run:
                mlflow.log_param("trial_number", trial.number)
                mlflow.log_params({k: v for k, v in sampled.items() if v is not None})

                model = build_adapter(
                    model_type=self.model_type,
                    params=sampled,
                    random_state=self._random_state,
                    task=task,
                )
                model.fit(X_train, y_train)
                score = _compute_score(model, X_val, y_val, self._scoring_metric, task)

                mlflow.log_metric(self._scoring_metric, score)
                mlflow.log_param("trial_state", "completed")

                logger.debug(
                    f"Trial {trial.number}",
                    score=round(score, 4),
                    params={k: v for k, v in sampled.items() if k != "n_jobs"},
                )

            return -score if self._negate_score else score

        except Exception as exc:  # noqa: BLE001
            logger.warning(f"Trial {trial.number} failed", error=str(exc))
            # Return a bad score so the trial is not selected
            return float("inf") if self._direction == "minimize" else float("-inf")
