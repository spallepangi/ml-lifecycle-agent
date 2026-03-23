"""
Concrete model adapters — one class per algorithm.

Each adapter wraps a scikit-learn-compatible estimator and bridges it to
the BaseModel interface. They are instantiated via ModelTrainer.build_model().

Supported algorithms
--------------------
  random_forest        → RandomForestClassifier / RandomForestRegressor
  xgboost              → XGBClassifier / XGBRegressor
  lightgbm             → LGBMClassifier / LGBMRegressor
  logistic_regression  → LogisticRegression (classification only)
  linear_regression    → Ridge (regression only)
"""

from __future__ import annotations

import datetime
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

from src.models.base import BaseModel, ModelError
from src.utils.logging import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------

def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def _classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None,
) -> dict[str, float]:
    metrics: dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
    }
    if y_proba is not None:
        try:
            n_classes = y_proba.shape[1] if y_proba.ndim > 1 else 2
            if n_classes == 2:
                prob = y_proba[:, 1] if y_proba.ndim > 1 else y_proba
                metrics["roc_auc"] = float(roc_auc_score(y_true, prob))
            else:
                metrics["roc_auc"] = float(
                    roc_auc_score(y_true, y_proba, multi_class="ovr", average="weighted")
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning("ROC-AUC computation failed", error=str(exc))
    return metrics


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "rmse": _rmse(y_true, y_pred),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def _record_fit_metadata(model: BaseModel, X: pd.DataFrame, y: pd.Series) -> None:
    model.feature_names_ = list(X.columns)
    model.model_version = datetime.datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    model.training_metadata_ = {
        "n_train_samples": len(X),
        "n_features": len(X.columns),
        "target_name": y.name,
        "fit_timestamp": model.model_version,
        "params": model.params,
    }


# ---------------------------------------------------------------------------
# RandomForest adapter
# ---------------------------------------------------------------------------

class RandomForestAdapter(BaseModel):
    """Wraps RandomForestClassifier / RandomForestRegressor."""

    def __init__(self, params: dict[str, Any], random_state: int = 42, task: str = "classification") -> None:
        super().__init__(params, random_state)
        self._task = task

    def _build(self) -> Any:
        p = self.params
        common = dict(
            n_estimators=int(p.get("n_estimators", 100)),
            max_depth=p.get("max_depth", None),
            min_samples_split=int(p.get("min_samples_split", 2)),
            min_samples_leaf=int(p.get("min_samples_leaf", 1)),
            random_state=self.random_state,
            n_jobs=int(p.get("n_jobs", -1)),
        )
        if self._task == "classification":
            return RandomForestClassifier(**common)
        return RandomForestRegressor(**common)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "RandomForestAdapter":
        self._model = self._build()
        self._model.fit(X.values, y.values)
        _record_fit_metadata(self, X, y)
        logger.debug("RandomForestAdapter fitted", n_samples=len(X), n_features=len(X.columns))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise ModelError("Model not fitted.")
        return self._model.predict(X.values)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise ModelError("Model not fitted.")
        if self._task != "classification":
            raise ModelError("predict_proba only available for classification.")
        return self._model.predict_proba(X.values)

    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
        preds = self.predict(X)
        proba = None
        if self._task == "classification":
            try:
                proba = self.predict_proba(X)
            except Exception:  # noqa: BLE001
                pass
            return _classification_metrics(y.values, preds, proba)
        return _regression_metrics(y.values, preds)


# ---------------------------------------------------------------------------
# XGBoost adapter
# ---------------------------------------------------------------------------

class XGBoostAdapter(BaseModel):
    """Wraps XGBClassifier / XGBRegressor."""

    def __init__(self, params: dict[str, Any], random_state: int = 42, task: str = "classification") -> None:
        super().__init__(params, random_state)
        self._task = task

    def _build(self) -> Any:
        try:
            from xgboost import XGBClassifier, XGBRegressor
        except ImportError as exc:
            raise ModelError("xgboost is not installed. Run: pip install xgboost") from exc
        p = self.params
        common = dict(
            n_estimators=int(p.get("n_estimators", 100)),
            max_depth=int(p.get("max_depth", 6)),
            learning_rate=float(p.get("learning_rate", 0.1)),
            subsample=float(p.get("subsample", 0.8)),
            colsample_bytree=float(p.get("colsample_bytree", 0.8)),
            random_state=self.random_state,
            n_jobs=int(p.get("n_jobs", -1)),
            verbosity=0,
        )
        if self._task == "classification":
            return XGBClassifier(**common, eval_metric="logloss", use_label_encoder=False)
        return XGBRegressor(**common)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "XGBoostAdapter":
        self._model = self._build()
        self._model.fit(X.values, y.values)
        _record_fit_metadata(self, X, y)
        logger.debug("XGBoostAdapter fitted", n_samples=len(X))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise ModelError("Model not fitted.")
        return self._model.predict(X.values)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise ModelError("Model not fitted.")
        if self._task != "classification":
            raise ModelError("predict_proba only available for classification.")
        return self._model.predict_proba(X.values)

    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
        preds = self.predict(X)
        proba = None
        if self._task == "classification":
            try:
                proba = self.predict_proba(X)
            except Exception:  # noqa: BLE001
                pass
            return _classification_metrics(y.values, preds, proba)
        return _regression_metrics(y.values, preds)


# ---------------------------------------------------------------------------
# LightGBM adapter
# ---------------------------------------------------------------------------

class LightGBMAdapter(BaseModel):
    """Wraps LGBMClassifier / LGBMRegressor."""

    def __init__(self, params: dict[str, Any], random_state: int = 42, task: str = "classification") -> None:
        super().__init__(params, random_state)
        self._task = task

    def _build(self) -> Any:
        try:
            from lightgbm import LGBMClassifier, LGBMRegressor
        except ImportError as exc:
            raise ModelError("lightgbm is not installed. Run: pip install lightgbm") from exc
        p = self.params
        common = dict(
            n_estimators=int(p.get("n_estimators", 100)),
            max_depth=int(p.get("max_depth", -1)),
            learning_rate=float(p.get("learning_rate", 0.1)),
            num_leaves=int(p.get("num_leaves", 31)),
            random_state=self.random_state,
            n_jobs=int(p.get("n_jobs", -1)),
            verbose=-1,
        )
        if self._task == "classification":
            return LGBMClassifier(**common)
        return LGBMRegressor(**common)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "LightGBMAdapter":
        self._model = self._build()
        self._model.fit(X.values, y.values)
        _record_fit_metadata(self, X, y)
        logger.debug("LightGBMAdapter fitted", n_samples=len(X))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise ModelError("Model not fitted.")
        return self._model.predict(X.values)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise ModelError("Model not fitted.")
        if self._task != "classification":
            raise ModelError("predict_proba only available for classification.")
        return self._model.predict_proba(X.values)

    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
        preds = self.predict(X)
        proba = None
        if self._task == "classification":
            try:
                proba = self.predict_proba(X)
            except Exception:  # noqa: BLE001
                pass
            return _classification_metrics(y.values, preds, proba)
        return _regression_metrics(y.values, preds)


# ---------------------------------------------------------------------------
# LogisticRegression adapter (classification only)
# ---------------------------------------------------------------------------

class LogisticRegressionAdapter(BaseModel):
    """Wraps sklearn LogisticRegression."""

    def __init__(self, params: dict[str, Any], random_state: int = 42, task: str = "classification") -> None:
        super().__init__(params, random_state)
        self._task = task

    def _build(self) -> LogisticRegression:
        p = self.params
        return LogisticRegression(
            C=float(p.get("C", 1.0)),
            max_iter=int(p.get("max_iter", 1000)),
            random_state=self.random_state,
            n_jobs=int(p.get("n_jobs", -1)),
        )

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "LogisticRegressionAdapter":
        self._model = self._build()
        self._model.fit(X.values, y.values)
        _record_fit_metadata(self, X, y)
        logger.debug("LogisticRegressionAdapter fitted", n_samples=len(X))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise ModelError("Model not fitted.")
        return self._model.predict(X.values)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise ModelError("Model not fitted.")
        return self._model.predict_proba(X.values)

    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
        preds = self.predict(X)
        proba = None
        try:
            proba = self.predict_proba(X)
        except Exception:  # noqa: BLE001
            pass
        return _classification_metrics(y.values, preds, proba)


# ---------------------------------------------------------------------------
# LinearRegression adapter (regression only — uses Ridge for regularisation)
# ---------------------------------------------------------------------------

class LinearRegressionAdapter(BaseModel):
    """Wraps sklearn Ridge regression."""

    def __init__(self, params: dict[str, Any], random_state: int = 42, task: str = "regression") -> None:
        super().__init__(params, random_state)
        self._task = task

    def _build(self) -> Ridge:
        p = self.params
        return Ridge(alpha=float(p.get("alpha", 1.0)))

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "LinearRegressionAdapter":
        self._model = self._build()
        self._model.fit(X.values, y.values)
        _record_fit_metadata(self, X, y)
        logger.debug("LinearRegressionAdapter fitted", n_samples=len(X))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise ModelError("Model not fitted.")
        return self._model.predict(X.values)

    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
        preds = self.predict(X)
        return _regression_metrics(y.values, preds)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

ADAPTER_REGISTRY: dict[str, type[BaseModel]] = {
    "random_forest": RandomForestAdapter,
    "xgboost": XGBoostAdapter,
    "lightgbm": LightGBMAdapter,
    "logistic_regression": LogisticRegressionAdapter,
    "linear_regression": LinearRegressionAdapter,
}

CLASSIFICATION_ONLY = frozenset({"logistic_regression"})
REGRESSION_ONLY = frozenset({"linear_regression"})


def build_adapter(
    model_type: str,
    params: dict[str, Any],
    random_state: int = 42,
    task: str = "classification",
) -> BaseModel:
    """Instantiate the correct adapter for *model_type*."""
    if model_type not in ADAPTER_REGISTRY:
        raise ModelError(
            f"Unknown model_type {model_type!r}. Choose from: {sorted(ADAPTER_REGISTRY)}"
        )
    cls = ADAPTER_REGISTRY[model_type]
    return cls(params=params, random_state=random_state, task=task)
