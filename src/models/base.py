"""
Abstract BaseModel and shared model interface.

Every algorithm adapter must subclass BaseModel and implement
fit(), predict(), and evaluate(). Optional predict_proba() is
supported for classifiers.

Usage::

    # Subclass (done in _adapters.py):
    class MyModel(BaseModel):
        def fit(self, X, y): ...
        def predict(self, X): ...
        def evaluate(self, X, y): ...

    # Save / load:
    model.save(Path("models/trained/model.pkl"))
    model = BaseModel.load(Path("models/trained/model.pkl"))
"""

from __future__ import annotations

import datetime
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.utils.logging import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Exception
# ---------------------------------------------------------------------------

class ModelError(Exception):
    """Raised for model-layer errors."""


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class BaseModel(ABC):
    """Unified interface for all ML model wrappers.

    Subclasses must implement ``fit``, ``predict``, and ``evaluate``.
    ``predict_proba`` is optional (classifiers only).

    Attributes set after fit():
        feature_names_:      Ordered list of feature column names.
        training_metadata_:  Dict with fit timestamp, dataset sizes, etc.
        model_version:       ISO-format UTC timestamp set at construction.
    """

    def __init__(self, params: dict[str, Any], random_state: int = 42) -> None:
        self.params: dict[str, Any] = dict(params)
        self.random_state = random_state
        self._model: Any = None

        # Set at construction; updated if re-trained
        self.model_version: str = datetime.datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
        self.feature_names_: list[str] = []
        self.training_metadata_: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "BaseModel":
        """Train the model on (X, y). Must populate feature_names_."""
        ...

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return hard predictions (class labels or regression values)."""
        ...

    @abstractmethod
    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
        """Return a metrics dict for the given split."""
        ...

    # ------------------------------------------------------------------
    # Optional (classifiers override)
    # ------------------------------------------------------------------

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return class probability estimates (classifiers only)."""
        raise ModelError(f"{self.__class__.__name__} does not support predict_proba.")

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: Path) -> None:
        """Serialise the full model wrapper to *path* using joblib."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        logger.info("Model saved", path=str(path), version=self.model_version)

    @classmethod
    def load(cls, path: Path) -> "BaseModel":
        """Deserialise a model wrapper previously saved with save()."""
        path = Path(path)
        if not path.exists():
            raise ModelError(f"Model file not found: {path}")
        obj = joblib.load(path)
        logger.info("Model loaded", path=str(path), version=getattr(obj, "model_version", "unknown"))
        return obj  # type: ignore[return-value]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @property
    def is_fitted(self) -> bool:
        return self._model is not None

    @property
    def feature_importances(self) -> dict[str, float] | None:
        """Feature importance dict (name → score) if available, else None."""
        if self._model is None:
            return None
        inner = self._model
        if hasattr(inner, "feature_importances_"):
            scores = inner.feature_importances_
        elif hasattr(inner, "coef_"):
            coef = np.array(inner.coef_)
            scores = np.abs(coef).mean(axis=0) if coef.ndim > 1 else np.abs(coef)
        else:
            return None
        if len(self.feature_names_) == len(scores):
            return dict(zip(self.feature_names_, scores.tolist()))
        return None

    def get_params(self) -> dict[str, Any]:
        return dict(self.params)

    def set_params(self, **params: Any) -> "BaseModel":
        self.params.update(params)
        return self
