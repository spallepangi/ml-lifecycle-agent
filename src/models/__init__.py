"""Model training, tuning, and evaluation package."""

from src.models.base import BaseModel, ModelError
from src.models._adapters import (
    RandomForestAdapter,
    XGBoostAdapter,
    LightGBMAdapter,
    LogisticRegressionAdapter,
    LinearRegressionAdapter,
    build_adapter,
    ADAPTER_REGISTRY,
)
from src.models.trainer import ModelTrainer
from src.models.tuner import HyperparameterTuner, SEARCH_SPACES
from src.models.evaluator import ModelEvaluator

__all__ = [
    "BaseModel",
    "ModelError",
    "RandomForestAdapter",
    "XGBoostAdapter",
    "LightGBMAdapter",
    "LogisticRegressionAdapter",
    "LinearRegressionAdapter",
    "build_adapter",
    "ADAPTER_REGISTRY",
    "ModelTrainer",
    "HyperparameterTuner",
    "SEARCH_SPACES",
    "ModelEvaluator",
]
