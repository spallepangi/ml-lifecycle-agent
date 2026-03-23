"""
Claude tool definition: model training & hyperparameter tuning.

Exposes tool schemas and handler functions for the training stage.
"""

from __future__ import annotations

# TODO: from src.models.trainer import ModelTrainer
# TODO: from src.models.tuner import HyperparameterTuner
# TODO: from src.models.evaluator import ModelEvaluator
# TODO: from src.utils.mlflow_utils import start_run

TOOL_SCHEMA: dict = {
    "name": "train_model",
    "description": (
        "Train a machine learning model on the processed feature set, "
        "optionally run hyperparameter tuning via Optuna, and log all "
        "metrics and artifacts to MLflow."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "train_data_path": {
                "type": "string",
                "description": "Path to training features parquet file.",
            },
            "val_data_path": {
                "type": "string",
                "description": "Path to validation features parquet file.",
            },
            "model_type": {
                "type": "string",
                "enum": [
                    "random_forest",
                    "xgboost",
                    "lightgbm",
                    "logistic_regression",
                    "linear_regression",
                ],
                "description": "Algorithm to train.",
            },
            "run_tuning": {
                "type": "boolean",
                "description": "Run Optuna hyperparameter search before final training.",
                "default": True,
            },
            "experiment_name": {
                "type": "string",
                "description": "MLflow experiment name to log runs under.",
            },
        },
        "required": ["train_data_path", "val_data_path", "model_type"],
    },
}


def handle_train_model(tool_input: dict) -> str:
    """Execute model training and return metrics summary."""
    # TODO: HyperparameterTuner(...).tune() if run_tuning
    # TODO: ModelTrainer(...).train()
    # TODO: ModelEvaluator(...).evaluate()
    # TODO: log to MLflow
    raise NotImplementedError
