"""
DVC stage: train
=================
Entry point called by ``dvc repro train``.

Full pipeline:
  1. Load params from params.yaml via dvc.api
  2. Load processed feature splits from data/processed/
  3. (Optional) Hyperparameter tuning with Optuna — logs each trial as a nested MLflow run
  4. Train final model with best params (or defaults if tuning disabled)
  5. Run cross-validation on training set
  6. Evaluate on validation and test sets
  7. Save model artifact to models/trained/model.pkl
  8. Save evaluation report to reports/models/evaluation_report.json
  9. Register the best model in MLflow Model Registry as 'Staging'
 10. Write models/trained/metrics.json for DVC metrics tracking

Run manually::

    python -m pipelines.train

Or via DVC::

    dvc repro train
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import dvc.api
import mlflow
import pandas as pd

from src.models.evaluator import ModelEvaluator
from src.models.trainer import ModelTrainer
from src.models.tuner import HyperparameterTuner
from src.utils.logging import configure_logging, get_logger
from src.utils.mlflow_utils import log_model, register_model

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Output paths
# ---------------------------------------------------------------------------

PROCESSED_DIR = Path("data/processed")
TRAINED_DIR = Path("models/trained")
REPORTS_DIR = Path("reports/models")

MODEL_PATH = TRAINED_DIR / "model.pkl"
METRICS_PATH = TRAINED_DIR / "metrics.json"
EVAL_REPORT_PATH = REPORTS_DIR / "evaluation_report.json"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_split(path: Path, target_col: str) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_parquet(path)
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in {path}")
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return X, y


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Run the full training pipeline stage."""
    level = os.environ.get("LOG_LEVEL", "INFO")
    fmt = os.environ.get("LOG_FORMAT", "text")
    configure_logging(level=level, fmt=fmt)

    logger.info("Starting train pipeline stage")

    # --- Params ---
    params = dvc.api.params_show()
    data_cfg: dict = params.get("data", {})
    training_cfg: dict = params.get("training", {})
    tuning_cfg: dict = params.get("tuning", {})
    eval_cfg: dict = params.get("evaluation", {})
    mlflow_cfg: dict = params.get("mlflow", {})

    target_col: str = data_cfg.get("target_column", "target")
    model_type: str = training_cfg.get("model_type", "random_forest")
    scoring_metric: str = training_cfg.get("scoring_metric", "f1_weighted")

    TRAINED_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # --- MLflow setup ---
    tracking_uri = os.environ.get(
        "MLFLOW_TRACKING_URI", "sqlite:///experiments/mlflow/tracking.db"
    )
    experiment_name: str = mlflow_cfg.get("experiment_name", "ml-lifecycle-default")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    run_tags: dict = {
        "pipeline_stage": "train",
        "model_type": model_type,
        **mlflow_cfg.get("run_tags", {}),
    }

    with mlflow.start_run(run_name="train", tags=run_tags):
        # ----------------------------------------------------------------
        # Step 1 — Load processed splits
        # ----------------------------------------------------------------
        logger.info("Step 1/6 — Loading processed splits")
        try:
            X_train, y_train = _load_split(PROCESSED_DIR / "train_features.parquet", target_col)
            X_val, y_val = _load_split(PROCESSED_DIR / "val_features.parquet", target_col)
            X_test, y_test = _load_split(PROCESSED_DIR / "test_features.parquet", target_col)
        except Exception as exc:
            logger.error("Failed to load processed data", error=str(exc))
            sys.exit(1)

        logger.info(
            "Splits loaded",
            train=len(X_train),
            val=len(X_val),
            test=len(X_test),
            n_features=len(X_train.columns),
        )
        mlflow.log_param("target_column", target_col)
        mlflow.log_param("model_type", model_type)
        mlflow.log_param("scoring_metric", scoring_metric)
        mlflow.log_metric("train_rows", len(X_train))
        mlflow.log_metric("n_features", len(X_train.columns))

        # ----------------------------------------------------------------
        # Step 2 — Hyperparameter tuning (optional)
        # ----------------------------------------------------------------
        best_params: dict = {}
        tuning_enabled: bool = bool(tuning_cfg.get("enabled", False))
        mlflow.log_param("tuning_enabled", tuning_enabled)

        if tuning_enabled:
            logger.info(
                "Step 2/6 — Hyperparameter tuning",
                n_trials=tuning_cfg.get("n_trials", 20),
            )
            mlflow.log_param("n_trials", tuning_cfg.get("n_trials", 20))
            mlflow.log_param("tuning_framework", tuning_cfg.get("framework", "optuna"))

            try:
                tuner = HyperparameterTuner(
                    model_type=model_type,
                    config=tuning_cfg,
                    training_config=training_cfg,
                    target_column=target_col,
                )
                best_params, best_score = tuner.tune(X_train, y_train, X_val, y_val)
                mlflow.set_tag("tuning_status", "passed")
                logger.info("Tuning complete", best_score=round(best_score, 4))
            except Exception as exc:
                logger.warning("Tuning failed — using default params", error=str(exc))
                mlflow.set_tag("tuning_status", "failed")
        else:
            logger.info("Step 2/6 — Tuning disabled, using default params")
            mlflow.set_tag("tuning_status", "skipped")

        # ----------------------------------------------------------------
        # Step 3 — Train final model
        # ----------------------------------------------------------------
        logger.info("Step 3/6 — Training final model", params=best_params or "defaults")

        trainer = ModelTrainer(config=training_cfg, target_column=target_col)
        try:
            model = trainer.train(
                X_train, y_train, X_val, y_val,
                params=best_params,
                log_to_mlflow=True,
            )
            mlflow.set_tag("training_status", "passed")
        except Exception as exc:
            logger.error("Training failed", error=str(exc))
            mlflow.set_tag("training_status", "failed")
            sys.exit(1)

        # ----------------------------------------------------------------
        # Step 4 — Cross-validation
        # ----------------------------------------------------------------
        logger.info("Step 4/6 — Cross-validation")
        cv_results = trainer.cross_validate(
            X_train, y_train, params=best_params, log_to_mlflow=True
        )
        logger.info(
            "CV complete",
            mean=round(cv_results["mean"], 4),
            std=round(cv_results["std"], 4),
        )

        # ----------------------------------------------------------------
        # Step 5 — Evaluate on val and test sets
        # ----------------------------------------------------------------
        logger.info("Step 5/6 — Evaluating model")
        evaluator = ModelEvaluator(model=model, config=eval_cfg, output_dir=REPORTS_DIR)

        val_metrics = evaluator.evaluate(X_val, y_val, log_to_mlflow=True, split_name="val")
        test_metrics = evaluator.evaluate(X_test, y_test, log_to_mlflow=True, split_name="test")

        # Registry comparison
        registry_name: str = mlflow_cfg.get("model_registry_name", "ml-lifecycle-model")
        comparison = evaluator.compare_with_registry(
            registry_name=registry_name,
            current_metrics=test_metrics,
            primary_metric=scoring_metric.replace("weighted", "weighted"),
        )
        mlflow.log_param("is_improvement", comparison.get("is_improvement", True))
        if comparison.get("delta") is not None:
            mlflow.log_metric("improvement_delta", comparison["delta"])

        # ----------------------------------------------------------------
        # Step 6 — Save model and register
        # ----------------------------------------------------------------
        logger.info("Step 6/6 — Saving model and registering")

        model.save(MODEL_PATH)

        # Log to MLflow artifact store
        register_to_mlflow: bool = mlflow_cfg.get("register_model", False)
        model_uri: str | None = None
        try:
            sample_input = X_train.iloc[:5]
            model_uri = log_model(
                model,
                artifact_path="model",
                input_example=sample_input,
                registered_name=registry_name if register_to_mlflow else None,
            )
        except Exception as exc:
            logger.warning("MLflow model logging failed", error=str(exc))

        # Register in Model Registry
        model_version: str | None = None
        if register_to_mlflow and model_uri:
            model_version = register_model(
                model_uri=model_uri,
                registry_name=registry_name,
                stage="Staging",
            )

        # Log model artifact (joblib file)
        if mlflow_cfg.get("log_artifacts", True) and MODEL_PATH.exists():
            mlflow.log_artifact(str(MODEL_PATH), artifact_path="model_artifact")

        # DVC metrics file
        dvc_metrics: dict = {
            "model_type": model_type,
            "n_features": len(X_train.columns),
            "train_rows": len(X_train),
            **{f"val_{k}": round(v, 6) for k, v in val_metrics.items()},
            **{f"test_{k}": round(v, 6) for k, v in test_metrics.items()},
            "cv_mean": round(cv_results["mean"], 6),
            "cv_std": round(cv_results["std"], 6),
        }
        METRICS_PATH.write_text(json.dumps(dvc_metrics, indent=2))

        if mlflow_cfg.get("log_artifacts", True) and REPORTS_DIR.exists():
            if EVAL_REPORT_PATH.exists():
                mlflow.log_artifact(str(EVAL_REPORT_PATH), artifact_path="evaluation")

        mlflow.set_tag("model_version", model.model_version)
        if model_version:
            mlflow.set_tag("registry_version", model_version)

        logger.info(
            "Train stage complete",
            model_path=str(MODEL_PATH),
            metrics_path=str(METRICS_PATH),
            registry_version=model_version,
            **{f"test_{k}": round(v, 4) for k, v in test_metrics.items()},
        )


if __name__ == "__main__":
    main()
