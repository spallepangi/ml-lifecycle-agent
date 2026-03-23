"""
DVC stage: ingest
=================
Entry point called by ``dvc repro ingest``.

Full pipeline:
  1. Load params from params.yaml via dvc.api
  2. Ingest raw data (local or cloud) using DataIngester
  3. Validate the raw DataFrame using DataValidator
  4. Preprocess and split with DataPreprocessor
  5. Save train / val / test splits to data/interim/ as Parquet
  6. Write data/interim/ingestion_metrics.json for DVC metrics tracking
  7. Log all params, metrics, and validation status to MLflow

Run manually::

    python -m pipelines.ingest

Or via DVC::

    dvc repro ingest
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import dvc.api
import mlflow
import pandas as pd

from src.data.ingester import DataIngester, IngestionError
from src.data.preprocessor import DataPreprocessor, PreprocessingError
from src.data.validator import DataValidator, ValidationError
from src.utils.logging import configure_logging, get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Output paths
# ---------------------------------------------------------------------------

INTERIM_DIR = Path("data/interim")
METRICS_PATH = INTERIM_DIR / "ingestion_metrics.json"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Run the full ingest pipeline stage."""
    # --- Logging ---
    level = os.environ.get("LOG_LEVEL", "INFO")
    fmt = os.environ.get("LOG_FORMAT", "text")
    configure_logging(level=level, fmt=fmt)

    logger.info("Starting ingest pipeline stage")

    # --- Params ---
    params = dvc.api.params_show()
    data_cfg: dict = params.get("data", {})
    val_cfg: dict = params.get("validation", {})
    prep_cfg: dict = params.get("preprocessing", {})
    mlflow_cfg: dict = params.get("mlflow", {})

    # Merge split params into preprocessing config
    prep_cfg["test_size"] = data_cfg.get("test_size", 0.2)
    prep_cfg["val_size"] = data_cfg.get("val_size", 0.1)
    prep_cfg["random_state"] = data_cfg.get("random_state", 42)

    source: str = data_cfg["source"]
    target_col: str = data_cfg["target_column"]
    encoding: str = data_cfg.get("encoding", "utf-8")

    INTERIM_DIR.mkdir(parents=True, exist_ok=True)

    # --- MLflow setup ---
    tracking_uri = os.environ.get(
        "MLFLOW_TRACKING_URI", "sqlite:///experiments/mlflow/tracking.db"
    )
    experiment_name: str = mlflow_cfg.get("experiment_name", "ml-lifecycle-default")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    run_tags: dict = {
        "pipeline_stage": "ingest",
        **mlflow_cfg.get("run_tags", {}),
    }

    with mlflow.start_run(run_name="ingest", tags=run_tags):
        # ----------------------------------------------------------------
        # Step 1 — Ingest
        # ----------------------------------------------------------------
        logger.info("Step 1/4 — Ingesting data", source=source)
        mlflow.log_param("source", source)
        mlflow.log_param("target_column", target_col)
        mlflow.log_param("encoding", encoding)

        try:
            ingester = DataIngester(source=source, encoding=encoding)
            df, quality_report = ingester.run()
        except IngestionError as exc:
            logger.error("Ingestion failed", error=str(exc))
            mlflow.set_tag("ingestion_status", "failed")
            sys.exit(1)

        mlflow.log_param("format", quality_report["format"])
        mlflow.log_metric("raw_rows", quality_report["rows"])
        mlflow.log_metric("raw_cols", quality_report["cols"])
        mlflow.log_metric("null_count_total", quality_report["null_count_total"])
        mlflow.log_metric("null_pct_total", quality_report["null_pct_total"])
        mlflow.log_metric("duplicate_rows", quality_report["duplicate_rows"])
        mlflow.log_metric("memory_mb", quality_report["memory_mb"])

        # Log per-column null counts as individual metrics
        for col, cnt in quality_report["null_by_column"].items():
            safe_col = col.replace(" ", "_").replace("/", "_")
            mlflow.log_metric(f"null_{safe_col}", cnt)

        # ----------------------------------------------------------------
        # Step 2 — Validate
        # ----------------------------------------------------------------
        logger.info("Step 2/4 — Validating data")
        raise_on_failure: bool = val_cfg.get("raise_on_failure", True)

        validator = DataValidator(
            config=val_cfg,
            target_column=target_col,
            raise_on_failure=raise_on_failure,
        )

        try:
            val_report = validator.validate(df)
        except ValidationError as exc:
            logger.error("Validation failed", error=str(exc))
            mlflow.set_tag("validation_status", "failed")
            sys.exit(1)

        mlflow.set_tag("validation_status", "passed" if val_report.passed else "failed")
        mlflow.log_metric("validation_passed", int(val_report.passed))
        logger.info(val_report.summary())

        if not val_report.passed and not raise_on_failure:
            logger.warning("Validation failed but raise_on_failure=false — continuing")

        # ----------------------------------------------------------------
        # Step 3 — Preprocess & Split
        # ----------------------------------------------------------------
        logger.info(
            "Step 3/4 — Preprocessing",
            fill_strategy=prep_cfg.get("fill_strategy"),
            outlier_method=prep_cfg.get("outlier_method"),
            scale_method=prep_cfg.get("scale_method"),
        )

        mlflow.log_param("fill_strategy", prep_cfg.get("fill_strategy"))
        mlflow.log_param("outlier_method", prep_cfg.get("outlier_method"))
        mlflow.log_param("scale_method", prep_cfg.get("scale_method"))

        try:
            preprocessor = DataPreprocessor(config=prep_cfg, target_column=target_col)
            train_raw, val_raw, test_raw = preprocessor.split(df)
            train = preprocessor.fit_transform(train_raw)
            val = preprocessor.transform(val_raw)
            test = preprocessor.transform(test_raw)
        except PreprocessingError as exc:
            logger.error("Preprocessing failed", error=str(exc))
            mlflow.set_tag("preprocessing_status", "failed")
            sys.exit(1)

        mlflow.log_metric("train_rows", len(train))
        mlflow.log_metric("val_rows", len(val))
        mlflow.log_metric("test_rows", len(test))

        # ----------------------------------------------------------------
        # Step 4 — Save outputs
        # ----------------------------------------------------------------
        logger.info("Step 4/4 — Saving splits to data/interim/")

        train.to_parquet(INTERIM_DIR / "train.parquet", index=False)
        val.to_parquet(INTERIM_DIR / "val.parquet", index=False)
        test.to_parquet(INTERIM_DIR / "test.parquet", index=False)

        # DVC metrics file
        metrics: dict = {
            "source": source,
            "raw_rows": quality_report["rows"],
            "raw_cols": quality_report["cols"],
            "null_pct_total": quality_report["null_pct_total"],
            "duplicate_rows": quality_report["duplicate_rows"],
            "train_rows": len(train),
            "val_rows": len(val),
            "test_rows": len(test),
            "validation_passed": val_report.passed,
        }
        METRICS_PATH.write_text(json.dumps(metrics, indent=2))

        # Log the metrics file as an MLflow artifact
        if mlflow_cfg.get("log_artifacts", True):
            mlflow.log_artifact(str(METRICS_PATH), artifact_path="ingest")

        mlflow.set_tag("preprocessing_status", "passed")
        logger.info(
            "Ingest stage complete",
            train=len(train),
            val=len(val),
            test=len(test),
            metrics_path=str(METRICS_PATH),
        )


if __name__ == "__main__":
    main()
