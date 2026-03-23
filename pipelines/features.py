"""
DVC stage: feature_engineering
================================
Entry point called by ``dvc repro feature_engineering``.

Full pipeline:
  1. Load params from params.yaml via dvc.api
  2. Run EDA on the training set (plots + correlation report)
  3. Apply FeatureEngineer (datetime, log-transform, interactions / poly)
  4. Apply FeatureSelector (variance → correlation → MI/RF importance → top-N)
  5. Save engineered train / val / test splits to data/processed/ as Parquet
  6. Save selected_features.json to reports/features/
  7. Write data/processed/feature_metrics.json for DVC metrics tracking
  8. Log all params, metrics, and top importances to MLflow

Run manually::

    python -m pipelines.features

Or via DVC::

    dvc repro feature_engineering
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import dvc.api
import mlflow
import pandas as pd

from src.features.eda import EDAAnalyzer
from src.features.engineer import FeatureEngineer, EngineeringError
from src.features.selector import FeatureSelector, SelectionError
from src.utils.logging import configure_logging, get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Output paths
# ---------------------------------------------------------------------------

INTERIM_DIR = Path("data/interim")
PROCESSED_DIR = Path("data/processed")
REPORTS_EDA_DIR = Path("reports/eda")
REPORTS_FEAT_DIR = Path("reports/features")

FEATURE_METRICS_PATH = PROCESSED_DIR / "feature_metrics.json"
SELECTED_FEATURES_PATH = REPORTS_FEAT_DIR / "selected_features.json"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Run the full feature engineering pipeline stage."""
    # --- Logging ---
    level = os.environ.get("LOG_LEVEL", "INFO")
    fmt = os.environ.get("LOG_FORMAT", "text")
    configure_logging(level=level, fmt=fmt)

    logger.info("Starting feature_engineering pipeline stage")

    # --- Params ---
    params = dvc.api.params_show()
    features_cfg: dict = params.get("features", {})
    data_cfg: dict = params.get("data", {})
    mlflow_cfg: dict = params.get("mlflow", {})

    target_col: str = data_cfg.get("target_column", "target")

    # Create output directories
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_EDA_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_FEAT_DIR.mkdir(parents=True, exist_ok=True)

    # --- MLflow setup ---
    tracking_uri = os.environ.get(
        "MLFLOW_TRACKING_URI", "sqlite:///experiments/mlflow/tracking.db"
    )
    experiment_name: str = mlflow_cfg.get("experiment_name", "ml-lifecycle-default")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    run_tags: dict = {
        "pipeline_stage": "feature_engineering",
        **mlflow_cfg.get("run_tags", {}),
    }

    with mlflow.start_run(run_name="feature_engineering", tags=run_tags):
        # ----------------------------------------------------------------
        # Step 1 — Load splits
        # ----------------------------------------------------------------
        logger.info("Step 1/5 — Loading interim splits")
        try:
            train = pd.read_parquet(INTERIM_DIR / "train.parquet")
            val = pd.read_parquet(INTERIM_DIR / "val.parquet")
            test = pd.read_parquet(INTERIM_DIR / "test.parquet")
        except Exception as exc:
            logger.error("Failed to load interim data", error=str(exc))
            sys.exit(1)

        logger.info(
            "Splits loaded",
            train_rows=len(train),
            val_rows=len(val),
            test_rows=len(test),
            n_cols=len(train.columns),
        )
        mlflow.log_metric("input_train_rows", len(train))
        mlflow.log_metric("input_cols", len(train.columns) - 1)  # exclude target

        # ----------------------------------------------------------------
        # Step 2 — EDA
        # ----------------------------------------------------------------
        logger.info("Step 2/5 — Running EDA")
        mlflow.log_param("n_top_importances", features_cfg.get("n_top_importances", 10))
        mlflow.log_param("correlation_threshold", features_cfg.get("correlation_threshold", 0.9))

        try:
            eda = EDAAnalyzer(
                config=features_cfg,
                target_column=target_col,
                output_dir=REPORTS_EDA_DIR,
            )
            eda_report = eda.analyze(train)
        except Exception as exc:
            logger.warning("EDA analysis failed — continuing", error=str(exc))
            eda_report = None

        if eda_report is not None:
            mlflow.log_metric("eda_n_numeric_cols", len(eda_report.numeric_cols))
            mlflow.log_metric("eda_n_categorical_cols", len(eda_report.categorical_cols))
            mlflow.log_metric("eda_n_datetime_cols", len(eda_report.datetime_cols))
            mlflow.log_metric("eda_high_corr_pairs", len(eda_report.high_correlation_pairs))

            # Log EDA plots as artifacts
            if mlflow_cfg.get("log_artifacts", True):
                for plot_path in eda_report.plot_paths:
                    p = Path(plot_path)
                    if p.exists():
                        mlflow.log_artifact(str(p), artifact_path="eda_plots")

            logger.info(
                "EDA complete",
                numeric_cols=len(eda_report.numeric_cols),
                categorical_cols=len(eda_report.categorical_cols),
                high_corr_pairs=len(eda_report.high_correlation_pairs),
            )

        # ----------------------------------------------------------------
        # Step 3 — Feature engineering
        # ----------------------------------------------------------------
        logger.info("Step 3/5 — Engineering features")
        mlflow.log_param("polynomial_degree", features_cfg.get("polynomial_degree", 1))
        mlflow.log_param("interaction_terms", features_cfg.get("interaction_terms", False))
        mlflow.log_param("skew_threshold", features_cfg.get("skew_threshold", 1.0))

        try:
            engineer = FeatureEngineer(config=features_cfg, target_column=target_col)
            train_eng = engineer.fit_transform(train)
            val_eng = engineer.transform(val)
            test_eng = engineer.transform(test)
        except EngineeringError as exc:
            logger.error("Feature engineering failed", error=str(exc))
            mlflow.set_tag("engineering_status", "failed")
            sys.exit(1)

        n_new_features = len(train_eng.columns) - len(train.columns)
        mlflow.log_metric("engineered_cols", len(train_eng.columns) - 1)
        mlflow.log_metric("new_features_created", max(n_new_features, 0))
        mlflow.set_tag("engineering_status", "passed")
        logger.info(
            "Feature engineering complete",
            cols_before=len(train.columns),
            cols_after=len(train_eng.columns),
            new_features=max(n_new_features, 0),
        )

        # ----------------------------------------------------------------
        # Step 4 — Feature selection
        # ----------------------------------------------------------------
        logger.info("Step 4/5 — Selecting features")
        mlflow.log_param("selection_method", features_cfg.get("selection_method", "mutual_info"))
        mlflow.log_param("max_features", features_cfg.get("max_features", 50))
        mlflow.log_param("variance_threshold", features_cfg.get("variance_threshold", 0.01))

        try:
            selector = FeatureSelector(config=features_cfg, target_column=target_col)
            train_sel = selector.fit_transform(train_eng)
            val_sel = selector.transform(val_eng)
            test_sel = selector.transform(test_eng)
        except SelectionError as exc:
            logger.error("Feature selection failed", error=str(exc))
            mlflow.set_tag("selection_status", "failed")
            sys.exit(1)

        selected = selector.selected_features
        importances = selector.feature_importances

        mlflow.log_metric("selected_features", len(selected))
        mlflow.log_metric("low_variance_removed", len(selector.low_variance_removed))
        mlflow.log_metric("high_corr_removed", len(selector.high_corr_removed))
        mlflow.set_tag("selection_status", "passed")

        # Log top-N feature importances
        n_top = int(features_cfg.get("n_top_importances", 10))
        top_importances = dict(list(importances.items())[:n_top])
        for feat, score in top_importances.items():
            safe_feat = feat.replace(" ", "_").replace("/", "_")[:50]
            mlflow.log_metric(f"importance_{safe_feat}", score)

        logger.info(
            "Feature selection complete",
            selected=len(selected),
            low_var_removed=len(selector.low_variance_removed),
            high_corr_removed=len(selector.high_corr_removed),
            top_feature=selected[0] if selected else None,
        )

        # ----------------------------------------------------------------
        # Step 5 — Save outputs
        # ----------------------------------------------------------------
        logger.info("Step 5/5 — Saving processed splits and reports")

        train_sel.to_parquet(PROCESSED_DIR / "train_features.parquet", index=False)
        val_sel.to_parquet(PROCESSED_DIR / "val_features.parquet", index=False)
        test_sel.to_parquet(PROCESSED_DIR / "test_features.parquet", index=False)

        # Selected features report
        features_report = {
            "selected_features": selected,
            "n_selected": len(selected),
            "selection_method": features_cfg.get("selection_method", "mutual_info"),
            "low_variance_removed": selector.low_variance_removed,
            "high_corr_removed": selector.high_corr_removed,
            "top_importances": top_importances,
        }
        SELECTED_FEATURES_PATH.write_text(json.dumps(features_report, indent=2))

        # DVC metrics file
        metrics: dict = {
            "input_train_rows": len(train),
            "input_cols": len(train.columns) - 1,
            "engineered_cols": len(train_eng.columns) - 1,
            "selected_features": len(selected),
            "low_variance_removed": len(selector.low_variance_removed),
            "high_corr_removed": len(selector.high_corr_removed),
            "eda_high_corr_pairs": len(eda_report.high_correlation_pairs) if eda_report else 0,
        }
        FEATURE_METRICS_PATH.write_text(json.dumps(metrics, indent=2))

        # Log artifacts to MLflow
        if mlflow_cfg.get("log_artifacts", True):
            mlflow.log_artifact(str(SELECTED_FEATURES_PATH), artifact_path="features")
            mlflow.log_artifact(str(FEATURE_METRICS_PATH), artifact_path="features")

        logger.info(
            "Feature engineering stage complete",
            selected_features=len(selected),
            metrics_path=str(FEATURE_METRICS_PATH),
            report_path=str(SELECTED_FEATURES_PATH),
        )


if __name__ == "__main__":
    main()
