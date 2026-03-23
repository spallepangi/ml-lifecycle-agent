"""
DVC stage: deploy
==================
Entry point called by ``dvc repro deploy``.

Full pipeline:
  1. Load params from params.yaml via dvc.api
  2. Package the trained model into models/serving/
  3. Run a smoke test via FastAPI TestClient (no live server needed)
  4. Run drift check against the validation set as baseline
  5. Generate an HTML drift report
  6. Track everything in MLflow (version, hash, smoke result, drift share)
  7. Write reports/deployment_report.json

Run manually::

    python -m pipelines.deploy

Or via DVC::

    dvc repro deploy
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import dvc.api
import mlflow
import pandas as pd

from src.deployment.monitor import DriftMonitor
from src.deployment.packager import ModelPackager
from src.utils.logging import configure_logging, get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

TRAINED_DIR = Path("models/trained")
SERVING_DIR = Path("models/serving")
REPORTS_DIR = Path("reports")
MONITORING_DIR = Path("reports/monitoring")
DEPLOY_REPORT_PATH = REPORTS_DIR / "deployment_report.json"

EVAL_REPORT_PATH = Path("reports/models/evaluation_report.json")
SELECTED_FEATURES_PATH = Path("reports/features/selected_features.json")
METRICS_PATH = TRAINED_DIR / "metrics.json"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    level = os.environ.get("LOG_LEVEL", "INFO")
    fmt = os.environ.get("LOG_FORMAT", "text")
    configure_logging(level=level, fmt=fmt)

    logger.info("Starting deploy pipeline stage")

    # --- Params ---
    params = dvc.api.params_show()
    data_cfg: dict = params.get("data", {})
    mlflow_cfg: dict = params.get("mlflow", {})
    monitoring_cfg: dict = params.get("monitoring", {})

    target_col: str = data_cfg.get("target_column", "target")

    SERVING_DIR.mkdir(parents=True, exist_ok=True)
    MONITORING_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # --- MLflow setup ---
    tracking_uri = os.environ.get(
        "MLFLOW_TRACKING_URI", "sqlite:///experiments/mlflow/tracking.db"
    )
    experiment_name: str = mlflow_cfg.get("experiment_name", "ml-lifecycle-default")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    run_tags: dict = {
        "pipeline_stage": "deploy",
        **mlflow_cfg.get("run_tags", {}),
    }

    with mlflow.start_run(run_name="deploy", tags=run_tags) as mlflow_run:
        run_id = mlflow_run.info.run_id

        # ----------------------------------------------------------------
        # Step 1 — Load metrics from prior stage
        # ----------------------------------------------------------------
        test_metrics: dict = {}
        if METRICS_PATH.exists():
            raw = json.loads(METRICS_PATH.read_text())
            test_metrics = {
                k.removeprefix("test_"): v
                for k, v in raw.items()
                if k.startswith("test_")
            }

        # ----------------------------------------------------------------
        # Step 2 — Package model
        # ----------------------------------------------------------------
        logger.info("Step 2/5 — Packaging model")
        packager = ModelPackager(
            model_path=TRAINED_DIR / "model.pkl",
            config=mlflow_cfg,
            output_dir=SERVING_DIR,
        )
        try:
            bundle_path, bundle_info = packager.package(
                metrics=test_metrics,
                eval_report_path=EVAL_REPORT_PATH,
                selected_features_path=SELECTED_FEATURES_PATH,
                load_from_registry=False,
                mlflow_run_id=run_id,
            )
            mlflow.log_param("bundle_hash", bundle_info["bundle_hash"][:16])
            mlflow.log_param("model_version", bundle_info["model_version"])
            mlflow.log_param("n_features", bundle_info["n_features"])
            mlflow.set_tag("model_type", bundle_info.get("model_type", "unknown"))
            mlflow.log_artifact(str(SERVING_DIR / "model_card.json"), artifact_path="bundle")
            mlflow.set_tag("packaging_status", "passed")
        except Exception as exc:
            logger.error("Packaging failed", error=str(exc))
            mlflow.set_tag("packaging_status", "failed")
            sys.exit(1)

        # ----------------------------------------------------------------
        # Step 3 — Smoke test via TestClient
        # ----------------------------------------------------------------
        logger.info("Step 3/5 — Running smoke test")
        smoke_passed = False
        smoke_details: dict = {}
        try:
            from fastapi.testclient import TestClient
            from src.deployment.server import create_app

            test_app = create_app(bundle_path)
            import json as _json
            schema = _json.loads((SERVING_DIR / "feature_schema.json").read_text())
            zero_features = {f["name"]: 0.0 for f in schema.get("features", [])}

            with TestClient(test_app) as client:
                # Health check
                health_resp = client.get("/health")
                smoke_passed = health_resp.status_code == 200

                # Single prediction with zero-vector input
                pred_resp = client.post("/predict", json={"features": zero_features})
                smoke_passed = smoke_passed and pred_resp.status_code == 200

                smoke_details = {
                    "health_status": health_resp.status_code,
                    "predict_status": pred_resp.status_code,
                    "prediction": pred_resp.json().get("prediction") if pred_resp.status_code == 200 else None,
                }
            logger.info("Smoke test complete", passed=smoke_passed)
        except Exception as exc:
            logger.warning("Smoke test failed", error=str(exc))
            smoke_details = {"error": str(exc)}

        mlflow.log_param("smoke_test_passed", smoke_passed)
        mlflow.set_tag("smoke_test_status", "passed" if smoke_passed else "failed")

        if not smoke_passed:
            logger.warning("Smoke test did not pass — deployment proceeding with warning")

        # ----------------------------------------------------------------
        # Step 4 — Drift check on validation set as baseline
        # ----------------------------------------------------------------
        logger.info("Step 4/5 — Drift check (validation set baseline)")
        drift_report_dict: dict = {}
        try:
            train_df = pd.read_parquet("data/processed/train_features.parquet")
            val_df = pd.read_parquet("data/processed/val_features.parquet")

            # Drop target column for drift analysis
            train_feats = train_df.drop(columns=[target_col], errors="ignore")
            val_feats = val_df.drop(columns=[target_col], errors="ignore")

            monitor = DriftMonitor(
                reference_data=train_feats,
                config=monitoring_cfg,
                output_dir=MONITORING_DIR,
            )
            drift_report = monitor.check(val_feats)
            html_path = monitor.generate_html_report(val_feats, "baseline_drift")
            drift_report.html_report_path = str(html_path)

            drift_report_dict = drift_report.to_dict()

            mlflow.log_metric("drift_share", drift_report.share_drifted_features)
            mlflow.log_metric("n_drifted_features", drift_report.n_drifted_features)
            mlflow.set_tag("drift_alert", str(drift_report.alert_triggered))

            if mlflow_cfg.get("log_artifacts", True) and html_path.exists():
                mlflow.log_artifact(str(html_path), artifact_path="drift_reports")

            logger.info(
                "Drift check complete",
                share_drifted=round(drift_report.share_drifted_features, 3),
                alert=drift_report.alert_triggered,
            )
        except Exception as exc:
            logger.warning("Drift check failed — skipping", error=str(exc))
            drift_report_dict = {"error": str(exc)}
            mlflow.set_tag("drift_status", "failed")

        # ----------------------------------------------------------------
        # Step 5 — Save deployment report
        # ----------------------------------------------------------------
        logger.info("Step 5/5 — Saving deployment report")
        deploy_report: dict = {
            "run_id": run_id,
            "bundle_info": bundle_info,
            "smoke_test": {
                "passed": smoke_passed,
                **smoke_details,
            },
            "drift_check": drift_report_dict,
            "deployment_endpoint": os.environ.get(
                "SERVING_ENDPOINT", f"http://localhost:8080"
            ),
        }
        DEPLOY_REPORT_PATH.write_text(json.dumps(deploy_report, indent=2, default=str))

        if mlflow_cfg.get("log_artifacts", True):
            mlflow.log_artifact(str(DEPLOY_REPORT_PATH), artifact_path="deploy")

        mlflow.set_tag("deploy_status", "passed")

        logger.info(
            "Deploy stage complete",
            bundle=str(SERVING_DIR),
            smoke_passed=smoke_passed,
            report=str(DEPLOY_REPORT_PATH),
        )


if __name__ == "__main__":
    main()
