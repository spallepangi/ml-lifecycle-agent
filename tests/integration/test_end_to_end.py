"""
Integration tests — full ML lifecycle pipeline on sample.csv.

These tests exercise the real pipeline stages (ingest → features → train → deploy)
against the sample dataset, and assert that all expected output artifacts exist
with sane content.

Run::

    pytest tests/integration/test_end_to_end.py -v

Note: These tests are slow (several minutes) because they run actual model training.
Mark them explicitly to avoid running in the normal unit-test suite:
    pytest -m "not integration" tests/unit/
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]
SAMPLE_CSV = ROOT / "data/raw/sample.csv"

# Interim
TRAIN_PARQUET = ROOT / "data/interim/train.parquet"
VAL_PARQUET = ROOT / "data/interim/val.parquet"
TEST_PARQUET = ROOT / "data/interim/test.parquet"
INGESTION_METRICS = ROOT / "data/interim/ingestion_metrics.json"

# Processed
TRAIN_FEAT = ROOT / "data/processed/train_features.parquet"
VAL_FEAT = ROOT / "data/processed/val_features.parquet"
TEST_FEAT = ROOT / "data/processed/test_features.parquet"
FEATURE_METRICS = ROOT / "data/processed/feature_metrics.json"
SELECTED_FEATURES = ROOT / "reports/features/selected_features.json"

# Models
TRAINED_MODEL = ROOT / "models/trained/model.pkl"
TRAINED_METRICS = ROOT / "models/trained/metrics.json"
EVAL_REPORT = ROOT / "reports/models/evaluation_report.json"

# Serving
SERVING_MODEL = ROOT / "models/serving/model.pkl"
FEATURE_SCHEMA = ROOT / "models/serving/feature_schema.json"
MODEL_CARD = ROOT / "models/serving/model_card.json"

# Reports
DEPLOY_REPORT = ROOT / "reports/deployment_report.json"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module", autouse=True)
def run_pipeline():
    """Run all four pipeline stages once for the whole module."""
    os.chdir(ROOT)
    # Ensure params.yaml points at sample.csv / churn
    import yaml
    params_path = ROOT / "params.yaml"
    with params_path.open() as fh:
        params = yaml.safe_load(fh)
    params["data"]["source"] = "data/raw/sample.csv"
    params["data"]["target_column"] = "churn"
    params["tuning"]["n_trials"] = 5       # keep fast for tests
    params["tuning"]["enabled"] = True
    params["evaluation"]["generate_shap"] = False  # skip slow SHAP in CI
    with params_path.open("w") as fh:
        yaml.dump(params, fh, default_flow_style=False, sort_keys=False)

    from pipelines.ingest import main as ingest_main
    from pipelines.features import main as features_main
    from pipelines.train import main as train_main
    from pipelines.deploy import main as deploy_main

    ingest_main()
    features_main()
    train_main()
    deploy_main()

    yield  # tests run here

    # restore n_trials
    with params_path.open() as fh:
        params = yaml.safe_load(fh)
    params["tuning"]["n_trials"] = 15
    params["evaluation"]["generate_shap"] = True
    with params_path.open("w") as fh:
        yaml.dump(params, fh, default_flow_style=False, sort_keys=False)


# ---------------------------------------------------------------------------
# Stage 1 — Ingest
# ---------------------------------------------------------------------------

class TestIngestOutputs:
    def test_sample_csv_exists(self):
        assert SAMPLE_CSV.exists(), "sample.csv not found"

    def test_sample_csv_has_enough_rows(self):
        df = pd.read_csv(SAMPLE_CSV)
        assert len(df) >= 1000

    def test_sample_csv_has_target_column(self):
        df = pd.read_csv(SAMPLE_CSV)
        assert "churn" in df.columns

    def test_sample_csv_binary_target(self):
        df = pd.read_csv(SAMPLE_CSV)
        assert set(df["churn"].unique()).issubset({0, 1})

    def test_train_parquet_exists(self):
        assert TRAIN_PARQUET.exists()

    def test_val_parquet_exists(self):
        assert VAL_PARQUET.exists()

    def test_test_parquet_exists(self):
        assert TEST_PARQUET.exists()

    def test_split_sizes(self):
        train = pd.read_parquet(TRAIN_PARQUET)
        val = pd.read_parquet(VAL_PARQUET)
        test = pd.read_parquet(TEST_PARQUET)
        total = len(train) + len(val) + len(test)
        assert total >= 1000
        assert len(train) > len(val)
        assert len(train) > len(test)

    def test_ingestion_metrics_exists(self):
        assert INGESTION_METRICS.exists()

    def test_ingestion_metrics_content(self):
        m = json.loads(INGESTION_METRICS.read_text())
        assert "train_rows" in m
        assert m["train_rows"] > 0
        assert "raw_cols" in m or "n_features" in m

    def test_target_in_splits(self):
        """Target column must be present for supervised learning."""
        train = pd.read_parquet(TRAIN_PARQUET)
        assert "churn" in train.columns


# ---------------------------------------------------------------------------
# Stage 2 — Feature Engineering
# ---------------------------------------------------------------------------

class TestFeatureEngineeringOutputs:
    def test_train_features_exists(self):
        assert TRAIN_FEAT.exists()

    def test_val_features_exists(self):
        assert VAL_FEAT.exists()

    def test_test_features_exists(self):
        assert TEST_FEAT.exists()

    def test_feature_metrics_exists(self):
        assert FEATURE_METRICS.exists()

    def test_feature_metrics_content(self):
        m = json.loads(FEATURE_METRICS.read_text())
        # key name depends on pipeline version
        n_features = m.get("n_features_after") or m.get("selected_features") or m.get("engineered_cols")
        assert n_features is not None and n_features > 0

    def test_selected_features_json_exists(self):
        assert SELECTED_FEATURES.exists()

    def test_selected_features_content(self):
        sf = json.loads(SELECTED_FEATURES.read_text())
        assert "selected_features" in sf
        assert len(sf["selected_features"]) > 0

    def test_feature_columns_consistent(self):
        """Train, val, test processed files must have the same columns."""
        train_cols = set(pd.read_parquet(TRAIN_FEAT).columns)
        val_cols = set(pd.read_parquet(VAL_FEAT).columns)
        test_cols = set(pd.read_parquet(TEST_FEAT).columns)
        assert train_cols == val_cols == test_cols

    def test_features_have_target_column(self):
        """Target column must be present for supervised learning."""
        train = pd.read_parquet(TRAIN_FEAT)
        assert "churn" in train.columns


# ---------------------------------------------------------------------------
# Stage 3 — Training
# ---------------------------------------------------------------------------

class TestTrainingOutputs:
    def test_trained_model_exists(self):
        assert TRAINED_MODEL.exists()

    def test_training_metrics_exists(self):
        assert TRAINED_METRICS.exists()

    def test_training_metrics_content(self):
        m = json.loads(TRAINED_METRICS.read_text())
        assert any(k.startswith("test_") for k in m), "no test metrics found"

    def test_test_accuracy_positive(self):
        m = json.loads(TRAINED_METRICS.read_text())
        acc = m.get("test_accuracy", m.get("test_r2", 0))
        assert acc > 0

    def test_evaluation_report_exists(self):
        assert EVAL_REPORT.exists()

    def test_evaluation_report_has_metrics(self):
        report = json.loads(EVAL_REPORT.read_text())
        assert "metrics" in report or "test_accuracy" in report or len(report) > 0

    def test_model_loadable(self):
        import joblib
        model = joblib.load(TRAINED_MODEL)
        assert hasattr(model, "predict")

    def test_model_predicts(self):
        import joblib
        model = joblib.load(TRAINED_MODEL)
        X = pd.read_parquet(TEST_FEAT).drop(columns=["churn"], errors="ignore")
        preds = model.predict(X[:5])
        assert len(preds) == 5

    def test_confusion_matrix_csv(self):
        cm_path = ROOT / "reports/models/confusion_matrix.csv"
        assert cm_path.exists()

    def test_roc_curve_csv(self):
        roc_path = ROOT / "reports/models/roc_curve.csv"
        assert roc_path.exists()


# ---------------------------------------------------------------------------
# Stage 4 — Deploy
# ---------------------------------------------------------------------------

class TestDeployOutputs:
    def test_serving_model_exists(self):
        assert SERVING_MODEL.exists()

    def test_feature_schema_exists(self):
        assert FEATURE_SCHEMA.exists()

    def test_feature_schema_content(self):
        schema = json.loads(FEATURE_SCHEMA.read_text())
        assert "features" in schema
        assert len(schema["features"]) > 0
        for feat in schema["features"]:
            assert "name" in feat
            assert "dtype" in feat

    def test_model_card_exists(self):
        assert MODEL_CARD.exists()

    def test_model_card_content(self):
        card = json.loads(MODEL_CARD.read_text())
        assert "model_type" in card
        assert "n_features" in card
        assert "bundle_hash" in card

    def test_deploy_report_exists(self):
        assert DEPLOY_REPORT.exists()

    def test_deploy_report_content(self):
        report = json.loads(DEPLOY_REPORT.read_text())
        assert "smoke_test" in report
        assert "bundle_info" in report
        assert "drift_check" in report

    def test_smoke_test_passed(self):
        report = json.loads(DEPLOY_REPORT.read_text())
        assert report["smoke_test"]["passed"] is True, (
            f"Smoke test failed: {report['smoke_test']}"
        )

    def test_drift_check_ran(self):
        report = json.loads(DEPLOY_REPORT.read_text())
        drift = report.get("drift_check", {})
        assert "share_drifted_features" in drift

    def test_no_drift_alert_on_val_set(self):
        """Drift between train and val should be low."""
        report = json.loads(DEPLOY_REPORT.read_text())
        drift = report.get("drift_check", {})
        share = drift.get("share_drifted_features", 0)
        assert share < 0.5, f"Unexpectedly high drift share: {share}"


# ---------------------------------------------------------------------------
# End-to-end: server can serve predictions
# ---------------------------------------------------------------------------

class TestServerPredictions:
    def test_server_health(self):
        from fastapi.testclient import TestClient
        from src.deployment.server import create_app

        app = create_app(ROOT / "models/serving")
        with TestClient(app) as client:
            resp = client.get("/health")
            assert resp.status_code == 200
            data = resp.json()
            assert data["status"] == "ok"

    def test_server_predict_single(self):
        from fastapi.testclient import TestClient
        from src.deployment.server import create_app

        schema = json.loads(FEATURE_SCHEMA.read_text())
        features = {f["name"]: 0.0 for f in schema["features"]}

        app = create_app(ROOT / "models/serving")
        with TestClient(app) as client:
            resp = client.post("/predict", json={"features": features})
            assert resp.status_code == 200
            data = resp.json()
            assert "prediction" in data

    def test_server_predict_batch(self):
        from fastapi.testclient import TestClient
        from src.deployment.server import create_app

        schema = json.loads(FEATURE_SCHEMA.read_text())
        features = {f["name"]: 0.0 for f in schema["features"]}

        app = create_app(ROOT / "models/serving")
        with TestClient(app) as client:
            resp = client.post("/predict/batch", json={"records": [features, features]})
            assert resp.status_code == 200
            data = resp.json()
            assert "predictions" in data
            assert len(data["predictions"]) == 2

    def test_server_metrics_endpoint(self):
        from fastapi.testclient import TestClient
        from src.deployment.server import create_app

        schema = json.loads(FEATURE_SCHEMA.read_text())
        features = {f["name"]: 0.0 for f in schema["features"]}

        app = create_app(ROOT / "models/serving")
        with TestClient(app) as client:
            client.post("/predict", json={"features": features})
            resp = client.get("/metrics")
            assert resp.status_code == 200
            data = resp.json()
            # key is request_count or total_requests depending on server version
            count = data.get("total_requests") or data.get("request_count", 0)
            assert count >= 1


# ---------------------------------------------------------------------------
# Orchestrator smoke test
# ---------------------------------------------------------------------------

class TestOrchestrator:
    def test_status_returns_dict(self):
        from src.agent.orchestrator import MLLifecycleAgent

        agent = MLLifecycleAgent(
            source="data/raw/sample.csv",
            target="churn",
            log_level="WARNING",
        )
        result = agent.status()
        assert isinstance(result, dict)
        assert "models/trained/model.pkl" in result

    def test_all_artifacts_present(self):
        from src.agent.orchestrator import MLLifecycleAgent

        agent = MLLifecycleAgent(
            source="data/raw/sample.csv",
            target="churn",
            log_level="WARNING",
        )
        result = agent.status()
        missing = [k for k, v in result.items() if not v]
        assert missing == [], f"Missing artifacts: {missing}"
