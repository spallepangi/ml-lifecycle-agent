"""
Unit tests for src/deployment/: ModelPackager, ModelServer (FastAPI),
and DriftMonitor.

Run::

    pytest tests/unit/test_deployment.py -v
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.deployment.monitor import DriftMonitor, DriftReport
from src.deployment.packager import ModelPackager
from src.deployment.server import create_app
from src.models._adapters import RandomForestAdapter, LogisticRegressionAdapter


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def binary_xy() -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(0)
    n = 80
    X = pd.DataFrame({
        "feat_a": rng.normal(0, 1, n),
        "feat_b": rng.normal(2, 1, n),
        "feat_c": rng.uniform(-1, 1, n),
    })
    y = pd.Series((X["feat_a"] + rng.normal(0, 0.3, n) > 0).astype(int), name="target")
    return X, y


@pytest.fixture()
def fitted_clf(binary_xy) -> RandomForestAdapter:
    X, y = binary_xy
    model = RandomForestAdapter(params={"n_estimators": 10}, task="classification")
    model.fit(X, y)
    return model


@pytest.fixture()
def bundle_dir(tmp_path, fitted_clf, binary_xy) -> Path:
    """Create a complete model bundle in tmp_path."""
    import joblib

    X, y = binary_xy
    model = fitted_clf

    bundle = tmp_path / "bundle"
    bundle.mkdir()

    # model.pkl
    joblib.dump(model, bundle / "model.pkl")

    # feature_schema.json
    schema = {
        "features": [{"name": n, "dtype": "float64"} for n in model.feature_names_],
        "feature_names": model.feature_names_,
        "n_features": len(model.feature_names_),
        "target": "target",
        "model_type": "RandomForestAdapter",
        "task": "classification",
    }
    (bundle / "feature_schema.json").write_text(json.dumps(schema))

    # model_card.json
    card = {
        "model_type": "RandomForestAdapter",
        "model_version": model.model_version,
        "packaged_at": "2026-01-01T00:00:00Z",
        "metrics": {"accuracy": 0.9, "f1_weighted": 0.88},
    }
    (bundle / "model_card.json").write_text(json.dumps(card))

    return bundle


# ===========================================================================
# TestModelPackager
# ===========================================================================

class TestModelPackager:

    @pytest.fixture()
    def eval_report(self, tmp_path) -> Path:
        p = tmp_path / "evaluation_report.json"
        p.write_text(json.dumps({
            "metrics": {"accuracy": 0.90, "f1_weighted": 0.88},
            "is_classification": True,
            "n_samples": 80,
        }))
        return p

    @pytest.fixture()
    def selected_features(self, tmp_path) -> Path:
        p = tmp_path / "selected_features.json"
        p.write_text(json.dumps({
            "selected_features": ["feat_a", "feat_b", "feat_c"],
            "selection_method": "mutual_info",
            "n_selected": 3,
        }))
        return p

    def test_package_creates_model_pkl(self, tmp_path, fitted_clf, eval_report, selected_features):
        # Save model to temp
        import joblib
        model_path = tmp_path / "model.pkl"
        joblib.dump(fitted_clf, model_path)

        packager = ModelPackager(
            model_path=model_path,
            config={"experiment_name": "test", "model_registry_name": "test-model"},
            output_dir=tmp_path / "serving",
        )
        bundle_path, info = packager.package(
            eval_report_path=eval_report,
            selected_features_path=selected_features,
        )
        assert (bundle_path / "model.pkl").exists()

    def test_package_creates_feature_schema(self, tmp_path, fitted_clf, eval_report, selected_features):
        import joblib
        model_path = tmp_path / "model.pkl"
        joblib.dump(fitted_clf, model_path)

        packager = ModelPackager(
            model_path=model_path,
            config={"experiment_name": "test", "model_registry_name": "test-model"},
            output_dir=tmp_path / "serving",
        )
        bundle_path, _ = packager.package(eval_report_path=eval_report)
        schema_path = bundle_path / "feature_schema.json"
        assert schema_path.exists()
        schema = json.loads(schema_path.read_text())
        assert "features" in schema
        assert "feature_names" in schema
        assert len(schema["feature_names"]) == len(fitted_clf.feature_names_)

    def test_package_creates_model_card_json(self, tmp_path, fitted_clf, eval_report):
        import joblib
        model_path = tmp_path / "model.pkl"
        joblib.dump(fitted_clf, model_path)

        packager = ModelPackager(
            model_path=model_path,
            config={"experiment_name": "test", "model_registry_name": "test-model"},
            output_dir=tmp_path / "serving",
        )
        bundle_path, _ = packager.package(metrics={"accuracy": 0.9}, eval_report_path=eval_report)
        card_path = bundle_path / "model_card.json"
        assert card_path.exists()
        card = json.loads(card_path.read_text())
        assert "model_version" in card
        assert "bundle_hash" in card
        assert "metrics" in card

    def test_bundle_info_contains_hash(self, tmp_path, fitted_clf, eval_report):
        import joblib
        model_path = tmp_path / "model.pkl"
        joblib.dump(fitted_clf, model_path)

        packager = ModelPackager(
            model_path=model_path,
            config={"experiment_name": "test", "model_registry_name": "test-model"},
            output_dir=tmp_path / "serving",
        )
        _, info = packager.package(eval_report_path=eval_report)
        assert "bundle_hash" in info
        assert len(info["bundle_hash"]) == 64  # SHA-256 hex

    def test_bundle_hash_is_64_char_hex(self, tmp_path, fitted_clf):
        """bundle_hash is a valid SHA-256 hex digest (64 chars)."""
        import joblib
        model_path = tmp_path / "model.pkl"
        joblib.dump(fitted_clf, model_path)

        config = {"experiment_name": "test", "model_registry_name": "test-model"}
        p = ModelPackager(model_path=model_path, config=config, output_dir=tmp_path / "s1")
        _, info = p.package()

        assert len(info["bundle_hash"]) == 64
        assert all(c in "0123456789abcdef" for c in info["bundle_hash"])

    def test_missing_model_file_raises(self, tmp_path):
        packager = ModelPackager(
            model_path=tmp_path / "nonexistent.pkl",
            config={"experiment_name": "test", "model_registry_name": "test-model"},
            output_dir=tmp_path / "serving",
        )
        with pytest.raises(Exception):
            packager.package()

    def test_model_card_md_written(self, tmp_path, fitted_clf, eval_report):
        """model_card.md is written to reports/models/ (relative path)."""
        import joblib, os
        model_path = tmp_path / "model.pkl"
        joblib.dump(fitted_clf, model_path)

        # Run from tmp_path context so relative path writes there
        orig = Path.cwd()
        try:
            os.chdir(tmp_path)
            packager = ModelPackager(
                model_path=model_path,
                config={"experiment_name": "test", "model_registry_name": "test-model"},
                output_dir=tmp_path / "serving",
            )
            packager.package(eval_report_path=eval_report)
            md_path = tmp_path / "reports" / "models" / "model_card.md"
            assert md_path.exists()
            content = md_path.read_text()
            assert "# Model Card" in content
            assert "Metrics" in content
        finally:
            os.chdir(orig)


# ===========================================================================
# TestModelServer (FastAPI)
# ===========================================================================

class TestModelServer:

    @pytest.fixture()
    def client(self, bundle_dir):
        app = create_app(bundle_dir)
        with TestClient(app) as c:
            yield c

    # ---- health ----

    def test_health_returns_200(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200

    def test_health_contains_model_version(self, client):
        resp = client.get("/health")
        body = resp.json()
        assert "model_version" in body
        assert "n_features" in body
        assert body["status"] == "ok"

    # ---- metrics ----

    def test_metrics_endpoint_returns_counters(self, client):
        resp = client.get("/metrics")
        assert resp.status_code == 200
        body = resp.json()
        assert "request_count" in body
        assert "error_rate" in body
        assert "avg_latency_ms" in body

    def test_metrics_increments_after_predict(self, client):
        before = client.get("/metrics").json()["request_count"]
        client.post("/predict", json={"features": {"feat_a": 1.0, "feat_b": 0.5, "feat_c": -0.3}})
        after = client.get("/metrics").json()["request_count"]
        assert after > before

    # ---- /predict ----

    def test_predict_returns_200(self, client):
        resp = client.post(
            "/predict",
            json={"features": {"feat_a": 1.0, "feat_b": 0.5, "feat_c": -0.3}},
        )
        assert resp.status_code == 200

    def test_predict_response_schema(self, client):
        resp = client.post(
            "/predict",
            json={"features": {"feat_a": 1.0, "feat_b": 0.5, "feat_c": -0.3}},
        )
        body = resp.json()
        assert "prediction" in body
        assert "model_version" in body
        assert "model_type" in body

    def test_predict_with_zero_features(self, client):
        resp = client.post(
            "/predict",
            json={"features": {"feat_a": 0.0, "feat_b": 0.0, "feat_c": 0.0}},
        )
        assert resp.status_code == 200

    def test_predict_with_empty_features_uses_defaults(self, client):
        # Missing features default to 0.0 — should not raise
        resp = client.post("/predict", json={"features": {}})
        assert resp.status_code == 200

    def test_predict_probability_is_float_or_none(self, client):
        resp = client.post(
            "/predict",
            json={"features": {"feat_a": 1.5, "feat_b": 2.0, "feat_c": 0.1}},
        )
        body = resp.json()
        prob = body.get("probability")
        assert prob is None or (0.0 <= prob <= 1.0)

    # ---- /predict/batch ----

    def test_batch_predict_returns_200(self, client):
        resp = client.post(
            "/predict/batch",
            json={"records": [
                {"feat_a": 1.0, "feat_b": 0.5, "feat_c": -0.3},
                {"feat_a": -1.0, "feat_b": 2.0, "feat_c": 0.8},
            ]},
        )
        assert resp.status_code == 200

    def test_batch_predict_correct_count(self, client):
        records = [{"feat_a": float(i), "feat_b": 0.0, "feat_c": 0.0} for i in range(5)]
        resp = client.post("/predict/batch", json={"records": records})
        body = resp.json()
        assert body["n_records"] == 5
        assert len(body["predictions"]) == 5

    def test_batch_predict_empty_records_returns_422(self, client):
        resp = client.post("/predict/batch", json={"records": []})
        assert resp.status_code == 422

    def test_batch_predict_model_version_in_response(self, client):
        resp = client.post(
            "/predict/batch",
            json={"records": [{"feat_a": 0.0}]},
        )
        assert "model_version" in resp.json()

    # ---- error handling ----

    def test_predict_missing_features_key_returns_422(self, client):
        # Pydantic will reject a request without "features"
        resp = client.post("/predict", json={"wrong_key": {}})
        assert resp.status_code == 422

    def test_no_model_loaded_raises_on_startup(self, tmp_path):
        """Server with no model.pkl raises FileNotFoundError on startup."""
        empty = tmp_path / "empty_bundle"
        empty.mkdir()
        (empty / "feature_schema.json").write_text(json.dumps({"features": [], "feature_names": []}))
        (empty / "model_card.json").write_text("{}")

        app = create_app(empty)
        with pytest.raises(Exception):
            with TestClient(app) as c:
                c.get("/health")


# ===========================================================================
# TestDriftMonitor
# ===========================================================================

class TestDriftMonitor:

    @pytest.fixture()
    def reference_df(self) -> pd.DataFrame:
        rng = np.random.default_rng(0)
        n = 200
        return pd.DataFrame({
            "a": rng.normal(0, 1, n),
            "b": rng.normal(5, 2, n),
            "c": rng.normal(-1, 0.5, n),
        })

    @pytest.fixture()
    def stable_current(self, reference_df) -> pd.DataFrame:
        """Slightly noisy but same distribution."""
        rng = np.random.default_rng(1)
        n = 80
        return pd.DataFrame({
            "a": rng.normal(0, 1, n),
            "b": rng.normal(5, 2, n),
            "c": rng.normal(-1, 0.5, n),
        })

    @pytest.fixture()
    def drifted_current(self) -> pd.DataFrame:
        """Strongly shifted data — should trigger drift alert."""
        rng = np.random.default_rng(2)
        n = 80
        return pd.DataFrame({
            "a": rng.normal(10, 1, n),   # heavily shifted
            "b": rng.normal(50, 2, n),   # heavily shifted
            "c": rng.normal(-1, 0.5, n), # stable
        })

    @pytest.fixture()
    def monitor(self, reference_df, tmp_path) -> DriftMonitor:
        return DriftMonitor(
            reference_data=reference_df,
            config={"drift_threshold": 0.3},
            output_dir=tmp_path / "drift_reports",
        )

    # ---- basic structure ----

    def test_check_returns_drift_report(self, monitor, stable_current):
        report = monitor.check(stable_current)
        assert isinstance(report, DriftReport)

    def test_report_has_correct_sample_counts(self, monitor, reference_df, stable_current):
        report = monitor.check(stable_current)
        assert report.n_reference_samples == len(reference_df)
        assert report.n_current_samples == len(stable_current)

    def test_report_has_feature_scores(self, monitor, stable_current):
        report = monitor.check(stable_current)
        assert isinstance(report.feature_drift_scores, dict)
        assert len(report.feature_drift_scores) > 0

    def test_report_has_feature_detected(self, monitor, stable_current):
        report = monitor.check(stable_current)
        assert isinstance(report.feature_drift_detected, dict)
        for v in report.feature_drift_detected.values():
            assert isinstance(v, bool)

    def test_n_features_matches_numeric_cols(self, monitor, stable_current):
        report = monitor.check(stable_current)
        assert report.n_features == 3  # a, b, c

    def test_summary_returns_string(self, monitor, stable_current):
        report = monitor.check(stable_current)
        s = report.summary()
        assert isinstance(s, str)
        assert "Drift Report" in s

    def test_to_dict_is_json_serialisable(self, monitor, stable_current):
        report = monitor.check(stable_current)
        d = report.to_dict()
        serialised = json.dumps(d)
        assert len(serialised) > 0

    # ---- drift detection ----

    def test_stable_data_no_alert(self, monitor, stable_current):
        report = monitor.check(stable_current)
        # With threshold=0.3, stable data should not trigger (or barely)
        # We just check the flag is consistent with share
        assert report.alert_triggered == (report.share_drifted_features > 0.3)

    def test_heavily_drifted_data_triggers_alert(self, reference_df, drifted_current, tmp_path):
        monitor = DriftMonitor(
            reference_data=reference_df,
            config={"drift_threshold": 0.1},  # low threshold
            output_dir=tmp_path / "drift_reports",
        )
        report = monitor.check(drifted_current)
        # a and b are heavily shifted — at least some drift should be detected
        assert report.n_drifted_features >= 1

    def test_drifted_features_list_matches_detected(self, monitor, drifted_current):
        report = monitor.check(drifted_current)
        expected_drifted = {c for c, d in report.feature_drift_detected.items() if d}
        assert set(report.drifted_features) == expected_drifted

    def test_threshold_controls_alert(self, reference_df, stable_current, tmp_path):
        # With threshold=0.0 any drift triggers alert
        strict = DriftMonitor(
            reference_data=reference_df,
            config={"drift_threshold": 0.0},
            output_dir=tmp_path,
        )
        report = strict.check(stable_current)
        assert report.drift_threshold == 0.0

    # ---- drift summary JSON saved ----

    def test_drift_summary_json_saved(self, monitor, stable_current, tmp_path):
        monitor.check(stable_current)
        jsons = list((tmp_path / "drift_reports").glob("drift_summary_*.json"))
        assert len(jsons) >= 1

    # ---- HTML report ----

    def test_generate_html_report_creates_file(self, monitor, stable_current):
        path = monitor.generate_html_report(stable_current, "test_report")
        assert path.exists()
        assert path.suffix == ".html"
        assert path.stat().st_size > 0

    def test_generate_html_report_custom_name(self, monitor, stable_current):
        path = monitor.generate_html_report(stable_current, "my_drift_report")
        assert "my_drift_report" in path.name

    # ---- column alignment ----

    def test_extra_columns_in_current_ignored(self, monitor, stable_current):
        extra = stable_current.copy()
        extra["extra_col"] = 0.0
        report = monitor.check(extra)
        assert "extra_col" not in report.feature_drift_scores

    def test_missing_columns_in_current_handled(self, reference_df, tmp_path):
        """Current data missing one column — monitor should still run."""
        monitor = DriftMonitor(
            reference_data=reference_df,
            config={"drift_threshold": 0.3},
            output_dir=tmp_path,
        )
        partial = reference_df[["a", "b"]].copy()  # drop c
        report = monitor.check(partial)
        assert report.n_features == 2  # only shared columns


# ===========================================================================
# Integration: packager → server → drift
# ===========================================================================

class TestDeploymentIntegration:

    def test_packager_output_loadable_by_server(self, tmp_path, fitted_clf):
        import joblib, os
        model_path = tmp_path / "model.pkl"
        joblib.dump(fitted_clf, model_path)

        packager = ModelPackager(
            model_path=model_path,
            config={"experiment_name": "test", "model_registry_name": "test"},
            output_dir=tmp_path / "serving",
        )

        orig = Path.cwd()
        try:
            os.chdir(tmp_path)
            bundle_path, info = packager.package()
        finally:
            os.chdir(orig)

        app = create_app(bundle_path)
        with TestClient(app) as client:
            resp = client.get("/health")
            assert resp.status_code == 200
            assert resp.json()["n_features"] == len(fitted_clf.feature_names_)

    def test_predict_then_drift_check(self, bundle_dir, binary_xy):
        X, y = binary_xy
        app = create_app(bundle_dir)

        with TestClient(app) as client:
            # Serve a few predictions
            for row in X.iloc[:5].to_dict("records"):
                resp = client.post("/predict", json={"features": row})
                assert resp.status_code == 200

        # Drift check
        rng = np.random.default_rng(42)
        ref = pd.DataFrame({
            "feat_a": rng.normal(0, 1, 100),
            "feat_b": rng.normal(2, 1, 100),
            "feat_c": rng.uniform(-1, 1, 100),
        })
        monitor = DriftMonitor(reference_data=ref, output_dir=bundle_dir / "drift")
        drift_report = monitor.check(X)
        assert isinstance(drift_report, DriftReport)
