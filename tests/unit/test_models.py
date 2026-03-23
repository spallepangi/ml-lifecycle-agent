"""
Unit tests for src/models/: BaseModel, adapters, ModelTrainer,
HyperparameterTuner, and ModelEvaluator.

Run::

    pytest tests/unit/test_models.py -v
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from src.models.base import BaseModel, ModelError
from src.models._adapters import (
    ADAPTER_REGISTRY,
    LinearRegressionAdapter,
    LogisticRegressionAdapter,
    RandomForestAdapter,
    build_adapter,
)
from src.models.evaluator import ModelEvaluator
from src.models.trainer import ModelTrainer, _infer_task
from src.models.tuner import HyperparameterTuner, SEARCH_SPACES, _sample_params


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def binary_df() -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(0)
    n = 100
    X = pd.DataFrame({
        "f1": rng.normal(0, 1, n),
        "f2": rng.normal(1, 2, n),
        "f3": rng.uniform(-1, 1, n),
    })
    y = pd.Series((X["f1"] + rng.normal(0, 0.5, n) > 0).astype(int), name="target")
    return X, y


@pytest.fixture()
def multiclass_df() -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(1)
    n = 150
    X = pd.DataFrame({
        "f1": rng.normal(0, 1, n),
        "f2": rng.normal(2, 1, n),
    })
    y = pd.Series(rng.choice([0, 1, 2], n), name="target")
    return X, y


@pytest.fixture()
def regression_df() -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(2)
    n = 120
    X = pd.DataFrame({
        "x1": rng.normal(0, 1, n),
        "x2": rng.uniform(0, 10, n),
        "x3": rng.normal(5, 2, n),
    })
    y = pd.Series(2 * X["x1"] - X["x2"] + rng.normal(0, 0.5, n), name="target")
    return X, y


@pytest.fixture()
def training_config() -> dict:
    return {
        "model_type": "random_forest",
        "cv_folds": 3,
        "scoring_metric": "f1_weighted",
        "random_state": 42,
        "n_jobs": 1,
    }


@pytest.fixture()
def tuning_config() -> dict:
    return {
        "n_trials": 3,
        "timeout_seconds": 30,
        "direction": "maximize",
        "framework": "optuna",
    }


# ===========================================================================
# TestBaseModel
# ===========================================================================

class TestBaseModel:
    """Test the abstract BaseModel interface through concrete adapters."""

    def test_build_adapter_all_types(self, binary_df):
        X, y = binary_df
        for model_type in ADAPTER_REGISTRY:
            task = "regression" if model_type == "linear_regression" else "classification"
            model = build_adapter(model_type, params={}, random_state=42, task=task)
            assert isinstance(model, BaseModel)

    def test_unknown_model_type_raises(self):
        with pytest.raises(ModelError, match="Unknown model_type"):
            build_adapter("neural_network", params={})

    def test_is_fitted_before_fit(self, binary_df):
        X, y = binary_df
        model = RandomForestAdapter(params={}, task="classification")
        assert not model.is_fitted

    def test_is_fitted_after_fit(self, binary_df):
        X, y = binary_df
        model = RandomForestAdapter(params={}, task="classification")
        model.fit(X, y)
        assert model.is_fitted

    def test_feature_names_populated_after_fit(self, binary_df):
        X, y = binary_df
        model = RandomForestAdapter(params={}, task="classification")
        model.fit(X, y)
        assert model.feature_names_ == list(X.columns)

    def test_training_metadata_populated_after_fit(self, binary_df):
        X, y = binary_df
        model = RandomForestAdapter(params={}, task="classification")
        model.fit(X, y)
        assert model.training_metadata_["n_train_samples"] == len(X)
        assert model.training_metadata_["n_features"] == len(X.columns)

    def test_model_version_is_set(self):
        model = RandomForestAdapter(params={})
        assert isinstance(model.model_version, str)
        assert len(model.model_version) > 0

    def test_save_and_load_roundtrip(self, binary_df, tmp_path):
        X, y = binary_df
        model = RandomForestAdapter(params={"n_estimators": 10}, task="classification")
        model.fit(X, y)
        preds_before = model.predict(X)

        path = tmp_path / "model.pkl"
        model.save(path)
        assert path.exists()

        loaded = BaseModel.load(path)
        preds_after = loaded.predict(X)
        np.testing.assert_array_equal(preds_before, preds_after)

    def test_load_nonexistent_raises(self, tmp_path):
        with pytest.raises(ModelError, match="not found"):
            BaseModel.load(tmp_path / "ghost.pkl")

    def test_feature_importances_available(self, binary_df):
        X, y = binary_df
        model = RandomForestAdapter(params={"n_estimators": 10}, task="classification")
        model.fit(X, y)
        fi = model.feature_importances
        assert fi is not None
        assert set(fi.keys()) == set(X.columns)
        assert abs(sum(fi.values()) - 1.0) < 1e-6

    def test_feature_importances_linear(self, regression_df):
        X, y = regression_df
        model = LinearRegressionAdapter(params={}, task="regression")
        model.fit(X, y)
        fi = model.feature_importances
        assert fi is not None
        assert len(fi) == len(X.columns)


# ===========================================================================
# TestAdapters
# ===========================================================================

class TestAdapters:

    # ---- RandomForest ----

    def test_rf_classification_predict_shape(self, binary_df):
        X, y = binary_df
        model = RandomForestAdapter(params={"n_estimators": 10}, task="classification")
        model.fit(X, y)
        preds = model.predict(X)
        assert preds.shape == (len(X),)

    def test_rf_classification_predict_proba(self, binary_df):
        X, y = binary_df
        model = RandomForestAdapter(params={"n_estimators": 10}, task="classification")
        model.fit(X, y)
        proba = model.predict_proba(X)
        assert proba.shape == (len(X), 2)
        assert np.allclose(proba.sum(axis=1), 1.0)

    def test_rf_regression_predict_continuous(self, regression_df):
        X, y = regression_df
        model = RandomForestAdapter(params={"n_estimators": 10}, task="regression")
        model.fit(X, y)
        preds = model.predict(X)
        assert preds.dtype in (np.float32, np.float64)

    def test_rf_regression_no_predict_proba(self, regression_df):
        X, y = regression_df
        model = RandomForestAdapter(params={"n_estimators": 10}, task="regression")
        model.fit(X, y)
        with pytest.raises(ModelError):
            model.predict_proba(X)

    def test_rf_evaluate_classification(self, binary_df):
        X, y = binary_df
        model = RandomForestAdapter(params={"n_estimators": 10}, task="classification")
        model.fit(X, y)
        metrics = model.evaluate(X, y)
        assert "accuracy" in metrics
        assert "f1_weighted" in metrics
        assert 0 <= metrics["accuracy"] <= 1

    def test_rf_evaluate_regression(self, regression_df):
        X, y = regression_df
        model = RandomForestAdapter(params={"n_estimators": 10}, task="regression")
        model.fit(X, y)
        metrics = model.evaluate(X, y)
        assert "rmse" in metrics
        assert "r2" in metrics

    def test_rf_predict_without_fit_raises(self, binary_df):
        X, _ = binary_df
        model = RandomForestAdapter(params={})
        with pytest.raises(ModelError):
            model.predict(X)

    # ---- LogisticRegression ----

    def test_lr_predict_proba(self, binary_df):
        X, y = binary_df
        model = LogisticRegressionAdapter(params={"max_iter": 200}, task="classification")
        model.fit(X, y)
        proba = model.predict_proba(X)
        assert proba.shape[0] == len(X)
        assert np.allclose(proba.sum(axis=1), 1.0)

    def test_lr_evaluate_returns_roc_auc(self, binary_df):
        X, y = binary_df
        model = LogisticRegressionAdapter(params={"max_iter": 200}, task="classification")
        model.fit(X, y)
        metrics = model.evaluate(X, y)
        assert "roc_auc" in metrics

    # ---- LinearRegression ----

    def test_linear_regression_evaluate(self, regression_df):
        X, y = regression_df
        model = LinearRegressionAdapter(params={}, task="regression")
        model.fit(X, y)
        metrics = model.evaluate(X, y)
        assert "r2" in metrics
        assert metrics["r2"] > 0.5  # should fit well on simple linear data

    # ---- XGBoost ----

    def test_xgboost_classification(self, binary_df):
        X, y = binary_df
        model = build_adapter("xgboost", {"n_estimators": 10}, task="classification")
        model.fit(X, y)
        preds = model.predict(X)
        assert preds.shape == (len(X),)

    # ---- LightGBM ----

    def test_lightgbm_classification(self, binary_df):
        X, y = binary_df
        model = build_adapter("lightgbm", {"n_estimators": 10}, task="classification")
        model.fit(X, y)
        preds = model.predict(X)
        assert preds.shape == (len(X),)


# ===========================================================================
# TestModelTrainer
# ===========================================================================

class TestModelTrainer:

    def test_task_inference_classification(self, binary_df):
        _, y = binary_df
        assert _infer_task(y) == "classification"

    def test_task_inference_regression(self, regression_df):
        _, y = regression_df
        assert _infer_task(y) == "regression"

    def test_invalid_model_type_raises(self):
        with pytest.raises(ModelError, match="Unknown model_type"):
            ModelTrainer(config={"model_type": "svm"}, target_column="target")

    def test_build_model_returns_base_model(self, training_config):
        trainer = ModelTrainer(config=training_config, target_column="target")
        model = trainer.build_model(task="classification")
        assert isinstance(model, BaseModel)

    @patch("mlflow.log_param")
    @patch("mlflow.log_metric")
    def test_train_returns_fitted_model(self, mock_metric, mock_param, binary_df, training_config):
        X, y = binary_df
        mid = len(X) // 2
        trainer = ModelTrainer(config=training_config, target_column="target")
        model = trainer.train(X[:mid], y[:mid], X[mid:], y[mid:], log_to_mlflow=True)
        assert isinstance(model, BaseModel)
        assert model.is_fitted

    @patch("mlflow.log_param")
    @patch("mlflow.log_metric")
    def test_train_val_metrics_logged(self, mock_metric, mock_param, binary_df, training_config):
        X, y = binary_df
        mid = len(X) // 2
        trainer = ModelTrainer(config=training_config, target_column="target")
        trainer.train(X[:mid], y[:mid], X[mid:], y[mid:], log_to_mlflow=True)
        # mlflow.log_metric should have been called for val metrics
        assert mock_metric.called

    @patch("mlflow.log_metric")
    def test_cross_validate_returns_stats(self, mock_metric, binary_df, training_config):
        X, y = binary_df
        trainer = ModelTrainer(config=training_config, target_column="target")
        result = trainer.cross_validate(X, y, log_to_mlflow=False)
        assert "mean" in result
        assert "std" in result
        assert "cv_scores" in result
        assert len(result["cv_scores"]) == training_config["cv_folds"]

    @patch("mlflow.log_metric")
    def test_cross_validate_regression(self, mock_metric, regression_df):
        X, y = regression_df
        config = {"model_type": "linear_regression", "cv_folds": 3,
                  "scoring_metric": "r2", "random_state": 42, "n_jobs": 1}
        trainer = ModelTrainer(config=config, target_column="target")
        result = trainer.cross_validate(X, y, log_to_mlflow=False)
        assert not np.isnan(result["mean"])

    @patch("mlflow.log_param")
    @patch("mlflow.log_metric")
    def test_train_with_custom_params(self, mock_metric, mock_param, binary_df, training_config):
        X, y = binary_df
        mid = len(X) // 2
        trainer = ModelTrainer(config=training_config, target_column="target")
        model = trainer.train(
            X[:mid], y[:mid], X[mid:], y[mid:],
            params={"n_estimators": 5, "max_depth": 2},
            log_to_mlflow=False,
        )
        assert model.is_fitted


# ===========================================================================
# TestHyperparameterTuner
# ===========================================================================

class TestHyperparameterTuner:

    def test_search_spaces_defined_for_all_models(self):
        for model_type in ADAPTER_REGISTRY:
            assert model_type in SEARCH_SPACES, f"No search space for {model_type}"

    def test_sample_params_returns_valid_dict(self):
        import optuna
        study = optuna.create_study(direction="maximize")
        trial = study.ask()
        params = _sample_params(trial, "random_forest")
        assert "n_estimators" in params
        assert "min_samples_split" in params

    def test_invalid_model_type_raises(self, tuning_config, training_config):
        with pytest.raises(ModelError, match="Unknown model_type"):
            HyperparameterTuner(
                model_type="svm",
                config=tuning_config,
                training_config=training_config,
                target_column="target",
            )

    @patch("mlflow.start_run")
    @patch("mlflow.log_param")
    @patch("mlflow.log_metric")
    @patch("mlflow.log_params")
    @patch("mlflow.active_run", return_value=None)
    def test_tune_returns_best_params(
        self, mock_active, mock_log_params, mock_metric, mock_param, mock_run,
        binary_df, tuning_config, training_config
    ):
        # Mock the nested MLflow run
        mock_ctx = MagicMock()
        mock_ctx.__enter__ = MagicMock(return_value=MagicMock())
        mock_ctx.__exit__ = MagicMock(return_value=False)
        mock_run.return_value = mock_ctx

        X, y = binary_df
        mid = len(X) // 2
        tuner = HyperparameterTuner(
            model_type="random_forest",
            config={**tuning_config, "n_trials": 2},
            training_config=training_config,
            target_column="target",
        )
        best_params, best_score = tuner.tune(X[:mid], y[:mid], X[mid:], y[mid:])
        assert isinstance(best_params, dict)
        assert isinstance(best_score, float)
        assert not np.isnan(best_score)

    def test_all_model_types_have_sample_params(self):
        import optuna
        for model_type in SEARCH_SPACES:
            study = optuna.create_study(direction="maximize")
            trial = study.ask()
            params = _sample_params(trial, model_type)
            assert isinstance(params, dict)

    def test_loss_metric_flips_direction(self, training_config, tuning_config):
        cfg = {**training_config, "scoring_metric": "rmse"}
        tuner = HyperparameterTuner(
            model_type="random_forest",
            config={**tuning_config, "direction": "maximize"},
            training_config=cfg,
            target_column="target",
        )
        # rmse should flip direction to minimize
        assert tuner._direction == "minimize"


# ===========================================================================
# TestModelEvaluator
# ===========================================================================

class TestModelEvaluator:

    @pytest.fixture()
    def fitted_clf(self, binary_df):
        X, y = binary_df
        model = RandomForestAdapter(params={"n_estimators": 10}, task="classification")
        model.fit(X, y)
        return model, X, y

    @pytest.fixture()
    def fitted_reg(self, regression_df):
        X, y = regression_df
        model = LinearRegressionAdapter(params={}, task="regression")
        model.fit(X, y)
        return model, X, y

    @pytest.fixture()
    def eval_config(self) -> dict:
        return {
            "threshold": 0.5,
            "generate_shap": False,
            "generate_confusion_matrix": True,
            "export_metrics": True,
        }

    # ---- instantiation ----

    def test_unfitted_model_raises(self, eval_config, tmp_path):
        model = RandomForestAdapter(params={})
        with pytest.raises(ModelError, match="unfitted"):
            ModelEvaluator(model=model, config=eval_config, output_dir=tmp_path)

    # ---- classification evaluation ----

    @patch("mlflow.log_metric")
    @patch("mlflow.log_artifact")
    def test_clf_evaluate_returns_metrics(self, mock_art, mock_metric, fitted_clf, eval_config, tmp_path):
        model, X, y = fitted_clf
        ev = ModelEvaluator(model=model, config=eval_config, output_dir=tmp_path)
        metrics = ev.evaluate(X, y, log_to_mlflow=False)
        assert "accuracy" in metrics
        assert "f1_weighted" in metrics
        assert "precision_weighted" in metrics
        assert "recall_weighted" in metrics
        assert 0 <= metrics["accuracy"] <= 1

    @patch("mlflow.log_metric")
    @patch("mlflow.log_artifact")
    def test_clf_evaluate_saves_report(self, mock_art, mock_metric, fitted_clf, eval_config, tmp_path):
        model, X, y = fitted_clf
        ev = ModelEvaluator(model=model, config=eval_config, output_dir=tmp_path)
        ev.evaluate(X, y, log_to_mlflow=False)
        report_path = tmp_path / "evaluation_report.json"
        assert report_path.exists()
        report = json.loads(report_path.read_text())
        assert "metrics" in report
        assert report["is_classification"] is True

    @patch("mlflow.log_metric")
    @patch("mlflow.log_artifact")
    def test_clf_confusion_matrix_saved(self, mock_art, mock_metric, fitted_clf, eval_config, tmp_path):
        model, X, y = fitted_clf
        ev = ModelEvaluator(model=model, config=eval_config, output_dir=tmp_path)
        ev.evaluate(X, y, log_to_mlflow=False)
        assert (tmp_path / "confusion_matrix.png").exists()
        assert (tmp_path / "confusion_matrix.csv").exists()

    @patch("mlflow.log_metric")
    @patch("mlflow.log_artifact")
    def test_clf_roc_curve_saved(self, mock_art, mock_metric, fitted_clf, eval_config, tmp_path):
        model, X, y = fitted_clf
        ev = ModelEvaluator(model=model, config=eval_config, output_dir=tmp_path)
        ev.evaluate(X, y, log_to_mlflow=False)
        assert (tmp_path / "roc_curve.png").exists()
        assert (tmp_path / "roc_curve.csv").exists()

    @patch("mlflow.log_metric")
    @patch("mlflow.log_artifact")
    def test_feature_importance_plot_saved(self, mock_art, mock_metric, fitted_clf, eval_config, tmp_path):
        model, X, y = fitted_clf
        ev = ModelEvaluator(model=model, config=eval_config, output_dir=tmp_path)
        ev.evaluate(X, y, log_to_mlflow=False)
        assert (tmp_path / "feature_importance.png").exists()

    @patch("mlflow.log_metric")
    @patch("mlflow.log_artifact")
    def test_learning_curve_saved(self, mock_art, mock_metric, fitted_clf, eval_config, tmp_path):
        model, X, y = fitted_clf
        ev = ModelEvaluator(model=model, config=eval_config, output_dir=tmp_path)
        ev.evaluate(X, y, log_to_mlflow=False)
        assert (tmp_path / "learning_curve.png").exists()

    # ---- regression evaluation ----

    @patch("mlflow.log_metric")
    @patch("mlflow.log_artifact")
    def test_reg_evaluate_returns_metrics(self, mock_art, mock_metric, fitted_reg, eval_config, tmp_path):
        model, X, y = fitted_reg
        ev = ModelEvaluator(model=model, config=eval_config, output_dir=tmp_path)
        metrics = ev.evaluate(X, y, log_to_mlflow=False)
        assert "rmse" in metrics
        assert "mae" in metrics
        assert "r2" in metrics
        assert metrics["rmse"] >= 0

    @patch("mlflow.log_metric")
    @patch("mlflow.log_artifact")
    def test_reg_report_is_classification_false(self, mock_art, mock_metric, fitted_reg, eval_config, tmp_path):
        model, X, y = fitted_reg
        ev = ModelEvaluator(model=model, config=eval_config, output_dir=tmp_path)
        ev.evaluate(X, y, log_to_mlflow=False)
        report = json.loads((tmp_path / "evaluation_report.json").read_text())
        assert report["is_classification"] is False

    # ---- MLflow logging ----

    @patch("mlflow.log_metric")
    @patch("mlflow.log_artifact")
    def test_mlflow_metrics_logged(self, mock_art, mock_metric, fitted_clf, eval_config, tmp_path):
        model, X, y = fitted_clf
        ev = ModelEvaluator(model=model, config=eval_config, output_dir=tmp_path)
        ev.evaluate(X, y, log_to_mlflow=True, split_name="test")
        # log_metric should have been called for each metric
        assert mock_metric.called
        calls = [call.args[0] for call in mock_metric.call_args_list]
        assert any("test_" in c for c in calls)

    # ---- compare_with_registry ----

    @patch("mlflow.tracking.MlflowClient")
    def test_compare_no_prior_versions(self, mock_client_cls, fitted_clf, eval_config, tmp_path):
        model, X, y = fitted_clf
        mock_client = MagicMock()
        mock_client.search_model_versions.return_value = []
        mock_client_cls.return_value = mock_client

        ev = ModelEvaluator(model=model, config=eval_config, output_dir=tmp_path)
        result = ev.compare_with_registry(
            registry_name="test-model",
            current_metrics={"f1_weighted": 0.85},
            primary_metric="f1_weighted",
        )
        assert result["is_improvement"] is True
        assert result["previous_score"] is None

    @patch("mlflow.get_run")
    @patch("mlflow.tracking.MlflowClient")
    def test_compare_detects_improvement(self, mock_client_cls, mock_get_run, fitted_clf, eval_config, tmp_path):
        model, X, y = fitted_clf

        mock_version = MagicMock()
        mock_version.run_id = "abc123"
        mock_client = MagicMock()
        mock_client.search_model_versions.return_value = [mock_version]
        mock_client_cls.return_value = mock_client

        mock_run = MagicMock()
        mock_run.data.metrics = {"test_f1_weighted": 0.75}
        mock_get_run.return_value = mock_run

        ev = ModelEvaluator(model=model, config=eval_config, output_dir=tmp_path)
        result = ev.compare_with_registry(
            registry_name="test-model",
            current_metrics={"f1_weighted": 0.85},
            primary_metric="f1_weighted",
        )
        assert result["is_improvement"] is True
        assert abs(result["delta"] - 0.10) < 1e-6


# ===========================================================================
# Integration: trainer → evaluator
# ===========================================================================

class TestTrainerEvaluatorIntegration:

    @patch("mlflow.log_param")
    @patch("mlflow.log_metric")
    @patch("mlflow.log_artifact")
    def test_end_to_end_classification(self, mock_art, mock_metric, mock_param, binary_df, tmp_path):
        X, y = binary_df
        n = len(X)
        split = int(n * 0.6)
        vsplit = int(n * 0.8)

        training_cfg = {
            "model_type": "random_forest",
            "cv_folds": 3,
            "scoring_metric": "f1_weighted",
            "random_state": 42,
            "n_jobs": 1,
        }
        eval_cfg = {
            "threshold": 0.5,
            "generate_shap": False,
            "generate_confusion_matrix": True,
            "export_metrics": True,
        }

        trainer = ModelTrainer(config=training_cfg, target_column="target")
        model = trainer.train(
            X[:split], y[:split],
            X[split:vsplit], y[split:vsplit],
            log_to_mlflow=False,
        )
        assert model.is_fitted

        ev = ModelEvaluator(model=model, config=eval_cfg, output_dir=tmp_path)
        test_metrics = ev.evaluate(X[vsplit:], y[vsplit:], log_to_mlflow=False, split_name="test")
        assert "accuracy" in test_metrics

        report_path = tmp_path / "evaluation_report.json"
        assert report_path.exists()

    @patch("mlflow.log_param")
    @patch("mlflow.log_metric")
    @patch("mlflow.log_artifact")
    def test_end_to_end_regression(self, mock_art, mock_metric, mock_param, regression_df, tmp_path):
        X, y = regression_df
        n = len(X)
        split = int(n * 0.6)
        vsplit = int(n * 0.8)

        training_cfg = {
            "model_type": "linear_regression",
            "cv_folds": 3,
            "scoring_metric": "r2",
            "random_state": 42,
            "n_jobs": 1,
        }
        eval_cfg = {
            "threshold": 0.5,
            "generate_shap": False,
            "generate_confusion_matrix": False,
            "export_metrics": True,
        }

        trainer = ModelTrainer(config=training_cfg, target_column="target")
        model = trainer.train(
            X[:split], y[:split],
            X[split:vsplit], y[split:vsplit],
            log_to_mlflow=False,
        )
        ev = ModelEvaluator(model=model, config=eval_cfg, output_dir=tmp_path)
        metrics = ev.evaluate(X[vsplit:], y[vsplit:], log_to_mlflow=False)
        assert "r2" in metrics
        assert metrics["rmse"] >= 0
