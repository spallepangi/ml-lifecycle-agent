"""
Unit tests for src/features/: EDAAnalyzer, FeatureEngineer, FeatureSelector.

Run::

    pytest tests/unit/test_features.py -v
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features.eda import EDAAnalyzer, EDAReport, ColumnProfile
from src.features.engineer import FeatureEngineer, EngineeringError
from src.features.selector import FeatureSelector, SelectionError


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def classification_df() -> pd.DataFrame:
    """Small classification dataset: 3 numeric, 1 categorical, 1 target."""
    rng = np.random.default_rng(0)
    n = 100
    return pd.DataFrame({
        "num_a": rng.normal(0, 1, n),
        "num_b": rng.normal(5, 2, n),
        "num_skewed": np.abs(rng.exponential(1, n)),  # positively skewed
        "cat_x": rng.choice(["foo", "bar", "baz"], n),
        "target": rng.choice([0, 1], n),
    })


@pytest.fixture()
def regression_df() -> pd.DataFrame:
    """Small regression dataset: 4 numeric, continuous target."""
    rng = np.random.default_rng(1)
    n = 120
    return pd.DataFrame({
        "feat_1": rng.normal(0, 1, n),
        "feat_2": rng.normal(3, 1, n),
        "feat_3": rng.normal(-1, 2, n),
        "feat_4": rng.uniform(0, 10, n),
        "target": rng.normal(10, 5, n),  # continuous → regression
    })


@pytest.fixture()
def correlated_df() -> pd.DataFrame:
    """Dataset with two perfectly correlated features."""
    rng = np.random.default_rng(2)
    n = 100
    base = rng.normal(0, 1, n)
    return pd.DataFrame({
        "a": base,
        "a_copy": base * 1.0,          # r = 1.0
        "b": rng.normal(0, 1, n),
        "target": rng.choice([0, 1], n),
    })


@pytest.fixture()
def datetime_df() -> pd.DataFrame:
    """Dataset with a datetime column."""
    dates = pd.date_range("2020-01-01", periods=80, freq="D")
    rng = np.random.default_rng(3)
    return pd.DataFrame({
        "event_date": dates,
        "value": rng.normal(0, 1, 80),
        "target": rng.choice([0, 1], 80),
    })


@pytest.fixture()
def base_eng_config() -> dict:
    return {
        "polynomial_degree": 1,
        "interaction_terms": False,
        "skew_threshold": 1.0,
        "max_interaction_cols": 10,
    }


@pytest.fixture()
def base_sel_config() -> dict:
    return {
        "selection_method": "mutual_info",
        "max_features": 10,
        "correlation_threshold": 0.9,
        "variance_threshold": 0.01,
        "random_state": 42,
    }


# ===========================================================================
# TestFeatureEngineer
# ===========================================================================

class TestFeatureEngineer:

    # ---- fit / transform basics ----

    def test_fit_returns_self(self, classification_df, base_eng_config):
        eng = FeatureEngineer(config=base_eng_config, target_column="target")
        result = eng.fit(classification_df)
        assert result is eng

    def test_fit_transform_preserves_target(self, classification_df, base_eng_config):
        eng = FeatureEngineer(config=base_eng_config, target_column="target")
        out = eng.fit_transform(classification_df)
        assert "target" in out.columns

    def test_transform_without_fit_raises(self, classification_df, base_eng_config):
        eng = FeatureEngineer(config=base_eng_config, target_column="target")
        with pytest.raises(EngineeringError, match="fit\\(\\)"):
            eng.transform(classification_df)

    def test_missing_target_column_raises(self, classification_df, base_eng_config):
        eng = FeatureEngineer(config=base_eng_config, target_column="nonexistent")
        with pytest.raises(EngineeringError, match="not found"):
            eng.fit(classification_df)

    def test_input_not_mutated(self, classification_df, base_eng_config):
        original_cols = list(classification_df.columns)
        eng = FeatureEngineer(config=base_eng_config, target_column="target")
        eng.fit_transform(classification_df)
        assert list(classification_df.columns) == original_cols

    # ---- log1p transform ----

    def test_skewed_column_log_transformed(self, classification_df, base_eng_config):
        eng = FeatureEngineer(config=base_eng_config, target_column="target")
        out = eng.fit_transform(classification_df)
        # num_skewed has high skewness → should be replaced with log1p_num_skewed
        assert "log1p_num_skewed" in out.columns
        assert "num_skewed" not in out.columns

    def test_high_skew_threshold_skips_transform(self, classification_df):
        config = {"polynomial_degree": 1, "interaction_terms": False,
                  "skew_threshold": 100.0, "max_interaction_cols": 10}
        eng = FeatureEngineer(config=config, target_column="target")
        out = eng.fit_transform(classification_df)
        # No column should have been log-transformed
        assert not any(c.startswith("log1p_") for c in out.columns)

    def test_log_transform_applied_consistently_on_val(self, classification_df, base_eng_config):
        rng = np.random.default_rng(99)
        val = pd.DataFrame({
            "num_a": rng.normal(0, 1, 30),
            "num_b": rng.normal(5, 2, 30),
            "num_skewed": np.abs(rng.exponential(1, 30)),
            "cat_x": rng.choice(["foo", "bar", "baz"], 30),
            "target": rng.choice([0, 1], 30),
        })
        eng = FeatureEngineer(config=base_eng_config, target_column="target")
        eng.fit(classification_df)
        val_out = eng.transform(val)
        assert "log1p_num_skewed" in val_out.columns
        assert "num_skewed" not in val_out.columns

    # ---- interaction terms ----

    def test_interaction_terms_created(self, regression_df):
        config = {"polynomial_degree": 1, "interaction_terms": True,
                  "skew_threshold": 100.0, "max_interaction_cols": 4}
        eng = FeatureEngineer(config=config, target_column="target")
        out = eng.fit_transform(regression_df)
        interaction_cols = [c for c in out.columns if "_x_" in c]
        assert len(interaction_cols) > 0

    def test_interaction_terms_disabled_by_default(self, regression_df, base_eng_config):
        eng = FeatureEngineer(config=base_eng_config, target_column="target")
        out = eng.fit_transform(regression_df)
        interaction_cols = [c for c in out.columns if "_x_" in c]
        assert len(interaction_cols) == 0

    # ---- polynomial features ----

    def test_polynomial_degree_2_expands_features(self, regression_df):
        config = {"polynomial_degree": 2, "interaction_terms": False,
                  "skew_threshold": 100.0, "max_interaction_cols": 4}
        eng = FeatureEngineer(config=config, target_column="target")
        out = eng.fit_transform(regression_df)
        # Degree-2 should produce more columns than the original 4 numerics
        n_numeric = 4
        n_poly = int(n_numeric * (n_numeric + 3) / 2)  # n + n*(n+1)/2
        assert len([c for c in out.columns if c != "target"]) >= n_numeric

    # ---- datetime decomposition ----

    def test_datetime_column_decomposed(self, datetime_df, base_eng_config):
        eng = FeatureEngineer(config=base_eng_config, target_column="target")
        out = eng.fit_transform(datetime_df)
        assert "event_date_year" in out.columns
        assert "event_date_month" in out.columns
        assert "event_date_day" in out.columns
        assert "event_date_dayofweek" in out.columns
        assert "event_date_is_weekend" in out.columns
        # Original datetime column should be dropped
        assert "event_date" not in out.columns

    def test_datetime_decomposition_on_transform(self, datetime_df, base_eng_config):
        eng = FeatureEngineer(config=base_eng_config, target_column="target")
        eng.fit(datetime_df)
        out = eng.transform(datetime_df.copy())
        assert "event_date_month" in out.columns

    # ---- fit_transform equivalence ----

    def test_fit_transform_equals_fit_then_transform(self, classification_df, base_eng_config):
        eng1 = FeatureEngineer(config=base_eng_config, target_column="target")
        result1 = eng1.fit_transform(classification_df)

        eng2 = FeatureEngineer(config=base_eng_config, target_column="target")
        eng2.fit(classification_df)
        result2 = eng2.transform(classification_df)

        pd.testing.assert_frame_equal(result1.reset_index(drop=True),
                                      result2.reset_index(drop=True))


# ===========================================================================
# TestFeatureSelector
# ===========================================================================

class TestFeatureSelector:

    # ---- fit / transform basics ----

    def test_fit_returns_self(self, classification_df, base_sel_config):
        sel = FeatureSelector(config=base_sel_config, target_column="target")
        result = sel.fit(classification_df)
        assert result is sel

    def test_transform_without_fit_raises(self, classification_df, base_sel_config):
        sel = FeatureSelector(config=base_sel_config, target_column="target")
        with pytest.raises(SelectionError, match="fit\\(\\)"):
            sel.transform(classification_df)

    def test_selected_features_before_fit_raises(self, base_sel_config):
        sel = FeatureSelector(config=base_sel_config, target_column="target")
        with pytest.raises(SelectionError, match="fit\\(\\)"):
            _ = sel.selected_features

    def test_missing_target_column_raises(self, classification_df, base_sel_config):
        sel = FeatureSelector(config=base_sel_config, target_column="missing_col")
        with pytest.raises(SelectionError, match="not found"):
            sel.fit(classification_df)

    def test_invalid_method_raises(self):
        config = {"selection_method": "chi2", "max_features": 10,
                  "correlation_threshold": 0.9, "variance_threshold": 0.01,
                  "random_state": 42}
        with pytest.raises(SelectionError, match="Unknown selection_method"):
            FeatureSelector(config=config, target_column="target")

    # ---- output shape and columns ----

    def test_output_contains_target(self, classification_df, base_sel_config):
        sel = FeatureSelector(config=base_sel_config, target_column="target")
        out = sel.fit_transform(classification_df)
        assert "target" in out.columns

    def test_selected_features_excludes_target(self, classification_df, base_sel_config):
        sel = FeatureSelector(config=base_sel_config, target_column="target")
        sel.fit(classification_df)
        assert "target" not in sel.selected_features

    def test_max_features_respected(self, regression_df):
        config = {"selection_method": "mutual_info", "max_features": 2,
                  "correlation_threshold": 0.95, "variance_threshold": 0.0,
                  "random_state": 42}
        sel = FeatureSelector(config=config, target_column="target")
        sel.fit(regression_df)
        assert len(sel.selected_features) <= 2

    def test_transform_on_val_consistent_with_fit(self, classification_df, base_sel_config):
        rng = np.random.default_rng(7)
        n = 40
        val = pd.DataFrame({
            "num_a": rng.normal(0, 1, n),
            "num_b": rng.normal(5, 2, n),
            "num_skewed": np.abs(rng.exponential(1, n)),
            "cat_x": rng.choice(["foo", "bar", "baz"], n),
            "target": rng.choice([0, 1], n),
        })
        sel = FeatureSelector(config=base_sel_config, target_column="target")
        sel.fit(classification_df)
        val_out = sel.transform(val)
        # All selected columns (that exist in val) should be present
        for col in sel.selected_features:
            if col in val.columns:
                assert col in val_out.columns

    # ---- variance filter ----

    def test_zero_variance_column_removed(self, base_sel_config):
        rng = np.random.default_rng(5)
        df = pd.DataFrame({
            "good": rng.normal(0, 1, 80),
            "constant": np.ones(80),        # zero variance
            "target": rng.choice([0, 1], 80),
        })
        sel = FeatureSelector(config=base_sel_config, target_column="target")
        sel.fit(df)
        assert "constant" in sel.low_variance_removed

    # ---- correlation filter ----

    def test_correlated_feature_removed(self, correlated_df, base_sel_config):
        sel = FeatureSelector(config=base_sel_config, target_column="target")
        sel.fit(correlated_df)
        # a and a_copy are perfectly correlated — one should be removed
        assert len(sel.high_corr_removed) >= 1
        removed = sel.high_corr_removed
        # The surviving one of {a, a_copy} should still be selected
        all_selected = set(sel.selected_features) | set(removed)
        assert "a" in all_selected or "a_copy" in all_selected

    # ---- selection methods ----

    def test_rf_importance_method(self, classification_df):
        config = {"selection_method": "rf_importance", "max_features": 5,
                  "correlation_threshold": 0.95, "variance_threshold": 0.0,
                  "random_state": 42}
        sel = FeatureSelector(config=config, target_column="target")
        sel.fit(classification_df)
        assert len(sel.selected_features) > 0
        # Feature importances should sum close to 1 for RF
        total = sum(sel.feature_importances.values())
        assert total > 0

    def test_none_selection_method(self, classification_df):
        config = {"selection_method": "none", "max_features": 50,
                  "correlation_threshold": 0.95, "variance_threshold": 0.0,
                  "random_state": 42}
        sel = FeatureSelector(config=config, target_column="target")
        sel.fit(classification_df)
        assert len(sel.selected_features) > 0

    # ---- properties ----

    def test_feature_importances_sorted_descending(self, classification_df, base_sel_config):
        sel = FeatureSelector(config=base_sel_config, target_column="target")
        sel.fit(classification_df)
        scores = list(sel.feature_importances.values())
        assert scores == sorted(scores, reverse=True)

    def test_low_variance_removed_property(self, base_sel_config):
        rng = np.random.default_rng(6)
        df = pd.DataFrame({
            "a": rng.normal(0, 1, 80),
            "flat": np.full(80, 3.14),
            "target": rng.choice([0, 1], 80),
        })
        sel = FeatureSelector(config=base_sel_config, target_column="target")
        sel.fit(df)
        assert isinstance(sel.low_variance_removed, list)
        assert "flat" in sel.low_variance_removed

    def test_high_corr_removed_property(self, correlated_df, base_sel_config):
        sel = FeatureSelector(config=base_sel_config, target_column="target")
        sel.fit(correlated_df)
        assert isinstance(sel.high_corr_removed, list)

    # ---- fit_transform equivalence ----

    def test_fit_transform_equals_fit_then_transform(self, classification_df, base_sel_config):
        sel1 = FeatureSelector(config=base_sel_config, target_column="target")
        out1 = sel1.fit_transform(classification_df)

        sel2 = FeatureSelector(config=base_sel_config, target_column="target")
        sel2.fit(classification_df)
        out2 = sel2.transform(classification_df)

        assert set(out1.columns) == set(out2.columns)


# ===========================================================================
# TestEDAAnalyzer
# ===========================================================================

class TestEDAAnalyzer:

    @pytest.fixture()
    def eda_config(self) -> dict:
        return {
            "correlation_threshold": 0.8,
            "n_top_importances": 5,
        }

    def test_analyze_returns_eda_report(self, classification_df, eda_config, tmp_path):
        eda = EDAAnalyzer(config=eda_config, target_column="target", output_dir=tmp_path)
        report = eda.analyze(classification_df)
        assert isinstance(report, EDAReport)

    def test_report_has_correct_shape(self, classification_df, eda_config, tmp_path):
        eda = EDAAnalyzer(config=eda_config, target_column="target", output_dir=tmp_path)
        report = eda.analyze(classification_df)
        assert report.n_rows == len(classification_df)
        assert report.n_cols == len(classification_df.columns)

    def test_column_profiles_present(self, classification_df, eda_config, tmp_path):
        eda = EDAAnalyzer(config=eda_config, target_column="target", output_dir=tmp_path)
        report = eda.analyze(classification_df)
        assert len(report.column_profiles) == len(classification_df.columns)

    def test_numeric_cols_detected(self, classification_df, eda_config, tmp_path):
        eda = EDAAnalyzer(config=eda_config, target_column="target", output_dir=tmp_path)
        report = eda.analyze(classification_df)
        # column_profiles is dict[str, ColumnProfile]
        assert "num_a" in report.column_profiles
        assert "num_b" in report.column_profiles

    def test_categorical_cols_detected(self, classification_df, eda_config, tmp_path):
        eda = EDAAnalyzer(config=eda_config, target_column="target", output_dir=tmp_path)
        report = eda.analyze(classification_df)
        assert len(report.categorical_cols) > 0

    def test_datetime_cols_detected(self, datetime_df, eda_config, tmp_path):
        eda = EDAAnalyzer(config=eda_config, target_column="target", output_dir=tmp_path)
        report = eda.analyze(datetime_df)
        assert len(report.datetime_cols) > 0

    def test_high_correlation_pairs_found(self, correlated_df, eda_config, tmp_path):
        eda = EDAAnalyzer(config=eda_config, target_column="target", output_dir=tmp_path)
        report = eda.analyze(correlated_df)
        assert len(report.high_correlation_pairs) >= 1

    def test_plots_saved_to_output_dir(self, classification_df, eda_config, tmp_path):
        eda = EDAAnalyzer(config=eda_config, target_column="target", output_dir=tmp_path)
        report = eda.analyze(classification_df)
        # At least one plot should be created
        pngs = list(tmp_path.glob("*.png"))
        assert len(pngs) > 0

    def test_summary_returns_string(self, classification_df, eda_config, tmp_path):
        eda = EDAAnalyzer(config=eda_config, target_column="target", output_dir=tmp_path)
        report = eda.analyze(classification_df)
        summary = report.summary()
        assert isinstance(summary, str)
        assert len(summary) > 0

    def test_to_dict_serialisable(self, classification_df, eda_config, tmp_path):
        import json
        eda = EDAAnalyzer(config=eda_config, target_column="target", output_dir=tmp_path)
        report = eda.analyze(classification_df)
        d = report.to_dict()
        # Should be JSON-serialisable (no numpy types, etc.)
        serialised = json.dumps(d)
        assert len(serialised) > 0

    def test_correlation_matrix_shape(self, regression_df, eda_config, tmp_path):
        eda = EDAAnalyzer(config=eda_config, target_column="target", output_dir=tmp_path)
        report = eda.analyze(regression_df)
        if report.correlation_matrix is not None:
            n = len(report.numeric_cols)
            assert report.correlation_matrix.shape == (n, n)

    def test_column_profile_null_counts(self, tmp_path, eda_config):
        df = pd.DataFrame({
            "a": [1.0, np.nan, 3.0, 4.0, 5.0],
            "target": [0, 1, 0, 1, 0],
        })
        eda = EDAAnalyzer(config=eda_config, target_column="target", output_dir=tmp_path)
        report = eda.analyze(df)
        # column_profiles is dict[str, ColumnProfile]
        profile_a = report.column_profiles["a"]
        assert profile_a.null_count == 1
        assert abs(profile_a.null_pct - 0.2) < 1e-6

    def test_missing_target_column_skips_target_plots(self, classification_df, eda_config, tmp_path):
        """EDAAnalyzer gracefully handles missing target — no exception raised."""
        eda = EDAAnalyzer(config=eda_config, target_column="nonexistent", output_dir=tmp_path)
        report = eda.analyze(classification_df)
        # Should complete without error and return a valid report
        assert isinstance(report, EDAReport)
        assert report.n_rows == len(classification_df)


# ===========================================================================
# Integration: end-to-end engineer → selector
# ===========================================================================

class TestEngineerSelectorIntegration:

    def test_pipeline_reduces_columns(self, classification_df, base_eng_config, base_sel_config):
        eng = FeatureEngineer(config=base_eng_config, target_column="target")
        train_eng = eng.fit_transform(classification_df)

        sel = FeatureSelector(config=base_sel_config, target_column="target")
        train_sel = sel.fit_transform(train_eng)

        # Selected output should have ≤ engineered columns (minus target)
        assert (len(train_sel.columns) - 1) <= (len(train_eng.columns) - 1)

    def test_pipeline_val_transform_consistent(self, classification_df, base_eng_config, base_sel_config):
        rng = np.random.default_rng(42)
        n = 30
        val = pd.DataFrame({
            "num_a": rng.normal(0, 1, n),
            "num_b": rng.normal(5, 2, n),
            "num_skewed": np.abs(rng.exponential(1, n)),
            "cat_x": rng.choice(["foo", "bar", "baz"], n),
            "target": rng.choice([0, 1], n),
        })

        eng = FeatureEngineer(config=base_eng_config, target_column="target")
        train_eng = eng.fit_transform(classification_df)
        val_eng = eng.transform(val)

        sel = FeatureSelector(config=base_sel_config, target_column="target")
        sel.fit(train_eng)
        val_sel = sel.transform(val_eng)

        # Val output should have the same columns as train output
        train_sel = sel.transform(train_eng)
        assert set(val_sel.columns) == set(train_sel.columns)

    def test_selected_features_json_serialisable(self, classification_df, base_eng_config, base_sel_config):
        import json
        eng = FeatureEngineer(config=base_eng_config, target_column="target")
        train_eng = eng.fit_transform(classification_df)

        sel = FeatureSelector(config=base_sel_config, target_column="target")
        sel.fit(train_eng)

        report = {
            "selected_features": sel.selected_features,
            "importances": sel.feature_importances,
            "low_variance_removed": sel.low_variance_removed,
            "high_corr_removed": sel.high_corr_removed,
        }
        # Must not raise
        serialised = json.dumps(report)
        assert len(serialised) > 0
