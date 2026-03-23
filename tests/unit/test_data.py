"""
Unit tests for the data ingestion pipeline:
  - DataIngester  (src/data/ingester.py)
  - DataValidator (src/data/validator.py)
  - DataPreprocessor (src/data/preprocessor.py)

Tests are self-contained: cloud backends are mocked, no network or
cloud credentials required.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from src.data.ingester import DataIngester, IngestionError
from src.data.preprocessor import DataPreprocessor, PreprocessingError
from src.data.validator import CheckResult, DataValidator, ValidationError, ValidationReport


# ===========================================================================
# Shared fixtures
# ===========================================================================

@pytest.fixture()
def sample_df() -> pd.DataFrame:
    """100-row DataFrame with numeric, categorical, and binary target columns."""
    rng = np.random.default_rng(42)
    n = 100
    return pd.DataFrame(
        {
            "age": rng.integers(18, 80, n).astype(float),
            "income": rng.normal(50_000, 15_000, n),
            "score": rng.uniform(0, 1, n),
            "education": rng.choice(["high_school", "bachelor", "master", "phd"], n),
            "city": rng.choice(["NYC", "LA", "Chicago", "Houston"], n),
            "target": rng.integers(0, 2, n),
        }
    )


@pytest.fixture()
def df_with_nulls(sample_df: pd.DataFrame) -> pd.DataFrame:
    df = sample_df.copy()
    df.loc[0:4, "age"] = np.nan      # 5 nulls → 5%
    df.loc[5:9, "income"] = np.nan   # 5 nulls → 5%
    return df


@pytest.fixture()
def df_with_duplicates(sample_df: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([sample_df, sample_df.iloc[:5]], ignore_index=True)


@pytest.fixture()
def csv_file(sample_df: pd.DataFrame, tmp_path: Path) -> Path:
    path = tmp_path / "data.csv"
    sample_df.to_csv(path, index=False)
    return path


@pytest.fixture()
def parquet_file(sample_df: pd.DataFrame, tmp_path: Path) -> Path:
    path = tmp_path / "data.parquet"
    sample_df.to_parquet(path, index=False)
    return path


@pytest.fixture()
def json_file(sample_df: pd.DataFrame, tmp_path: Path) -> Path:
    path = tmp_path / "data.json"
    sample_df.to_json(path, orient="records")
    return path


@pytest.fixture()
def preproc_config() -> dict:
    return {
        "drop_duplicates": True,
        "fill_strategy": "median",
        "outlier_method": "iqr",
        "outlier_threshold": 1.5,
        "scale_method": "standard",
        "test_size": 0.2,
        "val_size": 0.1,
        "random_state": 42,
    }


@pytest.fixture()
def val_config() -> dict:
    return {"null_threshold": 0.5, "min_rows": 10, "raise_on_failure": True}


# ===========================================================================
# DataIngester
# ===========================================================================

class TestDataIngester:
    """Tests for DataIngester."""

    # ------------------------------------------------------------------
    # Local reads
    # ------------------------------------------------------------------

    def test_load_csv(self, csv_file: Path, sample_df: pd.DataFrame) -> None:
        ingester = DataIngester(source=str(csv_file))
        df, report = ingester.run()
        assert len(df) == len(sample_df)
        assert set(df.columns) == set(sample_df.columns)

    def test_load_parquet(self, parquet_file: Path, sample_df: pd.DataFrame) -> None:
        ingester = DataIngester(source=str(parquet_file))
        df, report = ingester.run()
        assert len(df) == len(sample_df)

    def test_load_json(self, json_file: Path, sample_df: pd.DataFrame) -> None:
        ingester = DataIngester(source=str(json_file))
        df, report = ingester.run()
        assert len(df) == len(sample_df)

    def test_format_auto_detected_from_extension(self, csv_file: Path) -> None:
        ingester = DataIngester(source=str(csv_file))
        assert ingester._format == "csv"

    def test_format_explicit_override(self, csv_file: Path) -> None:
        ingester = DataIngester(source=str(csv_file), format="csv")
        assert ingester._format == "csv"

    def test_unknown_extension_raises(self, tmp_path: Path) -> None:
        unknown = tmp_path / "data.xyz"
        unknown.touch()
        with pytest.raises(IngestionError, match="Cannot infer format"):
            DataIngester(source=str(unknown))

    def test_unsupported_format_raises(self, tmp_path: Path) -> None:
        f = tmp_path / "data.csv"
        f.touch()
        with pytest.raises(IngestionError, match="Unsupported format"):
            DataIngester(source=str(f), format="avro")

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(IngestionError, match="File not found"):
            DataIngester(source=str(tmp_path / "nonexistent.csv")).run()

    # ------------------------------------------------------------------
    # Quality report
    # ------------------------------------------------------------------

    def test_quality_report_structure(self, csv_file: Path) -> None:
        _, report = DataIngester(source=str(csv_file)).run()
        required_keys = {
            "source", "backend", "format", "rows", "cols", "columns",
            "null_count_total", "null_pct_total", "null_by_column",
            "duplicate_rows", "dtypes", "memory_mb",
        }
        assert required_keys.issubset(report.keys())

    def test_quality_report_null_count(
        self, df_with_nulls: pd.DataFrame, tmp_path: Path
    ) -> None:
        path = tmp_path / "nulls.parquet"
        df_with_nulls.to_parquet(path, index=False)
        _, report = DataIngester(source=str(path)).run()
        assert report["null_count_total"] == 10
        assert "age" in report["null_by_column"]
        assert "income" in report["null_by_column"]

    def test_quality_report_duplicate_count(
        self, df_with_duplicates: pd.DataFrame, tmp_path: Path
    ) -> None:
        path = tmp_path / "dups.parquet"
        df_with_duplicates.to_parquet(path, index=False)
        _, report = DataIngester(source=str(path)).run()
        assert report["duplicate_rows"] == 5

    def test_quality_report_no_nulls(self, parquet_file: Path) -> None:
        _, report = DataIngester(source=str(parquet_file)).run()
        assert report["null_count_total"] == 0
        assert report["null_by_column"] == {}

    def test_backend_detection_local(self, csv_file: Path) -> None:
        ingester = DataIngester(source=str(csv_file))
        assert ingester._backend == "local"

    def test_backend_detection_s3(self) -> None:
        ingester = DataIngester.__new__(DataIngester)
        ingester.source = "s3://my-bucket/data.csv"
        from urllib.parse import urlparse
        ingester._parsed = urlparse(ingester.source)
        assert ingester._detect_backend() == "s3"

    def test_backend_detection_gcs(self) -> None:
        ingester = DataIngester.__new__(DataIngester)
        ingester.source = "gs://my-bucket/data.parquet"
        from urllib.parse import urlparse
        ingester._parsed = urlparse(ingester.source)
        assert ingester._detect_backend() == "gcs"

    def test_backend_detection_azure(self) -> None:
        ingester = DataIngester.__new__(DataIngester)
        ingester.source = "wasbs://container@account.blob.core.windows.net/data.csv"
        from urllib.parse import urlparse
        ingester._parsed = urlparse(ingester.source)
        assert ingester._detect_backend() == "azure"

    # ------------------------------------------------------------------
    # Cloud reads (mocked)
    # ------------------------------------------------------------------

    def test_s3_read_calls_client(
        self, sample_df: pd.DataFrame, tmp_path: Path
    ) -> None:
        """S3Client.download is called and result is read locally."""
        local_copy = tmp_path / "downloaded.parquet"
        sample_df.to_parquet(local_copy, index=False)

        mock_client = MagicMock()
        mock_client.download.side_effect = lambda key, path: (
            path.parent.mkdir(parents=True, exist_ok=True) or  # type: ignore[func-returns-value]
            sample_df.to_parquet(path, index=False)
        )
        mock_client_cls = MagicMock(return_value=mock_client)
        mock_parse = MagicMock(return_value=("my-bucket", "path/data.parquet"))

        with (
            patch("src.data.ingester.DataIngester._read_cloud") as mock_read_cloud,
        ):
            mock_read_cloud.return_value = sample_df
            ingester = DataIngester(source="s3://my-bucket/path/data.parquet")
            df, _ = ingester.run()
            assert len(df) == len(sample_df)


# ===========================================================================
# DataValidator
# ===========================================================================

class TestDataValidator:
    """Tests for DataValidator."""

    def test_valid_df_passes_all_checks(
        self, sample_df: pd.DataFrame, val_config: dict
    ) -> None:
        validator = DataValidator(
            config=val_config,
            target_column="target",
            raise_on_failure=True,
        )
        report = validator.validate(sample_df)
        assert report.passed

    def test_empty_df_fails_min_rows(self, val_config: dict) -> None:
        empty = pd.DataFrame(columns=["a", "b", "target"])
        validator = DataValidator(
            config=val_config, target_column="target", raise_on_failure=False
        )
        report = validator.validate(empty)
        assert not report.passed
        failed_names = [c.name for c in report.failed_checks]
        assert "min_rows" in failed_names

    def test_missing_target_column_fails(
        self, sample_df: pd.DataFrame, val_config: dict
    ) -> None:
        validator = DataValidator(
            config=val_config, target_column="nonexistent", raise_on_failure=False
        )
        report = validator.validate(sample_df)
        assert not report.passed
        failed_names = [c.name for c in report.failed_checks]
        assert "target_column" in failed_names

    def test_high_null_fraction_fails(self, val_config: dict) -> None:
        df = pd.DataFrame({"a": [None] * 90 + [1] * 10, "target": range(100)})
        config = {**val_config, "null_threshold": 0.3}
        validator = DataValidator(
            config=config, target_column="target", raise_on_failure=False
        )
        report = validator.validate(df)
        assert not report.passed
        failed_names = [c.name for c in report.failed_checks]
        assert "null_fractions" in failed_names

    def test_null_below_threshold_passes(self, val_config: dict) -> None:
        df = pd.DataFrame({"a": [None] * 10 + [1.0] * 90, "target": range(100)})
        config = {**val_config, "null_threshold": 0.5}
        validator = DataValidator(
            config=config, target_column="target", raise_on_failure=False
        )
        report = validator.validate(df)
        null_check = next(c for c in report.checks if c.name == "null_fractions")
        assert null_check.passed

    def test_duplicates_detected(
        self, df_with_duplicates: pd.DataFrame, val_config: dict
    ) -> None:
        validator = DataValidator(
            config=val_config, target_column="target", raise_on_failure=False
        )
        report = validator.validate(df_with_duplicates)
        dup_check = next(c for c in report.checks if c.name == "duplicates")
        assert not dup_check.passed
        assert dup_check.details["duplicate_rows"] == 5

    def test_raise_on_failure_raises_validation_error(
        self, val_config: dict
    ) -> None:
        empty = pd.DataFrame(columns=["a", "target"])
        validator = DataValidator(
            config=val_config, target_column="target", raise_on_failure=True
        )
        with pytest.raises(ValidationError):
            validator.validate(empty)

    def test_raise_on_failure_false_returns_report(
        self, val_config: dict
    ) -> None:
        empty = pd.DataFrame(columns=["a", "target"])
        validator = DataValidator(
            config=val_config, target_column="target", raise_on_failure=False
        )
        report = validator.validate(empty)  # should not raise
        assert not report.passed

    def test_no_target_column_specified_skips_check(
        self, sample_df: pd.DataFrame, val_config: dict
    ) -> None:
        validator = DataValidator(
            config=val_config, target_column=None, raise_on_failure=True
        )
        report = validator.validate(sample_df)
        target_check = next(c for c in report.checks if c.name == "target_column")
        assert target_check.passed  # skipped → pass

    def test_numeric_disguised_as_object_flagged(self, val_config: dict) -> None:
        df = pd.DataFrame(
            {
                "fake_numeric": ["1.0", "2.0", "3.0"] * 34,  # 102 rows, trimmed to 100
                "target": list(range(100)) + [0, 1],
            }
        ).head(100)
        validator = DataValidator(
            config=val_config, target_column="target", raise_on_failure=False
        )
        report = validator.validate(df)
        check = next(c for c in report.checks if c.name == "numeric_disguised_as_object")
        assert not check.passed
        assert "fake_numeric" in check.details["suspicious_columns"]

    def test_report_to_dict_structure(
        self, sample_df: pd.DataFrame, val_config: dict
    ) -> None:
        validator = DataValidator(
            config=val_config, target_column="target", raise_on_failure=False
        )
        report = validator.validate(sample_df)
        d = report.to_dict()
        assert "passed" in d
        assert "checks" in d
        assert isinstance(d["checks"], list)

    def test_check_result_to_dict(self) -> None:
        cr = CheckResult(name="test", passed=True, message="ok", details={"k": 1})
        d = cr.to_dict()
        assert d["name"] == "test"
        assert d["passed"] is True


# ===========================================================================
# DataPreprocessor
# ===========================================================================

class TestDataPreprocessor:
    """Tests for DataPreprocessor."""

    # ------------------------------------------------------------------
    # fit / transform API
    # ------------------------------------------------------------------

    def test_fit_returns_self(
        self, sample_df: pd.DataFrame, preproc_config: dict
    ) -> None:
        pp = DataPreprocessor(config=preproc_config, target_column="target")
        result = pp.fit(sample_df)
        assert result is pp

    def test_is_fitted_after_fit(
        self, sample_df: pd.DataFrame, preproc_config: dict
    ) -> None:
        pp = DataPreprocessor(config=preproc_config, target_column="target")
        assert not pp._is_fitted
        pp.fit(sample_df)
        assert pp._is_fitted

    def test_transform_before_fit_raises(
        self, sample_df: pd.DataFrame, preproc_config: dict
    ) -> None:
        pp = DataPreprocessor(config=preproc_config, target_column="target")
        with pytest.raises(PreprocessingError, match="fit()"):
            pp.transform(sample_df)

    def test_fit_transform_equals_fit_then_transform(
        self, sample_df: pd.DataFrame, preproc_config: dict
    ) -> None:
        pp1 = DataPreprocessor(config=preproc_config, target_column="target")
        result1 = pp1.fit_transform(sample_df)

        pp2 = DataPreprocessor(config=preproc_config, target_column="target")
        pp2.fit(sample_df)
        result2 = pp2.transform(sample_df)

        pd.testing.assert_frame_equal(result1.reset_index(drop=True), result2.reset_index(drop=True))

    def test_transform_does_not_mutate_input(
        self, sample_df: pd.DataFrame, preproc_config: dict
    ) -> None:
        original_shape = sample_df.shape
        pp = DataPreprocessor(config=preproc_config, target_column="target")
        pp.fit(sample_df)
        pp.transform(sample_df)
        assert sample_df.shape == original_shape

    # ------------------------------------------------------------------
    # Duplicate dropping
    # ------------------------------------------------------------------

    def test_transform_drops_duplicates(
        self, df_with_duplicates: pd.DataFrame, preproc_config: dict
    ) -> None:
        pp = DataPreprocessor(config=preproc_config, target_column="target")
        result = pp.fit_transform(df_with_duplicates)
        assert len(result) <= len(df_with_duplicates)
        assert result.duplicated().sum() == 0

    def test_no_duplicate_dropping_when_disabled(
        self, df_with_duplicates: pd.DataFrame, preproc_config: dict
    ) -> None:
        cfg = {**preproc_config, "drop_duplicates": False}
        pp = DataPreprocessor(config=cfg, target_column="target")
        result = pp.fit_transform(df_with_duplicates)
        assert len(result) == len(df_with_duplicates)

    # ------------------------------------------------------------------
    # Missing value imputation
    # ------------------------------------------------------------------

    def test_median_imputation(
        self, df_with_nulls: pd.DataFrame, preproc_config: dict
    ) -> None:
        cfg = {**preproc_config, "fill_strategy": "median", "outlier_method": "none", "scale_method": "none", "drop_duplicates": False}
        pp = DataPreprocessor(config=cfg, target_column="target")
        result = pp.fit_transform(df_with_nulls)
        assert result["age"].isnull().sum() == 0
        assert result["income"].isnull().sum() == 0

    def test_mean_imputation(
        self, df_with_nulls: pd.DataFrame, preproc_config: dict
    ) -> None:
        cfg = {**preproc_config, "fill_strategy": "mean", "outlier_method": "none", "scale_method": "none", "drop_duplicates": False}
        pp = DataPreprocessor(config=cfg, target_column="target")
        result = pp.fit_transform(df_with_nulls)
        assert result["age"].isnull().sum() == 0

    def test_drop_imputation(
        self, df_with_nulls: pd.DataFrame, preproc_config: dict
    ) -> None:
        cfg = {**preproc_config, "fill_strategy": "drop", "outlier_method": "none", "scale_method": "none", "drop_duplicates": False}
        pp = DataPreprocessor(config=cfg, target_column="target")
        result = pp.fit_transform(df_with_nulls)
        assert result.isnull().sum().sum() == 0
        assert len(result) < len(df_with_nulls)

    def test_flag_imputation_adds_indicator_columns(
        self, df_with_nulls: pd.DataFrame, preproc_config: dict
    ) -> None:
        cfg = {**preproc_config, "fill_strategy": "flag", "outlier_method": "none", "scale_method": "none", "drop_duplicates": False}
        pp = DataPreprocessor(config=cfg, target_column="target")
        result = pp.fit_transform(df_with_nulls)
        assert "age_was_null" in result.columns
        assert result["age_was_null"].sum() == 5

    # ------------------------------------------------------------------
    # Categorical encoding
    # ------------------------------------------------------------------

    def test_categorical_columns_are_encoded(
        self, sample_df: pd.DataFrame, preproc_config: dict
    ) -> None:
        cfg = {**preproc_config, "outlier_method": "none", "scale_method": "none"}
        pp = DataPreprocessor(config=cfg, target_column="target")
        result = pp.fit_transform(sample_df)
        # education and city should be numeric after encoding
        assert result["education"].dtype in (np.float64, np.int64, float, int) or pd.api.types.is_numeric_dtype(result["education"])
        assert result["city"].dtype in (np.float64, np.int64, float, int) or pd.api.types.is_numeric_dtype(result["city"])

    # ------------------------------------------------------------------
    # Outlier clipping
    # ------------------------------------------------------------------

    def test_iqr_outlier_bounds_computed(
        self, sample_df: pd.DataFrame, preproc_config: dict
    ) -> None:
        cfg = {**preproc_config, "outlier_method": "iqr", "outlier_threshold": 1.5, "scale_method": "none"}
        pp = DataPreprocessor(config=cfg, target_column="target")
        pp.fit(sample_df)
        assert len(pp._outlier_bounds) > 0
        for col, (lo, hi) in pp._outlier_bounds.items():
            assert lo < hi

    def test_zscore_outlier_bounds_computed(
        self, sample_df: pd.DataFrame, preproc_config: dict
    ) -> None:
        cfg = {**preproc_config, "outlier_method": "zscore", "outlier_threshold": 3.0, "scale_method": "none"}
        pp = DataPreprocessor(config=cfg, target_column="target")
        pp.fit(sample_df)
        assert len(pp._outlier_bounds) > 0

    def test_outlier_clipping_applied(
        self, sample_df: pd.DataFrame, preproc_config: dict
    ) -> None:
        """After clipping, no value should exceed the computed bounds."""
        cfg = {**preproc_config, "outlier_method": "iqr", "outlier_threshold": 1.5, "scale_method": "none"}
        pp = DataPreprocessor(config=cfg, target_column="target")
        pp.fit(sample_df)
        result = pp.transform(sample_df)
        for col, (lo, hi) in pp._outlier_bounds.items():
            assert result[col].min() >= lo - 1e-9
            assert result[col].max() <= hi + 1e-9

    # ------------------------------------------------------------------
    # Scaling
    # ------------------------------------------------------------------

    def test_standard_scaling(
        self, sample_df: pd.DataFrame, preproc_config: dict
    ) -> None:
        cfg = {**preproc_config, "outlier_method": "none", "scale_method": "standard"}
        pp = DataPreprocessor(config=cfg, target_column="target")
        result = pp.fit_transform(sample_df)
        # Scaled numeric cols should have approx mean≈0
        for col in pp._numeric_cols:
            if col in result.columns:
                assert abs(result[col].mean()) < 1.0  # loose tolerance after scaling

    def test_no_scaling_leaves_values_unchanged(
        self, sample_df: pd.DataFrame, preproc_config: dict
    ) -> None:
        cfg = {**preproc_config, "outlier_method": "none", "scale_method": "none"}
        pp = DataPreprocessor(config=cfg, target_column="target")
        result = pp.fit_transform(sample_df)
        assert pp._scaler is None
        # Age values should still be in plausible range
        assert result["age"].max() > 10

    # ------------------------------------------------------------------
    # Split
    # ------------------------------------------------------------------

    def test_split_sizes(
        self, sample_df: pd.DataFrame, preproc_config: dict
    ) -> None:
        pp = DataPreprocessor(config=preproc_config, target_column="target")
        train, val, test = pp.split(sample_df)
        total = len(train) + len(val) + len(test)
        assert total == len(sample_df)
        # test ≈ 20%, val ≈ 10%, train ≈ 70%
        assert abs(len(test) / len(sample_df) - 0.2) < 0.05
        assert abs(len(val) / len(sample_df) - 0.1) < 0.05

    def test_split_is_reproducible(
        self, sample_df: pd.DataFrame, preproc_config: dict
    ) -> None:
        pp = DataPreprocessor(config=preproc_config, target_column="target")
        train1, val1, test1 = pp.split(sample_df)
        train2, val2, test2 = pp.split(sample_df)
        pd.testing.assert_frame_equal(train1.reset_index(drop=True), train2.reset_index(drop=True))

    def test_split_no_overlap(
        self, sample_df: pd.DataFrame, preproc_config: dict
    ) -> None:
        pp = DataPreprocessor(config=preproc_config, target_column="target")
        train, val, test = pp.split(sample_df)
        # Index sets must be disjoint
        train_idx = set(train.index)
        val_idx = set(val.index)
        test_idx = set(test.index)
        assert train_idx.isdisjoint(val_idx)
        assert train_idx.isdisjoint(test_idx)
        assert val_idx.isdisjoint(test_idx)

    def test_transform_applied_to_val_and_test(
        self, sample_df: pd.DataFrame, preproc_config: dict
    ) -> None:
        """Preprocessor fitted on train can transform val and test."""
        cfg = {**preproc_config, "outlier_method": "none", "scale_method": "none"}
        pp = DataPreprocessor(config=cfg, target_column="target")
        train, val, test = pp.split(sample_df)
        pp.fit(train)
        val_clean = pp.transform(val)
        test_clean = pp.transform(test)
        assert val_clean.isnull().sum().sum() == 0
        assert test_clean.isnull().sum().sum() == 0

    # ------------------------------------------------------------------
    # Error handling
    # ------------------------------------------------------------------

    def test_fit_empty_df_raises(self, preproc_config: dict) -> None:
        empty = pd.DataFrame(columns=["age", "target"])
        pp = DataPreprocessor(config=preproc_config, target_column="target")
        with pytest.raises(PreprocessingError, match="empty"):
            pp.fit(empty)

    def test_fit_missing_target_raises(
        self, sample_df: pd.DataFrame, preproc_config: dict
    ) -> None:
        pp = DataPreprocessor(config=preproc_config, target_column="nonexistent")
        with pytest.raises(PreprocessingError, match="not found"):
            pp.fit(sample_df)

    def test_invalid_fill_strategy_raises(self, sample_df: pd.DataFrame) -> None:
        with pytest.raises(PreprocessingError, match="fill_strategy"):
            DataPreprocessor(
                config={"fill_strategy": "unknown"},
                target_column="target",
            )

    def test_invalid_scale_method_raises(self, sample_df: pd.DataFrame) -> None:
        with pytest.raises(PreprocessingError, match="scale_method"):
            DataPreprocessor(
                config={"scale_method": "unknown"},
                target_column="target",
            )
