"""
Data preprocessing — cleaning, encoding, scaling, and splitting.

All parameters are driven by the ``preprocessing`` block in params.yaml.
The class follows a sklearn-style fit / transform / fit_transform API so
that the same fitted object can be used to transform train, val, and test
sets consistently.

Transformation order (fit+transform):
  1. Drop duplicate rows (optional, configured via drop_duplicates)
  2. Impute missing values (mean | median | mode | drop | flag)
  3. Encode categorical columns (OrdinalEncoder — works with all model types)
  4. Detect and clip outliers (IQR | zscore | none)
  5. Scale numerical features (standard | minmax | robust | none)

Usage::

    pp = DataPreprocessor(config=params["preprocessing"], target_column="label")
    train, val, test = pp.split(df)
    train_clean = pp.fit_transform(train)
    val_clean   = pp.transform(val)
    test_clean  = pp.transform(test)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import (
    MinMaxScaler,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
)

from src.utils.logging import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class PreprocessingError(Exception):
    """Raised when preprocessing encounters an unrecoverable problem."""


# ---------------------------------------------------------------------------
# DataPreprocessor
# ---------------------------------------------------------------------------

FILL_STRATEGIES = frozenset({"mean", "median", "mode", "drop", "flag"})
OUTLIER_METHODS = frozenset({"iqr", "zscore", "none"})
SCALE_METHODS = frozenset({"standard", "minmax", "robust", "none"})


class DataPreprocessor:
    """Fit and apply a configurable preprocessing pipeline.

    Args:
        config:        Preprocessing config dict from params.yaml.
                       Expected keys: drop_duplicates, fill_strategy,
                       outlier_method, outlier_threshold, scale_method,
                       test_size, val_size, random_state.
        target_column: Label column excluded from all transformations.
    """

    def __init__(self, config: dict[str, Any], target_column: str) -> None:
        self.config = config
        self.target_column = target_column

        # Fitted state — populated by fit()
        self._is_fitted = False
        self._numeric_cols: list[str] = []
        self._cat_cols: list[str] = []
        self._indicator_cols: list[str] = []   # added by "flag" strategy

        self._imputer_num: SimpleImputer | None = None
        self._imputer_cat: SimpleImputer | None = None
        self._encoder: OrdinalEncoder | None = None
        self._scaler: StandardScaler | MinMaxScaler | RobustScaler | None = None
        self._outlier_bounds: dict[str, tuple[float, float]] = {}

        # Validate config values
        fill = self.config.get("fill_strategy", "median")
        if fill not in FILL_STRATEGIES:
            raise PreprocessingError(
                f"Unknown fill_strategy {fill!r}. Choose from: {sorted(FILL_STRATEGIES)}"
            )
        outlier = self.config.get("outlier_method", "none")
        if outlier not in OUTLIER_METHODS:
            raise PreprocessingError(
                f"Unknown outlier_method {outlier!r}. Choose from: {sorted(OUTLIER_METHODS)}"
            )
        scale = self.config.get("scale_method", "none")
        if scale not in SCALE_METHODS:
            raise PreprocessingError(
                f"Unknown scale_method {scale!r}. Choose from: {sorted(SCALE_METHODS)}"
            )

    # ------------------------------------------------------------------
    # Public — sklearn-style API
    # ------------------------------------------------------------------

    def fit(self, df: pd.DataFrame) -> "DataPreprocessor":
        """Fit all transformers on *df* (should be the training set only).

        Raises:
            PreprocessingError: If the DataFrame is empty or target column absent.
        """
        if df.empty:
            raise PreprocessingError("Cannot fit on an empty DataFrame.")
        if self.target_column not in df.columns:
            raise PreprocessingError(
                f"Target column '{self.target_column}' not found in DataFrame."
            )

        feature_cols = [c for c in df.columns if c != self.target_column]
        self._numeric_cols = (
            df[feature_cols].select_dtypes(include="number").columns.tolist()
        )
        self._cat_cols = (
            df[feature_cols]
            .select_dtypes(include=["object", "category"])
            .columns.tolist()
        )

        logger.debug(
            "Fitting preprocessor",
            numeric_cols=len(self._numeric_cols),
            cat_cols=len(self._cat_cols),
            fill_strategy=self.config.get("fill_strategy"),
            outlier_method=self.config.get("outlier_method"),
            scale_method=self.config.get("scale_method"),
        )

        # Work with a temporary clean copy so statistics are computed on good data
        fill_strategy = self.config.get("fill_strategy", "median")
        if fill_strategy == "drop":
            df_fit = df.dropna()
            if df_fit.empty:
                raise PreprocessingError("DataFrame is empty after dropping NaN rows.")
        else:
            df_fit = df.copy()

        # --- Numeric imputer ---
        if self._numeric_cols:
            num_strategy = _fill_to_imputer_strategy(fill_strategy)
            self._imputer_num = SimpleImputer(strategy=num_strategy)
            self._imputer_num.fit(df_fit[self._numeric_cols])

        # --- Categorical imputer ---
        if self._cat_cols:
            self._imputer_cat = SimpleImputer(strategy="most_frequent")
            self._imputer_cat.fit(df_fit[self._cat_cols])

            # Fit encoder on imputed categoricals
            cat_imputed = pd.DataFrame(
                self._imputer_cat.transform(df_fit[self._cat_cols]),
                columns=self._cat_cols,
            )
            self._encoder = OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1,
            )
            self._encoder.fit(cat_imputed)

        # --- Outlier bounds ---
        outlier_method = self.config.get("outlier_method", "none")
        threshold = float(self.config.get("outlier_threshold", 1.5))
        if outlier_method != "none" and self._numeric_cols:
            # Compute bounds on imputed numeric data
            if self._imputer_num is not None:
                num_clean = pd.DataFrame(
                    self._imputer_num.transform(df_fit[self._numeric_cols]),
                    columns=self._numeric_cols,
                )
            else:
                num_clean = df_fit[self._numeric_cols]

            for col in self._numeric_cols:
                series = num_clean[col].dropna()
                if outlier_method == "iqr":
                    q1, q3 = series.quantile(0.25), series.quantile(0.75)
                    iqr = q3 - q1
                    self._outlier_bounds[col] = (
                        float(q1 - threshold * iqr),
                        float(q3 + threshold * iqr),
                    )
                elif outlier_method == "zscore":
                    mean, std = float(series.mean()), float(series.std())
                    self._outlier_bounds[col] = (
                        mean - threshold * std,
                        mean + threshold * std,
                    )

            logger.debug(
                "Outlier bounds computed",
                method=outlier_method,
                threshold=threshold,
                n_cols=len(self._outlier_bounds),
            )

        # --- Scaler ---
        scale_method = self.config.get("scale_method", "none")
        if scale_method != "none" and self._numeric_cols:
            scalers: dict[str, Any] = {
                "standard": StandardScaler(),
                "minmax": MinMaxScaler(),
                "robust": RobustScaler(),
            }
            self._scaler = scalers[scale_method]
            # Fit on imputed (and possibly outlier-clipped) data
            num_for_scale = (
                pd.DataFrame(
                    self._imputer_num.transform(df_fit[self._numeric_cols]),
                    columns=self._numeric_cols,
                )
                if self._imputer_num is not None
                else df_fit[self._numeric_cols].copy()
            )
            if self._outlier_bounds:
                for col, (lo, hi) in self._outlier_bounds.items():
                    if col in num_for_scale.columns:
                        num_for_scale[col] = num_for_scale[col].clip(lo, hi)
            self._scaler.fit(num_for_scale)

        self._is_fitted = True
        logger.info(
            "Preprocessor fitted",
            numeric_cols=self._numeric_cols,
            cat_cols=self._cat_cols,
        )
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply fitted transformations to *df*.

        Returns a new DataFrame (original is never mutated).

        Raises:
            PreprocessingError: If fit() has not been called first.
        """
        if not self._is_fitted:
            raise PreprocessingError("Must call fit() before transform().")

        result = df.copy()

        # 1. Drop duplicates
        if self.config.get("drop_duplicates", True):
            before = len(result)
            result = result.drop_duplicates()
            dropped = before - len(result)
            if dropped > 0:
                logger.debug("Dropped duplicate rows", count=dropped)

        # 2. Handle missing values
        fill_strategy = self.config.get("fill_strategy", "median")
        result = self._apply_imputation(result, fill_strategy)

        # 3. Encode categoricals
        if self._cat_cols and self._encoder is not None:
            present_cats = [c for c in self._cat_cols if c in result.columns]
            if present_cats:
                encoded = self._encoder.transform(result[present_cats])
                result[present_cats] = encoded.astype(float)
                logger.debug("Encoded categorical columns", cols=present_cats)

        # 4. Clip outliers
        if self._outlier_bounds:
            outlier_counts: dict[str, int] = {}
            for col, (lo, hi) in self._outlier_bounds.items():
                if col not in result.columns:
                    continue
                n_out = int(((result[col] < lo) | (result[col] > hi)).sum())
                if n_out:
                    outlier_counts[col] = n_out
                result[col] = result[col].clip(lo, hi)
            if outlier_counts:
                logger.debug("Clipped outliers", columns=outlier_counts)

        # 5. Scale numerics
        if self._scaler is not None and self._numeric_cols:
            present_nums = [c for c in self._numeric_cols if c in result.columns]
            if present_nums:
                result[present_nums] = self._scaler.transform(result[present_nums])
                logger.debug("Scaled numeric columns", method=self.config.get("scale_method"))

        return result

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit on *df* then transform it. Equivalent to fit(df).transform(df)."""
        return self.fit(df).transform(df)

    def split(
        self, df: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Split *df* into stratified train / val / test sets.

        Returns:
            (train_df, val_df, test_df)
        """
        test_size: float = self.config.get("test_size", 0.2)
        val_size: float = self.config.get("val_size", 0.1)
        random_state: int = self.config.get("random_state", 42)

        stratify: pd.Series | None = None
        if self.target_column in df.columns:
            target = df[self.target_column]
            n_unique = target.nunique()
            if target.dtype == "object" or target.dtype.name == "category" or n_unique <= 20:
                # Only stratify if every class has at least 2 members
                min_class_count = target.value_counts().min()
                if min_class_count >= 2:
                    stratify = target

        train_val, test = train_test_split(
            df,
            test_size=test_size,
            random_state=random_state,
            stratify=stratify,
        )

        # Adjust val_size to be relative to train+val portion
        val_size_adj = val_size / (1.0 - test_size)
        stratify_tv: pd.Series | None = None
        if stratify is not None and self.target_column in train_val.columns:
            tv_target = train_val[self.target_column]
            if tv_target.value_counts().min() >= 2:
                stratify_tv = tv_target

        train, val = train_test_split(
            train_val,
            test_size=val_size_adj,
            random_state=random_state,
            stratify=stratify_tv,
        )

        logger.info(
            "Data split complete",
            train=len(train),
            val=len(val),
            test=len(test),
            stratified=stratify is not None,
        )
        return train, val, test

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _apply_imputation(self, df: pd.DataFrame, strategy: str) -> pd.DataFrame:
        """Apply the configured missing-value strategy."""
        if strategy == "drop":
            before = len(df)
            df = df.dropna()
            logger.debug("Dropped rows with nulls", count=before - len(df))
            return df

        if strategy == "flag":
            # Add binary indicator columns for each column that had nulls during fit
            for col in self._numeric_cols + self._cat_cols:
                if col in df.columns and df[col].isnull().any():
                    df[f"{col}_was_null"] = df[col].isnull().astype(int)

        # Impute numeric
        if self._imputer_num is not None and self._numeric_cols:
            present = [c for c in self._numeric_cols if c in df.columns]
            if present:
                df[present] = self._imputer_num.transform(df[present])

        # Impute categorical
        if self._imputer_cat is not None and self._cat_cols:
            present = [c for c in self._cat_cols if c in df.columns]
            if present:
                df[present] = self._imputer_cat.transform(df[present])

        return df


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _fill_to_imputer_strategy(fill_strategy: str) -> str:
    """Map our fill_strategy names to sklearn SimpleImputer strategy strings."""
    mapping = {
        "mean": "mean",
        "median": "median",
        "mode": "most_frequent",
        "flag": "median",  # flag adds indicators then imputes with median
        "drop": "median",  # drop is handled separately; this is never used
    }
    return mapping.get(fill_strategy, "median")
