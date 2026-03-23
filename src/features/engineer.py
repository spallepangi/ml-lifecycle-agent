"""
Feature engineering — construct new features from preprocessed data.

Transformation pipeline (applied in order):
  1. Datetime decomposition — year, month, day, dayofweek, hour, is_weekend
  2. Log1p transform       — applied to skewed continuous cols (|skew| > threshold)
  3. Interaction terms     — pairwise products of numeric cols (when degree == 1)
  4. Polynomial features   — sklearn PolynomialFeatures (when degree > 1)

Follows sklearn's fit / transform / fit_transform interface so train statistics
are never leaked into val/test sets.

Usage::

    eng = FeatureEngineer(config=params["features"], target_column="label")
    train_eng = eng.fit_transform(train)
    val_eng   = eng.transform(val)
    test_eng  = eng.transform(test)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import PolynomialFeatures

from src.utils.logging import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class EngineeringError(Exception):
    """Raised when feature engineering encounters an unrecoverable problem."""


# ---------------------------------------------------------------------------
# FeatureEngineer
# ---------------------------------------------------------------------------

class FeatureEngineer:
    """Build a richer feature matrix from preprocessed data.

    Args:
        config:        Features config dict from params.yaml.
                       Keys consumed: polynomial_degree, interaction_terms,
                       skew_threshold, max_interaction_cols.
        target_column: Label column — never transformed or dropped.
    """

    def __init__(self, config: dict[str, Any], target_column: str) -> None:
        self.config = config
        self.target_column = target_column

        self._degree: int = int(config.get("polynomial_degree", 1))
        self._interaction_terms: bool = bool(config.get("interaction_terms", False))
        self._skew_threshold: float = float(config.get("skew_threshold", 1.0))
        self._max_inter_cols: int = int(config.get("max_interaction_cols", 10))

        # --- Fitted state ---
        self._is_fitted = False
        self._numeric_cols: list[str] = []          # continuous cols after all other detection
        self._datetime_cols: list[str] = []          # cols to decompose
        self._datetime_is_str: dict[str, bool] = {}  # True if originally object dtype
        self._log_cols: list[str] = []               # cols to log1p-transform
        self._log_shifts: dict[str, float] = {}      # shift per log col so min → 0+ε
        self._interaction_pairs: list[tuple[str, str]] = []
        self._poly: PolynomialFeatures | None = None
        self._poly_input_cols: list[str] = []

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def fit(self, df: pd.DataFrame) -> "FeatureEngineer":
        """Learn all transformation parameters from the training set.

        Raises:
            EngineeringError: If target_column is absent from the DataFrame.
        """
        if self.target_column not in df.columns:
            raise EngineeringError(
                f"Target column '{self.target_column}' not found."
            )

        feature_cols = [c for c in df.columns if c != self.target_column]

        # 1. Detect datetime columns
        self._datetime_cols = []
        self._datetime_is_str = {}
        for col in feature_cols:
            if pd.api.types.is_datetime64_any_dtype(df[col]):
                self._datetime_cols.append(col)
                self._datetime_is_str[col] = False
            elif df[col].dtype == object:
                # Probe first 50 non-null values
                sample = df[col].dropna().head(50)
                if len(sample) > 0:
                    try:
                        parsed = pd.to_datetime(sample, errors="coerce")
                        if parsed.notna().mean() > 0.8:
                            self._datetime_cols.append(col)
                            self._datetime_is_str[col] = True
                    except Exception:  # noqa: BLE001
                        pass

        non_datetime_feats = [c for c in feature_cols if c not in self._datetime_cols]

        # 2. Identify continuous numeric columns
        self._numeric_cols = (
            df[non_datetime_feats].select_dtypes(include="number").columns.tolist()
        )

        # 3. Detect skewed columns (fit-time skewness, positive values only)
        self._log_cols = []
        self._log_shifts = {}
        for col in self._numeric_cols:
            clean = df[col].dropna()
            if len(clean) == 0:
                continue
            skewness = float(clean.skew())
            if abs(skewness) > self._skew_threshold:
                min_val = float(clean.min())
                # Shift so that all values ≥ 0 before log1p
                shift = max(0.0, -min_val + 1e-6)
                self._log_cols.append(col)
                self._log_shifts[col] = shift

        logger.debug(
            "Skewed columns detected for log transform",
            n=len(self._log_cols),
            threshold=self._skew_threshold,
            cols=self._log_cols,
        )

        # 4a. Interaction pairs (degree == 1 only)
        if self._interaction_terms and self._degree == 1:
            inter_cols = self._numeric_cols[: self._max_inter_cols]
            self._interaction_pairs = [
                (inter_cols[i], inter_cols[j])
                for i in range(len(inter_cols))
                for j in range(i + 1, len(inter_cols))
            ]
            logger.debug(
                "Interaction pairs planned",
                n_pairs=len(self._interaction_pairs),
                n_cols=len(inter_cols),
            )

        # 4b. Polynomial features (degree > 1)
        if self._degree > 1 and self._numeric_cols:
            self._poly_input_cols = list(self._numeric_cols)
            self._poly = PolynomialFeatures(
                degree=self._degree,
                interaction_only=False,
                include_bias=False,
            )
            self._poly.fit(df[self._poly_input_cols].fillna(0))
            logger.debug(
                "PolynomialFeatures fitted",
                degree=self._degree,
                input_cols=len(self._poly_input_cols),
                output_cols=len(self._poly.get_feature_names_out(self._poly_input_cols)),
            )

        self._is_fitted = True
        logger.info(
            "FeatureEngineer fitted",
            datetime_cols=len(self._datetime_cols),
            log_cols=len(self._log_cols),
            interaction_pairs=len(self._interaction_pairs),
            poly_degree=self._degree if self._degree > 1 else None,
        )
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply all fitted transformations to *df*.

        Returns a new DataFrame (input is never mutated).

        Raises:
            EngineeringError: If fit() has not been called first.
        """
        if not self._is_fitted:
            raise EngineeringError("Must call fit() before transform().")

        result = df.copy()

        # Step 1 — Datetime decomposition
        if self._datetime_cols:
            result = self._apply_datetime_decomposition(result)

        # Step 2 — Log1p transform for skewed features
        if self._log_cols:
            result = self._apply_log_transform(result)

        # Step 3a — Interaction terms
        if self._interaction_pairs:
            result = self._apply_interaction_terms(result)

        # Step 3b — Polynomial features
        elif self._poly is not None and self._poly_input_cols:
            result = self._apply_polynomial_features(result)

        n_new = len(result.columns) - len(df.columns)
        logger.debug(
            "FeatureEngineer transform complete",
            input_cols=len(df.columns),
            output_cols=len(result.columns),
            new_features=n_new,
        )
        return result

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit on *df* then transform it. Use only on the training set."""
        return self.fit(df).transform(df)

    @property
    def feature_names_out(self) -> list[str]:
        """Column names that will be present after transform (excluding target)."""
        if not self._is_fitted:
            raise EngineeringError("Must call fit() first.")
        # This is a rough estimate — exact names depend on transform()
        names = [c for c in self._numeric_cols if c not in self._log_cols]
        names += [f"log1p_{c}" for c in self._log_cols]
        if self._poly is not None:
            names = list(self._poly.get_feature_names_out(self._poly_input_cols))
        return names

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _apply_datetime_decomposition(self, df: pd.DataFrame) -> pd.DataFrame:
        for col in self._datetime_cols:
            if col not in df.columns:
                continue
            try:
                if self._datetime_is_str.get(col, False):
                    dt = pd.to_datetime(df[col], errors="coerce")
                else:
                    dt = df[col]

                prefix = col
                df[f"{prefix}_year"] = dt.dt.year.astype("float32")
                df[f"{prefix}_month"] = dt.dt.month.astype("float32")
                df[f"{prefix}_day"] = dt.dt.day.astype("float32")
                df[f"{prefix}_dayofweek"] = dt.dt.dayofweek.astype("float32")
                df[f"{prefix}_is_weekend"] = (
                    dt.dt.dayofweek >= 5
                ).astype("float32")
                # Hour only if non-midnight variance exists
                if hasattr(dt.dt, "hour") and dt.dt.hour.nunique() > 1:
                    df[f"{prefix}_hour"] = dt.dt.hour.astype("float32")
                df = df.drop(columns=[col])
                logger.debug("Datetime column decomposed", col=col)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Datetime decomposition failed", col=col, error=str(exc))
        return df

    def _apply_log_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        for col in self._log_cols:
            if col not in df.columns:
                continue
            shift = self._log_shifts.get(col, 0.0)
            new_col = f"log1p_{col}"
            df[new_col] = np.log1p(df[col].clip(lower=-shift) + shift)
            df = df.drop(columns=[col])
            logger.debug("Log1p transform applied", col=col, shift=shift, new_col=new_col)
        return df

    def _apply_interaction_terms(self, df: pd.DataFrame) -> pd.DataFrame:
        eps = 1e-9
        created = 0
        for c1, c2 in self._interaction_pairs:
            if c1 not in df.columns or c2 not in df.columns:
                continue
            df[f"{c1}_x_{c2}"] = df[c1] * df[c2]
            created += 1
        logger.debug("Interaction terms created", n=created)
        return df

    def _apply_polynomial_features(self, df: pd.DataFrame) -> pd.DataFrame:
        assert self._poly is not None
        present = [c for c in self._poly_input_cols if c in df.columns]
        if not present:
            return df

        X = df[self._poly_input_cols].fillna(0).values
        poly_out = self._poly.transform(X)
        raw_names = self._poly.get_feature_names_out(self._poly_input_cols)
        # Replace spaces with _x_ for cleaner column names
        clean_names = [n.replace(" ", "_x_").replace("^", "_pow") for n in raw_names]

        poly_df = pd.DataFrame(poly_out, columns=clean_names, index=df.index)

        # Drop original numeric cols (they're included in poly_df as degree-1 terms)
        df = df.drop(columns=[c for c in self._poly_input_cols if c in df.columns])
        df = pd.concat([df, poly_df], axis=1)
        logger.debug(
            "Polynomial features applied",
            input_cols=len(self._poly_input_cols),
            output_cols=len(clean_names),
        )
        return df
