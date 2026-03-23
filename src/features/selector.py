"""
Feature selection — rank and prune the feature matrix.

Selection pipeline (applied in order during fit):
  1. Variance filter     — drop near-zero variance features (VarianceThreshold)
  2. Correlation filter  — greedy removal of one column in each highly correlated pair
  3. Importance ranking  — rank remaining features by mutual_info | rf_importance | none
  4. Top-N cut           — keep at most max_features

Follows sklearn's fit / transform / fit_transform interface.

Usage::

    sel = FeatureSelector(config=params["features"], target_column="label")
    train_sel = sel.fit_transform(train)
    val_sel   = sel.transform(val)
    test_sel  = sel.transform(test)
    print(sel.selected_features)
    print(sel.feature_importances)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import VarianceThreshold, mutual_info_classif, mutual_info_regression

from src.utils.logging import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class SelectionError(Exception):
    """Raised when feature selection fails."""


# ---------------------------------------------------------------------------
# FeatureSelector
# ---------------------------------------------------------------------------

SELECTION_METHODS = frozenset({"mutual_info", "rf_importance", "none"})


class FeatureSelector:
    """Select the most informative features from the engineered matrix.

    Args:
        config:        Features config dict from params.yaml.
                       Keys consumed: selection_method, max_features,
                       correlation_threshold, variance_threshold, random_state.
        target_column: Label column — excluded from selection, always retained.
    """

    def __init__(self, config: dict[str, Any], target_column: str) -> None:
        self.config = config
        self.target_column = target_column

        self._method: str = config.get("selection_method", "mutual_info")
        self._max_features: int = int(config.get("max_features", 50))
        self._corr_threshold: float = float(config.get("correlation_threshold", 0.9))
        self._var_threshold: float = float(config.get("variance_threshold", 0.01))
        self._random_state: int = int(config.get("random_state", 42))

        if self._method not in SELECTION_METHODS:
            raise SelectionError(
                f"Unknown selection_method {self._method!r}. "
                f"Choose from: {sorted(SELECTION_METHODS)}"
            )

        # Fitted state
        self._is_fitted = False
        self._selected: list[str] = []
        self._importances: dict[str, float] = {}

        # Removal tracking
        self._low_variance_removed: list[str] = []
        self._high_corr_removed: list[str] = []

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def fit(self, df: pd.DataFrame) -> "FeatureSelector":
        """Learn which features to keep from the training set.

        Raises:
            SelectionError: If target_column absent or < 2 feature columns.
        """
        if self.target_column not in df.columns:
            raise SelectionError(f"Target column '{self.target_column}' not found.")

        feature_cols = [c for c in df.columns if c != self.target_column]
        if len(feature_cols) < 1:
            raise SelectionError("DataFrame has no feature columns.")

        X = df[feature_cols].copy()
        y = df[self.target_column]

        # Only operate on numeric columns
        numeric_mask = X.dtypes.apply(lambda d: pd.api.types.is_numeric_dtype(d))
        X_num = X.loc[:, numeric_mask].fillna(0)
        non_numeric = X.columns[~numeric_mask].tolist()

        logger.info(
            "Starting feature selection",
            n_features=len(feature_cols),
            n_numeric=len(X_num.columns),
            method=self._method,
        )

        # Step 1 — Variance filter
        candidates, low_var_removed = self._apply_variance_filter(X_num)
        self._low_variance_removed = low_var_removed
        logger.debug(
            "Variance filter applied",
            removed=len(low_var_removed),
            remaining=len(candidates),
        )

        # Step 2 — Correlation filter
        candidates, high_corr_removed = self._apply_correlation_filter(
            X_num[candidates], y
        )
        self._high_corr_removed = high_corr_removed
        logger.debug(
            "Correlation filter applied",
            removed=len(high_corr_removed),
            remaining=len(candidates),
        )

        # Step 3 — Rank by importance
        importances = self._compute_importances(X_num[candidates], y)
        self._importances = importances

        # Step 4 — Top-N cut
        ranked = sorted(importances, key=lambda c: importances[c], reverse=True)
        top_numeric = ranked[: self._max_features]

        # Always include non-numeric features (pass-through)
        self._selected = top_numeric + non_numeric

        logger.info(
            "Feature selection complete",
            n_selected=len(self._selected),
            n_low_var_removed=len(low_var_removed),
            n_high_corr_removed=len(high_corr_removed),
            top_feature=ranked[0] if ranked else None,
        )
        self._is_fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a DataFrame with only selected features + target column.

        Raises:
            SelectionError: If fit() has not been called first.
        """
        if not self._is_fitted:
            raise SelectionError("Must call fit() before transform().")
        keep = [c for c in self._selected if c in df.columns]
        if self.target_column in df.columns:
            keep = [c for c in keep if c != self.target_column] + [self.target_column]
        return df[keep].copy()

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit on *df* then transform it. Use only on the training set."""
        return self.fit(df).transform(df)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def selected_features(self) -> list[str]:
        """Feature names selected during fit (excludes target column)."""
        if not self._is_fitted:
            raise SelectionError("Must call fit() first.")
        return [c for c in self._selected if c != self.target_column]

    @property
    def feature_importances(self) -> dict[str, float]:
        """Feature → importance score dict, sorted descending."""
        if not self._is_fitted:
            raise SelectionError("Must call fit() first.")
        return dict(
            sorted(self._importances.items(), key=lambda kv: kv[1], reverse=True)
        )

    @property
    def low_variance_removed(self) -> list[str]:
        return list(self._low_variance_removed)

    @property
    def high_corr_removed(self) -> list[str]:
        return list(self._high_corr_removed)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _apply_variance_filter(
        self, X: pd.DataFrame
    ) -> tuple[list[str], list[str]]:
        """Return (kept_cols, removed_cols) after variance threshold."""
        if X.empty or self._var_threshold <= 0:
            return list(X.columns), []
        sel = VarianceThreshold(threshold=self._var_threshold)
        sel.fit(X)
        mask = sel.get_support()
        kept = X.columns[mask].tolist()
        removed = X.columns[~mask].tolist()
        return kept, removed

    def _apply_correlation_filter(
        self, X: pd.DataFrame, y: pd.Series
    ) -> tuple[list[str], list[str]]:
        """Greedy removal of the lower-MI column from each correlated pair."""
        if len(X.columns) < 2:
            return list(X.columns), []

        corr = X.corr().abs()
        removed: set[str] = set()

        # Compute a simple proxy importance (variance) for tie-breaking
        proxy = X.var().to_dict()

        # Collect all pairs above threshold, sorted by |corr| descending
        pairs: list[tuple[str, str, float]] = []
        cols = X.columns.tolist()
        for i, c1 in enumerate(cols):
            for c2 in cols[i + 1:]:
                r = float(corr.loc[c1, c2])
                if r >= self._corr_threshold:
                    pairs.append((c1, c2, r))
        pairs.sort(key=lambda x: x[2], reverse=True)

        for c1, c2, _ in pairs:
            if c1 in removed or c2 in removed:
                continue
            # Drop the one with lower proxy importance
            drop = c2 if proxy.get(c1, 0) >= proxy.get(c2, 0) else c1
            removed.add(drop)
            logger.debug("Removed correlated feature", dropped=drop, kept=(c1 if drop == c2 else c2))

        kept = [c for c in cols if c not in removed]
        return kept, list(removed)

    def _is_classification(self, y: pd.Series) -> bool:
        return (
            y.dtype == object
            or y.dtype.name == "category"
            or y.dtype == bool
            or y.nunique() <= 20
        )

    def _compute_importances(
        self, X: pd.DataFrame, y: pd.Series
    ) -> dict[str, float]:
        """Return {feature: importance} for all candidates."""
        if X.empty or len(X.columns) == 0:
            return {}

        cols = list(X.columns)
        X_arr = X.values
        y_arr = y.values
        is_cls = self._is_classification(y)

        if self._method == "mutual_info":
            try:
                fn = mutual_info_classif if is_cls else mutual_info_regression
                scores = fn(X_arr, y_arr, random_state=self._random_state)
                return {col: float(score) for col, score in zip(cols, scores)}
            except Exception as exc:  # noqa: BLE001
                logger.warning("Mutual info failed, falling back to variance", error=str(exc))
                variances = X.var().to_dict()
                return {c: float(v) for c, v in variances.items()}

        elif self._method == "rf_importance":
            try:
                rf_cls = RandomForestClassifier if is_cls else RandomForestRegressor
                rf = rf_cls(
                    n_estimators=50,
                    max_depth=5,
                    random_state=self._random_state,
                    n_jobs=-1,
                )
                rf.fit(X_arr, y_arr)
                return {col: float(imp) for col, imp in zip(cols, rf.feature_importances_)}
            except Exception as exc:  # noqa: BLE001
                logger.warning("RF importance failed, falling back to variance", error=str(exc))
                variances = X.var().to_dict()
                return {c: float(v) for c, v in variances.items()}

        else:  # "none" — rank by variance
            variances = X.var().to_dict()
            return {c: float(v) for c, v in variances.items()}
