"""
Exploratory Data Analysis — statistical profiling and visualisation.

Usage::

    analyzer = EDAAnalyzer(
        config=params["features"],
        target_column="target",
        output_dir=Path("reports/eda"),
    )
    report = analyzer.analyze(df)
    print(report.summary())
    report_dict = report.to_dict()

Plots are saved as PNG files to *output_dir*. No interactive display is used
(``matplotlib`` Agg backend), so this is safe to run in headless environments.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")  # must precede pyplot import
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.utils.logging import get_logger

logger = get_logger(__name__)

REPORTS_EDA_DIR = Path("reports/eda")


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class ColumnProfile:
    """Statistical profile for a single column."""

    name: str
    dtype_detected: str          # continuous | categorical | datetime | text
    pandas_dtype: str
    n_unique: int
    null_count: int
    null_pct: float

    # Numeric fields (None for non-numeric columns)
    mean: float | None = None
    std: float | None = None
    min_val: float | None = None
    max_val: float | None = None
    median: float | None = None
    skewness: float | None = None
    kurtosis: float | None = None

    # Categorical fields
    top_values: dict[str, int] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if v is not None}


@dataclass
class EDAReport:
    """Aggregated results from an EDA run."""

    n_rows: int
    n_cols: int
    target_column: str | None
    correlation_threshold: float
    column_profiles: dict[str, ColumnProfile]
    correlation_matrix: pd.DataFrame | None
    high_correlation_pairs: list[tuple[str, str, float]]
    plot_paths: list[str] = field(default_factory=list)

    # ------------------------------------------------------------------
    # Convenience properties
    # ------------------------------------------------------------------

    @property
    def numeric_cols(self) -> list[str]:
        return [n for n, p in self.column_profiles.items() if p.dtype_detected == "continuous"]

    @property
    def categorical_cols(self) -> list[str]:
        return [n for n, p in self.column_profiles.items() if p.dtype_detected == "categorical"]

    @property
    def datetime_cols(self) -> list[str]:
        return [n for n, p in self.column_profiles.items() if p.dtype_detected == "datetime"]

    @property
    def text_cols(self) -> list[str]:
        return [n for n, p in self.column_profiles.items() if p.dtype_detected == "text"]

    # ------------------------------------------------------------------
    # Output
    # ------------------------------------------------------------------

    def summary(self) -> str:
        lines = [
            f"EDA Report — {self.n_rows} rows × {self.n_cols} cols",
            f"  Continuous : {len(self.numeric_cols)}",
            f"  Categorical: {len(self.categorical_cols)}",
            f"  Datetime   : {len(self.datetime_cols)}",
            f"  Text       : {len(self.text_cols)}",
            f"  High-corr pairs (|r| ≥ {self.correlation_threshold}): {len(self.high_correlation_pairs)}",
            f"  Plots saved: {len(self.plot_paths)}",
        ]
        if self.high_correlation_pairs:
            lines.append("  Top correlated pairs:")
            for c1, c2, r in self.high_correlation_pairs[:5]:
                lines.append(f"    {c1} ↔ {c2}  r={r:.3f}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_rows": self.n_rows,
            "n_cols": self.n_cols,
            "target_column": self.target_column,
            "n_continuous": len(self.numeric_cols),
            "n_categorical": len(self.categorical_cols),
            "n_datetime": len(self.datetime_cols),
            "n_text": len(self.text_cols),
            "n_high_corr_pairs": len(self.high_correlation_pairs),
            "high_correlation_pairs": [
                {"col1": c1, "col2": c2, "correlation": round(r, 4)}
                for c1, c2, r in self.high_correlation_pairs
            ],
            "plot_paths": self.plot_paths,
            "column_profiles": {
                name: prof.to_dict() for name, prof in self.column_profiles.items()
            },
        }


# ---------------------------------------------------------------------------
# EDAAnalyzer
# ---------------------------------------------------------------------------

class EDAAnalyzer:
    """Generate a full statistical profile and visualisations for a DataFrame.

    Args:
        config:       Features config dict from params.yaml. Reads
                      ``correlation_threshold`` (default 0.9).
        target_column: Label column — excluded from distributions, included
                       in target-analysis plots.
        output_dir:   Directory where PNG plots are saved.
    """

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        target_column: str | None = None,
        output_dir: Path = REPORTS_EDA_DIR,
    ) -> None:
        self.config: dict[str, Any] = config or {}
        self.target_column = target_column
        self.output_dir = Path(output_dir)
        self._corr_threshold = float(self.config.get("correlation_threshold", 0.9))

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def analyze(self, df: pd.DataFrame) -> EDAReport:
        """Run the full EDA pipeline and return an EDAReport.

        Steps:
            1. Profile every column (type, nulls, stats, top-values)
            2. Compute correlation matrix for continuous columns
            3. Flag highly correlated pairs
            4. Generate and save distribution plots
            5. Generate and save correlation heatmap
            6. Generate and save target-analysis plots (if target set)
        """
        logger.info("Starting EDA", rows=len(df), cols=len(df.columns))
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # 1. Column profiles
        profiles: dict[str, ColumnProfile] = {
            col: self._profile_column(df[col]) for col in df.columns
        }

        # 2 & 3. Correlation
        num_cols = [
            n for n, p in profiles.items()
            if p.dtype_detected == "continuous"
        ]
        if len(num_cols) >= 2:
            corr_matrix: pd.DataFrame | None = df[num_cols].corr()
            high_corr = self._find_high_correlations(corr_matrix)
        else:
            corr_matrix = None
            high_corr = []

        # 4–6. Plots
        plot_paths: list[str] = []
        plot_paths.extend(self._plot_numeric_distributions(df, profiles))
        plot_paths.extend(self._plot_categorical_distributions(df, profiles))
        if corr_matrix is not None:
            p = self._plot_correlation_heatmap(corr_matrix)
            if p:
                plot_paths.append(p)
        if self.target_column and self.target_column in df.columns:
            plot_paths.extend(self._plot_target_analysis(df, profiles))

        report = EDAReport(
            n_rows=len(df),
            n_cols=len(df.columns),
            target_column=self.target_column,
            correlation_threshold=self._corr_threshold,
            column_profiles=profiles,
            correlation_matrix=corr_matrix,
            high_correlation_pairs=high_corr,
            plot_paths=plot_paths,
        )

        logger.info(
            "EDA complete",
            continuous=len(report.numeric_cols),
            categorical=len(report.categorical_cols),
            high_corr_pairs=len(high_corr),
            plots=len(plot_paths),
        )
        return report

    # ------------------------------------------------------------------
    # Type detection
    # ------------------------------------------------------------------

    def _detect_dtype(self, series: pd.Series) -> str:
        """Classify a Series into continuous | categorical | datetime | text."""
        # Already a datetime
        if pd.api.types.is_datetime64_any_dtype(series):
            return "datetime"

        # Object: probe for datetime strings
        if series.dtype == object:
            non_null = series.dropna()
            if len(non_null) > 0:
                try:
                    parsed = pd.to_datetime(non_null.head(50), errors="coerce")
                    if parsed.notna().mean() > 0.8:
                        return "datetime"
                except Exception:  # noqa: BLE001
                    pass

                # Long strings → text
                avg_len = non_null.astype(str).str.len().mean()
                unique_rate = series.nunique() / max(len(non_null), 1)
                if avg_len > 50 or (unique_rate > 0.9 and len(non_null) > 100):
                    return "text"

            return "categorical"

        # Numeric
        if pd.api.types.is_numeric_dtype(series):
            if series.nunique() <= 20:
                return "categorical"
            return "continuous"

        return "categorical"

    # ------------------------------------------------------------------
    # Column profiling
    # ------------------------------------------------------------------

    def _profile_column(self, series: pd.Series) -> ColumnProfile:
        dtype_det = self._detect_dtype(series)
        null_count = int(series.isnull().sum())
        n = len(series)

        profile = ColumnProfile(
            name=str(series.name),
            dtype_detected=dtype_det,
            pandas_dtype=str(series.dtype),
            n_unique=int(series.nunique()),
            null_count=null_count,
            null_pct=round(null_count / max(n, 1), 6),
        )

        if dtype_det == "continuous":
            clean = series.dropna()
            if len(clean) > 0:
                profile.mean = round(float(clean.mean()), 6)
                profile.std = round(float(clean.std()), 6)
                profile.min_val = round(float(clean.min()), 6)
                profile.max_val = round(float(clean.max()), 6)
                profile.median = round(float(clean.median()), 6)
                profile.skewness = round(float(clean.skew()), 6)
                profile.kurtosis = round(float(clean.kurtosis()), 6)

        elif dtype_det == "categorical":
            vc = series.value_counts().head(10)
            profile.top_values = {str(k): int(v) for k, v in vc.items()}

        return profile

    # ------------------------------------------------------------------
    # Correlation
    # ------------------------------------------------------------------

    def _find_high_correlations(
        self, corr_matrix: pd.DataFrame
    ) -> list[tuple[str, str, float]]:
        """Return all pairs where |r| >= correlation_threshold, sorted descending."""
        pairs: list[tuple[str, str, float]] = []
        cols = corr_matrix.columns.tolist()
        for i, c1 in enumerate(cols):
            for c2 in cols[i + 1:]:
                r = float(corr_matrix.loc[c1, c2])
                if abs(r) >= self._corr_threshold:
                    pairs.append((c1, c2, round(r, 6)))
        return sorted(pairs, key=lambda x: abs(x[2]), reverse=True)

    # ------------------------------------------------------------------
    # Plotting helpers
    # ------------------------------------------------------------------

    def _plot_numeric_distributions(
        self, df: pd.DataFrame, profiles: dict[str, ColumnProfile]
    ) -> list[str]:
        cols = [
            n for n, p in profiles.items()
            if p.dtype_detected == "continuous" and n != self.target_column
        ][:20]
        if not cols:
            return []

        ncols = min(3, len(cols))
        nrows = (len(cols) + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4 * nrows))
        ax_flat = np.array(axes).flatten()

        for i, col in enumerate(cols):
            ax = ax_flat[i]
            data = df[col].dropna()
            ax.hist(data, bins=min(30, max(5, len(data) // 10)), alpha=0.75,
                    color="steelblue", edgecolor="white")
            skew = profiles[col].skewness
            ax.set_title(f"{col}\nskew={skew:.2f}" if skew is not None else col,
                         fontsize=9)
            ax.set_xlabel(col, fontsize=8)
            ax.set_ylabel("Count", fontsize=8)
            ax.tick_params(labelsize=7)

        for j in range(len(cols), len(ax_flat)):
            ax_flat[j].set_visible(False)

        fig.suptitle("Numeric Feature Distributions", fontsize=13, y=1.01)
        plt.tight_layout()
        path = self.output_dir / "distribution_numeric.png"
        fig.savefig(path, dpi=100, bbox_inches="tight")
        plt.close(fig)
        logger.debug("Saved numeric distribution plot", path=str(path))
        return [str(path)]

    def _plot_categorical_distributions(
        self, df: pd.DataFrame, profiles: dict[str, ColumnProfile]
    ) -> list[str]:
        cols = [
            n for n, p in profiles.items()
            if p.dtype_detected == "categorical" and n != self.target_column
        ][:12]
        if not cols:
            return []

        ncols = min(3, len(cols))
        nrows = (len(cols) + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4 * nrows))
        ax_flat = np.array(axes).flatten()

        for i, col in enumerate(cols):
            ax = ax_flat[i]
            vc = df[col].value_counts().head(10)
            ax.bar(range(len(vc)), vc.values, color="coral", edgecolor="white")
            ax.set_xticks(range(len(vc)))
            ax.set_xticklabels(
                [str(v)[:12] for v in vc.index], rotation=45, ha="right", fontsize=7
            )
            ax.set_title(col, fontsize=9)
            ax.set_ylabel("Count", fontsize=8)

        for j in range(len(cols), len(ax_flat)):
            ax_flat[j].set_visible(False)

        fig.suptitle("Categorical Feature Distributions", fontsize=13, y=1.01)
        plt.tight_layout()
        path = self.output_dir / "distribution_categorical.png"
        fig.savefig(path, dpi=100, bbox_inches="tight")
        plt.close(fig)
        logger.debug("Saved categorical distribution plot", path=str(path))
        return [str(path)]

    def _plot_correlation_heatmap(self, corr_matrix: pd.DataFrame) -> str | None:
        n = len(corr_matrix)
        if n < 2:
            return None

        size = max(8, min(int(n * 0.7), 22))
        fig, ax = plt.subplots(figsize=(size, int(size * 0.85)))
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        sns.heatmap(
            corr_matrix,
            mask=mask,
            annot=n <= 15,
            fmt=".2f",
            cmap="coolwarm",
            center=0,
            vmin=-1,
            vmax=1,
            ax=ax,
            square=True,
            linewidths=0.3,
            annot_kws={"size": 7},
        )
        ax.set_title("Feature Correlation Matrix", fontsize=13)
        plt.tight_layout()
        path = self.output_dir / "correlation_heatmap.png"
        fig.savefig(path, dpi=100, bbox_inches="tight")
        plt.close(fig)
        logger.debug("Saved correlation heatmap", path=str(path))
        return str(path)

    def _plot_target_analysis(
        self, df: pd.DataFrame, profiles: dict[str, ColumnProfile]
    ) -> list[str]:
        assert self.target_column is not None
        target = df[self.target_column].dropna()
        profile = profiles.get(self.target_column)
        paths: list[str] = []

        fig, ax = plt.subplots(figsize=(8, 4))
        if profile and profile.dtype_detected in ("categorical",) or target.nunique() <= 20:
            vc = target.value_counts()
            ax.bar(range(len(vc)), vc.values, color="mediumseagreen", edgecolor="white")
            ax.set_xticks(range(len(vc)))
            ax.set_xticklabels([str(v) for v in vc.index], rotation=45, ha="right")
        else:
            ax.hist(target, bins=30, color="mediumseagreen", alpha=0.8, edgecolor="white")
        ax.set_title(f"Target Distribution: {self.target_column}", fontsize=12)
        ax.set_ylabel("Count")
        plt.tight_layout()
        path = self.output_dir / "target_distribution.png"
        fig.savefig(path, dpi=100, bbox_inches="tight")
        plt.close(fig)
        paths.append(str(path))

        # Box plots of numeric features vs target (classification only)
        if target.nunique() <= 10:
            num_cols = [
                n for n, p in profiles.items()
                if p.dtype_detected == "continuous" and n != self.target_column
            ][:9]
            if num_cols:
                ncols = min(3, len(num_cols))
                nrows = (len(num_cols) + ncols - 1) // ncols
                fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4 * nrows))
                ax_flat = np.array(axes).flatten()
                for i, col in enumerate(num_cols):
                    groups = [
                        df.loc[df[self.target_column] == cls, col].dropna()
                        for cls in sorted(target.unique())
                    ]
                    ax_flat[i].boxplot(groups, labels=[str(c) for c in sorted(target.unique())])
                    ax_flat[i].set_title(col, fontsize=9)
                    ax_flat[i].tick_params(labelsize=7)
                for j in range(len(num_cols), len(ax_flat)):
                    ax_flat[j].set_visible(False)
                fig.suptitle("Features vs Target (Box Plots)", fontsize=13, y=1.01)
                plt.tight_layout()
                path2 = self.output_dir / "feature_vs_target_boxplots.png"
                fig.savefig(path2, dpi=100, bbox_inches="tight")
                plt.close(fig)
                paths.append(str(path2))

        logger.debug("Saved target analysis plots", n_plots=len(paths))
        return paths
