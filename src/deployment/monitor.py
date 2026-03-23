"""
Drift monitor — detect feature and data-quality drift using Evidently.

Uses the Evidently legacy API (evidently.legacy) which provides the full
DataDriftPreset + DataQualityPreset + ColumnDriftMetric interface.

The ``check()`` method returns a structured ``DriftReport`` and logs a
WARNING when the share of drifted features exceeds the configured threshold.

Usage::

    monitor = DriftMonitor(
        reference_data=train_df,
        config=params.get("monitoring", {}),
        output_dir=Path("reports/monitoring"),
    )
    report = monitor.check(current_data=serving_df)
    print(report.summary())
    html_path = monitor.generate_html_report(serving_df, "baseline")
"""

from __future__ import annotations

import datetime
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from src.utils.logging import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class DriftReport:
    """Structured summary of a single drift check run."""

    timestamp: str
    n_reference_samples: int
    n_current_samples: int
    n_features: int
    n_drifted_features: int
    share_drifted_features: float
    dataset_drift_detected: bool
    feature_drift_scores: dict[str, float]          # feature → raw drift score
    feature_drift_detected: dict[str, bool]          # feature → drifted?
    drifted_features: list[str]
    drift_threshold: float
    alert_triggered: bool
    html_report_path: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> str:
        lines = [
            f"Drift Report [{self.timestamp}]",
            f"  Reference samples : {self.n_reference_samples}",
            f"  Current samples   : {self.n_current_samples}",
            f"  Features checked  : {self.n_features}",
            f"  Drifted features  : {self.n_drifted_features} "
            f"({self.share_drifted_features:.1%})",
            f"  Dataset drift     : {'YES' if self.dataset_drift_detected else 'no'}",
            f"  Alert threshold   : {self.drift_threshold:.1%}",
            f"  Alert triggered   : {'*** YES ***' if self.alert_triggered else 'no'}",
        ]
        if self.drifted_features:
            lines.append(f"  Drifted cols      : {', '.join(self.drifted_features[:10])}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# DriftMonitor
# ---------------------------------------------------------------------------

class DriftMonitor:
    """Compare current serving data against a reference training distribution.

    Args:
        reference_data:  Training-set DataFrame (features only, no target).
        config:          Monitoring config dict from params.yaml.
                         Keys consumed: ``drift_threshold`` (default 0.1).
        output_dir:      Directory for HTML reports (reports/monitoring/).
    """

    def __init__(
        self,
        reference_data: pd.DataFrame,
        config: dict[str, Any] | None = None,
        output_dir: Path = Path("reports/monitoring"),
    ) -> None:
        self._reference = reference_data.copy()
        self._config = config or {}
        self._threshold: float = float(self._config.get("drift_threshold", 0.1))
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Select only numeric columns for drift analysis
        self._columns = self._reference.select_dtypes(include="number").columns.tolist()

        logger.info(
            "DriftMonitor initialised",
            n_reference=len(self._reference),
            n_numeric_cols=len(self._columns),
            threshold=self._threshold,
        )

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def check(self, current_data: pd.DataFrame) -> DriftReport:
        """Run drift checks and return a DriftReport.

        Logs a WARNING if the share of drifted features exceeds the threshold.

        Args:
            current_data: DataFrame of current serving data (same schema as reference).

        Returns:
            DriftReport with per-feature drift scores and summary statistics.
        """
        from evidently.legacy.report import Report
        from evidently.legacy.metric_preset import DataDriftPreset, DataQualityPreset
        from evidently.legacy.metrics import ColumnDriftMetric

        current = current_data.copy()
        # Align columns to reference numerics only
        shared_cols = [c for c in self._columns if c in current.columns]
        ref_sub = self._reference[shared_cols]
        cur_sub = current[shared_cols]

        # Build per-column drift metrics in addition to dataset-level preset
        col_metrics = [ColumnDriftMetric(col) for col in shared_cols]

        report = Report(metrics=[
            DataDriftPreset(),
            DataQualityPreset(),
            *col_metrics,
        ])
        report.run(reference_data=ref_sub, current_data=cur_sub)
        result_dict = report.as_dict()

        # ---- Parse results ----
        dataset_result = self._extract_dataset_drift(result_dict)
        feature_scores, feature_detected = self._extract_column_drifts(result_dict, shared_cols)

        n_drifted = sum(feature_detected.values())
        share_drifted = n_drifted / max(len(shared_cols), 1)
        drifted_list = [c for c, d in feature_detected.items() if d]
        alert = share_drifted > self._threshold

        ts = datetime.datetime.utcnow().isoformat() + "Z"
        report_obj = DriftReport(
            timestamp=ts,
            n_reference_samples=len(ref_sub),
            n_current_samples=len(cur_sub),
            n_features=len(shared_cols),
            n_drifted_features=n_drifted,
            share_drifted_features=share_drifted,
            dataset_drift_detected=dataset_result.get("dataset_drift", False),
            feature_drift_scores=feature_scores,
            feature_drift_detected=feature_detected,
            drifted_features=drifted_list,
            drift_threshold=self._threshold,
            alert_triggered=alert,
        )

        if alert:
            logger.warning(
                "DRIFT ALERT — share of drifted features exceeds threshold",
                share_drifted=round(share_drifted, 3),
                threshold=self._threshold,
                drifted_features=drifted_list[:10],
            )
        else:
            logger.info(
                "Drift check passed",
                share_drifted=round(share_drifted, 3),
                threshold=self._threshold,
                n_drifted=n_drifted,
            )

        # Persist JSON summary
        summary_path = self.output_dir / f"drift_summary_{ts[:10]}.json"
        summary_path.write_text(json.dumps(report_obj.to_dict(), indent=2))
        logger.debug("Drift summary saved", path=str(summary_path))

        return report_obj

    def generate_html_report(
        self, current_data: pd.DataFrame, report_name: str
    ) -> Path:
        """Save a full Evidently HTML drift report.

        Args:
            current_data: Current serving data.
            report_name:  Base filename (without extension).

        Returns:
            Path to the saved HTML file.
        """
        from evidently.legacy.report import Report
        from evidently.legacy.metric_preset import DataDriftPreset, DataQualityPreset

        shared_cols = [c for c in self._columns if c in current_data.columns]
        ref_sub = self._reference[shared_cols]
        cur_sub = current_data[shared_cols]

        report = Report(metrics=[DataDriftPreset(), DataQualityPreset()])
        report.run(reference_data=ref_sub, current_data=cur_sub)

        out_path = self.output_dir / f"{report_name}.html"
        report.save_html(str(out_path))

        logger.info("HTML drift report saved", path=str(out_path))
        return out_path

    # ------------------------------------------------------------------
    # Private parsers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_dataset_drift(result_dict: dict) -> dict[str, Any]:
        """Pull dataset-level drift metrics from the Evidently result dict."""
        for m in result_dict.get("metrics", []):
            metric_name = m.get("metric", "")
            if metric_name in ("DatasetDriftMetric", "DataDriftTable"):
                return m.get("result", {})
        return {}

    @staticmethod
    def _extract_column_drifts(
        result_dict: dict, columns: list[str]
    ) -> tuple[dict[str, float], dict[str, bool]]:
        """Extract per-column drift scores and detected flags."""
        scores: dict[str, float] = {}
        detected: dict[str, bool] = {}

        for m in result_dict.get("metrics", []):
            if m.get("metric") == "ColumnDriftMetric":
                res = m.get("result", {})
                col = res.get("column_name")
                if col and col in columns:
                    scores[col] = float(res.get("drift_score", 0.0))
                    detected[col] = bool(res.get("drift_detected", False))

        # Fill in any columns not covered by ColumnDriftMetric
        # (may appear in DataDriftTable drift_by_columns)
        for m in result_dict.get("metrics", []):
            res = m.get("result", {})
            drift_by_cols = res.get("drift_by_columns", {})
            for col, col_res in drift_by_cols.items():
                if col not in scores:
                    scores[col] = float(col_res.get("drift_score", 0.0))
                    detected[col] = bool(col_res.get("drift_detected", False))

        # Ensure all requested columns are present
        for col in columns:
            scores.setdefault(col, 0.0)
            detected.setdefault(col, False)

        return scores, detected
