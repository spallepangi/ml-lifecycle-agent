"""
Drift monitoring — detect data and prediction drift using Evidently.

Compares incoming inference data against a reference dataset to
surface feature drift, data quality issues, and prediction drift.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd

# TODO: from evidently.report import Report
# TODO: from evidently.metric_preset import DataDriftPreset, DataQualityPreset
# TODO: from src.utils.logging import get_logger
# logger = get_logger(__name__)


class DriftMonitor:
    """Monitor a live model endpoint for data and prediction drift.

    Args:
        reference_data_path: Path to the training/reference dataset.
        drift_threshold: Fraction of drifted features that triggers an alert.
        output_dir: Directory to write HTML drift reports.
    """

    def __init__(
        self,
        reference_data_path: Path,
        drift_threshold: float = 0.1,
        output_dir: Path = Path("experiments/drift_reports"),
    ) -> None:
        # TODO: load reference data
        # TODO: initialise Evidently Report
        raise NotImplementedError

    def check(self, current_data: "pd.DataFrame") -> dict:
        """Run drift checks against current_data. Returns summary dict."""
        # TODO: report.run(reference_data=..., current_data=current_data)
        # TODO: extract drift metrics
        # TODO: trigger alert if drift > threshold
        raise NotImplementedError

    def generate_html_report(self, current_data: "pd.DataFrame", report_name: str) -> Path:
        """Save a full Evidently HTML drift report and return its path."""
        # TODO: report.save_html(output_dir / f"{report_name}.html")
        raise NotImplementedError
