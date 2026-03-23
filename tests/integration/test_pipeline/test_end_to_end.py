"""
End-to-end integration test — runs the full pipeline on a tiny
synthetic dataset without cloud dependencies.
"""

from __future__ import annotations

import pytest

# TODO: import pandas as pd
# TODO: from src.data.ingestion import DataIngester
# TODO: from src.data.preprocessing import DataPreprocessor
# TODO: from src.features.engineering import FeatureEngineer
# TODO: from src.models.trainer import ModelTrainer


@pytest.mark.integration()
class TestEndToEndPipeline:
    """Full pipeline smoke test on synthetic data."""

    @pytest.fixture()
    def synthetic_csv(self, tmp_path: object) -> object:
        # TODO: create a small synthetic CSV and return its path
        pytest.skip("Not implemented yet")

    def test_ingest_to_train(self, synthetic_csv: object, tmp_path: object) -> None:
        """Verify that data flows from ingestion through training without errors."""
        pytest.skip("Not implemented yet")

    def test_metrics_written(self, synthetic_csv: object, tmp_path: object) -> None:
        """Verify metrics.json is written after training."""
        pytest.skip("Not implemented yet")
