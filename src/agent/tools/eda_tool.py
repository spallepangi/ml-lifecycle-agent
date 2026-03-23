"""
Claude tool definition: EDA & feature engineering.

Exposes tool schemas and handler functions for exploratory analysis
and feature construction.
"""

from __future__ import annotations

# TODO: from src.features.engineering import FeatureEngineer
# TODO: from src.features.selection import FeatureSelector

TOOL_SCHEMA: dict = {
    "name": "run_eda",
    "description": (
        "Run exploratory data analysis on the preprocessed dataset: "
        "distributions, correlations, missing values, class balance, "
        "and optional feature engineering."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "data_path": {
                "type": "string",
                "description": "Path to the preprocessed dataset (parquet or csv).",
            },
            "target_column": {
                "type": "string",
                "description": "Name of the target column.",
            },
            "generate_plots": {
                "type": "boolean",
                "description": "Save EDA plots to the notebooks/01_eda directory.",
                "default": True,
            },
            "run_feature_engineering": {
                "type": "boolean",
                "description": "Apply feature engineering steps after EDA.",
                "default": False,
            },
        },
        "required": ["data_path", "target_column"],
    },
}


def handle_run_eda(tool_input: dict) -> str:
    """Execute EDA and return a summary of findings."""
    # TODO: load data
    # TODO: compute descriptive statistics
    # TODO: generate distribution / correlation plots
    # TODO: optionally run FeatureEngineer + FeatureSelector
    raise NotImplementedError
