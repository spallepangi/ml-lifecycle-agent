"""
Claude tool definition: data ingestion & preprocessing.

Exposes tool schemas and handler functions for the ingestion stage.
"""

from __future__ import annotations

# TODO: from src.data.ingestion import DataIngester
# TODO: from src.data.preprocessing import DataPreprocessor
# TODO: from src.data.validation import DataValidator

TOOL_SCHEMA: dict = {
    "name": "ingest_data",
    "description": (
        "Load a dataset from a local path or cloud URI, run schema validation, "
        "and apply preprocessing steps defined in params.yaml."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "source": {
                "type": "string",
                "description": "File path or cloud URI (s3://, gs://, az://) to the raw dataset.",
            },
            "format": {
                "type": "string",
                "enum": ["csv", "parquet", "json", "excel"],
                "description": "File format of the source dataset.",
            },
            "target_column": {
                "type": "string",
                "description": "Name of the target/label column.",
            },
            "run_validation": {
                "type": "boolean",
                "description": "Whether to run Great Expectations / Pandera validation.",
                "default": True,
            },
        },
        "required": ["source", "target_column"],
    },
}


def handle_ingest_data(tool_input: dict) -> str:
    """Execute data ingestion and return a summary string."""
    # TODO: DataIngester(...).run()
    # TODO: DataValidator(...).validate()
    # TODO: DataPreprocessor(...).run()
    raise NotImplementedError
