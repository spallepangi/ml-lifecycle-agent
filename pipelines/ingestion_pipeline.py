"""
DVC stage: ingest

Entry point called by `dvc repro` for the `ingest` stage.
Reads params from params.yaml, loads raw data, validates it,
and writes the canonical raw CSV to data/raw/.
"""

from __future__ import annotations

# TODO: from src.data.ingestion import DataIngester
# TODO: from src.data.validation import DataValidator
# TODO: from src.utils.config import load_config
# TODO: from src.utils.logging import configure_logging, get_logger
# TODO: import dvc.api

# logger = get_logger(__name__)


def main() -> None:
    """Run the ingestion pipeline stage."""
    # TODO: params = dvc.api.params_show()["data"]
    # TODO: configure_logging()
    # TODO: ingester = DataIngester(source=params["source"], ...)
    # TODO: df = ingester.run()
    # TODO: validator = DataValidator()
    # TODO: validator.validate(df)
    # TODO: df.to_csv("data/raw/dataset.csv", index=False)
    # TODO: logger.info("Ingestion complete", rows=len(df), cols=len(df.columns))
    raise NotImplementedError


if __name__ == "__main__":
    main()
