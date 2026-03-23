"""
Data ingestion — load raw data from local paths or cloud URIs.

Supported formats : CSV, Parquet, JSON, JSONL, Excel
Cloud backends    : S3 (s3://), GCS (gs://), Azure Blob (wasbs:// | az://)
Format detection  : inferred from file extension; override with ``format=``

Usage::

    ingester = DataIngester("data/raw/sales.csv")
    df, report = ingester.run()
    # report contains row count, null counts, duplicate count, dtypes, etc.

    ingester = DataIngester("s3://my-bucket/data/sales.parquet")
    df, report = ingester.run()
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

from src.utils.logging import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SUPPORTED_FORMATS: frozenset[str] = frozenset({"csv", "parquet", "json", "excel"})
CLOUD_SCHEMES: frozenset[str] = frozenset({"s3", "gs", "az", "wasbs"})

_EXT_TO_FORMAT: dict[str, str] = {
    ".csv": "csv",
    ".parquet": "parquet",
    ".pq": "parquet",
    ".json": "json",
    ".jsonl": "json",
    ".xlsx": "excel",
    ".xls": "excel",
}


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class IngestionError(Exception):
    """Raised when data ingestion fails for a recoverable or configuration reason."""


# ---------------------------------------------------------------------------
# DataIngester
# ---------------------------------------------------------------------------

class DataIngester:
    """Load a raw dataset from a local path or cloud URI into a pandas DataFrame.

    Args:
        source:   Local file path or cloud URI (s3://, gs://, wasbs://).
        format:   File format override. Auto-detected from extension when None.
        encoding: Text encoding for CSV / JSON files. Default: 'utf-8'.
    """

    def __init__(
        self,
        source: str,
        format: str | None = None,  # noqa: A002  (shadows builtin intentionally)
        encoding: str = "utf-8",
    ) -> None:
        self.source = source
        self.encoding = encoding
        self._parsed = urlparse(source)
        self._backend: str = self._detect_backend()
        self._format: str = format or self._detect_format()

        if self._format not in SUPPORTED_FORMATS:
            raise IngestionError(
                f"Unsupported format {self._format!r}. "
                f"Must be one of: {sorted(SUPPORTED_FORMATS)}"
            )
        logger.debug(
            "DataIngester initialised",
            source=source,
            backend=self._backend,
            format=self._format,
        )

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def run(self) -> tuple[pd.DataFrame, dict]:
        """Load the dataset and return ``(DataFrame, quality_report)``.

        The quality report contains:
            source, backend, format, rows, cols, columns, null_count_total,
            null_pct_total, null_by_column, duplicate_rows, dtypes, memory_mb
        """
        logger.info("Starting data ingestion", source=self.source, backend=self._backend)

        try:
            if self._backend == "local":
                df = self._read_local(Path(self.source))
            else:
                df = self._read_cloud()
        except IngestionError:
            raise
        except Exception as exc:
            logger.error("Ingestion failed", source=self.source, error=str(exc))
            raise IngestionError(f"Failed to load {self.source!r}: {exc}") from exc

        report = self._build_quality_report(df)
        logger.info(
            "Ingestion complete",
            rows=report["rows"],
            cols=report["cols"],
            null_pct=report["null_pct_total"],
            duplicates=report["duplicate_rows"],
            memory_mb=report["memory_mb"],
        )
        return df, report

    # ------------------------------------------------------------------
    # Private — backend detection
    # ------------------------------------------------------------------

    def _detect_backend(self) -> str:
        scheme = self._parsed.scheme.lower()
        if scheme == "s3":
            return "s3"
        if scheme == "gs":
            return "gcs"
        if scheme in ("az", "wasbs"):
            return "azure"
        return "local"

    def _detect_format(self) -> str:
        path = self._parsed.path
        ext = Path(path).suffix.lower()
        if ext in _EXT_TO_FORMAT:
            return _EXT_TO_FORMAT[ext]
        raise IngestionError(
            f"Cannot infer format from extension {ext!r} in source {self.source!r}. "
            "Pass format= explicitly."
        )

    # ------------------------------------------------------------------
    # Private — local reads
    # ------------------------------------------------------------------

    def _read_local(self, path: Path) -> pd.DataFrame:
        if not path.exists():
            raise IngestionError(f"File not found: {path}")

        logger.debug("Reading local file", path=str(path), format=self._format)

        match self._format:
            case "csv":
                return pd.read_csv(path, encoding=self.encoding)
            case "parquet":
                return pd.read_parquet(path)
            case "json":
                try:
                    return pd.read_json(path, encoding=self.encoding)
                except ValueError:
                    # Try JSONL (newline-delimited JSON)
                    return pd.read_json(path, lines=True, encoding=self.encoding)
            case "excel":
                return pd.read_excel(path)
            case _:
                raise IngestionError(f"Unhandled format: {self._format!r}")

    # ------------------------------------------------------------------
    # Private — cloud reads
    # ------------------------------------------------------------------

    def _read_cloud(self) -> pd.DataFrame:
        """Download the cloud object to a temp file, then read locally."""
        filename = Path(self._parsed.path).name or "data"
        logger.debug("Downloading from cloud", backend=self._backend, source=self.source)

        with tempfile.TemporaryDirectory() as tmp_dir:
            local_path = Path(tmp_dir) / filename

            match self._backend:
                case "s3":
                    from src.cloud.aws.s3_client import S3Client
                    bucket, key = S3Client.parse_uri(self.source)
                    S3Client(bucket=bucket).download(key, local_path)

                case "gcs":
                    from src.cloud.gcp.gcs_client import GCSClient
                    bucket, blob = GCSClient.parse_uri(self.source)
                    GCSClient(bucket=bucket).download(blob, local_path)

                case "azure":
                    from src.cloud.azure.blob_client import AzureBlobClient
                    account, container, blob = AzureBlobClient.parse_uri(self.source)
                    AzureBlobClient(
                        account_name=account, container_name=container
                    ).download(blob, local_path)

                case _:
                    raise IngestionError(f"Unknown cloud backend: {self._backend!r}")

            return self._read_local(local_path)

    # ------------------------------------------------------------------
    # Private — quality report
    # ------------------------------------------------------------------

    def _build_quality_report(self, df: pd.DataFrame) -> dict:
        null_by_col = df.isnull().sum()
        total_nulls = int(null_by_col.sum())
        total_cells = len(df) * len(df.columns)

        return {
            "source": self.source,
            "backend": self._backend,
            "format": self._format,
            "rows": len(df),
            "cols": len(df.columns),
            "columns": list(df.columns),
            "null_count_total": total_nulls,
            "null_pct_total": round(total_nulls / max(total_cells, 1), 6),
            "null_by_column": {
                col: int(cnt) for col, cnt in null_by_col.items() if cnt > 0
            },
            "duplicate_rows": int(df.duplicated().sum()),
            "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
            "memory_mb": round(df.memory_usage(deep=True).sum() / 1024**2, 4),
        }
