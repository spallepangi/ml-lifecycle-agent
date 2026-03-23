"""
GCP Cloud Storage client wrapper for dataset and artifact I/O.
"""

from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import urlparse

from google.cloud import storage
from google.api_core.exceptions import GoogleAPIError

from src.utils.logging import get_logger

logger = get_logger(__name__)


class StorageError(Exception):
    """Raised when a GCS operation fails."""


class GCSClient:
    """Thin wrapper around google-cloud-storage for ML artifact storage.

    Args:
        bucket: Default GCS bucket name.
        project_id: GCP project. Falls back to GOOGLE_CLOUD_PROJECT env var.
    """

    def __init__(self, bucket: str, project_id: str | None = None) -> None:
        resolved_project = project_id or os.environ.get("GCP_PROJECT_ID")
        self._bucket_name = bucket
        self._client = storage.Client(project=resolved_project)
        self._bucket = self._client.bucket(bucket)
        logger.debug("GCSClient initialised", bucket=bucket, project=resolved_project)

    def upload(self, local_path: Path, gcs_blob: str) -> str:
        """Upload a local file to GCS. Returns the gs:// URI."""
        uri = f"gs://{self._bucket_name}/{gcs_blob}"
        logger.debug("Uploading to GCS", local_path=str(local_path), uri=uri)
        try:
            self._bucket.blob(gcs_blob).upload_from_filename(str(local_path))
        except GoogleAPIError as exc:
            logger.error("GCS upload failed", uri=uri, error=str(exc))
            raise StorageError(f"GCS upload failed for {uri}: {exc}") from exc
        logger.debug("GCS upload complete", uri=uri)
        return uri

    def download(self, gcs_blob: str, local_path: Path) -> Path:
        """Download a GCS blob to a local path. Returns local_path."""
        uri = f"gs://{self._bucket_name}/{gcs_blob}"
        local_path.parent.mkdir(parents=True, exist_ok=True)
        logger.debug("Downloading from GCS", uri=uri, dest=str(local_path))
        try:
            self._bucket.blob(gcs_blob).download_to_filename(str(local_path))
        except GoogleAPIError as exc:
            logger.error("GCS download failed", uri=uri, error=str(exc))
            raise StorageError(f"GCS download failed for {uri}: {exc}") from exc
        logger.debug("GCS download complete", dest=str(local_path))
        return local_path

    def list_blobs(self, prefix: str) -> list[str]:
        """List all blob names under the given prefix."""
        try:
            return [b.name for b in self._client.list_blobs(self._bucket_name, prefix=prefix)]
        except GoogleAPIError as exc:
            logger.error("GCS list failed", bucket=self._bucket_name, prefix=prefix, error=str(exc))
            raise StorageError(f"GCS list failed: {exc}") from exc

    @staticmethod
    def parse_uri(uri: str) -> tuple[str, str]:
        """Parse ``'gs://bucket/blob'`` → ``(bucket, blob)``."""
        parsed = urlparse(uri)
        if parsed.scheme != "gs":
            raise ValueError(f"Expected gs:// URI, got: {uri!r}")
        return parsed.netloc, parsed.path.lstrip("/")
