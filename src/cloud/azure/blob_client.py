"""
Azure Blob Storage client wrapper for dataset and artifact I/O.

URI format supported:
  wasbs://container@account.blob.core.windows.net/blob/path
"""

from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import urlparse

from azure.storage.blob import BlobServiceClient
from azure.core.exceptions import AzureError

from src.utils.logging import get_logger

logger = get_logger(__name__)


class StorageError(Exception):
    """Raised when an Azure Blob operation fails."""


class AzureBlobClient:
    """Thin wrapper around azure-storage-blob for ML artifact storage.

    Args:
        account_name:   Azure storage account name.
        container_name: Default blob container name.
        account_key:    Storage account key. Falls back to AZURE_STORAGE_KEY env var.
    """

    def __init__(
        self,
        account_name: str,
        container_name: str,
        account_key: str | None = None,
    ) -> None:
        key = account_key or os.environ.get("AZURE_STORAGE_KEY", "")
        account_url = f"https://{account_name}.blob.core.windows.net"
        self._account_name = account_name
        self._container_name = container_name
        self._service = BlobServiceClient(account_url=account_url, credential=key or None)
        self._container = self._service.get_container_client(container_name)
        logger.debug(
            "AzureBlobClient initialised",
            account=account_name,
            container=container_name,
        )

    def upload(self, local_path: Path, blob_name: str) -> str:
        """Upload a local file to Azure Blob. Returns the wasbs:// URI."""
        uri = f"wasbs://{self._container_name}@{self._account_name}.blob.core.windows.net/{blob_name}"
        logger.debug("Uploading to Azure Blob", local_path=str(local_path), uri=uri)
        try:
            with open(local_path, "rb") as data:
                self._container.upload_blob(name=blob_name, data=data, overwrite=True)
        except AzureError as exc:
            logger.error("Azure Blob upload failed", uri=uri, error=str(exc))
            raise StorageError(f"Azure Blob upload failed for {uri}: {exc}") from exc
        logger.debug("Azure Blob upload complete", uri=uri)
        return uri

    def download(self, blob_name: str, local_path: Path) -> Path:
        """Download a blob to a local path. Returns local_path."""
        uri = f"wasbs://{self._container_name}@{self._account_name}.blob.core.windows.net/{blob_name}"
        local_path.parent.mkdir(parents=True, exist_ok=True)
        logger.debug("Downloading from Azure Blob", uri=uri, dest=str(local_path))
        try:
            blob_client = self._container.get_blob_client(blob_name)
            with open(local_path, "wb") as fh:
                fh.write(blob_client.download_blob().readall())
        except AzureError as exc:
            logger.error("Azure Blob download failed", uri=uri, error=str(exc))
            raise StorageError(f"Azure Blob download failed for {uri}: {exc}") from exc
        logger.debug("Azure Blob download complete", dest=str(local_path))
        return local_path

    def list_blobs(self, prefix: str) -> list[str]:
        """List all blob names under the given prefix."""
        try:
            return [b.name for b in self._container.list_blobs(name_starts_with=prefix)]
        except AzureError as exc:
            logger.error(
                "Azure Blob list failed",
                container=self._container_name,
                prefix=prefix,
                error=str(exc),
            )
            raise StorageError(f"Azure Blob list failed: {exc}") from exc

    @staticmethod
    def parse_uri(uri: str) -> tuple[str, str, str]:
        """Parse ``'wasbs://container@account.blob.core.windows.net/blob'``
        → ``(account_name, container_name, blob_path)``."""
        parsed = urlparse(uri)
        if parsed.scheme not in ("wasbs", "az"):
            raise ValueError(f"Expected wasbs:// or az:// URI, got: {uri!r}")
        # netloc: container@account.blob.core.windows.net
        container, host = parsed.netloc.split("@", 1)
        account = host.split(".")[0]
        blob = parsed.path.lstrip("/")
        return account, container, blob
