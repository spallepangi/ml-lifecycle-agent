"""
AWS S3 client wrapper for dataset and artifact I/O.
"""

from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import urlparse

import boto3
from botocore.exceptions import ClientError

from src.utils.logging import get_logger

logger = get_logger(__name__)


class StorageError(Exception):
    """Raised when an S3 operation fails."""


class S3Client:
    """Thin wrapper around boto3 S3 for ML artifact storage.

    Args:
        bucket: Default S3 bucket name.
        region: AWS region. Falls back to AWS_DEFAULT_REGION env var.
    """

    def __init__(self, bucket: str, region: str | None = None) -> None:
        self._bucket = bucket
        self._region = region or os.environ.get("AWS_DEFAULT_REGION", "us-east-1")
        self._client = boto3.client("s3", region_name=self._region)
        logger.debug("S3Client initialised", bucket=bucket, region=self._region)

    def upload(self, local_path: Path, s3_key: str) -> str:
        """Upload a local file to S3. Returns the s3:// URI."""
        uri = f"s3://{self._bucket}/{s3_key}"
        logger.debug("Uploading to S3", local_path=str(local_path), uri=uri)
        try:
            self._client.upload_file(str(local_path), self._bucket, s3_key)
        except ClientError as exc:
            logger.error("S3 upload failed", uri=uri, error=str(exc))
            raise StorageError(f"S3 upload failed for {uri}: {exc}") from exc
        logger.debug("S3 upload complete", uri=uri)
        return uri

    def download(self, s3_key: str, local_path: Path) -> Path:
        """Download an S3 object to a local path. Returns local_path."""
        uri = f"s3://{self._bucket}/{s3_key}"
        local_path.parent.mkdir(parents=True, exist_ok=True)
        logger.debug("Downloading from S3", uri=uri, dest=str(local_path))
        try:
            self._client.download_file(self._bucket, s3_key, str(local_path))
        except ClientError as exc:
            logger.error("S3 download failed", uri=uri, error=str(exc))
            raise StorageError(f"S3 download failed for {uri}: {exc}") from exc
        logger.debug("S3 download complete", dest=str(local_path))
        return local_path

    def list_objects(self, prefix: str) -> list[str]:
        """List all S3 keys under the given prefix."""
        keys: list[str] = []
        paginator = self._client.get_paginator("list_objects_v2")
        try:
            for page in paginator.paginate(Bucket=self._bucket, Prefix=prefix):
                for obj in page.get("Contents", []):
                    keys.append(obj["Key"])
        except ClientError as exc:
            logger.error("S3 list failed", bucket=self._bucket, prefix=prefix, error=str(exc))
            raise StorageError(f"S3 list failed: {exc}") from exc
        return keys

    @staticmethod
    def parse_uri(uri: str) -> tuple[str, str]:
        """Parse ``'s3://bucket/key'`` → ``(bucket, key)``."""
        parsed = urlparse(uri)
        if parsed.scheme != "s3":
            raise ValueError(f"Expected s3:// URI, got: {uri!r}")
        return parsed.netloc, parsed.path.lstrip("/")
