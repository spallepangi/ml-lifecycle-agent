"""
Centralised logging using Loguru.

Provides a BoundLogger wrapper that supports the project's convention::

    logger = get_logger(__name__)
    logger.info("Ingestion complete", rows=1000, nulls=3)
    # → 2025-01-01 12:00:00.000 | INFO     | src.data.ingester | Ingestion complete | nulls=3 rows=1000

Call ``configure_logging()`` once at application startup.
In cloud environments set LOG_FORMAT=json to emit one JSON object per line.
"""

from __future__ import annotations

import os
import sys
from typing import Any

from loguru import logger as _loguru_logger

_CONFIGURED = False


# ---------------------------------------------------------------------------
# Formatter
# ---------------------------------------------------------------------------

def _make_text_format() -> Any:
    """Return a callable Loguru format that appends key=value extras."""

    def _fmt(record: dict) -> str:  # type: ignore[type-arg]
        extras = {
            k: v
            for k, v in record["extra"].items()
            if k not in ("module",)
        }
        kv = ""
        if extras:
            kv = " | " + " ".join(f"{k}={v!r}" for k, v in sorted(extras.items()))
        module = record["extra"].get("module", record["name"])
        return (
            "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
            "<level>{level: <8}</level> | "
            f"<cyan>{module:<45}</cyan> | "
            "<level>{message}</level>"
            + kv
            + "\n"
        )

    return _fmt


# ---------------------------------------------------------------------------
# BoundLogger wrapper
# ---------------------------------------------------------------------------

class BoundLogger:
    """Thin wrapper over a Loguru logger that supports keyword-arg extras.

    Calling ``logger.info("msg", key=value)`` appends ``key=value`` pairs to
    the log line, both in text and JSON modes.
    """

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    # ------------------------------------------------------------------
    # Log levels
    # ------------------------------------------------------------------

    def debug(self, message: str, **kwargs: Any) -> None:
        self._inner.opt(depth=1).bind(**kwargs).debug(message)

    def info(self, message: str, **kwargs: Any) -> None:
        self._inner.opt(depth=1).bind(**kwargs).info(message)

    def warning(self, message: str, **kwargs: Any) -> None:
        self._inner.opt(depth=1).bind(**kwargs).warning(message)

    def error(self, message: str, **kwargs: Any) -> None:
        self._inner.opt(depth=1).bind(**kwargs).error(message)

    def critical(self, message: str, **kwargs: Any) -> None:
        self._inner.opt(depth=1).bind(**kwargs).critical(message)

    def exception(self, message: str, **kwargs: Any) -> None:
        self._inner.opt(depth=1).bind(**kwargs).exception(message)

    # ------------------------------------------------------------------
    # Context binding
    # ------------------------------------------------------------------

    def bind(self, **kwargs: Any) -> "BoundLogger":
        """Return a new BoundLogger with persistent extra fields."""
        return BoundLogger(self._inner.bind(**kwargs))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def configure_logging(level: str = "INFO", fmt: str = "text") -> None:
    """Configure the global Loguru logger.

    Args:
        level: Minimum log level (DEBUG | INFO | WARNING | ERROR | CRITICAL).
        fmt:   Output format — 'text' for coloured human-readable output,
               'json' for structured JSON lines (recommended for cloud).
    """
    global _CONFIGURED
    _loguru_logger.remove()

    if fmt == "json":
        _loguru_logger.add(sys.stdout, level=level, serialize=True, enqueue=False)
    else:
        _loguru_logger.add(
            sys.stdout,
            level=level,
            format=_make_text_format(),
            colorize=True,
            enqueue=False,
        )

    _CONFIGURED = True


def get_logger(name: str) -> BoundLogger:
    """Return a BoundLogger for the given module name.

    Lazily calls configure_logging() on first use, reading LOG_LEVEL and
    LOG_FORMAT from environment variables (defaults: INFO, text).
    """
    global _CONFIGURED
    if not _CONFIGURED:
        level = os.environ.get("LOG_LEVEL", "INFO")
        fmt = os.environ.get("LOG_FORMAT", "text")
        configure_logging(level=level, fmt=fmt)
    return BoundLogger(_loguru_logger.bind(module=name))
