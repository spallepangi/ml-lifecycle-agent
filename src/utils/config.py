"""
Configuration loader — merges base.yaml with an environment override file.

Usage::

    from src.utils.config import load_config
    cfg = load_config(env="aws")
    print(cfg["mlflow"]["tracking_uri"])

Environment resolution order:
  1. ``env`` argument passed to load_config()
  2. ENVIRONMENT environment variable
  3. Falls back to 'local'

${VAR} placeholders in YAML values are substituted from os.environ.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml

CONFIG_DIR = Path(__file__).parents[3] / "config"

_ENV_VAR_RE = re.compile(r"\$\{([^}]+)\}")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_config(
    env: str | None = None,
    config_dir: Path = CONFIG_DIR,
) -> dict[str, Any]:
    """Load and return the merged configuration dictionary.

    Args:
        env:        Environment name ('local' | 'aws' | 'gcp' | 'azure').
        config_dir: Override the default config/ directory.

    Returns:
        A plain dict with dot-notation access via nested dicts.
        All ``${VAR}`` placeholders are resolved from os.environ.
    """
    resolved_env = env or os.environ.get("ENVIRONMENT", "local")

    base_path = config_dir / "base.yaml"
    base_cfg: dict[str, Any] = {}
    if base_path.exists():
        with open(base_path) as fh:
            base_cfg = yaml.safe_load(fh) or {}

    env_path = config_dir / f"{resolved_env}.yaml"
    if env_path.exists():
        with open(env_path) as fh:
            env_cfg: dict[str, Any] = yaml.safe_load(fh) or {}
        merged = _deep_merge(base_cfg, env_cfg)
    else:
        merged = base_cfg

    return _substitute_env_vars(merged)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge *override* into *base*. Override wins on conflicts."""
    result: dict[str, Any] = dict(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _substitute_env_vars(obj: Any) -> Any:
    """Walk *obj* recursively and replace ``${VAR}`` with os.environ values."""
    if isinstance(obj, str):
        def _replace(m: re.Match) -> str:  # type: ignore[type-arg]
            return os.environ.get(m.group(1), m.group(0))
        return _ENV_VAR_RE.sub(_replace, obj)
    if isinstance(obj, dict):
        return {k: _substitute_env_vars(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_substitute_env_vars(v) for v in obj]
    return obj
