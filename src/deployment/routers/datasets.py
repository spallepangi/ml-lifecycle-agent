"""Dataset upload and profiling endpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import APIRouter, HTTPException, UploadFile

from src.utils.logging import get_logger

logger = get_logger(__name__)
router = APIRouter(prefix="/datasets", tags=["datasets"])

ROOT = Path(__file__).resolve().parents[3]
RAW_DATA_DIR = ROOT / "data" / "raw"

_SUPPORTED = {".csv", ".parquet", ".json", ".xlsx"}


def _profile(df: pd.DataFrame, filename: str) -> dict[str, Any]:
    null_counts = df.isnull().sum().to_dict()
    n = max(len(df), 1)
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    stats: dict[str, Any] = {}
    if numeric_cols:
        desc = df[numeric_cols].describe()
        stats = {
            col: {k: round(float(v), 4) for k, v in vals.items()}
            for col, vals in desc.to_dict().items()
        }
    return {
        "filename": filename,
        "shape": {"rows": len(df), "columns": len(df.columns)},
        "columns": list(df.columns),
        "dtypes": {col: str(df[col].dtype) for col in df.columns},
        "null_counts": {k: int(v) for k, v in null_counts.items()},
        "null_pct": {col: round(null_counts[col] / n * 100, 2) for col in df.columns},
        "numeric_stats": stats,
        "sample_rows": df.head(5).fillna("").astype(str).to_dict(orient="records"),
    }


def _load(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".json":
        return pd.read_json(path)
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(path)
    raise ValueError(f"Unsupported format: {suffix}")


@router.post("/upload")
async def upload_dataset(file: UploadFile) -> dict[str, Any]:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in _SUPPORTED:
        raise HTTPException(400, detail=f"Unsupported file type '{suffix}'. Allowed: {_SUPPORTED}")

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    dest = RAW_DATA_DIR / (file.filename or "upload.csv")
    dest.write_bytes(await file.read())

    try:
        df = _load(dest)
    except Exception as exc:
        raise HTTPException(422, detail=f"Could not parse file: {exc}") from exc

    logger.info("Dataset uploaded", filename=dest.name, rows=len(df), cols=len(df.columns))
    return _profile(df, dest.name)


@router.get("/list")
async def list_datasets() -> list[dict[str, Any]]:
    if not RAW_DATA_DIR.exists():
        return []
    return [
        {
            "filename": p.name,
            "size_bytes": p.stat().st_size,
            "modified": p.stat().st_mtime,
        }
        for p in sorted(RAW_DATA_DIR.iterdir())
        if p.suffix.lower() in _SUPPORTED and p.is_file()
    ]


@router.get("/profile/{filename}")
async def profile_dataset(filename: str) -> dict[str, Any]:
    path = RAW_DATA_DIR / filename
    if not path.exists():
        raise HTTPException(404, detail=f"'{filename}' not found in data/raw/")
    try:
        df = _load(path)
    except Exception as exc:
        raise HTTPException(422, detail=f"Could not parse file: {exc}") from exc
    return _profile(df, filename)
