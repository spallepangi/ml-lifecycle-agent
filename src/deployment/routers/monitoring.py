"""Monitoring router — drift checks, alerts, and Evidently HTML reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from src.utils.logging import get_logger

logger = get_logger(__name__)
router = APIRouter(prefix="/monitoring", tags=["monitoring"])

ROOT = Path(__file__).resolve().parents[3]
REPORTS_DIR = ROOT / "reports" / "monitoring"
DEPLOY_REPORT = ROOT / "reports" / "deployment_report.json"


@router.get("/summary")
async def drift_summary() -> dict[str, Any]:
    """Latest drift scores — from saved summary or deployment report fallback."""
    result: dict[str, Any] = {
        "has_data": False,
        "feature_drift_scores": {},
        "feature_drift_detected": {},
        "share_drifted_features": None,
        "n_drifted_features": None,
        "n_features": None,
        "alert_triggered": False,
        "timestamp": None,
    }

    # Prefer saved per-run drift summary JSON
    if REPORTS_DIR.exists():
        summaries = sorted(REPORTS_DIR.glob("drift_summary_*.json"), reverse=True)
        if summaries:
            try:
                data = json.loads(summaries[0].read_text())
                result.update({
                    "has_data": True,
                    "feature_drift_scores": data.get("feature_drift_scores", {}),
                    "feature_drift_detected": data.get("feature_drift_detected", {}),
                    "share_drifted_features": data.get("share_drifted_features"),
                    "n_drifted_features": data.get("n_drifted_features"),
                    "n_features": data.get("n_features"),
                    "alert_triggered": data.get("alert_triggered", False),
                    "timestamp": data.get("timestamp"),
                })
                return result
            except Exception:
                pass

    # Fall back to deployment report drift_check block
    if DEPLOY_REPORT.exists():
        try:
            data = json.loads(DEPLOY_REPORT.read_text())
            drift = data.get("drift_check", {})
            if drift:
                result.update({
                    "has_data": True,
                    "feature_drift_scores": drift.get("feature_drift_scores", {}),
                    "feature_drift_detected": drift.get("feature_drift_detected", {}),
                    "share_drifted_features": drift.get("share_drifted_features"),
                    "n_drifted_features": drift.get("n_drifted_features"),
                    "n_features": drift.get("n_features"),
                    "alert_triggered": drift.get("alert_triggered", False),
                    "timestamp": drift.get("timestamp"),
                })
        except Exception:
            pass

    return result


@router.post("/drift")
async def run_drift(
    reference_path: str | None = None,
    current_path: str | None = None,
) -> dict[str, Any]:
    """Run a live drift check via DriftMonitor."""
    import yaml  # noqa: PLC0415
    import pandas as pd  # noqa: PLC0415

    params_path = ROOT / "params.yaml"
    monitoring_cfg: dict[str, Any] = {}
    if params_path.exists():
        with params_path.open() as f:
            monitoring_cfg = yaml.safe_load(f).get("monitoring", {})

    ref_p = Path(reference_path) if reference_path else ROOT / "data" / "interim" / "train.parquet"
    cur_p = Path(current_path) if current_path else ROOT / "data" / "interim" / "val.parquet"

    for label, p in [("Reference", ref_p), ("Current", cur_p)]:
        if not p.exists():
            raise HTTPException(404, detail=f"{label} data not found: {p}")

    try:
        ref_df = pd.read_parquet(ref_p)
        cur_df = pd.read_parquet(cur_p)
    except Exception as exc:
        raise HTTPException(422, detail=f"Could not load data: {exc}") from exc

    target = monitoring_cfg.get("target_column", "churn")
    ref_df = ref_df.drop(columns=[target], errors="ignore")
    cur_df = cur_df.drop(columns=[target], errors="ignore")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    try:
        from src.deployment.monitor import DriftMonitor  # noqa: PLC0415

        monitor = DriftMonitor(
            reference_data=ref_df,
            config=monitoring_cfg,
            output_dir=REPORTS_DIR,
        )
        report = monitor.check(cur_df)
        return report.to_dict()
    except ImportError as exc:
        raise HTTPException(501, detail=f"Evidently not installed: {exc}") from exc
    except Exception as exc:
        raise HTTPException(500, detail=f"Drift check failed: {exc}") from exc


@router.get("/alerts")
async def get_alerts() -> list[dict[str, Any]]:
    """Active drift alerts from deployment report and saved summaries."""
    alerts: list[dict[str, Any]] = []

    if DEPLOY_REPORT.exists():
        try:
            data = json.loads(DEPLOY_REPORT.read_text())
            drift = data.get("drift_check", {})
            if drift.get("alert_triggered"):
                share = drift.get("share_drifted_features", 0)
                alerts.append({
                    "source": "deployment",
                    "timestamp": drift.get("timestamp", data.get("timestamp", "")),
                    "share_drifted": share,
                    "threshold": drift.get("drift_threshold"),
                    "n_drifted": drift.get("n_drifted_features"),
                    "severity": "warning",
                    "message": f"{share:.1%} of features drifted at deployment time",
                })
        except Exception:
            pass

    if REPORTS_DIR.exists():
        for f in sorted(REPORTS_DIR.glob("drift_summary_*.json"), reverse=True)[:5]:
            try:
                data = json.loads(f.read_text())
                if data.get("alert_triggered"):
                    share = data.get("share_drifted_features", 0)
                    alerts.append({
                        "source": "drift_check",
                        "timestamp": data.get("timestamp", ""),
                        "share_drifted": share,
                        "threshold": data.get("drift_threshold"),
                        "n_drifted": data.get("n_drifted_features"),
                        "severity": "warning",
                        "message": f"{share:.1%} of features drifted",
                    })
            except Exception:
                pass

    return alerts


@router.get("/report")
async def list_reports() -> list[dict[str, Any]]:
    """List available Evidently HTML report files."""
    if not REPORTS_DIR.exists():
        return []
    return [
        {
            "filename": p.name,
            "size_bytes": p.stat().st_size,
            "modified": p.stat().st_mtime,
        }
        for p in sorted(REPORTS_DIR.glob("*.html"), reverse=True)
    ]


@router.get("/report/{filename}")
async def serve_report(filename: str) -> FileResponse:
    path = REPORTS_DIR / filename
    if not path.exists() or path.suffix != ".html":
        raise HTTPException(404, detail=f"Report '{filename}' not found")
    return FileResponse(path, media_type="text/html")
