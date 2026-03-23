"""Pipeline router — trigger, monitor, and stream logs for ML lifecycle runs."""

from __future__ import annotations

import asyncio
import datetime
import threading
import uuid
from typing import Any

from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel as PydanticBase

from src.utils.logging import get_logger

logger = get_logger(__name__)
router = APIRouter(prefix="/pipeline", tags=["pipeline"])

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_STAGES = ("ingest", "features", "train", "deploy")
_STAGE_METHOD: dict[str, str] = {
    "ingest": "ingest",
    "features": "run_eda",
    "train": "train",
    "deploy": "deploy",
}


# ---------------------------------------------------------------------------
# Run state
# ---------------------------------------------------------------------------

class _RunState:
    def __init__(self, run_id: str, source: str, target: str, stages: list[str]) -> None:
        self.run_id = run_id
        self.source = source
        self.target = target
        self.stages = stages
        self.stage_info: dict[str, dict[str, Any]] = {
            s: {"name": s, "status": "pending", "elapsed": None, "metrics": {}, "error": None}
            for s in stages
        }
        self.overall_status = "running"
        self.logs: list[str] = []
        self.error: str | None = None
        self.started_at = datetime.datetime.utcnow().isoformat() + "Z"
        self.finished_at: str | None = None
        self._lock = threading.Lock()

    def append_log(self, line: str) -> None:
        with self._lock:
            self.logs.append(line)

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "run_id": self.run_id,
                "source": self.source,
                "target": self.target,
                "stages": list(self.stage_info.values()),
                "status": self.overall_status,
                "error": self.error,
                "started_at": self.started_at,
                "finished_at": self.finished_at,
                "log_count": len(self.logs),
            }


_runs: dict[str, _RunState] = {}


# ---------------------------------------------------------------------------
# Background runner
# ---------------------------------------------------------------------------

def _run_pipeline(state: _RunState) -> None:
    from loguru import logger as _loguru  # noqa: PLC0415

    sink_id = _loguru.add(
        lambda msg: state.append_log(str(msg).strip()),
        format="{time:HH:mm:ss} | {level:<8} | {message}",
        colorize=False,
        level="INFO",
    )

    try:
        from src.agent.orchestrator import MLLifecycleAgent  # noqa: PLC0415

        agent = MLLifecycleAgent(source=state.source, target=state.target, log_level="INFO")

        for stage in state.stages:
            method_name = _STAGE_METHOD[stage]
            state.stage_info[stage]["status"] = "running"
            state.append_log(f">> [{stage.upper()}] Starting")
            try:
                metrics = getattr(agent, method_name)()
                state.stage_info[stage]["status"] = "completed"
                state.stage_info[stage]["metrics"] = metrics or {}
                state.append_log(f"OK [{stage.upper()}] Completed")
            except Exception as exc:
                state.stage_info[stage]["status"] = "failed"
                state.stage_info[stage]["error"] = str(exc)
                state.overall_status = "failed"
                state.error = f"Stage '{stage}' failed: {exc}"
                state.append_log(f"FAIL [{stage.upper()}] {exc}")
                return

        state.overall_status = "completed"
        state.append_log("Pipeline finished successfully")

    except Exception as exc:
        state.overall_status = "failed"
        state.error = str(exc)
        state.append_log(f"Pipeline error: {exc}")
        logger.error("Unhandled pipeline error", run_id=state.run_id, error=str(exc))
    finally:
        state.finished_at = datetime.datetime.utcnow().isoformat() + "Z"
        try:
            _loguru.remove(sink_id)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Request model
# ---------------------------------------------------------------------------

class RunRequest(PydanticBase):
    source: str = "data/raw/sample.csv"
    target: str = "churn"
    stages: list[str] = ["ingest", "features", "train", "deploy"]


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.post("/run")
async def run_pipeline(req: RunRequest) -> dict[str, Any]:
    bad = [s for s in req.stages if s not in VALID_STAGES]
    if bad:
        raise HTTPException(400, detail=f"Unknown stages: {bad}. Valid: {list(VALID_STAGES)}")

    run_id = uuid.uuid4().hex[:8]
    state = _RunState(run_id, req.source, req.target, req.stages)
    _runs[run_id] = state

    threading.Thread(target=_run_pipeline, args=(state,), daemon=True).start()
    logger.info("Pipeline run started", run_id=run_id, stages=req.stages)
    return {"run_id": run_id, "status": "running", "started_at": state.started_at}


@router.get("/runs")
async def list_runs() -> list[dict[str, Any]]:
    return [s.to_dict() for s in reversed(list(_runs.values()))]


@router.get("/status/{run_id}")
async def pipeline_status(run_id: str) -> dict[str, Any]:
    state = _runs.get(run_id)
    if not state:
        raise HTTPException(404, detail=f"Run '{run_id}' not found")
    return state.to_dict()


@router.websocket("/logs/{run_id}")
async def stream_logs(ws: WebSocket, run_id: str) -> None:
    await ws.accept()
    state = _runs.get(run_id)
    if not state:
        await ws.send_text("ERROR: run not found")
        await ws.close()
        return

    sent = 0
    try:
        while True:
            with state._lock:
                batch = state.logs[sent:]
                sent += len(batch)
            for line in batch:
                await ws.send_text(line)
            if state.overall_status in ("completed", "failed") and sent >= len(state.logs):
                await ws.send_text("__DONE__")
                break
            await asyncio.sleep(0.4)
    except WebSocketDisconnect:
        pass
