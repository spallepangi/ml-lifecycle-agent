"""
FastAPI model server — load a packaged bundle and serve predictions.

Endpoints
---------
  GET  /health          — liveness + model metadata
  GET  /metrics         — serving counters (requests, errors, avg latency)
  POST /predict         — single-record inference
  POST /predict/batch   — batch inference (list of records)

Usage (module-level app — pick up BUNDLE_PATH from env)::

    uvicorn src.deployment.server:app --host 0.0.0.0 --port 8080

Or via ModelServer wrapper (blocking)::

    from src.deployment.server import ModelServer
    ModelServer(bundle_path="models/serving", port=8080).start()

Or programmatic (e.g. tests)::

    from src.deployment.server import create_app
    app = create_app("models/serving")
    client = TestClient(app)
"""

from __future__ import annotations

import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel as PydanticBase, Field

from src.utils.logging import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Serving state — shared across requests (thread-safe counters)
# ---------------------------------------------------------------------------

class _ServingState:
    """Mutable server state: loaded artefacts and request counters."""

    def __init__(self) -> None:
        self.model: Any = None                      # fitted BaseModel
        self.schema: dict[str, Any] = {}            # feature_schema.json content
        self.card: dict[str, Any] = {}              # model_card.json content
        self.feature_names: list[str] = []
        self.bundle_path: str = ""

        # Counters (protected by lock)
        self._lock = threading.Lock()
        self._request_count: int = 0
        self._error_count: int = 0
        self._total_latency_ms: float = 0.0

    # --- counter helpers ---

    def record_request(self, latency_ms: float, error: bool = False) -> None:
        with self._lock:
            self._request_count += 1
            self._total_latency_ms += latency_ms
            if error:
                self._error_count += 1

    def get_metrics(self) -> dict[str, float]:
        with self._lock:
            n = self._request_count
            return {
                "request_count": n,
                "error_count": self._error_count,
                "error_rate": (self._error_count / n) if n > 0 else 0.0,
                "avg_latency_ms": (self._total_latency_ms / n) if n > 0 else 0.0,
            }


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------

class PredictRequest(PydanticBase):
    """Single-record prediction request.

    ``features`` is a dict of ``{column_name: value}``.
    Missing numeric columns default to 0.0.
    """
    features: dict[str, Any] = Field(..., description="Feature name → value mapping")


class PredictResponse(PydanticBase):
    prediction: Any = Field(..., description="Predicted class label or regression value")
    probability: float | None = Field(None, description="Max class probability (classifiers only)")
    model_version: str
    model_type: str


class BatchPredictRequest(PydanticBase):
    records: list[dict[str, Any]] = Field(..., description="List of feature dicts")


class BatchPredictResponse(PydanticBase):
    predictions: list[Any]
    probabilities: list[float | None]
    n_records: int
    model_version: str


# ---------------------------------------------------------------------------
# Bundle loader
# ---------------------------------------------------------------------------

def _load_bundle(bundle_path: str | Path) -> _ServingState:
    bundle_path = Path(bundle_path)
    state = _ServingState()
    state.bundle_path = str(bundle_path)

    model_pkl = bundle_path / "model.pkl"
    schema_json = bundle_path / "feature_schema.json"
    card_json = bundle_path / "model_card.json"

    if not model_pkl.exists():
        raise FileNotFoundError(f"model.pkl not found in bundle: {bundle_path}")

    import json
    state.model = joblib.load(model_pkl)
    state.schema = json.loads(schema_json.read_text()) if schema_json.exists() else {}
    state.card = json.loads(card_json.read_text()) if card_json.exists() else {}
    state.feature_names = state.schema.get(
        "feature_names",
        getattr(state.model, "feature_names_", []),
    )

    logger.info(
        "Model bundle loaded",
        bundle=str(bundle_path),
        n_features=len(state.feature_names),
        version=getattr(state.model, "model_version", "unknown"),
    )
    return state


# ---------------------------------------------------------------------------
# Inference helpers
# ---------------------------------------------------------------------------

def _build_feature_row(
    raw: dict[str, Any], feature_names: list[str]
) -> list[list[float]]:
    """Convert a raw feature dict to an ordered numeric row."""
    import numpy as np
    row = [float(raw.get(col, 0.0)) for col in feature_names]
    return [row]


def _run_inference(
    state: _ServingState, raw: dict[str, Any]
) -> tuple[Any, float | None]:
    """Return (prediction, probability) for one record."""
    import pandas as pd
    df = pd.DataFrame(_build_feature_row(raw, state.feature_names), columns=state.feature_names)
    pred = state.model.predict(df)[0]
    prob: float | None = None
    try:
        proba = state.model.predict_proba(df)
        prob = float(proba[0].max())
    except Exception:  # noqa: BLE001
        pass
    return pred, prob


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------

def create_app(bundle_path: str | Path) -> FastAPI:
    """Create and configure a FastAPI application for a given bundle path.

    Args:
        bundle_path: Directory containing model.pkl, feature_schema.json,
                     and model_card.json.

    Returns:
        Configured FastAPI application (not yet running).
    """
    _state: _ServingState | None = None

    @asynccontextmanager
    async def lifespan(app: FastAPI):  # noqa: ANN001
        nonlocal _state
        _state = _load_bundle(bundle_path)
        yield

    app = FastAPI(
        title="ML Lifecycle Agent — Model Server",
        description="Serve predictions from a packaged ML model bundle.",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Mount dashboard routers
    from src.deployment.routers.pipeline import router as pipeline_router
    from src.deployment.routers.datasets import router as datasets_router
    from src.deployment.routers.experiments import router as experiments_router
    from src.deployment.routers.monitoring import router as monitoring_router

    app.include_router(pipeline_router)
    app.include_router(datasets_router)
    app.include_router(experiments_router)
    app.include_router(monitoring_router)

    # ------------------------------------------------------------------
    # GET /health
    # ------------------------------------------------------------------

    @app.get("/health")
    async def health() -> JSONResponse:
        if _state is None or _state.model is None:
            raise HTTPException(status_code=503, detail="Model not loaded")
        return JSONResponse({
            "status": "ok",
            "model_version": getattr(_state.model, "model_version", "unknown"),
            "model_type": type(_state.model).__name__,
            "n_features": len(_state.feature_names),
            "bundle_path": _state.bundle_path,
        })

    # ------------------------------------------------------------------
    # GET /metrics
    # ------------------------------------------------------------------

    @app.get("/metrics")
    async def serving_metrics() -> JSONResponse:
        if _state is None:
            raise HTTPException(status_code=503, detail="Model not loaded")
        return JSONResponse(_state.get_metrics())

    # ------------------------------------------------------------------
    # GET /schema
    # ------------------------------------------------------------------

    @app.get("/schema")
    async def schema() -> JSONResponse:
        if _state is None or _state.model is None:
            raise HTTPException(status_code=503, detail="Model not loaded")
        return JSONResponse({
            "feature_names": _state.feature_names,
            "feature_schema": _state.schema.get("features", []),
            "n_features": len(_state.feature_names),
            "target": _state.schema.get("target", "unknown"),
            "model_type": _state.schema.get("model_type", type(_state.model).__name__),
            "task": _state.schema.get("task", "unknown"),
        })

    # ------------------------------------------------------------------
    # POST /predict
    # ------------------------------------------------------------------

    @app.post("/predict", response_model=PredictResponse)
    async def predict(request: PredictRequest) -> PredictResponse:
        if _state is None or _state.model is None:
            raise HTTPException(status_code=503, detail="Model not loaded")

        t0 = time.perf_counter()
        error = False
        try:
            pred, prob = _run_inference(_state, request.features)
            elapsed_ms = (time.perf_counter() - t0) * 1000

            logger.debug(
                "Prediction served",
                prediction=pred,
                probability=prob,
                latency_ms=round(elapsed_ms, 2),
            )
            return PredictResponse(
                prediction=pred if isinstance(pred, (int, float, str)) else str(pred),
                probability=prob,
                model_version=getattr(_state.model, "model_version", "unknown"),
                model_type=type(_state.model).__name__,
            )
        except Exception as exc:
            error = True
            logger.warning("Prediction failed", error=str(exc))
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        finally:
            elapsed_ms = (time.perf_counter() - t0) * 1000
            _state.record_request(elapsed_ms, error=error)

    # ------------------------------------------------------------------
    # POST /predict/batch
    # ------------------------------------------------------------------

    @app.post("/predict/batch", response_model=BatchPredictResponse)
    async def predict_batch(request: BatchPredictRequest) -> BatchPredictResponse:
        if _state is None or _state.model is None:
            raise HTTPException(status_code=503, detail="Model not loaded")
        if not request.records:
            raise HTTPException(status_code=422, detail="records list is empty")

        t0 = time.perf_counter()
        error = False
        try:
            preds: list[Any] = []
            probs: list[float | None] = []
            for record in request.records:
                p, pr = _run_inference(_state, record)
                preds.append(p if isinstance(p, (int, float, str)) else str(p))
                probs.append(pr)

            elapsed_ms = (time.perf_counter() - t0) * 1000
            logger.debug(
                "Batch prediction served",
                n_records=len(request.records),
                latency_ms=round(elapsed_ms, 2),
            )
            return BatchPredictResponse(
                predictions=preds,
                probabilities=probs,
                n_records=len(preds),
                model_version=getattr(_state.model, "model_version", "unknown"),
            )
        except HTTPException:
            raise
        except Exception as exc:
            error = True
            logger.warning("Batch prediction failed", error=str(exc))
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        finally:
            elapsed_ms = (time.perf_counter() - t0) * 1000
            _state.record_request(elapsed_ms, error=error)

    return app


# ---------------------------------------------------------------------------
# Module-level app — used by `uvicorn src.deployment.server:app`
# ---------------------------------------------------------------------------

_DEFAULT_BUNDLE = os.environ.get("BUNDLE_PATH", "models/serving")
app = create_app(_DEFAULT_BUNDLE)


# ---------------------------------------------------------------------------
# ModelServer — convenience wrapper for programmatic startup
# ---------------------------------------------------------------------------

class ModelServer:
    """Load a packaged model bundle and start a uvicorn server.

    Args:
        bundle_path: Directory containing the model bundle.
        host:        Bind address (default ``0.0.0.0``).
        port:        Bind port (default ``8080``).
    """

    def __init__(
        self,
        bundle_path: str | Path = "models/serving",
        host: str = "0.0.0.0",
        port: int = 8080,
    ) -> None:
        self.bundle_path = Path(bundle_path)
        self.host = host
        self.port = port
        self.app = create_app(bundle_path)

    def start(self) -> None:
        """Start uvicorn server (blocking)."""
        import uvicorn
        logger.info("Starting model server", host=self.host, port=self.port)
        uvicorn.run(self.app, host=self.host, port=self.port)
