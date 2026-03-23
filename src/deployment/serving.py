"""
Model serving — FastAPI application for online inference.

Endpoints:
  GET  /health          — liveness check
  GET  /info            — model metadata from model_card.json
  POST /predict         — single-record inference
  POST /predict/batch   — batch inference
"""

from __future__ import annotations

# TODO: from fastapi import FastAPI, HTTPException
# TODO: from pydantic import BaseModel as PydanticModel
# TODO: import joblib
# TODO: from src.utils.logging import get_logger
# logger = get_logger(__name__)

# app = FastAPI(title="ML Lifecycle Agent — Model Server")


class PredictionRequest:
    """Pydantic model for a single prediction request."""
    # TODO: define fields dynamically from feature_schema.json
    pass


class PredictionResponse:
    """Pydantic model for a prediction response."""
    # TODO: prediction: float | int | str
    # TODO: probability: float | None
    # TODO: model_version: str
    pass


class ModelServer:
    """Load a packaged model bundle and expose a FastAPI app.

    Args:
        bundle_path: Path to the packaged model directory.
        host: Bind address.
        port: Bind port.
    """

    def __init__(self, bundle_path: str, host: str = "0.0.0.0", port: int = 8080) -> None:
        # TODO: load model.pkl, preprocessor.pkl, feature_schema.json
        # TODO: build FastAPI routes
        raise NotImplementedError

    def start(self) -> None:
        """Start uvicorn server (blocking)."""
        # TODO: uvicorn.run(app, host=host, port=port)
        raise NotImplementedError
