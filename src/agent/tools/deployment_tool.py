"""
Claude tool definition: model deployment & monitoring.

Exposes tool schemas and handler functions for packaging, serving,
and drift monitoring of trained models.
"""

from __future__ import annotations

# TODO: from src.deployment.packager import ModelPackager
# TODO: from src.deployment.serving import ModelServer
# TODO: from src.deployment.monitoring import DriftMonitor

TOOL_SCHEMA: dict = {
    "name": "deploy_model",
    "description": (
        "Package a trained model, start a FastAPI serving endpoint, "
        "and optionally enable data drift monitoring with Evidently."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "model_path": {
                "type": "string",
                "description": "Path to the trained model artifact (.pkl or MLflow URI).",
            },
            "target_environment": {
                "type": "string",
                "enum": ["local", "aws", "gcp", "azure"],
                "description": "Deployment target environment.",
                "default": "local",
            },
            "enable_monitoring": {
                "type": "boolean",
                "description": "Attach drift monitoring to the serving endpoint.",
                "default": False,
            },
            "reference_data_path": {
                "type": "string",
                "description": "Path to reference dataset for drift baseline (required when enable_monitoring=true).",
            },
        },
        "required": ["model_path"],
    },
}


def handle_deploy_model(tool_input: dict) -> str:
    """Package and deploy the model, returning the endpoint URL."""
    # TODO: ModelPackager(...).package()
    # TODO: ModelServer(...).start()
    # TODO: DriftMonitor(...).attach() if enable_monitoring
    raise NotImplementedError
