"""
Model packager — bundle model + metadata into a self-contained serving artifact.

Bundle layout (models/serving/)
--------------------------------
  model.pkl            — joblib-serialised BaseModel wrapper
  feature_schema.json  — ordered feature list with dtypes, task type, target name
  model_card.json      — full metadata (metrics, version, run IDs, hash)
  model_card.md        — human-readable model card

Usage::

    packager = ModelPackager(
        model_path=Path("models/trained/model.pkl"),
        config=params["mlflow"],
        output_dir=Path("models/serving"),
    )
    bundle_path, bundle_info = packager.package(
        metrics=test_metrics,
        eval_report_path=Path("reports/models/evaluation_report.json"),
        selected_features_path=Path("reports/features/selected_features.json"),
    )
"""

from __future__ import annotations

import datetime
import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import mlflow

from src.models.base import BaseModel, ModelError
from src.utils.logging import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# ModelPackager
# ---------------------------------------------------------------------------

class ModelPackager:
    """Load, validate, and bundle a trained model for serving.

    Args:
        model_path: Path to the serialised BaseModel (models/trained/model.pkl).
                    If ``load_from_registry=True`` this is the fallback.
        config:     MLflow config dict from params.yaml.
        output_dir: Destination directory for the bundle (models/serving/).
    """

    def __init__(
        self,
        model_path: Path,
        config: dict[str, Any],
        output_dir: Path,
    ) -> None:
        self.model_path = Path(model_path)
        self.config = config
        self.output_dir = Path(output_dir)

        self._registry_name: str = config.get("model_registry_name", "ml-lifecycle-model")
        self._experiment_name: str = config.get("experiment_name", "ml-lifecycle-default")

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def package(
        self,
        metrics: dict[str, float] | None = None,
        eval_report_path: Path | None = None,
        selected_features_path: Path | None = None,
        load_from_registry: bool = False,
        mlflow_run_id: str | None = None,
    ) -> tuple[Path, dict[str, Any]]:
        """Assemble the model bundle and write all artefacts.

        Args:
            metrics:                 Test metrics dict (name → float).
            eval_report_path:        Path to evaluation_report.json (optional).
            selected_features_path:  Path to selected_features.json (optional).
            load_from_registry:      If True, load best Staging model from MLflow.
            mlflow_run_id:           Tag with the originating MLflow run ID.

        Returns:
            (bundle_path, bundle_info_dict)
        """
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # ---- Load model ----
        model = self._load_model(load_from_registry)
        logger.info(
            "Model loaded for packaging",
            version=model.model_version,
            n_features=len(model.feature_names_),
        )

        # ---- Load supplementary info ----
        eval_report: dict[str, Any] = {}
        if eval_report_path and Path(eval_report_path).exists():
            eval_report = json.loads(Path(eval_report_path).read_text())

        selected_info: dict[str, Any] = {}
        if selected_features_path and Path(selected_features_path).exists():
            selected_info = json.loads(Path(selected_features_path).read_text())

        resolved_metrics: dict[str, float] = metrics or eval_report.get("metrics", {})

        # ---- Serialise model ----
        model_pkl_path = self.output_dir / "model.pkl"
        joblib.dump(model, model_pkl_path)
        bundle_hash = self._sha256(model_pkl_path)
        logger.debug("Model serialised", path=str(model_pkl_path), sha256=bundle_hash[:16] + "…")

        # ---- feature_schema.json ----
        schema = self._build_feature_schema(model, selected_info)
        schema_path = self.output_dir / "feature_schema.json"
        schema_path.write_text(json.dumps(schema, indent=2))

        # ---- model_card.json ----
        card = self._build_model_card(
            model=model,
            schema=schema,
            metrics=resolved_metrics,
            bundle_hash=bundle_hash,
            eval_report=eval_report,
            selected_info=selected_info,
            mlflow_run_id=mlflow_run_id,
        )
        card_json_path = self.output_dir / "model_card.json"
        card_json_path.write_text(json.dumps(card, indent=2))

        # ---- model_card.md ----
        md_path = Path("reports/models/model_card.md")
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(self._render_model_card_md(card))

        bundle_info: dict[str, Any] = {
            "bundle_path": str(self.output_dir),
            "bundle_hash": bundle_hash,
            "model_version": model.model_version,
            "model_type": card.get("model_type", "unknown"),
            "n_features": len(model.feature_names_),
            "packaged_at": card["packaged_at"],
            "mlflow_run_id": mlflow_run_id,
        }

        logger.info(
            "Model bundle ready",
            path=str(self.output_dir),
            hash=bundle_hash[:16] + "…",
            n_features=len(model.feature_names_),
        )
        return self.output_dir, bundle_info

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load_model(self, from_registry: bool) -> BaseModel:
        """Load the BaseModel — registry first, fallback to file."""
        if from_registry:
            try:
                model = self._load_from_registry()
                logger.info("Model loaded from MLflow Registry", stage="Staging")
                return model
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Registry load failed, falling back to model.pkl",
                    error=str(exc),
                )

        if not self.model_path.exists():
            raise ModelError(f"Model file not found: {self.model_path}")
        model = joblib.load(self.model_path)
        logger.info("Model loaded from file", path=str(self.model_path))
        return model

    def _load_from_registry(self) -> BaseModel:
        """Download the Staging model from the MLflow Model Registry."""
        client = mlflow.tracking.MlflowClient()
        versions = client.search_model_versions(
            f"name='{self._registry_name}'"
        )
        # Prefer Staging, fall back to any available version
        staging = [v for v in versions if v.current_stage == "Staging"]
        chosen = staging[0] if staging else (versions[0] if versions else None)
        if chosen is None:
            raise ModelError(f"No versions found in registry '{self._registry_name}'")
        pyfunc = mlflow.pyfunc.load_model(f"runs:/{chosen.run_id}/model")
        # Unwrap if possible
        inner = getattr(pyfunc, "_model_impl", pyfunc)
        if not isinstance(inner, BaseModel):
            raise ModelError("Registry model is not a BaseModel — use file path instead")
        return inner

    def _build_feature_schema(
        self, model: BaseModel, selected_info: dict[str, Any]
    ) -> dict[str, Any]:
        features = [
            {"name": f, "dtype": "float64"}
            for f in model.feature_names_
        ]
        return {
            "features": features,
            "feature_names": model.feature_names_,
            "n_features": len(model.feature_names_),
            "target": model.training_metadata_.get("target_name", "target"),
            "model_type": type(model).__name__,
            "task": model.training_metadata_.get("task", "classification"),
            "selection_method": selected_info.get("selection_method", "unknown"),
        }

    def _build_model_card(
        self,
        model: BaseModel,
        schema: dict[str, Any],
        metrics: dict[str, float],
        bundle_hash: str,
        eval_report: dict[str, Any],
        selected_info: dict[str, Any],
        mlflow_run_id: str | None,
    ) -> dict[str, Any]:
        return {
            "model_type": type(model).__name__,
            "model_version": model.model_version,
            "packaged_at": datetime.datetime.utcnow().isoformat() + "Z",
            "mlflow_run_id": mlflow_run_id,
            "mlflow_experiment": self._experiment_name,
            "bundle_hash": bundle_hash,
            "metrics": {k: round(v, 6) for k, v in metrics.items()},
            "feature_names": model.feature_names_,
            "n_features": len(model.feature_names_),
            "training_data_info": {
                "n_train_samples": model.training_metadata_.get("n_train_samples"),
                "target_name": model.training_metadata_.get("target_name"),
                "fit_timestamp": model.training_metadata_.get("fit_timestamp"),
            },
            "hyperparameters": model.get_params(),
            "intended_use": (
                "Binary/multiclass classification or regression on tabular data. "
                "Predictions are for decision-support only and should be reviewed by domain experts."
            ),
            "limitations": (
                "Model performance may degrade on data that differs significantly "
                "from the training distribution. Monitor drift regularly."
            ),
            "n_drifted_features_at_package_time": selected_info.get("n_selected", 0),
        }

    @staticmethod
    def _render_model_card_md(card: dict[str, Any]) -> str:
        metrics_rows = "\n".join(
            f"| {k} | {v:.4f} |" for k, v in card.get("metrics", {}).items()
        )
        param_rows = "\n".join(
            f"| {k} | {v} |" for k, v in card.get("hyperparameters", {}).items()
            if v is not None
        )
        feat_list = "\n".join(f"- {f}" for f in card.get("feature_names", [])[:20])
        more_feats = ""
        if len(card.get("feature_names", [])) > 20:
            more_feats = f"\n_…and {len(card['feature_names']) - 20} more_"

        return f"""# Model Card

## Overview
| Field | Value |
|---|---|
| Model type | {card['model_type']} |
| Model version | {card['model_version']} |
| Packaged at | {card['packaged_at']} |
| MLflow run | {card.get('mlflow_run_id', 'N/A')} |
| Bundle hash (SHA-256) | `{card['bundle_hash'][:32]}…` |

## Metrics
| Metric | Value |
|---|---|
{metrics_rows}

## Hyperparameters
| Parameter | Value |
|---|---|
{param_rows}

## Features ({card['n_features']} total)
{feat_list}{more_feats}

## Training Data
| Field | Value |
|---|---|
| Training samples | {card['training_data_info'].get('n_train_samples', 'N/A')} |
| Target column | {card['training_data_info'].get('target_name', 'N/A')} |
| Fit timestamp | {card['training_data_info'].get('fit_timestamp', 'N/A')} |

## Intended Use
{card['intended_use']}

## Limitations
{card['limitations']}
"""

    @staticmethod
    def _sha256(path: Path) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
