"""
Model evaluator — comprehensive evaluation report with metrics and plots.

Generates:
  - Full metrics dict (classification or regression)
  - ROC curve  (PNG + CSV for DVC plots)
  - Confusion matrix (PNG + CSV for DVC plots)
  - Feature importance plot (PNG)
  - Learning curve plot (PNG)
  - evaluation_report.json (persisted to reports/models/)

Also compares the new model against the best registered model in MLflow.

Usage::

    evaluator = ModelEvaluator(
        model=fitted_model,
        config=params["evaluation"],
        output_dir=Path("reports/models"),
    )
    metrics = evaluator.evaluate(X_test, y_test)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_curve,
)
from sklearn.model_selection import learning_curve

from src.models.base import BaseModel, ModelError
from src.utils.logging import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def _is_classification(y: pd.Series) -> bool:
    return (
        y.dtype == object
        or y.dtype.name == "category"
        or y.dtype == bool
        or y.nunique() <= 20
    )


# ---------------------------------------------------------------------------
# ModelEvaluator
# ---------------------------------------------------------------------------

class ModelEvaluator:
    """Evaluate a fitted model and persist all outputs.

    Args:
        model:      A fitted BaseModel instance.
        config:     Evaluation config dict from params.yaml (evaluation section).
        output_dir: Directory where plots and reports are saved.
    """

    def __init__(
        self,
        model: BaseModel,
        config: dict[str, Any],
        output_dir: Path,
    ) -> None:
        if not model.is_fitted:
            raise ModelError("Cannot evaluate an unfitted model.")
        self.model = model
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self._threshold: float = float(config.get("threshold", 0.5))
        self._gen_shap: bool = bool(config.get("generate_shap", False))
        self._gen_cm: bool = bool(config.get("generate_confusion_matrix", True))
        self._export_metrics: bool = bool(config.get("export_metrics", True))

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def evaluate(
        self,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        log_to_mlflow: bool = True,
        split_name: str = "test",
    ) -> dict[str, float]:
        """Compute all metrics, generate plots, and save the evaluation report.

        Args:
            X_test:         Test features DataFrame.
            y_test:         Test labels Series.
            log_to_mlflow:  Log metrics to the active MLflow run.
            split_name:     Prefix for MLflow metric names ('test' or 'val').

        Returns:
            Dict of metric name → float value.
        """
        logger.info(
            "Starting model evaluation",
            split=split_name,
            n_samples=len(X_test),
        )

        is_cls = _is_classification(y_test)
        preds = self.model.predict(X_test)

        # Core metrics
        if is_cls:
            metrics = self._classification_metrics(X_test, y_test, preds)
        else:
            metrics = self._regression_metrics(y_test, preds)

        logger.info(
            "Evaluation metrics computed",
            split=split_name,
            **{k: round(v, 4) for k, v in metrics.items()},
        )

        # Plots
        plot_paths: list[str] = []

        if is_cls:
            if self._gen_cm:
                p = self._plot_confusion_matrix(y_test, preds)
                if p:
                    plot_paths.append(p)
            p = self._plot_roc_curve(X_test, y_test)
            if p:
                plot_paths.append(p)

        fi_path = self._plot_feature_importance()
        if fi_path:
            plot_paths.append(fi_path)

        lc_path = self._plot_learning_curve(X_test, y_test, is_cls)
        if lc_path:
            plot_paths.append(lc_path)

        # SHAP
        if self._gen_shap:
            sp = self._plot_shap_summary(X_test)
            if sp:
                plot_paths.append(sp)

        # Persist report JSON
        report: dict[str, Any] = {
            "split": split_name,
            "n_samples": len(X_test),
            "is_classification": is_cls,
            "metrics": metrics,
            "plot_paths": plot_paths,
            "model_version": self.model.model_version,
            "feature_names": self.model.feature_names_,
        }

        if self._export_metrics:
            report_path = self.output_dir / "evaluation_report.json"
            report_path.write_text(json.dumps(report, indent=2))
            logger.info("Evaluation report saved", path=str(report_path))

        # MLflow
        if log_to_mlflow:
            for k, v in metrics.items():
                mlflow.log_metric(f"{split_name}_{k}", v)
            for pp in plot_paths:
                p = Path(pp)
                if p.exists():
                    mlflow.log_artifact(str(p), artifact_path="evaluation")

        return metrics

    def compare_with_registry(
        self,
        registry_name: str,
        current_metrics: dict[str, float],
        primary_metric: str = "f1_weighted",
    ) -> dict[str, Any]:
        """Compare current model metrics against the best registered version.

        Returns dict with keys: ``is_improvement``, ``current_score``,
        ``previous_score``, ``delta``.
        """
        try:
            client = mlflow.tracking.MlflowClient()
            versions = client.search_model_versions(f"name='{registry_name}'")
            if not versions:
                logger.info("No previous model versions found in registry", name=registry_name)
                return {"is_improvement": True, "current_score": current_metrics.get(primary_metric), "previous_score": None, "delta": None}

            # Find the best previous score from run metrics
            best_prev_score: float | None = None
            for v in versions:
                run = mlflow.get_run(v.run_id)
                key = f"test_{primary_metric}"
                val = run.data.metrics.get(key) or run.data.metrics.get(primary_metric)
                if val is not None:
                    if best_prev_score is None or val > best_prev_score:
                        best_prev_score = val

            current_score = current_metrics.get(primary_metric)
            if current_score is None or best_prev_score is None:
                return {"is_improvement": True, "current_score": current_score, "previous_score": best_prev_score, "delta": None}

            delta = current_score - best_prev_score
            is_improvement = delta > 0

            logger.info(
                "Registry comparison",
                current=round(current_score, 4),
                previous=round(best_prev_score, 4),
                delta=round(delta, 4),
                is_improvement=is_improvement,
            )
            return {
                "is_improvement": is_improvement,
                "current_score": current_score,
                "previous_score": best_prev_score,
                "delta": delta,
            }

        except Exception as exc:  # noqa: BLE001
            logger.warning("Registry comparison failed", error=str(exc))
            return {"is_improvement": True, "current_score": current_metrics.get(primary_metric), "previous_score": None, "delta": None}

    # ------------------------------------------------------------------
    # Metric computation
    # ------------------------------------------------------------------

    def _classification_metrics(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        preds: np.ndarray,
    ) -> dict[str, float]:
        metrics: dict[str, float] = {
            "accuracy": float(accuracy_score(y, preds)),
            "f1_weighted": float(f1_score(y, preds, average="weighted", zero_division=0)),
            "precision_weighted": float(precision_score(y, preds, average="weighted", zero_division=0)),
            "recall_weighted": float(recall_score(y, preds, average="weighted", zero_division=0)),
        }
        try:
            proba = self.model.predict_proba(X)
            n_cls = proba.shape[1] if proba.ndim > 1 else 2
            if n_cls == 2:
                from sklearn.metrics import roc_auc_score
                metrics["roc_auc"] = float(roc_auc_score(y, proba[:, 1]))
            else:
                from sklearn.metrics import roc_auc_score
                metrics["roc_auc"] = float(
                    roc_auc_score(y, proba, multi_class="ovr", average="weighted")
                )
        except Exception as exc:  # noqa: BLE001
            logger.debug("ROC-AUC skipped", reason=str(exc))
        return metrics

    def _regression_metrics(self, y: pd.Series, preds: np.ndarray) -> dict[str, float]:
        return {
            "rmse": _rmse(y.values, preds),
            "mae": float(mean_absolute_error(y, preds)),
            "r2": float(r2_score(y, preds)),
        }

    # ------------------------------------------------------------------
    # Plot generators
    # ------------------------------------------------------------------

    def _plot_confusion_matrix(
        self, y_true: pd.Series, y_pred: np.ndarray
    ) -> str | None:
        try:
            labels = sorted(y_true.unique())
            cm = confusion_matrix(y_true, y_pred, labels=labels)

            # PNG plot
            fig, ax = plt.subplots(figsize=(max(6, len(labels)), max(5, len(labels) - 1)))
            disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
            disp.plot(ax=ax, colorbar=True, cmap="Blues")
            ax.set_title("Confusion Matrix")
            fig.tight_layout()
            png_path = self.output_dir / "confusion_matrix.png"
            fig.savefig(png_path, dpi=120)
            plt.close(fig)

            # CSV for DVC plots
            rows = []
            for i, actual in enumerate(labels):
                for j, predicted in enumerate(labels):
                    rows.append({"actual": str(actual), "predicted": str(predicted), "count": int(cm[i, j])})
            csv_path = self.output_dir / "confusion_matrix.csv"
            pd.DataFrame(rows).to_csv(csv_path, index=False)

            logger.debug("Confusion matrix saved", path=str(png_path))
            return str(png_path)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Confusion matrix plot failed", error=str(exc))
            return None

    def _plot_roc_curve(
        self, X: pd.DataFrame, y_true: pd.Series
    ) -> str | None:
        try:
            proba = self.model.predict_proba(X)
            n_cls = proba.shape[1] if proba.ndim > 1 else 2
            if n_cls != 2:
                logger.debug("ROC curve skipped for multiclass")
                return None

            y_score = proba[:, 1]
            fpr, tpr, _ = roc_curve(y_true, y_score)
            roc_auc_val = auc(fpr, tpr)

            # PNG
            fig, ax = plt.subplots(figsize=(7, 6))
            ax.plot(fpr, tpr, lw=2, label=f"AUC = {roc_auc_val:.3f}")
            ax.plot([0, 1], [0, 1], "k--", lw=1)
            ax.set_xlabel("False Positive Rate")
            ax.set_ylabel("True Positive Rate")
            ax.set_title("ROC Curve")
            ax.legend(loc="lower right")
            fig.tight_layout()
            png_path = self.output_dir / "roc_curve.png"
            fig.savefig(png_path, dpi=120)
            plt.close(fig)

            # CSV for DVC plots
            csv_path = self.output_dir / "roc_curve.csv"
            pd.DataFrame({"fpr": fpr, "tpr": tpr}).to_csv(csv_path, index=False)

            logger.debug("ROC curve saved", path=str(png_path), auc=round(roc_auc_val, 4))
            return str(png_path)
        except Exception as exc:  # noqa: BLE001
            logger.warning("ROC curve plot failed", error=str(exc))
            return None

    def _plot_feature_importance(self) -> str | None:
        try:
            importances = self.model.feature_importances
            if not importances:
                return None

            sorted_items = sorted(importances.items(), key=lambda kv: kv[1], reverse=True)
            top_n = min(20, len(sorted_items))
            names = [k for k, _ in sorted_items[:top_n]]
            scores = [v for _, v in sorted_items[:top_n]]

            fig, ax = plt.subplots(figsize=(9, max(4, top_n * 0.35)))
            y_pos = np.arange(top_n)
            ax.barh(y_pos, scores[::-1], align="center")
            ax.set_yticks(y_pos)
            ax.set_yticklabels(names[::-1], fontsize=8)
            ax.set_xlabel("Importance")
            ax.set_title("Feature Importances (top 20)")
            fig.tight_layout()
            path = self.output_dir / "feature_importance.png"
            fig.savefig(path, dpi=120)
            plt.close(fig)

            logger.debug("Feature importance plot saved", path=str(path))
            return str(path)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Feature importance plot failed", error=str(exc))
            return None

    def _plot_learning_curve(
        self, X: pd.DataFrame, y: pd.Series, is_cls: bool
    ) -> str | None:
        try:
            inner = self.model._model
            if inner is None:
                return None

            # Use a small subset to keep it fast
            n_samples = min(len(X), 2000)
            X_sub = X.iloc[:n_samples]
            y_sub = y.iloc[:n_samples]

            scorer = "f1_weighted" if is_cls else "r2"
            train_sizes, train_scores, val_scores = learning_curve(
                inner,
                X_sub.values,
                y_sub.values,
                cv=3,
                scoring=scorer,
                n_jobs=-1,
                train_sizes=np.linspace(0.2, 1.0, 5),
            )

            train_mean = np.mean(train_scores, axis=1)
            train_std = np.std(train_scores, axis=1)
            val_mean = np.mean(val_scores, axis=1)
            val_std = np.std(val_scores, axis=1)

            fig, ax = plt.subplots(figsize=(8, 5))
            ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.1)
            ax.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, alpha=0.1)
            ax.plot(train_sizes, train_mean, "o-", label="Training score")
            ax.plot(train_sizes, val_mean, "o-", label="CV score")
            ax.set_xlabel("Training samples")
            ax.set_ylabel(scorer)
            ax.set_title("Learning Curve")
            ax.legend(loc="lower right")
            fig.tight_layout()
            path = self.output_dir / "learning_curve.png"
            fig.savefig(path, dpi=120)
            plt.close(fig)

            logger.debug("Learning curve saved", path=str(path))
            return str(path)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Learning curve plot failed", error=str(exc))
            return None

    def _plot_shap_summary(self, X: pd.DataFrame) -> str | None:
        try:
            import shap  # optional dependency

            inner = self.model._model
            X_sample = X.iloc[: min(200, len(X))]
            X_arr = X_sample.values

            explainer: Any
            if hasattr(inner, "predict_proba") or hasattr(inner, "feature_importances_"):
                explainer = shap.TreeExplainer(inner)
                shap_values = explainer.shap_values(X_arr)
            elif hasattr(inner, "coef_"):
                explainer = shap.LinearExplainer(inner, X_arr)
                shap_values = explainer.shap_values(X_arr)
            else:
                return None

            # For multiclass, take the first class or sum of abs values
            if isinstance(shap_values, list):
                sv = np.abs(np.array(shap_values)).mean(axis=0)
            else:
                sv = shap_values

            fig, ax = plt.subplots(figsize=(9, 5))
            feature_names = self.model.feature_names_[: X_sample.shape[1]]
            mean_abs = np.abs(sv).mean(axis=0)
            top_n = min(20, len(feature_names))
            idx = np.argsort(mean_abs)[-top_n:]
            ax.barh(np.arange(top_n), mean_abs[idx])
            ax.set_yticks(np.arange(top_n))
            ax.set_yticklabels([feature_names[i] for i in idx], fontsize=8)
            ax.set_xlabel("Mean |SHAP value|")
            ax.set_title("SHAP Feature Importance")
            fig.tight_layout()
            path = self.output_dir / "shap_summary.png"
            fig.savefig(path, dpi=120)
            plt.close(fig)

            logger.debug("SHAP summary saved", path=str(path))
            return str(path)
        except Exception as exc:  # noqa: BLE001
            logger.warning("SHAP summary failed", error=str(exc))
            return None
