"""
ML Lifecycle Orchestrator
=========================
Single entry point for running the full ML lifecycle pipeline.

Usage::

    from src.agent.orchestrator import MLLifecycleAgent

    agent = MLLifecycleAgent(source="data/raw/sample.csv", target="churn")
    agent.run_full_pipeline()

    # Or run stages individually:
    agent.ingest()
    agent.run_eda()
    agent.train()
    agent.deploy()
    agent.status()
"""

from __future__ import annotations

import datetime
import json
import os
import time
from pathlib import Path
from typing import Any

import yaml
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box

from src.utils.logging import configure_logging, get_logger

logger = get_logger(__name__)
console = Console()

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]
PARAMS_PATH = ROOT / "params.yaml"
INGESTION_METRICS = ROOT / "data/interim/ingestion_metrics.json"
FEATURE_METRICS = ROOT / "data/processed/feature_metrics.json"
TRAINING_METRICS = ROOT / "models/trained/metrics.json"
DEPLOY_REPORT = ROOT / "reports/deployment_report.json"
MODEL_CARD = ROOT / "models/serving/model_card.json"


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _read_json(path: Path) -> dict:
    if path.exists():
        try:
            return json.loads(path.read_text())
        except Exception:
            return {}
    return {}


def _elapsed(start: float) -> str:
    secs = time.perf_counter() - start
    return f"{secs:.1f}s"


def _update_params(updates: dict[str, Any]) -> None:
    """Deep-merge *updates* into params.yaml."""
    with PARAMS_PATH.open() as fh:
        params = yaml.safe_load(fh)

    def _deep_set(d: dict, keys: list[str], value: Any) -> None:
        for k in keys[:-1]:
            d = d.setdefault(k, {})
        d[keys[-1]] = value

    for dotted_key, value in updates.items():
        _deep_set(params, dotted_key.split("."), value)

    with PARAMS_PATH.open("w") as fh:
        yaml.dump(params, fh, default_flow_style=False, allow_unicode=True, sort_keys=False)


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

class MLLifecycleAgent:
    """Orchestrates the full ML lifecycle: ingest → EDA → train → deploy.

    Parameters
    ----------
    source:
        Path to the raw dataset (local path or cloud URI).
    target:
        Name of the target column.
    param_overrides:
        Dict of dotted-key overrides applied to params.yaml before each stage.
        Example: ``{"training.model_type": "xgboost", "tuning.n_trials": 20}``
    log_level:
        Logging level ("DEBUG", "INFO", "WARNING").
    """

    def __init__(
        self,
        source: str = "data/raw/sample.csv",
        target: str = "target",
        param_overrides: dict[str, Any] | None = None,
        log_level: str = "INFO",
    ) -> None:
        configure_logging(level=log_level, fmt=os.environ.get("LOG_FORMAT", "text"))
        self.source = source
        self.target = target
        self.param_overrides = param_overrides or {}
        self._session_log: list[dict[str, Any]] = []
        self._start_time = datetime.datetime.utcnow().isoformat()

        logger.info("MLLifecycleAgent initialised", source=source, target=target)

    # ------------------------------------------------------------------
    # Public stage methods
    # ------------------------------------------------------------------

    def ingest(self) -> dict[str, Any]:
        """Run data ingestion, validation, and preprocessing stage."""
        console.rule("[bold blue]Stage 1 — Data Ingestion")
        t0 = time.perf_counter()

        # Patch params.yaml with source/target and any overrides
        _update_params(
            {
                "data.source": self.source,
                "data.target_column": self.target,
                **{k: v for k, v in self.param_overrides.items() if k.startswith("data.") or k.startswith("validation.") or k.startswith("preprocessing.")},
            }
        )

        from pipelines.ingest import main as ingest_main  # local import to avoid circular deps

        try:
            ingest_main()
        except SystemExit as exc:
            if exc.code != 0:
                raise RuntimeError("Ingest stage failed") from exc

        metrics = _read_json(INGESTION_METRICS)
        elapsed = _elapsed(t0)
        self._log_stage("ingest", elapsed, metrics)
        self._print_ingest_summary(metrics, elapsed)
        return metrics

    def run_eda(self) -> dict[str, Any]:
        """Run EDA and feature engineering stage."""
        console.rule("[bold blue]Stage 2 — Feature Engineering")
        t0 = time.perf_counter()

        _update_params(
            {k: v for k, v in self.param_overrides.items() if k.startswith("features.")}
        )

        from pipelines.features import main as features_main

        try:
            features_main()
        except SystemExit as exc:
            if exc.code != 0:
                raise RuntimeError("Feature engineering stage failed") from exc

        metrics = _read_json(FEATURE_METRICS)
        elapsed = _elapsed(t0)
        self._log_stage("run_eda", elapsed, metrics)
        self._print_eda_summary(metrics, elapsed)
        return metrics

    def train(self) -> dict[str, Any]:
        """Run model training and evaluation stage."""
        console.rule("[bold blue]Stage 3 — Training & Evaluation")
        t0 = time.perf_counter()

        _update_params(
            {k: v for k, v in self.param_overrides.items() if k.startswith("training.") or k.startswith("tuning.") or k.startswith("evaluation.")}
        )

        from pipelines.train import main as train_main

        try:
            train_main()
        except SystemExit as exc:
            if exc.code != 0:
                raise RuntimeError("Training stage failed") from exc

        metrics = _read_json(TRAINING_METRICS)
        elapsed = _elapsed(t0)
        self._log_stage("train", elapsed, metrics)
        self._print_train_summary(metrics, elapsed)
        return metrics

    def deploy(self) -> dict[str, Any]:
        """Run model packaging, smoke test, and drift check stage."""
        console.rule("[bold blue]Stage 4 — Deployment")
        t0 = time.perf_counter()

        _update_params(
            {k: v for k, v in self.param_overrides.items() if k.startswith("mlflow.") or k.startswith("monitoring.")}
        )

        from pipelines.deploy import main as deploy_main

        try:
            deploy_main()
        except SystemExit as exc:
            if exc.code != 0:
                raise RuntimeError("Deploy stage failed") from exc

        report = _read_json(DEPLOY_REPORT)
        elapsed = _elapsed(t0)
        self._log_stage("deploy", elapsed, report)
        self._print_deploy_summary(report, elapsed)
        return report

    def run_full_pipeline(self) -> dict[str, Any]:
        """Chain all four stages end-to-end and return a combined summary."""
        console.print(
            Panel.fit(
                f"[bold green]ML Lifecycle Pipeline[/bold green]\n"
                f"Source : [cyan]{self.source}[/cyan]\n"
                f"Target : [cyan]{self.target}[/cyan]",
                title="Starting",
                border_style="green",
            )
        )
        t0 = time.perf_counter()

        ingest_metrics = self.ingest()
        eda_metrics = self.run_eda()
        train_metrics = self.train()
        deploy_report = self.deploy()

        total = _elapsed(t0)

        console.rule("[bold green]Pipeline Complete")
        self._print_final_summary(ingest_metrics, eda_metrics, train_metrics, deploy_report, total)

        return {
            "ingest": ingest_metrics,
            "eda": eda_metrics,
            "train": train_metrics,
            "deploy": deploy_report,
            "total_elapsed": total,
        }

    def status(self) -> dict[str, Any]:
        """Show the status of all expected pipeline outputs."""
        console.rule("[bold yellow]Pipeline Status")

        outputs: dict[str, dict[str, Any]] = {
            "data/interim/train.parquet": ROOT / "data/interim/train.parquet",
            "data/interim/val.parquet": ROOT / "data/interim/val.parquet",
            "data/interim/test.parquet": ROOT / "data/interim/test.parquet",
            "data/processed/train_features.parquet": ROOT / "data/processed/train_features.parquet",
            "data/processed/val_features.parquet": ROOT / "data/processed/val_features.parquet",
            "data/processed/test_features.parquet": ROOT / "data/processed/test_features.parquet",
            "models/trained/model.pkl": ROOT / "models/trained/model.pkl",
            "models/trained/metrics.json": ROOT / "models/trained/metrics.json",
            "models/serving/model.pkl": ROOT / "models/serving/model.pkl",
            "models/serving/model_card.json": ROOT / "models/serving/model_card.json",
            "reports/deployment_report.json": ROOT / "reports/deployment_report.json",
        }

        table = Table(title="Artifact Status", box=box.ROUNDED)
        table.add_column("Artifact", style="cyan")
        table.add_column("Status", justify="center")
        table.add_column("Size", justify="right", style="dim")

        status_dict: dict[str, bool] = {}
        for name, path in outputs.items():
            exists = path.exists()
            status_dict[name] = exists
            size = f"{path.stat().st_size / 1024:.1f} KB" if exists else "—"
            icon = "[green]✓[/green]" if exists else "[red]✗[/red]"
            table.add_row(name, icon, size)

        console.print(table)

        # Session log
        if self._session_log:
            log_table = Table(title="Session Log", box=box.SIMPLE)
            log_table.add_column("Stage", style="bold")
            log_table.add_column("Elapsed")
            log_table.add_column("Timestamp")
            for entry in self._session_log:
                log_table.add_row(entry["stage"], entry["elapsed"], entry["timestamp"])
            console.print(log_table)
        else:
            console.print("[dim]No stages run in this session.[/dim]")

        return status_dict

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _log_stage(self, stage: str, elapsed: str, metrics: dict) -> None:
        self._session_log.append(
            {
                "stage": stage,
                "elapsed": elapsed,
                "timestamp": datetime.datetime.utcnow().isoformat(timespec="seconds"),
                "metrics": metrics,
            }
        )

    def _print_ingest_summary(self, metrics: dict, elapsed: str) -> None:
        table = Table(title=f"Ingestion Summary ({elapsed})", box=box.ROUNDED)
        table.add_column("Metric")
        table.add_column("Value", justify="right")

        display_keys = [
            ("train_rows", "Train rows"),
            ("val_rows", "Val rows"),
            ("test_rows", "Test rows"),
            ("n_features", "Features"),
            ("null_fraction", "Null fraction"),
            ("duplicates_dropped", "Duplicates dropped"),
        ]
        for key, label in display_keys:
            val = metrics.get(key)
            if val is not None:
                table.add_row(label, str(val))

        console.print(table)
        logger.info("Ingest stage complete", elapsed=elapsed)

    def _print_eda_summary(self, metrics: dict, elapsed: str) -> None:
        table = Table(title=f"Feature Engineering Summary ({elapsed})", box=box.ROUNDED)
        table.add_column("Metric")
        table.add_column("Value", justify="right")

        display_keys = [
            ("n_features_before", "Features before"),
            ("n_features_after", "Features after"),
            ("selection_method", "Selection method"),
            ("variance_dropped", "Low-variance dropped"),
            ("correlation_dropped", "High-correlation dropped"),
        ]
        for key, label in display_keys:
            val = metrics.get(key)
            if val is not None:
                table.add_row(label, str(val))

        console.print(table)
        logger.info("Feature engineering stage complete", elapsed=elapsed)

    def _print_train_summary(self, metrics: dict, elapsed: str) -> None:
        table = Table(title=f"Training Summary ({elapsed})", box=box.ROUNDED)
        table.add_column("Metric")
        table.add_column("Value", justify="right")

        for key, val in sorted(metrics.items()):
            if isinstance(val, float):
                table.add_row(key, f"{val:.4f}")
            else:
                table.add_row(key, str(val))

        console.print(table)
        logger.info("Training stage complete", elapsed=elapsed)

    def _print_deploy_summary(self, report: dict, elapsed: str) -> None:
        table = Table(title=f"Deployment Summary ({elapsed})", box=box.ROUNDED)
        table.add_column("Item")
        table.add_column("Value", justify="right")

        bundle = report.get("bundle_info", {})
        smoke = report.get("smoke_test", {})
        drift = report.get("drift_check", {})

        table.add_row("Model version", str(bundle.get("model_version", "—")))
        table.add_row("Model type", str(bundle.get("model_type", "—")))
        table.add_row("Features", str(bundle.get("n_features", "—")))
        table.add_row(
            "Smoke test",
            "[green]PASSED[/green]" if smoke.get("passed") else "[red]FAILED[/red]",
        )
        drift_share = drift.get("share_drifted_features")
        if drift_share is not None:
            table.add_row("Drift share", f"{drift_share:.1%}")
        alert = drift.get("alert_triggered")
        if alert is not None:
            table.add_row(
                "Drift alert",
                "[red]YES[/red]" if alert else "[green]NO[/green]",
            )
        table.add_row("Endpoint", str(report.get("deployment_endpoint", "—")))

        console.print(table)
        logger.info("Deploy stage complete", elapsed=elapsed)

    def _print_final_summary(
        self,
        ingest: dict,
        eda: dict,
        train: dict,
        deploy: dict,
        total: str,
    ) -> None:
        bundle = deploy.get("bundle_info", {})
        smoke = deploy.get("smoke_test", {})

        best_metric_key = next(
            (k for k in ("test_f1_weighted", "test_roc_auc", "test_r2") if k in train),
            None,
        )
        best_metric_val = f"{train[best_metric_key]:.4f}" if best_metric_key else "—"

        console.print(
            Panel(
                f"[bold]Total time:[/bold] {total}\n"
                f"[bold]Train rows:[/bold] {ingest.get('train_rows', '—')}\n"
                f"[bold]Features:[/bold] {eda.get('n_features_after', bundle.get('n_features', '—'))}\n"
                f"[bold]Model:[/bold] {bundle.get('model_type', '—')}\n"
                f"[bold]{best_metric_key or 'metric'}:[/bold] {best_metric_val}\n"
                f"[bold]Smoke test:[/bold] {'[green]PASSED[/green]' if smoke.get('passed') else '[red]FAILED[/red]'}\n"
                f"[bold]Serve:[/bold] [cyan]bash scripts/serve.sh[/cyan]",
                title="[bold green]Pipeline Summary",
                border_style="green",
            )
        )
