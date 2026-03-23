"""
ML Lifecycle Agent — Typer CLI
================================
Commands:

    ml-agent ingest   --source data/raw/sample.csv --target churn
    ml-agent eda
    ml-agent train    --model random_forest --trials 30
    ml-agent deploy
    ml-agent run-all  --source data/raw/sample.csv --target churn
    ml-agent status

Run ``python -m src.agent.cli --help`` for full usage.
"""

from __future__ import annotations

import sys
from typing import Optional

import typer
from rich.console import Console

app = typer.Typer(
    name="ml-agent",
    help="ML Lifecycle Agent — drive the full ML pipeline from a single CLI.",
    add_completion=False,
    pretty_exceptions_enable=False,
)
console = Console()

# ---------------------------------------------------------------------------
# Shared options (used by multiple commands)
# ---------------------------------------------------------------------------

_SOURCE_OPT = typer.Option("data/raw/sample.csv", "--source", "-s", help="Path to raw dataset (local or cloud URI).")
_TARGET_OPT = typer.Option("target", "--target", "-t", help="Name of the target/label column.")
_LOG_LEVEL_OPT = typer.Option("INFO", "--log-level", "-l", help="Logging level: DEBUG | INFO | WARNING.")


def _parse_overrides(config: list[str]) -> dict:
    """Parse ``key=value`` strings into a flat dict."""
    overrides: dict = {}
    for item in config:
        if "=" not in item:
            console.print(f"[red]Invalid --config override (expected key=value): {item!r}[/red]")
            raise typer.Exit(1)
        k, _, v = item.partition("=")
        # Attempt numeric coercion
        try:
            v_parsed: object = int(v)
        except ValueError:
            try:
                v_parsed = float(v)
            except ValueError:
                if v.lower() in ("true", "false"):
                    v_parsed = v.lower() == "true"
                else:
                    v_parsed = v
        overrides[k.strip()] = v_parsed
    return overrides


def _make_agent(
    source: str,
    target: str,
    config: list[str],
    log_level: str,
):
    from src.agent.orchestrator import MLLifecycleAgent

    overrides = _parse_overrides(config)
    return MLLifecycleAgent(
        source=source,
        target=target,
        param_overrides=overrides,
        log_level=log_level,
    )


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

@app.command()
def ingest(
    source: str = _SOURCE_OPT,
    target: str = _TARGET_OPT,
    log_level: str = _LOG_LEVEL_OPT,
    config: list[str] = typer.Option([], "--config", "-c", help="Override params.yaml values: key=value (repeatable)."),
) -> None:
    """Ingest raw data, validate schema, and produce train/val/test splits."""
    agent = _make_agent(source, target, config, log_level)
    try:
        agent.ingest()
    except Exception as exc:
        console.print(f"[red]Ingestion failed: {exc}[/red]")
        raise typer.Exit(1)


@app.command()
def eda(
    source: str = _SOURCE_OPT,
    target: str = _TARGET_OPT,
    log_level: str = _LOG_LEVEL_OPT,
    config: list[str] = typer.Option([], "--config", "-c", help="Override params.yaml values: key=value (repeatable)."),
) -> None:
    """Run EDA and feature engineering on the preprocessed splits."""
    agent = _make_agent(source, target, config, log_level)
    try:
        agent.run_eda()
    except Exception as exc:
        console.print(f"[red]Feature engineering failed: {exc}[/red]")
        raise typer.Exit(1)


@app.command()
def train(
    source: str = _SOURCE_OPT,
    target: str = _TARGET_OPT,
    log_level: str = _LOG_LEVEL_OPT,
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Model type (overrides params.yaml): random_forest | xgboost | lightgbm | logistic_regression | linear_regression."),
    trials: Optional[int] = typer.Option(None, "--trials", "-n", help="Number of Optuna tuning trials (overrides params.yaml)."),
    config: list[str] = typer.Option([], "--config", "-c", help="Override params.yaml values: key=value (repeatable)."),
) -> None:
    """Train, tune, and evaluate the model; register in MLflow."""
    extra: dict = {}
    if model:
        extra["training.model_type"] = model
    if trials is not None:
        extra["tuning.n_trials"] = trials
    config_list = list(config) + [f"{k}={v}" for k, v in extra.items()]
    agent = _make_agent(source, target, config_list, log_level)
    try:
        agent.train()
    except Exception as exc:
        console.print(f"[red]Training failed: {exc}[/red]")
        raise typer.Exit(1)


@app.command()
def deploy(
    source: str = _SOURCE_OPT,
    target: str = _TARGET_OPT,
    log_level: str = _LOG_LEVEL_OPT,
    config: list[str] = typer.Option([], "--config", "-c", help="Override params.yaml values: key=value (repeatable)."),
) -> None:
    """Package the trained model, run smoke test, and check for data drift."""
    agent = _make_agent(source, target, config, log_level)
    try:
        agent.deploy()
    except Exception as exc:
        console.print(f"[red]Deployment failed: {exc}[/red]")
        raise typer.Exit(1)


@app.command(name="run-all")
def run_all(
    source: str = _SOURCE_OPT,
    target: str = _TARGET_OPT,
    log_level: str = _LOG_LEVEL_OPT,
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Model type override."),
    trials: Optional[int] = typer.Option(None, "--trials", "-n", help="Number of Optuna tuning trials."),
    config: list[str] = typer.Option([], "--config", "-c", help="Override params.yaml values: key=value (repeatable)."),
) -> None:
    """Run the full pipeline end-to-end: ingest → EDA → train → deploy."""
    extra: dict = {}
    if model:
        extra["training.model_type"] = model
    if trials is not None:
        extra["tuning.n_trials"] = trials
    config_list = list(config) + [f"{k}={v}" for k, v in extra.items()]
    agent = _make_agent(source, target, config_list, log_level)
    try:
        agent.run_full_pipeline()
    except Exception as exc:
        console.print(f"[red]Pipeline failed: {exc}[/red]")
        raise typer.Exit(1)


@app.command()
def status(
    source: str = _SOURCE_OPT,
    target: str = _TARGET_OPT,
    log_level: str = _LOG_LEVEL_OPT,
) -> None:
    """Show the status of all expected pipeline artifacts."""
    agent = _make_agent(source, target, [], log_level)
    agent.status()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    app()


if __name__ == "__main__":
    main()
