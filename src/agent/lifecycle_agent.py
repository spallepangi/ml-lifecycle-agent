"""
ML Lifecycle Agent — main orchestrator.

This module wires together the Claude API with lifecycle-stage tools
(ingestion, EDA, training, deployment) and manages conversation state.
"""

from __future__ import annotations

# TODO: import anthropic
# TODO: import tool definitions from src.agent.tools.*
# TODO: import config loader from src.utils.config


class MLLifecycleAgent:
    """Orchestrates the full ML lifecycle via Claude tool use.

    Lifecycle stages managed:
        1. Data ingestion & preprocessing
        2. EDA & feature engineering
        3. Model training & hyperparameter tuning
        4. Deployment & monitoring

    Usage::

        agent = MLLifecycleAgent(config_path="config/local.yaml")
        agent.run("Ingest data from data/raw/dataset.csv and profile it.")
    """

    def __init__(self, config_path: str = "config/local.yaml") -> None:
        # TODO: load config
        # TODO: initialise Anthropic client
        # TODO: register tools
        raise NotImplementedError

    def run(self, user_message: str) -> str:
        """Send a message and execute the agentic loop until completion."""
        # TODO: implement agentic loop with tool-use
        raise NotImplementedError

    def _handle_tool_call(self, tool_name: str, tool_input: dict) -> str:
        """Dispatch a tool call to the appropriate lifecycle handler."""
        # TODO: route tool_name -> handler
        raise NotImplementedError

    def reset(self) -> None:
        """Clear conversation history and start a new session."""
        # TODO: reset message history
        raise NotImplementedError
