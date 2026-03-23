"""
DVC stage: train

Entry point called by `dvc repro` for the `train` stage.
Loads processed features, optionally tunes hyperparameters,
trains the final model, and saves artifacts to models/trained/.
"""

from __future__ import annotations

# TODO: import pandas as pd
# TODO: import dvc.api
# TODO: from src.models.trainer import ModelTrainer
# TODO: from src.models.tuner import HyperparameterTuner
# TODO: from src.utils.config import load_config
# TODO: from src.utils.logging import configure_logging, get_logger

# logger = get_logger(__name__)


def main() -> None:
    """Run the training pipeline stage."""
    # TODO: params = dvc.api.params_show()
    # TODO: configure_logging()
    # TODO: load train/val features from data/processed/
    # TODO: if params["tuning"]["enabled"]:
    #           tuner = HyperparameterTuner(...)
    #           best_params = tuner.tune(X_train, y_train, X_val, y_val)
    # TODO: trainer = ModelTrainer(model_type=..., config=params["training"], ...)
    # TODO: model = trainer.train(X_train, y_train, X_val, y_val, params=best_params)
    # TODO: save model + preprocessor to models/trained/
    # TODO: write models/trained/metrics.json for DVC metrics tracking
    raise NotImplementedError


if __name__ == "__main__":
    main()
