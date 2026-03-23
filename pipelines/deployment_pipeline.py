"""
Deployment pipeline — package and serve a trained model.

Not part of the DVC DAG; invoked manually or via CI/CD after
training is approved for deployment.
"""

from __future__ import annotations

# TODO: from src.deployment.packager import ModelPackager
# TODO: from src.deployment.serving import ModelServer
# TODO: from src.deployment.monitoring import DriftMonitor
# TODO: from src.utils.config import load_config
# TODO: from src.utils.logging import configure_logging, get_logger

# logger = get_logger(__name__)


def main(
    model_path: str = "models/trained",
    env: str = "local",
    enable_monitoring: bool = False,
) -> None:
    """Package and deploy a trained model.

    Args:
        model_path: Path to trained model directory.
        env: Target environment ('local' | 'aws' | 'gcp' | 'azure').
        enable_monitoring: Attach Evidently drift monitor to serving endpoint.
    """
    # TODO: configure_logging()
    # TODO: config = load_config(env=env)
    # TODO: packager = ModelPackager(model=..., preprocessor=..., output_dir=...)
    # TODO: bundle_path = packager.package()
    # TODO: if enable_monitoring: DriftMonitor(...).attach()
    # TODO: server = ModelServer(bundle_path=bundle_path, ...)
    # TODO: server.start()
    raise NotImplementedError


if __name__ == "__main__":
    main()
