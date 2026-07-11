"""Logging setup for l1-gec.

This module is the single entry point for configuring logging across the
project. Every script (data loading, annotation, training, evaluation)
should call :func:`configure_logging` once at startup rather than calling
``logging.basicConfig`` directly, so that log formatting, verbosity, and
output destinations stay consistent and centrally editable via
``configs/logging.yaml`` (see ADR 0004: config-driven design).

Example
-------
>>> from l1_gec.logging_config import configure_logging
>>> import logging
>>> configure_logging()
>>> logger = logging.getLogger("l1_gec.data.fce_loader")
>>> logger.info("Loaded %d records", 75)
"""

from __future__ import annotations

import logging.config
from pathlib import Path

import yaml

DEFAULT_LOGGING_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "logging.yaml"


def configure_logging(config_path: Path | str | None = None) -> None:
    """Configure Python logging from the project's YAML logging config.

    Parameters
    ----------
    config_path:
        Path to a logging configuration YAML file compatible with
        ``logging.config.dictConfig``. If ``None``, defaults to
        ``configs/logging.yaml`` at the repository root.

    Raises
    ------
    FileNotFoundError:
        If the resolved configuration file does not exist. This fails loudly
        rather than silently falling back to an unconfigured root logger,
        since silent logging misconfiguration makes experiment debugging
        harder to reproduce.
    """
    resolved_path = Path(config_path) if config_path is not None else DEFAULT_LOGGING_CONFIG_PATH

    if not resolved_path.is_file():
        raise FileNotFoundError(
            f"Logging configuration not found at '{resolved_path}'. "
            "Pass an explicit config_path or ensure configs/logging.yaml exists."
        )

    with resolved_path.open("r", encoding="utf-8") as f:
        config_dict = yaml.safe_load(f)

    # The RotatingFileHandler target directory must exist before dictConfig
    # attempts to open the log file, or configuration will raise.
    for handler in config_dict.get("handlers", {}).values():
        filename = handler.get("filename")
        if filename:
            Path(filename).parent.mkdir(parents=True, exist_ok=True)

    logging.config.dictConfig(config_dict)
