"""Experiment infrastructure: reproducible seeding and experiment-folder management.

Separated from the training script itself so this logic (most of which has
no torch dependency) can be tested independently — see
tests/test_experiment_utils.py. Only :func:`set_seed`'s torch-seeding
branch is untestable without torch installed; it degrades gracefully
(logs a warning, does not crash) rather than failing when torch is absent,
which is also what makes it testable here.
"""

from __future__ import annotations

import json
import logging
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml

logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    """Seed Python's ``random``, ``numpy``, and (if installed) ``torch``
    for reproducible experiments (ADR 0004: every experiment parameter,
    including the seed, is config-driven, not hardcoded).

    Parameters
    ----------
    seed:
        The seed value, typically read from an experiment config
        (e.g., ``configs/experiment_configs/finetune_t5.yaml``'s
        ``training.seed`` field).

    Notes
    -----
    If ``torch`` is not installed, torch-specific seeding is skipped with a
    logged warning rather than raising — this lets the rest of this module
    (and its tests) run in environments without the full ML stack, while
    still failing loudly (via the warning, not silently) about what wasn't
    seeded.
    """
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        logger.info("Seeded random, numpy, and torch (seed=%d).", seed)
    except ImportError:
        logger.warning(
            "torch is not installed; seeded random and numpy only (seed=%d). "
            "Training runs require torch — this warning is expected only "
            "when using this module's non-training utilities in isolation.",
            seed,
        )


def create_experiment_dir(base_dir: Path | str, experiment_name: str) -> Path:
    """Create a timestamped experiment directory with standard subfolders.

    Parameters
    ----------
    base_dir:
        Parent directory under which experiment folders are created
        (e.g., ``"experiments/"``).
    experiment_name:
        Identifier from the experiment config's ``experiment_name`` field
        (e.g., ``"finetune_t5_turkish_fce"``).

    Returns
    -------
    Path
        The created experiment directory, containing empty ``checkpoints/``,
        ``logs/``, and ``figures/`` subdirectories, named
        ``{experiment_name}_{UTC timestamp}`` to avoid collisions between
        repeated runs of the same experiment.
    """
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    experiment_dir = Path(base_dir) / f"{experiment_name}_{timestamp}"

    for subdir in ("checkpoints", "logs", "figures"):
        (experiment_dir / subdir).mkdir(parents=True, exist_ok=True)

    logger.info("Created experiment directory: %s", experiment_dir)
    return experiment_dir


def save_config_snapshot(config: dict[str, Any], experiment_dir: Path) -> Path:
    """Save an exact snapshot of the experiment config used for this run.

    This is what makes a specific experiment's results traceable to the
    exact configuration that produced them (ADR 0004), independent of
    whatever the live config file under ``configs/`` may later be edited to.

    Parameters
    ----------
    config:
        The loaded experiment configuration dict.
    experiment_dir:
        The experiment directory created by :func:`create_experiment_dir`.

    Returns
    -------
    Path
        Path to the written ``config_snapshot.yaml`` file.
    """
    snapshot_path = experiment_dir / "config_snapshot.yaml"
    with snapshot_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, default_flow_style=False, sort_keys=False)

    logger.info("Saved config snapshot to %s", snapshot_path)
    return snapshot_path


def save_metrics_summary(metrics: dict[str, Any], experiment_dir: Path) -> Path:
    """Save a JSON summary of final metrics for an experiment run.

    Parameters
    ----------
    metrics:
        A flat or nested dict of metrics (e.g., final train/val loss,
        test-set BLEU/ChrF/ERRANT scores once available).
    experiment_dir:
        The experiment directory.

    Returns
    -------
    Path
        Path to the written ``metrics_summary.json`` file.
    """
    summary_path = experiment_dir / "metrics_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, sort_keys=True)

    logger.info("Saved metrics summary to %s", summary_path)
    return summary_path


def load_experiment_config(config_path: Path | str) -> dict[str, Any]:
    """Load and return an experiment configuration YAML file.

    Parameters
    ----------
    config_path:
        Path to a file under ``configs/experiment_configs/``.

    Returns
    -------
    dict[str, Any]

    Raises
    ------
    FileNotFoundError
        If ``config_path`` does not exist.
    """
    resolved = Path(config_path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Experiment config not found: '{resolved}'")

    with resolved.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)
