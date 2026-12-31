"""Result aggregation and reporting for l1-gec.

``plot_training_curves`` implemented in Step 4 (pulled forward from its
original Step 6-7 schedule). ``render_comparison_table_markdown`` and
``render_bootstrap_summary_markdown`` implemented in Step 7, to populate
``docs/report.md``'s Results section (Section 6) once real experiments
produce data — both handle the "no data yet" case explicitly rather than
crashing or fabricating placeholder numbers.
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # non-interactive backend; this code may run headless (CI, Docker)
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)


class EmptyLogHistoryError(ValueError):
    """Raised when plot_training_curves is given no usable data points."""


def plot_training_curves(
    log_history: list[dict[str, Any]],
    output_path: Path | str,
    title: str = "Training and Validation Loss",
) -> Path:
    """Plot training/validation loss curves from a HuggingFace Trainer's
    ``trainer.state.log_history``.

    Parameters
    ----------
    log_history:
        The list of dicts produced by ``transformers.Trainer`` during
        training, where entries contain a ``"loss"`` key (training loss,
        logged periodically) or an ``"eval_loss"`` key (validation loss,
        logged once per evaluation), alongside ``"epoch"`` and/or ``"step"``.
        This function does not depend on transformers itself — it only
        expects this plain-dict structure, so it can be tested with
        synthetic data (see tests/test_report_generator.py) without the
        ML stack installed.
    output_path:
        Where to save the resulting PNG figure.
    title:
        Plot title.

    Returns
    -------
    Path
        The path the figure was saved to (same as ``output_path``, resolved).

    Raises
    ------
    EmptyLogHistoryError
        If ``log_history`` contains no entries with a ``"loss"`` or
        ``"eval_loss"`` key — this indicates the training run produced no
        usable logs, which should be surfaced as an error, not a blank plot.
    """
    train_points = [
        (entry.get("epoch", entry.get("step")), entry["loss"])
        for entry in log_history
        if "loss" in entry
    ]
    eval_points = [
        (entry.get("epoch", entry.get("step")), entry["eval_loss"])
        for entry in log_history
        if "eval_loss" in entry
    ]

    if not train_points and not eval_points:
        raise EmptyLogHistoryError(
            "log_history contains no entries with a 'loss' or 'eval_loss' key; "
            "nothing to plot. This likely means training logging is misconfigured "
            "rather than that training genuinely produced zero log entries."
        )

    fig, ax = plt.subplots(figsize=(8, 5))

    if train_points:
        x_train, y_train = zip(*train_points, strict=True)
        ax.plot(x_train, y_train, label="Training loss", color="#1f77b4", linewidth=1.5)
    if eval_points:
        x_eval, y_eval = zip(*eval_points, strict=True)
        ax.plot(x_eval, y_eval, label="Validation loss", color="#d62728",
                marker="o", linewidth=1.5)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()

    resolved_path = Path(output_path)
    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(resolved_path, dpi=150)
    plt.close(fig)

    logger.info("Saved training curve plot to %s", resolved_path)
    return resolved_path


def render_comparison_table_markdown(csv_path: Path | str) -> str:
    """Render the system comparison CSV (from
    ``l1_gec.evaluation.error_breakdown.write_comparison_table_csv``) as a
    Markdown table, for direct inclusion in ``docs/report.md``'s Results
    section.

    Parameters
    ----------
    csv_path:
        Path to the comparison CSV, typically
        ``results/turkish_fce/baseline_comparison.csv``.

    Returns
    -------
    str
        A Markdown table if the file exists and has rows; otherwise an
        explicit, honest placeholder string stating that no results exist
        yet — this function never fabricates example rows to show what the
        table "would look like."
    """
    resolved_path = Path(csv_path)
    if not resolved_path.is_file():
        logger.info("No comparison table found at %s — returning placeholder.", resolved_path)
        return (
            "*No results available yet — this table will populate once real experiments "
            f"write to `{resolved_path}`.*"
        )

    with resolved_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        return f"*`{resolved_path}` exists but contains no rows yet.*"

    fieldnames = list(rows[0].keys())
    lines = [
        "| " + " | ".join(fieldnames) + " |",
        "|" + "|".join(["---"] * len(fieldnames)) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(row[field]) for field in fieldnames) + " |")

    logger.info("Rendered comparison table with %d rows from %s", len(rows), resolved_path)
    return "\n".join(lines)


def render_bootstrap_summary_markdown(
    bootstrap_results: dict[str, Any],
) -> str:
    """Render a dict of named bootstrap comparisons as a Markdown summary.

    Parameters
    ----------
    bootstrap_results:
        Maps a human-readable comparison label (e.g.,
        ``"t5_finetuned vs. gector_baseline"``) to a
        ``l1_gec.evaluation.bootstrap_significance.BootstrapResult``.
        Typed as ``dict[str, Any]`` rather than importing
        ``BootstrapResult`` directly, so this module doesn't take on a
        hard dependency on the evaluation subpackage merely for a type
        hint — callers pass real ``BootstrapResult`` instances.

    Returns
    -------
    str
        A Markdown bullet list, one line per comparison, each explicitly
        carrying the "exploratory" label — never silently dropped, per
        this project's established convention (see
        ``BootstrapResult.is_exploratory``). Returns an explicit
        placeholder string if ``bootstrap_results`` is empty.
    """
    if not bootstrap_results:
        return "*No bootstrap significance results available yet.*"

    lines = ["**Bootstrap 95% confidence intervals (exploratory — see Section 5):**", ""]
    for label, result in bootstrap_results.items():
        exploratory_note = " *(exploratory)*" if getattr(result, "is_exploratory", True) else ""
        lines.append(
            f"- {label}: observed diff = {result.observed_difference:+.4f}, "
            f"95% CI = [{result.ci_lower:+.4f}, {result.ci_upper:+.4f}]{exploratory_note}"
        )

    return "\n".join(lines)
