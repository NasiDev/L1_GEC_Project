"""Cross-system, cross-category error breakdown for GEC evaluation results.

Aggregates multiple systems' per-category PRFScore results (from
l1_gec.evaluation.errant_metrics.compute_prf_per_category) into a single
comparison structure, suitable for the technical report table described in
docs/RESEARCH_SPEC.md, Section 8. This module does not compute any scores
itself — it only aggregates and formats pre-computed PRFScore results,
keeping a clean separation from the scoring logic in errant_metrics.py.
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path

from l1_gec.evaluation.errant_metrics import PRFScore

logger = logging.getLogger(__name__)


class ErrorBreakdownError(ValueError):
    """Raised when aggregation input is malformed (e.g., inconsistent categories)."""


def build_comparison_table(
    system_category_scores: dict[str, dict[str, PRFScore]],
) -> list[dict[str, str | float]]:
    """Flatten multiple systems' per-category scores into row-oriented records.

    Parameters
    ----------
    system_category_scores:
        Maps system name (e.g., ``"t5_base_finetuned"``, ``"gector_baseline"``)
        to that system's per-category ``PRFScore`` dict (the output of
        ``errant_metrics.compute_prf_per_category``).

    Returns
    -------
    list[dict[str, str | float]]
        One row per (system, category) pair, each with keys:
        ``system``, ``category``, ``precision``, ``recall``, ``f0_5``,
        ``true_positives``, ``false_positives``, ``false_negatives``.
        Sorted by system name, then category name, for deterministic output.

    Raises
    ------
    ErrorBreakdownError
        If ``system_category_scores`` is empty.
    """
    if not system_category_scores:
        raise ErrorBreakdownError("system_category_scores must not be empty.")

    rows: list[dict[str, str | float]] = []
    for system_name in sorted(system_category_scores):
        category_scores = system_category_scores[system_name]
        for category in sorted(category_scores):
            score = category_scores[category]
            rows.append(
                {
                    "system": system_name,
                    "category": category,
                    "precision": score.precision,
                    "recall": score.recall,
                    "f0_5": score.f0_5,
                    "true_positives": score.true_positives,
                    "false_positives": score.false_positives,
                    "false_negatives": score.false_negatives,
                }
            )

    return rows


def find_weakest_category_per_system(
    system_category_scores: dict[str, dict[str, PRFScore]],
    exclude_categories: tuple[str, ...] = ("no_error",),
) -> dict[str, tuple[str, float]]:
    """For each system, identify its lowest-F0.5 category.

    This is the core analysis this project's hypotheses (H1 in
    docs/RESEARCH_SPEC.md, Section 2) care about: whether a system's
    weakest categories are specifically the Turkish L1-transfer categories
    (article_omission, preposition_substitution, word_order_transfer)
    rather than generic categories (spelling, punctuation, other).

    Parameters
    ----------
    system_category_scores:
        See :func:`build_comparison_table`.
    exclude_categories:
        Categories to ignore when finding the minimum (e.g., "no_error"
        isn't a real error category and would trivially score 0 for
        systems that report it).

    Returns
    -------
    dict[str, tuple[str, float]]
        Maps system name to ``(weakest_category, f0_5_score)``. A system
        with no scoreable categories (all excluded, or empty) is omitted
        from the result rather than raising — this is a reporting
        convenience function, not a validation gate.
    """
    weakest: dict[str, tuple[str, float]] = {}
    for system_name, category_scores in system_category_scores.items():
        scoreable = {
            cat: score for cat, score in category_scores.items() if cat not in exclude_categories
        }
        if not scoreable:
            continue
        weakest_category = min(scoreable, key=lambda c: scoreable[c].f0_5)
        weakest[system_name] = (weakest_category, scoreable[weakest_category].f0_5)

    return weakest


def write_comparison_table_csv(
    system_category_scores: dict[str, dict[str, PRFScore]], output_path: Path | str
) -> Path:
    """Write the flattened comparison table to a CSV file.

    Parameters
    ----------
    system_category_scores:
        See :func:`build_comparison_table`.
    output_path:
        Destination CSV path; parent directories are created if needed.

    Returns
    -------
    Path
        The resolved output path.
    """
    rows = build_comparison_table(system_category_scores)
    resolved_path = Path(output_path)
    resolved_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "system",
        "category",
        "precision",
        "recall",
        "f0_5",
        "true_positives",
        "false_positives",
        "false_negatives",
    ]
    with resolved_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    logger.info("Wrote %d comparison rows to %s", len(rows), resolved_path)
    return resolved_path
