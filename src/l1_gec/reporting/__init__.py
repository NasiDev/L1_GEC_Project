"""Result aggregation and reporting for l1-gec.

Implemented:
- :mod:`l1_gec.reporting.report_generator`:
  - ``plot_training_curves`` (Step 4) — loss-curve figures from a HuggingFace
    Trainer's log history.
  - ``render_comparison_table_markdown`` and ``render_bootstrap_summary_markdown``
    (Step 7) — render results/turkish_fce/baseline_comparison.csv and bootstrap
    significance results into Markdown for docs/report.md's Results section.
    Both explicitly return an honest "no data yet" placeholder rather than
    fabricating example output when no real results exist.
"""

from __future__ import annotations

from l1_gec.reporting.report_generator import (
    EmptyLogHistoryError,
    plot_training_curves,
    render_bootstrap_summary_markdown,
    render_comparison_table_markdown,
)

__all__ = [
    "EmptyLogHistoryError",
    "plot_training_curves",
    "render_comparison_table_markdown",
    "render_bootstrap_summary_markdown",
]
