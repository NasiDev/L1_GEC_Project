"""Evaluation and statistical analysis for l1-gec.

Implemented (Step 5):
- :mod:`l1_gec.evaluation.errant_metrics` — ERRANT-based Precision/Recall/F0.5,
  overall and per L1-transfer category. Core scoring logic
  (`compute_prf_from_edit_sets`, `compute_prf_per_category`) is pure Python
  and fully verified; `evaluate_predictions` requires errant/spaCy.
- :mod:`l1_gec.evaluation.bleu_chrf` — secondary fluency metrics via sacrebleu.

Implemented (Step 6), all pure Python + numpy, fully verified in the dev
sandbox with zero ML dependencies required:
- :mod:`l1_gec.evaluation.bootstrap_significance` — 1,000-iteration bootstrap
  resampling for 95% CIs on F0.5 differences between systems, explicitly
  and permanently labeled exploratory (`BootstrapResult.is_exploratory`)
  given this project's small test-set size (docs/RESEARCH_SPEC.md, Section 3).
- :mod:`l1_gec.evaluation.error_breakdown` — aggregates multiple systems'
  per-category scores into a single comparison table / CSV, and identifies
  each system's weakest error category (the core question behind H1).
"""

from __future__ import annotations

from l1_gec.evaluation.bleu_chrf import FluencyScores, compute_bleu_chrf
from l1_gec.evaluation.bootstrap_significance import BootstrapResult, bootstrap_f0_5_difference
from l1_gec.evaluation.errant_metrics import (
    PRFScore,
    compute_prf_from_edit_sets,
    compute_prf_per_category,
    evaluate_predictions,
)
from l1_gec.evaluation.error_breakdown import (
    ErrorBreakdownError,
    build_comparison_table,
    find_weakest_category_per_system,
    write_comparison_table_csv,
)

__all__ = [
    "PRFScore",
    "compute_prf_from_edit_sets",
    "compute_prf_per_category",
    "evaluate_predictions",
    "FluencyScores",
    "compute_bleu_chrf",
    "BootstrapResult",
    "bootstrap_f0_5_difference",
    "ErrorBreakdownError",
    "build_comparison_table",
    "find_weakest_category_per_system",
    "write_comparison_table_csv",
]
