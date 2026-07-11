# Results Analysis

**Status: tooling complete (Step 6); no real results yet.** No baseline system
(GECToR/instruct-LLM/API) has been executed against real data, and the T5 fine-tuning
pipeline has only been run as a smoke test (t5-small, synthetic data) — not on the real
Turkish-FCE corpus. This document describes the analysis tooling now available and
exactly what it will produce once real experiments are run; it does not contain
fabricated numbers.

## Tooling Available

- **`l1_gec.evaluation.bootstrap_significance.bootstrap_f0_5_difference`** — given two
  systems' per-sentence edits and gold edits, returns a `BootstrapResult` with the
  observed F0.5 difference and a 1,000-iteration-resampled 95% CI. Every `BootstrapResult`
  carries `is_exploratory=True` as a permanent, non-optional field — not just a caveat in
  prose — given this project's small test-set size (~11 held-out documents; see
  `docs/RESEARCH_SPEC.md`, Section 3).
- **`l1_gec.evaluation.error_breakdown.build_comparison_table`** — flattens multiple
  systems' per-category `PRFScore` results into row-oriented records for reporting.
- **`l1_gec.evaluation.error_breakdown.find_weakest_category_per_system`** — identifies
  each system's weakest-performing error category, which is the direct empirical
  question behind H1 (do generic systems specifically underperform on Turkish
  L1-transfer categories — article, preposition, word order — versus generic categories
  like spelling/punctuation?).
- **`l1_gec.evaluation.error_breakdown.write_comparison_table_csv`** — writes the
  flattened table to CSV for inclusion in the technical report (Step 7).

All of the above are pure Python + numpy, with zero ML dependencies, and were fully
unit-tested and verified during development (13 test functions across
`tests/test_bootstrap_significance.py` and `tests/test_error_breakdown.py`).

## What Will Populate This Document Once Real Experiments Run

- The full baseline comparison table (Precision/Recall/F0.5/BLEU/ChrF, overall and per
  ERRANT error category) for all four system conditions, read from
  `results/turkish_fce/baseline_comparison.csv`.
- Bootstrap 95% CIs on F0.5 differences between the fine-tuned model and each baseline,
  reported with the exploratory caveat intact, not stripped out for a cleaner-looking
  table.
- The robustness/control comparison against a matched non-Turkish L1 subset.
- An honest assessment of which of H1/H2/H3 (`docs/RESEARCH_SPEC.md`, Section 2) are
  supported, partially supported, or not supported — written only once real numbers
  exist, following the same standard applied throughout this project.
