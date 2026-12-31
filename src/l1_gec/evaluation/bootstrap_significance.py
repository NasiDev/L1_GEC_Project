"""Bootstrap significance testing for GEC system comparisons.

Per docs/RESEARCH_SPEC.md, Section 3 (Experimental Design): given the small
test-set size (~11 held-out documents at a 15% split), significance claims
are explicitly EXPLORATORY, not confirmatory hypothesis tests. This module
computes bootstrap-resampled 95% confidence intervals on the F0.5
difference between two systems, which is the appropriate, honest way to
quantify uncertainty at this scale — it does not manufacture false
statistical confidence from a small sample.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from l1_gec.annotation.errant_wrapper import EditAnnotation
from l1_gec.evaluation.errant_metrics import compute_prf_from_edit_sets

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BootstrapResult:
    """Bootstrap resampling result for one system-vs-system F0.5 comparison.

    Attributes
    ----------
    observed_difference:
        ``system_a.f0_5 - system_b.f0_5`` computed on the full (non-resampled) data.
    ci_lower, ci_upper:
        The 95% confidence interval bounds on that difference, from resampling.
    n_iterations:
        Number of bootstrap resamples performed.
    is_exploratory:
        Always ``True`` in this project — stated explicitly on the result
        object itself, not just in documentation, so downstream code
        (e.g., report generation) cannot accidentally present this as a
        confirmatory test without carrying the caveat.
    """

    observed_difference: float
    ci_lower: float
    ci_upper: float
    n_iterations: int
    is_exploratory: bool = True

    @property
    def excludes_zero(self) -> bool:
        """Whether the 95% CI excludes zero (i.e., the difference direction
        is consistent across resamples). NOTE: given this project's small
        test-set size, this should be reported as suggestive evidence, not
        as a confirmed significant difference — see Section 3 of
        docs/RESEARCH_SPEC.md."""
        return self.ci_lower > 0 or self.ci_upper < 0


def bootstrap_f0_5_difference(
    system_a_edits: list[list[EditAnnotation]],
    system_b_edits: list[list[EditAnnotation]],
    gold_edits: list[list[EditAnnotation]],
    n_iterations: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> BootstrapResult:
    """Bootstrap-resample sentence-level results to estimate a 95% CI on
    the F0.5 difference between two systems.

    Parameters
    ----------
    system_a_edits, system_b_edits:
        Per-sentence hypothesis edits for each system (same sentence order
        and count as `gold_edits`), e.g. from
        ``l1_gec.annotation.errant_wrapper.annotate_pair``.
    gold_edits:
        Per-sentence gold-standard edits, same order/count.
    n_iterations:
        Number of bootstrap resamples (1,000 per docs/RESEARCH_SPEC.md,
        Section 3).
    confidence_level:
        Confidence level for the interval (0.95 -> 95% CI).
    seed:
        Random seed for reproducibility (ADR 0004: no unseeded randomness).

    Returns
    -------
    BootstrapResult

    Raises
    ------
    ValueError
        If the three input lists don't all have equal length, or if there
        are zero sentences to resample.
    """
    n_sentences = len(gold_edits)
    if not (len(system_a_edits) == len(system_b_edits) == n_sentences):
        raise ValueError(
            f"system_a_edits ({len(system_a_edits)}), system_b_edits "
            f"({len(system_b_edits)}), and gold_edits ({n_sentences}) must "
            f"all have the same length."
        )
    if n_sentences == 0:
        raise ValueError("Cannot bootstrap resample zero sentences.")

    rng = np.random.default_rng(seed)

    observed_a = compute_prf_from_edit_sets(system_a_edits, gold_edits)
    observed_b = compute_prf_from_edit_sets(system_b_edits, gold_edits)
    observed_difference = observed_a.f0_5 - observed_b.f0_5

    resampled_differences = np.empty(n_iterations, dtype=float)
    for i in range(n_iterations):
        indices = rng.integers(0, n_sentences, size=n_sentences)
        resampled_a = [system_a_edits[j] for j in indices]
        resampled_b = [system_b_edits[j] for j in indices]
        resampled_gold = [gold_edits[j] for j in indices]

        score_a = compute_prf_from_edit_sets(resampled_a, resampled_gold)
        score_b = compute_prf_from_edit_sets(resampled_b, resampled_gold)
        resampled_differences[i] = score_a.f0_5 - score_b.f0_5

    alpha = 1 - confidence_level
    ci_lower = float(np.percentile(resampled_differences, 100 * (alpha / 2)))
    ci_upper = float(np.percentile(resampled_differences, 100 * (1 - alpha / 2)))

    logger.info(
        "Bootstrap (%d iterations, seed=%d): observed F0.5 diff=%.4f, "
        "%.0f%% CI=[%.4f, %.4f], n_sentences=%d (exploratory — see "
        "docs/RESEARCH_SPEC.md, Section 3)",
        n_iterations,
        seed,
        observed_difference,
        confidence_level * 100,
        ci_lower,
        ci_upper,
        n_sentences,
    )

    return BootstrapResult(
        observed_difference=observed_difference,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        n_iterations=n_iterations,
    )
