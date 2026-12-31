"""ERRANT-based Precision/Recall/F0.5 scoring for GEC system outputs.

Split deliberately into two layers:
- :func:`compute_prf_from_edit_sets` — pure Python, given precomputed edit
  lists. Fully testable without errant/spaCy installed (see
  tests/test_errant_metrics.py).
- :func:`evaluate_predictions` — orchestrates calling
  ``l1_gec.annotation.errant_wrapper.annotate_pair`` to get those edit
  lists in the first place, which does require errant/spaCy.

This mirrors the standard ERRANT scoring methodology (as used in the
BEA-2019 shared task and ``errant_compare``): hypothesis edits are extracted
between (source, model_output), gold edits between (source, reference), and
scored via exact-match set comparison — not by directly comparing
model_output to reference token-by-token.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from l1_gec.annotation.errant_wrapper import EditAnnotation

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PRFScore:
    """Precision/Recall/F0.5 with the underlying counts, for transparency.

    F0.5 (rather than F1) is the standard GEC metric, weighting precision
    higher than recall — per docs/RESEARCH_SPEC.md, Section 8.
    """

    precision: float
    recall: float
    f0_5: float
    true_positives: int
    false_positives: int
    false_negatives: int


def _edit_key(edit: EditAnnotation, match_type: bool) -> tuple:
    """Reduce an edit to a comparable tuple for exact-match scoring.

    Parameters
    ----------
    match_type:
        If True, the ERRANT type is part of the match key (used for
        per-category scoring). If False, only span + correction are
        compared (used for overall scoring, matching standard ERRANT
        practice where type-agnostic matching is the default).
    """
    base = (edit.o_start, edit.o_end, edit.c_str)
    return (*base, edit.errant_type) if match_type else base


def compute_prf_from_edit_sets(
    hypothesis_edits_per_sentence: list[list[EditAnnotation]],
    gold_edits_per_sentence: list[list[EditAnnotation]],
    match_type: bool = False,
) -> PRFScore:
    """Compute aggregate Precision/Recall/F0.5 given precomputed edit lists.

    Parameters
    ----------
    hypothesis_edits_per_sentence:
        One list of edits per sentence, extracted between (source,
        model_output).
    gold_edits_per_sentence:
        One list of edits per sentence, extracted between (source,
        reference) — must be the same length and same sentence order as
        ``hypothesis_edits_per_sentence``.
    match_type:
        See :func:`_edit_key`.

    Returns
    -------
    PRFScore

    Raises
    ------
    ValueError
        If the two lists have different lengths (they must correspond to
        the same sentences in the same order).
    """
    if len(hypothesis_edits_per_sentence) != len(gold_edits_per_sentence):
        raise ValueError(
            f"hypothesis and gold edit lists must have the same number of "
            f"sentences, got {len(hypothesis_edits_per_sentence)} vs "
            f"{len(gold_edits_per_sentence)}."
        )

    tp = fp = fn = 0
    for hyp_edits, gold_edits in zip(
        hypothesis_edits_per_sentence, gold_edits_per_sentence, strict=True
    ):
        hyp_keys = {_edit_key(e, match_type) for e in hyp_edits}
        gold_keys = {_edit_key(e, match_type) for e in gold_edits}

        tp += len(hyp_keys & gold_keys)
        fp += len(hyp_keys - gold_keys)
        fn += len(gold_keys - hyp_keys)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    beta_sq = 0.5**2
    denom = beta_sq * precision + recall
    f0_5 = (1 + beta_sq) * precision * recall / denom if denom > 0 else 0.0

    return PRFScore(
        precision=precision,
        recall=recall,
        f0_5=f0_5,
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
    )


def compute_prf_per_category(
    hypothesis_edits_per_sentence: list[list[EditAnnotation]],
    gold_edits_per_sentence: list[list[EditAnnotation]],
) -> dict[str, PRFScore]:
    """Compute per-L1-category Precision/Recall/F0.5.

    For each category present in either the hypothesis or gold edits,
    scores are computed considering only edits of that category — this is
    what lets the eventual analysis (Step 6) show whether a system fails
    specifically on Turkish L1-transfer categories (article, preposition,
    word order) versus generally.

    Returns
    -------
    dict[str, PRFScore]
        Keyed by ``l1_category`` (see ``errant_wrapper.ERRANT_TO_L1_CATEGORY``).
    """
    all_categories: set[str] = set()
    for sentence_edits in hypothesis_edits_per_sentence + gold_edits_per_sentence:
        all_categories.update(e.l1_category for e in sentence_edits)

    scores: dict[str, PRFScore] = {}
    for category in sorted(all_categories):
        filtered_hyp = [
            [e for e in edits if e.l1_category == category]
            for edits in hypothesis_edits_per_sentence
        ]
        filtered_gold = [
            [e for e in edits if e.l1_category == category] for edits in gold_edits_per_sentence
        ]
        scores[category] = compute_prf_from_edit_sets(filtered_hyp, filtered_gold)

    return scores


def evaluate_predictions(
    annotator,  # noqa: ANN001 — errant.Annotator, optional dependency
    source_texts: list[str],
    hypothesis_texts: list[str],
    reference_texts: list[str],
) -> tuple[PRFScore, dict[str, PRFScore]]:
    """Full ERRANT-based evaluation: extract edits and score in one call.

    Parameters
    ----------
    annotator:
        An annotator from ``l1_gec.annotation.errant_wrapper.load_annotator()``.
    source_texts, hypothesis_texts, reference_texts:
        Parallel lists of equal length: the original learner sentences,
        the system's corrected output, and the gold-standard correction.

    Returns
    -------
    tuple[PRFScore, dict[str, PRFScore]]
        Overall score, and per-category scores.

    Raises
    ------
    ValueError
        If the three input lists don't have equal length.
    """
    if not (len(source_texts) == len(hypothesis_texts) == len(reference_texts)):
        raise ValueError(
            f"source_texts ({len(source_texts)}), hypothesis_texts "
            f"({len(hypothesis_texts)}), and reference_texts "
            f"({len(reference_texts)}) must all have the same length."
        )

    from l1_gec.annotation.errant_wrapper import annotate_pair

    hyp_edits_per_sentence = [
        annotate_pair(annotator, src, hyp)
        for src, hyp in zip(source_texts, hypothesis_texts, strict=True)
    ]
    gold_edits_per_sentence = [
        annotate_pair(annotator, src, ref)
        for src, ref in zip(source_texts, reference_texts, strict=True)
    ]

    overall = compute_prf_from_edit_sets(hyp_edits_per_sentence, gold_edits_per_sentence)
    per_category = compute_prf_per_category(hyp_edits_per_sentence, gold_edits_per_sentence)

    logger.info(
        "Evaluated %d sentences: overall P=%.3f R=%.3f F0.5=%.3f",
        len(source_texts),
        overall.precision,
        overall.recall,
        overall.f0_5,
    )
    return overall, per_category
