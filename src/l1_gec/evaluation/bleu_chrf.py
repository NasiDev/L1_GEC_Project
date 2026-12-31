"""Secondary fluency metrics (BLEU, ChrF) via sacrebleu.

Per docs/RESEARCH_SPEC.md, Section 8: these contextualize overall rewrite
quality alongside ERRANT (the primary, field-standard GEC metric) — they
are not a replacement for ERRANT scoring.

VERIFICATION STATUS: sacrebleu is not installed in the development sandbox;
this module has not been executed. The logic is a thin, low-risk wrapper
around sacrebleu's documented corpus-level scoring functions.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FluencyScores:
    bleu: float
    chrf: float


def compute_bleu_chrf(hypotheses: list[str], references: list[str]) -> FluencyScores:
    """Compute corpus-level BLEU and ChrF scores.

    Parameters
    ----------
    hypotheses:
        System-generated corrected sentences.
    references:
        Gold-standard corrected sentences, same length and order as
        ``hypotheses``.

    Returns
    -------
    FluencyScores

    Raises
    ------
    ValueError
        If ``hypotheses`` and ``references`` have different lengths, or
        either is empty.
    """
    if len(hypotheses) != len(references):
        raise ValueError(
            f"hypotheses ({len(hypotheses)}) and references ({len(references)}) "
            f"must have the same length."
        )
    if not hypotheses:
        raise ValueError("Cannot compute BLEU/ChrF on empty input.")

    import sacrebleu

    # sacrebleu expects references as list[list[str]]: outer list is one
    # list per reference set (we have exactly one reference per hypothesis,
    # so this is [references] — a single-element list of the reference list).
    bleu = sacrebleu.corpus_bleu(hypotheses, [references])
    chrf = sacrebleu.corpus_chrf(hypotheses, [references])

    logger.info(
        "Computed BLEU=%.2f, ChrF=%.2f over %d sentences.", bleu.score, chrf.score, len(hypotheses)
    )
    return FluencyScores(bleu=bleu.score, chrf=chrf.score)
