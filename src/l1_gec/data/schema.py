"""Standardized data schema for learner-corpus records.

Every data loader in ``l1_gec.data`` (regardless of source corpus or L1
population) must produce records conforming to :class:`LearnerRecord`. This
is the contract that lets every downstream module — annotation, evaluation,
reporting — remain corpus-agnostic and L1-agnostic (ADR 0004: config-driven,
extensible design).

Adding a new data source (e.g., a future Persian or Azerbaijani corpus,
see ``configs/l1_profiles/persian.yaml``) requires only a new loader that
returns :class:`LearnerRecord` instances — no changes to annotation,
evaluation, or reporting code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class LearnerRecord:
    """A single learner-corpus example: one source sentence and its
    gold-corrected counterpart, with provenance metadata.

    Attributes
    ----------
    record_id:
        A stable, unique identifier for this record within its source
        corpus (e.g., ``"fce_tur_0001"``). Used to trace every reported
        result back to a specific example.
    l1_code:
        ISO 639-3 code of the learner's first language (e.g., ``"tur"``
        for Turkish). Must match the ``l1_code`` field in the corresponding
        L1 profile config (``configs/l1_profiles/*.yaml``).
    source_text:
        The original, uncorrected learner sentence.
    target_text:
        The gold-standard corrected sentence, as annotated in the source
        corpus.
    cefr_level:
        The learner's CEFR proficiency level, if available in the source
        corpus (e.g., ``"B2"``). ``None`` if not provided by the corpus.
    metadata:
        Corpus-specific extra fields that don't belong in the core schema
        (e.g., original document ID, exam script number). Kept as a dict
        so the core schema doesn't need to grow every time a new corpus
        exposes a slightly different set of extra fields.

    Raises
    ------
    ValueError:
        If ``source_text``, ``target_text``, ``record_id``, or ``l1_code``
        is empty. A record with missing core fields is not silently
        accepted — this would otherwise let a malformed row from an
        upstream corpus propagate silently into evaluation results.
    """

    record_id: str
    l1_code: str
    source_text: str
    target_text: str
    cefr_level: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.record_id.strip():
            raise ValueError("LearnerRecord.record_id must not be empty.")
        if not self.l1_code.strip():
            raise ValueError("LearnerRecord.l1_code must not be empty.")
        if not self.source_text.strip():
            raise ValueError(
                f"LearnerRecord.source_text must not be empty (record_id={self.record_id!r})."
            )
        if not self.target_text.strip():
            raise ValueError(
                f"LearnerRecord.target_text must not be empty (record_id={self.record_id!r})."
            )

    @property
    def is_unchanged(self) -> bool:
        """Whether the gold correction is identical to the source (no edits).

        Useful during annotation (Step 3) to distinguish sentences with zero
        gold-standard errors from sentences that genuinely require correction.
        """
        return self.source_text.strip() == self.target_text.strip()
