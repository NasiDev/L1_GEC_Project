"""Wrapper around ERRANT (Bryant, Felice & Briscoe, 2017) for edit extraction
and error-category classification.

IMPORTANT — verification status
--------------------------------
This module's dependency-free logic (category mapping, dataclasses) was
verified in the original development sandbox. The ERRANT-dependent path
(`load_annotator`, `annotate_pair`) has since been debugged against a real
local environment (Python 3.13.14, spaCy 3.8.14, ERRANT 3.0.2) after that
environment surfaced a real bug in `load_annotator` — see its docstring for
the full root-cause explanation. That specific bug is now fixed; re-run
`scripts/verify_errant_wrapper.py` to confirm the fix resolves it in your
environment.

API assumptions, stated explicitly
------------------------------------
- ``errant.load(lang, nlp=None)`` resolves ``nlp`` itself when not given
  one, by treating ``lang`` as a spaCy model name. This does NOT work
  correctly under spaCy 3.x for ``lang="en"`` (spaCy 3.x removed the old
  shortcut model names) — so this module explicitly loads the real spaCy
  model (``en_core_web_sm``) and passes it in via ``nlp=``, per ERRANT's
  own documented usage pattern. See ``load_annotator``'s docstring.
- The returned ``Annotator`` exposes ``.parse(text)`` and
  ``.annotate(orig_doc, cor_doc)``.
- Each returned ``Edit`` object exposes ``o_start``, ``o_end``, ``o_str``,
  ``c_start``, ``c_end``, ``c_str``, and ``type`` attributes, inferred from
  ERRANT's M2 output format (`A o_start o_end|||type|||c_str|||...`).
  If your installed ERRANT version differs, `verify_errant_wrapper.py`
  will surface an `AttributeError` immediately and print `vars(edit)`
  so the mismatch is easy to diagnose and fix in one place
  (`_edit_to_annotation` below).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from l1_gec.data.schema import LearnerRecord

logger = logging.getLogger(__name__)

# Maps an ERRANT "main type" (the second colon-separated segment of an edit
# type, e.g. "DET" in "M:DET") to this project's L1-transfer category
# taxonomy, as defined in configs/l1_profiles/turkish.yaml.
#
# CAVEAT (stated here and in docs/RESEARCH_SPEC.md, Section 4): ERRANT's
# "DET" category covers all determiners (a/an/the/this/that/my/...), not
# specifically articles. Mapping DET -> article_omission is therefore an
# approximation, not an exact match. This is exactly what the planned 15%
# manual-validation sample (Step 3, Week 2 of the milestone plan) is for —
# do not treat this mapping as ground truth without that spot-check.
ERRANT_TO_L1_CATEGORY: dict[str, str] = {
    "DET": "article_omission",           # approximation — see caveat above
    "PREP": "preposition_substitution",
    "WO": "word_order_transfer",
    "SPELL": "spelling",                  # control category
    "PUNCT": "punctuation",               # control category
}

# Edit types not in ERRANT_TO_L1_CATEGORY (e.g., VERB:TENSE, VERB:SVA, NOUN:NUM,
# ORTH, CONJ, MORPH, OTHER, ...) fall into this bucket. They are still recorded
# and reported (see category_distribution below) for completeness, but are not
# part of the primary L1-transfer hypothesis categories (H1/H2 in RESEARCH_SPEC).
UNMAPPED_CATEGORY = "other"
NO_EDIT_CATEGORY = "no_error"


@dataclass(frozen=True)
class EditAnnotation:
    """A single classified edit between a source and target sentence.

    Attributes
    ----------
    o_start, o_end:
        Token-index span of the edit in the original (source) sentence.
    o_str:
        The original text at that span (empty string for a pure insertion).
    c_start, c_end:
        Token-index span of the edit in the corrected (target) sentence.
    c_str:
        The corrected text at that span (empty string for a pure deletion).
    errant_type:
        The raw ERRANT edit type string, e.g. ``"M:DET"``, ``"R:VERB:SVA"``.
    l1_category:
        This project's mapped category (see ``ERRANT_TO_L1_CATEGORY``),
        one of the L1-transfer categories, a control category, ``"other"``,
        or ``"no_error"`` for sentences with a single ``noop`` edit.
    """

    o_start: int
    o_end: int
    o_str: str
    c_start: int
    c_end: int
    c_str: str
    errant_type: str
    l1_category: str


@dataclass
class AnnotatedRecord:
    """A :class:`LearnerRecord` paired with its extracted, classified edits."""

    record: LearnerRecord
    edits: list[EditAnnotation] = field(default_factory=list)

    @property
    def is_noop(self) -> bool:
        """Whether ERRANT found no edits (source and target considered equivalent)."""
        return len(self.edits) == 0 or all(e.errant_type == "noop" for e in self.edits)


def map_errant_type_to_l1_category(errant_type: str) -> str:
    """Map a raw ERRANT edit-type string to this project's category taxonomy.

    Parameters
    ----------
    errant_type:
        A raw ERRANT type string, e.g. ``"M:DET"``, ``"R:VERB:SVA"``,
        ``"U:PUNCT"``, or the special value ``"noop"``.

    Returns
    -------
    str
        One of the keys in :data:`ERRANT_TO_L1_CATEGORY`'s values,
        :data:`UNMAPPED_CATEGORY`, or :data:`NO_EDIT_CATEGORY`.
    """
    if errant_type == "noop":
        return NO_EDIT_CATEGORY

    parts = errant_type.split(":")
    # ERRANT types are "{operation}:{main_type}[:{sub_type}]", e.g. "M:DET"
    # or "R:VERB:SVA". The main type (what we map on) is always parts[1].
    main_type = parts[1] if len(parts) >= 2 else parts[0]
    return ERRANT_TO_L1_CATEGORY.get(main_type, UNMAPPED_CATEGORY)


def _print_diagnostics(context: str) -> None:
    """Print (not just log) environment diagnostics to stderr, guaranteed
    visible in pytest's captured output regardless of logging configuration.

    Deliberately uses `print`, not `logger`, per explicit instruction: this
    must be impossible to miss or filter out.
    """
    import sys
    import traceback

    print(f"\n{'=' * 70}", file=sys.stderr)
    print(f"DIAGNOSTIC DUMP — {context}", file=sys.stderr)
    print("=" * 70, file=sys.stderr)

    print(f"Python executable: {sys.executable}", file=sys.stderr)
    print(f"Python version: {sys.version}", file=sys.stderr)
    print(f"sys.path ({len(sys.path)} entries):", file=sys.stderr)
    for p in sys.path:
        print(f"    {p}", file=sys.stderr)

    try:
        import spacy
        print(f"spacy.__version__: {spacy.__version__}", file=sys.stderr)
        print(f"spacy imported from: {getattr(spacy, '__file__', '<unknown>')}", file=sys.stderr)
    except Exception as exc:  # noqa: BLE001 — diagnostic context, must not itself crash
        print(f"import spacy FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)

    try:
        import errant
        print(f"errant.__version__: {getattr(errant, '__version__', '<unknown>')}", file=sys.stderr)
        print(f"errant imported from: {getattr(errant, '__file__', '<unknown>')}", file=sys.stderr)
    except Exception as exc:  # noqa: BLE001
        print(f"import errant FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)

    try:
        import en_core_web_sm
        print(
            f"en_core_web_sm imported from: {getattr(en_core_web_sm, '__file__', '<unknown>')}",
            file=sys.stderr,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"import en_core_web_sm FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)

    print("Current exception traceback:", file=sys.stderr)
    traceback.print_exc(file=sys.stderr)
    print("=" * 70 + "\n", file=sys.stderr)


def load_annotator(lang: str = "en"):  # noqa: ANN201 — return type is errant.Annotator, an optional dependency
    """Load an ERRANT annotator.

    No exception wrapping of any kind. Every failure prints a full
    diagnostic dump (Python executable, sys.path, spaCy/ERRANT versions and
    locations, en_core_web_sm location, full traceback) to stderr, then the
    ORIGINAL exception propagates completely unchanged — no new exception
    type, no reworded message, no chaining through a different class.

    Parameters
    ----------
    lang:
        Language code. Only ``"en"`` is used in this project. Internally
        mapped to spaCy's full model package name (``"en_core_web_sm"``).

    Returns
    -------
    errant.annotator.Annotator

    Raises
    ------
    Exception
        Whatever ``import errant``/``import spacy``, ``spacy.load()``, or
        ``errant.load()`` actually raise, completely unmodified.
    """
    import errant
    import spacy

    spacy_model_name = "en_core_web_sm" if lang == "en" else lang

    try:
        nlp = spacy.load(spacy_model_name)
    except Exception:
        _print_diagnostics(f"spacy.load({spacy_model_name!r}) raised")
        raise

    try:
        annotator = errant.load(lang, nlp=nlp)
    except Exception:
        _print_diagnostics(f"errant.load({lang!r}, nlp=...) raised")
        raise

    logger.info(
        "Loaded ERRANT annotator for lang=%r using spaCy model %r.", lang, spacy_model_name
    )
    return annotator


def _edit_to_annotation(edit) -> EditAnnotation:  # noqa: ANN001 — edit is errant.edit.Edit
    """Convert a raw ERRANT ``Edit`` object into an :class:`EditAnnotation`.

    This is the single function to update if your installed ERRANT version's
    ``Edit`` attribute names differ from the ones assumed here (see module
    docstring) — everything else in this module depends only on
    :class:`EditAnnotation`, not on the raw ``Edit`` object.
    """
    errant_type = edit.type
    return EditAnnotation(
        o_start=edit.o_start,
        o_end=edit.o_end,
        o_str=edit.o_str,
        c_start=edit.c_start,
        c_end=edit.c_end,
        c_str=edit.c_str,
        errant_type=errant_type,
        l1_category=map_errant_type_to_l1_category(errant_type),
    )


def annotate_pair(annotator, source_text: str, target_text: str) -> list[EditAnnotation]:  # noqa: ANN001
    """Extract and classify edits between one source/target sentence pair.

    Parameters
    ----------
    annotator:
        An annotator returned by :func:`load_annotator`.
    source_text, target_text:
        The uncorrected and gold-corrected sentence.

    Returns
    -------
    list[EditAnnotation]
        Empty list if ERRANT finds the sentences equivalent (a ``noop``).
    """
    orig_doc = annotator.parse(source_text)
    cor_doc = annotator.parse(target_text)
    raw_edits = annotator.annotate(orig_doc, cor_doc)

    return [
        _edit_to_annotation(edit) for edit in raw_edits if edit.type != "noop"
    ]


def annotate_record(annotator, record: LearnerRecord) -> AnnotatedRecord:  # noqa: ANN001
    """Annotate a single :class:`LearnerRecord`, returning an :class:`AnnotatedRecord`."""
    edits = annotate_pair(annotator, record.source_text, record.target_text)
    return AnnotatedRecord(record=record, edits=edits)


def annotate_records(annotator, records: list[LearnerRecord]) -> list[AnnotatedRecord]:  # noqa: ANN001
    """Annotate a batch of records, logging progress every 25 records.

    Parameters
    ----------
    annotator:
        An annotator returned by :func:`load_annotator`.
    records:
        Records to annotate, typically the output of
        :meth:`~l1_gec.data.fce_loader.FCECorpusLoader.load`.

    Returns
    -------
    list[AnnotatedRecord]
    """
    annotated: list[AnnotatedRecord] = []
    for i, record in enumerate(records):
        annotated.append(annotate_record(annotator, record))
        if (i + 1) % 25 == 0:
            logger.info("Annotated %d/%d records.", i + 1, len(records))

    logger.info("Finished annotating %d records.", len(records))
    return annotated


def category_distribution(annotated_records: list[AnnotatedRecord]) -> dict[str, int]:
    """Count edits per L1 category across a batch of annotated records.

    Returns
    -------
    dict[str, int]
        Maps each category name (including ``"other"``) to its edit count.
        Does not include ``"no_error"`` sentences, since those contribute
        no edits by definition — use ``sum(r.is_noop for r in annotated_records)``
        to count error-free sentences separately.
    """
    counts: dict[str, int] = {}
    for annotated in annotated_records:
        for edit in annotated.edits:
            counts[edit.l1_category] = counts.get(edit.l1_category, 0) + 1
    return counts
