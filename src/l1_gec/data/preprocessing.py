"""Text preprocessing utilities shared by corpus loaders.

These functions are deliberately dependency-light (standard library only)
rather than pulling in spaCy/NLTK at this stage, since the FCE Turkish
subset is small (~75 documents) and a heavyweight sentence-segmentation
model is not justified yet. See :func:`segment_into_sentences` docstring
for the explicit limitations of this approach and the documented upgrade
path if segmentation quality turns out to matter for results.
"""

from __future__ import annotations

import re

# Matches sentence-ending punctuation (., !, ?) followed by whitespace and
# an uppercase letter or end of string — a standard, simple heuristic.
# Deliberately does not try to handle abbreviations (e.g., "Mr.", "e.g.")
# specially; see the docstring below for why that's an acceptable tradeoff
# at this project's scale, and what to do if it isn't.
_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'])")

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_whitespace(text: str) -> str:
    """Collapse runs of whitespace (including newlines/tabs) to single spaces
    and strip leading/trailing whitespace.

    This is applied uniformly to both source and target text before any
    comparison or metric computation, so that whitespace differences
    introduced by XML formatting (indentation, line breaks in the raw
    corpus file) are never mistaken for genuine grammatical edits.

    Parameters
    ----------
    text:
        Raw text, potentially containing irregular whitespace from XML
        pretty-printing or the original corpus formatting.

    Returns
    -------
    str
        Whitespace-normalized text.
    """
    return _WHITESPACE_RE.sub(" ", text).strip()


def segment_into_sentences(text: str) -> list[str]:
    """Split a paragraph of text into sentences using a simple regex heuristic.

    Limitations (stated explicitly, per project convention of not hiding
    known weaknesses — see docs/RESEARCH_SPEC.md, Section 10):
    - Does not special-case abbreviations (e.g., "Dr.", "e.g.", "U.S.") and
      will sometimes over-segment on these.
    - Does not handle nested quotations or unusual punctuation robustly.

    This is an acceptable tradeoff for a ~75-document corpus where manual
    spot-checking (planned in Step 3's ERRANT-annotation validation step)
    will catch systematic segmentation errors. If segmentation quality
    turns out to materially affect results, the documented upgrade path is
    to replace this function's implementation with spaCy's sentencizer
    (`en_core_web_sm`) without changing its signature or any caller code —
    this function is intentionally the single choke point for segmentation
    logic (ADR 0004: config-driven, swappable components).

    Parameters
    ----------
    text:
        A normalized (see :func:`normalize_whitespace`) paragraph of text.

    Returns
    -------
    list[str]
        Non-empty sentence strings, in original order.
    """
    normalized = normalize_whitespace(text)
    if not normalized:
        return []

    candidates = _SENTENCE_BOUNDARY_RE.split(normalized)
    return [s.strip() for s in candidates if s.strip()]
