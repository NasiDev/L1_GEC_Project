"""Unit tests for l1_gec.data.preprocessing."""

from __future__ import annotations

from l1_gec.data.preprocessing import normalize_whitespace, segment_into_sentences


def test_normalize_whitespace_collapses_multiple_spaces() -> None:
    assert normalize_whitespace("I  am   go to school.") == "I am go to school."


def test_normalize_whitespace_collapses_newlines_and_tabs() -> None:
    assert normalize_whitespace("Line one.\n\tLine two.") == "Line one. Line two."


def test_normalize_whitespace_strips_leading_and_trailing() -> None:
    assert normalize_whitespace("   padded text   ") == "padded text"


def test_normalize_whitespace_empty_string_returns_empty() -> None:
    assert normalize_whitespace("") == ""
    assert normalize_whitespace("   ") == ""


def test_segment_into_sentences_splits_on_period() -> None:
    result = segment_into_sentences("First sentence. Second sentence.")
    assert result == ["First sentence.", "Second sentence."]


def test_segment_into_sentences_splits_on_question_and_exclamation() -> None:
    result = segment_into_sentences("Are you here? Yes! I am.")
    assert result == ["Are you here?", "Yes!", "I am."]


def test_segment_into_sentences_empty_input_returns_empty_list() -> None:
    assert segment_into_sentences("") == []
    assert segment_into_sentences("   ") == []


def test_segment_into_sentences_single_sentence_no_split() -> None:
    assert segment_into_sentences("Just one sentence here.") == ["Just one sentence here."]


def test_segment_into_sentences_known_limitation_abbreviation() -> None:
    """Documents the known, accepted limitation (see preprocessing.py docstring):
    abbreviations are not special-cased, so this WILL over-segment. This test
    exists so that if the heuristic is ever swapped for something smarter,
    a developer notices this test's expectation needs revisiting rather than
    the behavior silently changing."""
    result = segment_into_sentences("Dr. Smith arrived early.")
    assert result == ["Dr.", "Smith arrived early."]
