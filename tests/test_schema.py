"""Unit tests for l1_gec.data.schema.LearnerRecord.

These are the only substantive tests possible at Step 1, since schema.py
is the only piece of genuine data-layer logic implemented so far
(base_loader.py is an abstract interface with no concrete behavior to test
until Step 2's FCECorpusLoader exists).
"""

from __future__ import annotations

import pytest

from l1_gec.data.schema import LearnerRecord


def test_valid_record_constructs_successfully() -> None:
    record = LearnerRecord(
        record_id="fce_tur_0001",
        l1_code="tur",
        source_text="I am go to school.",
        target_text="I am going to school.",
        cefr_level="B1",
    )
    assert record.record_id == "fce_tur_0001"
    assert record.l1_code == "tur"
    assert record.metadata == {}


def test_record_without_cefr_level_defaults_to_none() -> None:
    record = LearnerRecord(
        record_id="fce_tur_0002",
        l1_code="tur",
        source_text="She go to market.",
        target_text="She goes to the market.",
    )
    assert record.cefr_level is None


@pytest.mark.parametrize(
    "field_name,invalid_value",
    [
        ("record_id", ""),
        ("record_id", "   "),
        ("l1_code", ""),
        ("source_text", ""),
        ("source_text", "   "),
        ("target_text", ""),
    ],
)
def test_empty_required_fields_raise_value_error(field_name: str, invalid_value: str) -> None:
    valid_kwargs = {
        "record_id": "fce_tur_0003",
        "l1_code": "tur",
        "source_text": "I go school.",
        "target_text": "I go to school.",
    }
    valid_kwargs[field_name] = invalid_value

    with pytest.raises(ValueError):
        LearnerRecord(**valid_kwargs)


def test_is_unchanged_true_when_source_equals_target() -> None:
    record = LearnerRecord(
        record_id="fce_tur_0004",
        l1_code="tur",
        source_text="This sentence has no errors.",
        target_text="This sentence has no errors.",
    )
    assert record.is_unchanged is True


def test_is_unchanged_false_when_source_differs_from_target() -> None:
    record = LearnerRecord(
        record_id="fce_tur_0005",
        l1_code="tur",
        source_text="I am go to school.",
        target_text="I am going to school.",
    )
    assert record.is_unchanged is False


def test_is_unchanged_ignores_surrounding_whitespace() -> None:
    record = LearnerRecord(
        record_id="fce_tur_0006",
        l1_code="tur",
        source_text="  Identical sentence.  ",
        target_text="Identical sentence.",
    )
    assert record.is_unchanged is True


def test_metadata_defaults_are_independent_between_instances() -> None:
    """Guards against the classic mutable-default-argument bug: each record's
    metadata dict must be its own object, not a shared reference."""
    record_a = LearnerRecord(
        record_id="fce_tur_0007", l1_code="tur", source_text="a", target_text="a"
    )
    record_b = LearnerRecord(
        record_id="fce_tur_0008", l1_code="tur", source_text="b", target_text="b"
    )
    record_a.metadata["injected"] = True
    assert "injected" not in record_b.metadata
