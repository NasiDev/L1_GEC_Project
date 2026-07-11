"""Unit tests for l1_gec.data.splitting.

Unlike test_finetune_encoder_decoder.py, these tests have NO dependency on
torch/transformers and were fully executed during development — see
IMPLEMENTATION_STATUS.md for the manual verification run this mirrors.
"""

from __future__ import annotations

import pytest

from l1_gec.data.schema import LearnerRecord
from l1_gec.data.splitting import SplitConfigError, split_records


def _make_records(n: int, prefix: str, cefr_level: str | None = None) -> list[LearnerRecord]:
    return [
        LearnerRecord(
            record_id=f"{prefix}_{i}",
            l1_code="tur",
            source_text=f"source {i}",
            target_text=f"target {i}",
            cefr_level=cefr_level,
        )
        for i in range(n)
    ]


class TestSplitRecordsBasic:
    def test_splits_sum_to_total_record_count(self) -> None:
        records = _make_records(20, "r")
        train, val, test = split_records(records, 0.7, 0.15, 0.15, seed=42, stratify_by=None)
        assert len(train) + len(val) + len(test) == 20

    def test_no_records_dropped_or_duplicated(self) -> None:
        records = _make_records(20, "r")
        train, val, test = split_records(records, 0.7, 0.15, 0.15, seed=42, stratify_by=None)
        all_ids = [r.record_id for r in train + val + test]
        assert len(set(all_ids)) == 20

    def test_same_seed_is_reproducible(self) -> None:
        records = _make_records(20, "r")
        train1, val1, test1 = split_records(records, 0.7, 0.15, 0.15, seed=42, stratify_by=None)
        train2, val2, test2 = split_records(records, 0.7, 0.15, 0.15, seed=42, stratify_by=None)
        assert [r.record_id for r in train1] == [r.record_id for r in train2]
        assert [r.record_id for r in val1] == [r.record_id for r in val2]
        assert [r.record_id for r in test1] == [r.record_id for r in test2]

    def test_different_seed_gives_different_split(self) -> None:
        records = _make_records(20, "r")
        train1, _, _ = split_records(records, 0.7, 0.15, 0.15, seed=42, stratify_by=None)
        train2, _, _ = split_records(records, 0.7, 0.15, 0.15, seed=99, stratify_by=None)
        assert [r.record_id for r in train1] != [r.record_id for r in train2]


class TestSplitRecordsStratification:
    def test_stratifies_proportionally_across_groups(self) -> None:
        records = _make_records(10, "b1", cefr_level="B1") + _make_records(10, "b2", cefr_level="B2")
        train, val, test = split_records(records, 0.7, 0.15, 0.15, seed=42, stratify_by="cefr_level")

        b1_in_train = sum(1 for r in train if r.cefr_level == "B1")
        b2_in_train = sum(1 for r in train if r.cefr_level == "B2")
        assert 6 <= b1_in_train <= 8
        assert 6 <= b2_in_train <= 8

    def test_missing_stratify_attribute_falls_back_gracefully(self) -> None:
        records = _make_records(20, "r", cefr_level=None)
        train, val, test = split_records(records, 0.7, 0.15, 0.15, seed=42, stratify_by="cefr_level")
        assert len(train) + len(val) + len(test) == 20

    def test_stratify_by_none_does_single_split(self) -> None:
        records = _make_records(10, "b1", cefr_level="B1") + _make_records(10, "b2", cefr_level="B2")
        train, val, test = split_records(records, 0.7, 0.15, 0.15, seed=42, stratify_by=None)
        assert len(train) + len(val) + len(test) == 20


class TestSplitRecordsValidation:
    def test_empty_records_raises(self) -> None:
        with pytest.raises(SplitConfigError):
            split_records([], 0.7, 0.15, 0.15, seed=42)

    def test_fractions_not_summing_to_one_raises(self) -> None:
        records = _make_records(10, "r")
        with pytest.raises(SplitConfigError):
            split_records(records, 0.5, 0.5, 0.5, seed=42)

    def test_negative_fraction_raises(self) -> None:
        records = _make_records(10, "r")
        with pytest.raises(SplitConfigError):
            split_records(records, 1.1, -0.1, 0.0, seed=42)
