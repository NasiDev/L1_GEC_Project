"""Unit tests for l1_gec.evaluation.error_breakdown.

All tests here were genuinely executed during development (pure Python,
no dependencies beyond the standard library) — see IMPLEMENTATION_STATUS.md.
"""

from __future__ import annotations

import csv

import pytest

from l1_gec.evaluation.errant_metrics import PRFScore
from l1_gec.evaluation.error_breakdown import (
    ErrorBreakdownError,
    build_comparison_table,
    find_weakest_category_per_system,
    write_comparison_table_csv,
)


def _score(f0_5: float) -> PRFScore:
    return PRFScore(
        precision=f0_5,
        recall=f0_5,
        f0_5=f0_5,
        true_positives=1,
        false_positives=1,
        false_negatives=1,
    )


SAMPLE_SCORES = {
    "t5_finetuned": {"article_omission": _score(0.75), "spelling": _score(0.9)},
    "gector_baseline": {"article_omission": _score(0.38), "spelling": _score(0.84)},
}


class TestBuildComparisonTable:
    def test_produces_one_row_per_system_category_pair(self) -> None:
        rows = build_comparison_table(SAMPLE_SCORES)
        assert len(rows) == 4

    def test_rows_sorted_by_system_then_category(self) -> None:
        rows = build_comparison_table(SAMPLE_SCORES)
        assert rows[0]["system"] == "gector_baseline"
        assert rows[-1]["system"] == "t5_finetuned"

    def test_empty_input_raises(self) -> None:
        with pytest.raises(ErrorBreakdownError):
            build_comparison_table({})

    def test_row_contains_all_expected_fields(self) -> None:
        rows = build_comparison_table(SAMPLE_SCORES)
        expected_keys = {
            "system",
            "category",
            "precision",
            "recall",
            "f0_5",
            "true_positives",
            "false_positives",
            "false_negatives",
        }
        assert set(rows[0].keys()) == expected_keys


class TestFindWeakestCategoryPerSystem:
    def test_identifies_lowest_f0_5_category(self) -> None:
        weakest = find_weakest_category_per_system(SAMPLE_SCORES)
        assert weakest["t5_finetuned"] == ("article_omission", 0.75)
        assert weakest["gector_baseline"] == ("article_omission", 0.38)

    def test_excludes_no_error_category_by_default(self) -> None:
        scores = {"sys_a": {**SAMPLE_SCORES["t5_finetuned"], "no_error": _score(0.0)}}
        weakest = find_weakest_category_per_system(scores)
        assert weakest["sys_a"][0] == "article_omission"

    def test_system_with_only_excluded_categories_is_omitted(self) -> None:
        scores = {"sys_a": {"no_error": _score(0.0)}}
        weakest = find_weakest_category_per_system(scores)
        assert "sys_a" not in weakest


class TestWriteComparisonTableCSV:
    def test_writes_readable_csv_with_correct_row_count(self, tmp_path) -> None:
        output_path = tmp_path / "comparison.csv"
        result_path = write_comparison_table_csv(SAMPLE_SCORES, output_path)

        assert result_path == output_path
        with output_path.open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 4

    def test_creates_parent_directories(self, tmp_path) -> None:
        output_path = tmp_path / "nested" / "dir" / "comparison.csv"
        write_comparison_table_csv(SAMPLE_SCORES, output_path)
        assert output_path.is_file()
