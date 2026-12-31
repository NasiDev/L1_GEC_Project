"""Unit tests for l1_gec.evaluation.bootstrap_significance.

All tests here were genuinely executed during development (pure Python +
numpy, no ML dependency needed) — see IMPLEMENTATION_STATUS.md.
"""

from __future__ import annotations

import pytest

from l1_gec.annotation.errant_wrapper import EditAnnotation
from l1_gec.evaluation.bootstrap_significance import bootstrap_f0_5_difference


def _edit(o_start=1, c_str="is", errant_type="R:VERB:SVA", l1_category="other"):
    return EditAnnotation(
        o_start=o_start,
        o_end=o_start + 1,
        o_str="x",
        c_start=0,
        c_end=0,
        c_str=c_str,
        errant_type=errant_type,
        l1_category=l1_category,
    )


class TestBootstrapF05Difference:
    def test_clear_difference_is_detected_and_excludes_zero(self) -> None:
        perfect_edit = _edit(1, "is")
        wrong_edit = _edit(5, "wrong")
        gold = [[perfect_edit] for _ in range(20)]
        system_a = [[perfect_edit] for _ in range(20)]  # always matches gold
        system_b = [[wrong_edit] for _ in range(20)]  # never matches gold

        result = bootstrap_f0_5_difference(system_a, system_b, gold, n_iterations=500, seed=42)

        assert result.observed_difference == 1.0
        assert result.excludes_zero is True
        assert result.is_exploratory is True

    def test_identical_systems_have_zero_difference(self) -> None:
        gold = [[_edit(1, "is")] for _ in range(10)]
        result = bootstrap_f0_5_difference(gold, gold, gold, n_iterations=500, seed=42)
        assert result.observed_difference == 0.0
        assert result.excludes_zero is False

    def test_same_seed_is_reproducible(self) -> None:
        gold = [[_edit(1, "is")] for _ in range(10)]
        other = [[_edit(2, "was")] for _ in range(10)]
        r1 = bootstrap_f0_5_difference(gold, other, gold, n_iterations=200, seed=7)
        r2 = bootstrap_f0_5_difference(gold, other, gold, n_iterations=200, seed=7)
        assert r1.ci_lower == r2.ci_lower
        assert r1.ci_upper == r2.ci_upper

    def test_mismatched_lengths_raise(self) -> None:
        gold = [[_edit()] for _ in range(10)]
        short = [[_edit()] for _ in range(5)]
        with pytest.raises(ValueError):
            bootstrap_f0_5_difference(gold, short, gold, n_iterations=10)

    def test_empty_input_raises(self) -> None:
        with pytest.raises(ValueError):
            bootstrap_f0_5_difference([], [], [], n_iterations=10)

    def test_result_is_always_marked_exploratory(self) -> None:
        gold = [[_edit()] for _ in range(5)]
        result = bootstrap_f0_5_difference(gold, gold, gold, n_iterations=100, seed=1)
        assert result.is_exploratory is True

    def test_n_iterations_recorded_on_result(self) -> None:
        gold = [[_edit()] for _ in range(5)]
        result = bootstrap_f0_5_difference(gold, gold, gold, n_iterations=333, seed=1)
        assert result.n_iterations == 333
