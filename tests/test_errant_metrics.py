"""Unit tests for l1_gec.evaluation.errant_metrics.

All tests use hand-built EditAnnotation objects (bypassing errant entirely),
mirroring the manual verification run in IMPLEMENTATION_STATUS.md — these
were genuinely executed during development.
"""

from __future__ import annotations

import pytest

from l1_gec.annotation.errant_wrapper import EditAnnotation
from l1_gec.evaluation.errant_metrics import compute_prf_from_edit_sets, compute_prf_per_category


def _edit(o_start=1, o_end=2, c_str="is", errant_type="R:VERB:SVA", l1_category="other"):
    return EditAnnotation(
        o_start=o_start,
        o_end=o_end,
        o_str="x",
        c_start=0,
        c_end=0,
        c_str=c_str,
        errant_type=errant_type,
        l1_category=l1_category,
    )


class TestComputePRFFromEditSets:
    def test_perfect_match_gives_perfect_score(self) -> None:
        edit = _edit()
        score = compute_prf_from_edit_sets([[edit]], [[edit]])
        assert score.precision == 1.0
        assert score.recall == 1.0
        assert score.f0_5 == 1.0
        assert score.true_positives == 1
        assert score.false_positives == 0
        assert score.false_negatives == 0

    def test_completely_disjoint_edits_give_zero_score(self) -> None:
        hyp = _edit(o_start=1, o_end=2, c_str="is")
        gold = _edit(o_start=5, o_end=6, c_str="are")
        score = compute_prf_from_edit_sets([[hyp]], [[gold]])
        assert score.precision == 0.0
        assert score.recall == 0.0
        assert score.f0_5 == 0.0

    def test_no_edits_either_side_gives_zero_not_crash(self) -> None:
        score = compute_prf_from_edit_sets([[]], [[]])
        assert score.precision == 0.0
        assert score.recall == 0.0
        assert score.f0_5 == 0.0

    def test_partial_overlap_counts_correctly(self) -> None:
        shared = _edit(o_start=1, o_end=2, c_str="is")
        hyp_only = _edit(o_start=5, o_end=6, c_str="spurious", errant_type="R:SPELL")
        gold_only = _edit(o_start=2, o_end=2, c_str="a", errant_type="M:DET")

        score = compute_prf_from_edit_sets([[shared, hyp_only]], [[shared, gold_only]])
        assert score.true_positives == 1
        assert score.false_positives == 1
        assert score.false_negatives == 1
        assert score.precision == pytest.approx(0.5)
        assert score.recall == pytest.approx(0.5)

    def test_mismatched_sentence_counts_raises(self) -> None:
        with pytest.raises(ValueError):
            compute_prf_from_edit_sets([[]], [[], []])

    def test_match_type_true_distinguishes_same_span_different_type(self) -> None:
        """Two edits with the same span/correction but different ERRANT types
        should count as a mismatch when match_type=True, but a match when
        match_type=False (the default, standard ERRANT overall-scoring mode)."""
        hyp = _edit(o_start=1, o_end=2, c_str="is", errant_type="R:VERB:SVA")
        gold = _edit(o_start=1, o_end=2, c_str="is", errant_type="R:VERB:FORM")

        score_no_type = compute_prf_from_edit_sets([[hyp]], [[gold]], match_type=False)
        assert score_no_type.true_positives == 1

        score_with_type = compute_prf_from_edit_sets([[hyp]], [[gold]], match_type=True)
        assert score_with_type.true_positives == 0
        assert score_with_type.false_positives == 1
        assert score_with_type.false_negatives == 1


class TestComputePRFPerCategory:
    def test_isolates_each_category_independently(self) -> None:
        tp_edit = _edit(
            o_start=1, o_end=2, c_str="is", errant_type="R:VERB:SVA", l1_category="other"
        )
        fp_edit = _edit(
            o_start=5, o_end=6, c_str="x", errant_type="R:SPELL", l1_category="spelling"
        )
        fn_edit = _edit(
            o_start=2, o_end=2, c_str="a", errant_type="M:DET", l1_category="article_omission"
        )

        per_category = compute_prf_per_category([[tp_edit, fp_edit]], [[tp_edit, fn_edit]])

        assert per_category["other"].true_positives == 1
        assert per_category["other"].false_positives == 0
        assert per_category["spelling"].false_positives == 1
        assert per_category["article_omission"].false_negatives == 1

    def test_empty_input_returns_empty_dict(self) -> None:
        assert compute_prf_per_category([[]], [[]]) == {}
