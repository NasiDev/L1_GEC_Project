"""Unit tests for l1_gec.annotation.errant_wrapper.

VERIFICATION STATUS: these tests were written and carefully reviewed against
ERRANT's documented API and official README example, but could NOT be run
in the development sandbox (no network access to install `errant` or
download the spaCy `en_core_web_sm` model). `pytest.importorskip` below
means these tests will be silently skipped (not failed) in any environment
without `errant` installed — including, currently, this sandbox. Run
`make test` in your own environment (or `scripts/verify_errant_wrapper.py`
for a faster, non-pytest sanity check) and paste the output back so any
mismatch between this code and the real library can be fixed together.
"""

from __future__ import annotations

import pytest

errant = pytest.importorskip("errant")

from l1_gec.annotation.errant_wrapper import (  # noqa: E402
    annotate_pair,
    category_distribution,
    load_annotator,
    map_errant_type_to_l1_category,
)
from l1_gec.annotation.errant_wrapper import annotate_record  # noqa: E402
from l1_gec.data.schema import LearnerRecord  # noqa: E402


@pytest.fixture(scope="module")
def annotator():
    """Loaded once per test module — loading spaCy models is slow."""
    return load_annotator("en")


class TestMapErrantTypeToL1Category:
    def test_det_maps_to_article_omission(self) -> None:
        assert map_errant_type_to_l1_category("M:DET") == "article_omission"
        assert map_errant_type_to_l1_category("R:DET") == "article_omission"

    def test_prep_maps_to_preposition_substitution(self) -> None:
        assert map_errant_type_to_l1_category("R:PREP") == "preposition_substitution"

    def test_wo_maps_to_word_order_transfer(self) -> None:
        assert map_errant_type_to_l1_category("R:WO") == "word_order_transfer"

    def test_spell_maps_to_spelling_control_category(self) -> None:
        assert map_errant_type_to_l1_category("R:SPELL") == "spelling"

    def test_punct_maps_to_punctuation_control_category(self) -> None:
        assert map_errant_type_to_l1_category("U:PUNCT") == "punctuation"

    def test_unmapped_type_falls_back_to_other(self) -> None:
        assert map_errant_type_to_l1_category("R:VERB:SVA") == "other"
        assert map_errant_type_to_l1_category("R:NOUN:NUM") == "other"

    def test_noop_maps_to_no_error(self) -> None:
        assert map_errant_type_to_l1_category("noop") == "no_error"


class TestAnnotatePairAgainstOfficialERRANTExample:
    """Uses the exact example from ERRANT's own README (chrisjbryant/errant),
    where the expected M2 output is documented as:
        A 1 2|||R:VERB:SVA|||is|||REQUIRED|||-NONE-|||0
        A 2 2|||M:DET|||a|||REQUIRED|||-NONE-|||0
        A 2 3|||R:SPELL|||grammatical|||REQUIRED|||-NONE-|||0
    This is the strongest available correctness check, since the expected
    output comes from the library's own documentation, not our assumption.
    """

    def test_official_example_produces_three_documented_edits(self, annotator) -> None:
        edits = annotate_pair(
            annotator,
            "This are gramamtical sentence .",
            "This is a grammatical sentence .",
        )
        edit_types = sorted(e.errant_type for e in edits)
        assert edit_types == ["M:DET", "R:SPELL", "R:VERB:SVA"], (
            f"Expected exactly the 3 edit types documented in ERRANT's own README, "
            f"got: {edit_types}. If this fails, your installed ERRANT version may "
            f"produce different output than the documented example — worth checking "
            f"`pip show errant` version against the README's expectations."
        )

    def test_official_example_det_edit_has_correct_span_and_correction(self, annotator) -> None:
        edits = annotate_pair(
            annotator,
            "This are gramamtical sentence .",
            "This is a grammatical sentence .",
        )
        det_edit = next(e for e in edits if e.errant_type == "M:DET")
        assert det_edit.o_start == 2
        assert det_edit.o_end == 2
        assert det_edit.c_str == "a"
        assert det_edit.l1_category == "article_omission"


class TestAnnotatePairTurkishTransferPatterns:
    """Sentence pairs matching the synthetic fixtures used in
    tests/test_fce_loader.py, representative of Turkish L1-transfer patterns
    (docs/RESEARCH_SPEC.md, Section 4)."""

    def test_verb_form_error_produces_edits(self, annotator) -> None:
        edits = annotate_pair(annotator, "I am go to school every day.", "I am going to school every day.")
        assert len(edits) > 0

    def test_identical_sentences_produce_no_edits(self, annotator) -> None:
        edits = annotate_pair(
            annotator,
            "This sentence has no errors at all.",
            "This sentence has no errors at all.",
        )
        assert edits == []


class TestAnnotateRecordAndDistribution:
    def test_annotate_record_wraps_learner_record(self, annotator) -> None:
        record = LearnerRecord(
            record_id="test_0001",
            l1_code="tur",
            source_text="This are gramamtical sentence .",
            target_text="This is a grammatical sentence .",
        )
        annotated = annotate_record(annotator, record)
        assert annotated.record is record
        assert len(annotated.edits) == 3
        assert annotated.is_noop is False

    def test_noop_record_reports_is_noop_true(self, annotator) -> None:
        record = LearnerRecord(
            record_id="test_0002",
            l1_code="tur",
            source_text="No errors here.",
            target_text="No errors here.",
        )
        annotated = annotate_record(annotator, record)
        assert annotated.is_noop is True

    def test_category_distribution_counts_correctly(self, annotator) -> None:
        record = LearnerRecord(
            record_id="test_0003",
            l1_code="tur",
            source_text="This are gramamtical sentence .",
            target_text="This is a grammatical sentence .",
        )
        annotated = annotate_record(annotator, record)
        dist = category_distribution([annotated])

        assert dist.get("article_omission") == 1
        assert dist.get("spelling") == 1
        assert dist.get("other") == 1  # R:VERB:SVA falls into "other"
