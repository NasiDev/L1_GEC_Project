"""Unit tests for l1_gec.data.fce_loader.FCECorpusLoader.

All tests use synthetic XML fixtures under tests/fixtures/. The fixtures
follow the real FCE hierarchy verified from the licensed corpus:
<train>/<script>/<learner l1="..."> and answer elements inside that same
<script>. The real Turkish corpus value is "tr"; the internal project label
used in these tests is l1_code="tur".
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from l1_gec.data.fce_loader import (
    FCECorpusLoader,
    FCEXMLStructureError,
    inspect_xml_structure,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"
MIXED_FIXTURE = FIXTURES_DIR / "synthetic_fce_mixed_languages.xml"


def make_loader(
    source_path: Path,
    *,
    corpus_l1: str = "tr",
    l1_code: str = "tur",
) -> FCECorpusLoader:
    return FCECorpusLoader(
        source_path=source_path,
        l1_code=l1_code,
        l1_name_in_corpus=corpus_l1,
    )


class TestInspectXMLStructure:
    def test_reports_expected_tags_for_valid_fixture(self) -> None:
        result = inspect_xml_structure(FIXTURES_DIR / "synthetic_fce_turkish.xml")
        assert "script" in result
        assert "learner" in result
        assert "answer1" in result
        assert "text" in result
        assert "e" in result
        assert "i" in result
        assert "c" in result


class TestFCECorpusLoaderSingleFile:
    def test_loads_records_for_matching_language(self) -> None:
        records = make_loader(
            FIXTURES_DIR / "synthetic_fce_turkish.xml"
        ).load()

        assert len(records) > 0
        assert all(record.l1_code == "tur" for record in records)
        assert all(record.metadata["source_file"] == "synthetic_fce_turkish.xml"
                   for record in records)
        assert all("answer_group_id" in record.metadata for record in records)

    def test_reconstructs_source_text_using_incorrect_spans(self) -> None:
        records = make_loader(
            FIXTURES_DIR / "synthetic_fce_turkish.xml"
        ).load()
        combined_source = " ".join(record.source_text for record in records)

        assert "am go" in combined_source
        assert "am going" not in combined_source

    def test_reconstructs_target_text_using_correct_spans(self) -> None:
        records = make_loader(
            FIXTURES_DIR / "synthetic_fce_turkish.xml"
        ).load()
        combined_target = " ".join(record.target_text for record in records)

        assert "am going" in combined_target
        assert "am go " not in combined_target

    def test_unchanged_sentence_produces_identical_source_and_target(self) -> None:
        records = make_loader(
            FIXTURES_DIR / "synthetic_fce_turkish.xml"
        ).load()
        unchanged = [record for record in records if record.is_unchanged]

        assert any(
            "no errors at all" in record.source_text for record in unchanged
        ), "Expected the deliberately error-free sentence to load with source == target."

    def test_non_matching_language_returns_zero_records(self) -> None:
        records = make_loader(
            FIXTURES_DIR / "synthetic_fce_french.xml"
        ).load()
        assert records == []

    def test_missing_language_tag_raises_structure_error(self) -> None:
        loader = make_loader(
            FIXTURES_DIR / "synthetic_fce_missing_language.xml"
        )
        with pytest.raises(FCEXMLStructureError):
            loader.load()

    def test_malformed_xml_is_skipped_not_raised(self) -> None:
        """A malformed XML file is logged and skipped rather than crashing batch load."""
        loader = make_loader(
            FIXTURES_DIR / "synthetic_fce_malformed.xml"
        )
        assert loader.load() == []

    def test_nonexistent_path_raises_file_not_found(self) -> None:
        loader = make_loader(FIXTURES_DIR / "does_not_exist.xml")
        with pytest.raises(FileNotFoundError):
            loader.load()


class TestFCECorpusLoaderScriptScopedFiltering:
    def test_mixed_language_file_excludes_non_matching_script(self) -> None:
        records = make_loader(MIXED_FIXTURE).load()
        combined_text = " ".join(record.source_text for record in records)

        assert "Turkish script answer one." in combined_text
        assert "Turkish script answer two." in combined_text
        assert "Turkish second answer." in combined_text
        assert "French script content must never be loaded." not in combined_text

    def test_all_records_from_one_answer_share_group_identifier(self) -> None:
        records = make_loader(MIXED_FIXTURE).load()
        answer_one_records = [
            record for record in records
            if "Turkish script answer" in record.source_text
        ]

        assert len(answer_one_records) == 2
        assert {
            record.metadata["answer_group_id"] for record in answer_one_records
        } == {"synthetic_fce_mixed_languages.xml::a0"}
        assert {record.metadata["answer_idx"] for record in answer_one_records} == {0}

    def test_multiple_answers_in_one_script_get_distinct_group_identifiers(self) -> None:
        records = make_loader(MIXED_FIXTURE).load()
        answer_one = {
            record.metadata["answer_group_id"] for record in records
            if "Turkish script answer" in record.source_text
        }
        answer_two = {
            record.metadata["answer_group_id"] for record in records
            if "Turkish second answer." in record.source_text
        }

        assert answer_one == {"synthetic_fce_mixed_languages.xml::a0"}
        assert answer_two == {"synthetic_fce_mixed_languages.xml::a1"}

    def test_answer_group_identifiers_are_unique_across_scripts(self) -> None:
        turkish_records = make_loader(
            MIXED_FIXTURE, corpus_l1="tr", l1_code="tur"
        ).load()
        french_records = make_loader(
            MIXED_FIXTURE, corpus_l1="fre", l1_code="fre"
        ).load()

        turkish_groups = {
            record.metadata["answer_group_id"] for record in turkish_records
        }
        french_groups = {
            record.metadata["answer_group_id"] for record in french_records
        }

        assert turkish_groups == {
            "synthetic_fce_mixed_languages.xml::a0",
            "synthetic_fce_mixed_languages.xml::a1",
        }
        assert french_groups == {"synthetic_fce_mixed_languages.xml::a2"}
        assert turkish_groups.isdisjoint(french_groups)


class TestFCECorpusLoaderDirectory:
    def test_loads_only_matching_language_across_multiple_files(self) -> None:
        records = make_loader(FIXTURES_DIR).load()

        assert len(records) > 0
        assert all(record.l1_code == "tur" for record in records)
        assert not any(
            "filtered out" in record.source_text.lower()
            or "French script content" in record.source_text
            for record in records
        )


class TestChecksumValidation:
    def test_matching_checksum_returns_true(self) -> None:
        loader = make_loader(FIXTURES_DIR / "synthetic_fce_turkish.xml")
        expected = hashlib.sha256(
            (FIXTURES_DIR / "synthetic_fce_turkish.xml").read_bytes()
        ).hexdigest()

        assert loader.validate_checksum(expected) is True

    def test_mismatching_checksum_returns_false(self) -> None:
        loader = make_loader(FIXTURES_DIR / "synthetic_fce_turkish.xml")
        assert loader.validate_checksum("0" * 64) is False
