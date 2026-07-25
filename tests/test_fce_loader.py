"""Unit tests for l1_gec.data.fce_loader.FCECorpusLoader.

All tests use hand-constructed synthetic fixtures under tests/fixtures/,
NOT the real FCE Public Corpus, which cannot be redistributed under its
research-use license (see data/README.md). If the real corpus's XML
structure differs from these fixtures, `inspect_xml_structure()` (tested
below against the same fixtures) is the tool to re-verify assumptions —
see the module docstring in fce_loader.py.

Schema note: these fixtures use the CONFIRMED real schema documented in
fce_loader.py's module docstring — <train>/<script>/<learner l1="...">/
<answer*>/<text>/<e><i>...</i><c>...</c></e> — not the earlier, incorrect
<language>/<NS> assumption. `l1_name_in_corpus` below is therefore a short
code ("tur"), not a full language name ("Turkish") — per the loader's
current documented semantics, the only such short code actually confirmed
against a real corpus file so far is "ca" (Catalan); "tur" here is an
arbitrary choice for these synthetic fixtures only, not a confirmed real
value for Turkish.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from l1_gec.data.fce_loader import (
    FCECorpusLoader,
    FCEXMLStructureError,
    inspect_xml_structure,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"


class TestInspectXMLStructure:
    def test_reports_expected_tags_for_valid_fixture(self) -> None:
        result = inspect_xml_structure(FIXTURES_DIR / "synthetic_fce_turkish.xml")
        assert "learner" in result
        assert "text" in result
        assert "e" in result
        assert "i" in result
        assert "c" in result


class TestFCECorpusLoaderSingleFile:
    def test_loads_records_for_matching_language(self) -> None:
        loader = FCECorpusLoader(
            source_path=FIXTURES_DIR / "synthetic_fce_turkish.xml",
            l1_code="tur",
            l1_name_in_corpus="tur",
        )
        records = loader.load()

        assert len(records) > 0
        assert all(r.l1_code == "tur" for r in records)

    def test_reconstructs_source_text_using_incorrect_spans(self) -> None:
        loader = FCECorpusLoader(
            source_path=FIXTURES_DIR / "synthetic_fce_turkish.xml",
            l1_code="tur",
            l1_name_in_corpus="tur",
        )
        records = loader.load()
        combined_source = " ".join(r.source_text for r in records)

        assert "am go" in combined_source
        assert "am going" not in combined_source

    def test_reconstructs_target_text_using_correct_spans(self) -> None:
        loader = FCECorpusLoader(
            source_path=FIXTURES_DIR / "synthetic_fce_turkish.xml",
            l1_code="tur",
            l1_name_in_corpus="tur",
        )
        records = loader.load()
        combined_target = " ".join(r.target_text for r in records)

        assert "am going" in combined_target
        assert "am go " not in combined_target

    def test_unchanged_sentence_produces_identical_source_and_target(self) -> None:
        loader = FCECorpusLoader(
            source_path=FIXTURES_DIR / "synthetic_fce_turkish.xml",
            l1_code="tur",
            l1_name_in_corpus="tur",
        )
        records = loader.load()
        unchanged = [r for r in records if r.is_unchanged]

        assert any(
            "no errors at all" in r.source_text for r in unchanged
        ), "Expected the deliberately error-free sentence to load with source == target."

    def test_non_matching_language_returns_zero_records(self) -> None:
        loader = FCECorpusLoader(
            source_path=FIXTURES_DIR / "synthetic_fce_french.xml",
            l1_code="tur",
            l1_name_in_corpus="tur",
        )
        assert loader.load() == []

    def test_missing_language_tag_raises_structure_error(self) -> None:
        loader = FCECorpusLoader(
            source_path=FIXTURES_DIR / "synthetic_fce_missing_language.xml",
            l1_code="tur",
            l1_name_in_corpus="tur",
        )
        with pytest.raises(FCEXMLStructureError):
            loader.load()

    def test_malformed_xml_is_skipped_not_raised(self) -> None:
        """A single malformed file should not crash the whole batch load —
        it should be logged and skipped (see fce_loader.py _parse_single_document)."""
        loader = FCECorpusLoader(
            source_path=FIXTURES_DIR / "synthetic_fce_malformed.xml",
            l1_code="tur",
            l1_name_in_corpus="tur",
        )
        assert loader.load() == []

    def test_nonexistent_path_raises_file_not_found(self) -> None:
        loader = FCECorpusLoader(
            source_path=FIXTURES_DIR / "does_not_exist.xml",
            l1_code="tur",
            l1_name_in_corpus="tur",
        )
        with pytest.raises(FileNotFoundError):
            loader.load()


class TestFCECorpusLoaderDirectory:
    def test_loads_only_matching_language_across_multiple_files(self) -> None:
        loader = FCECorpusLoader(
            source_path=FIXTURES_DIR,
            l1_code="tur",
            l1_name_in_corpus="tur",
        )
        records = loader.load()

        assert len(records) > 0
        assert all(r.l1_code == "tur" for r in records)
        assert not any("filtered out" in r.source_text for r in records)


class TestChecksumValidation:
    def test_matching_checksum_returns_true(self) -> None:
        loader = FCECorpusLoader(
            source_path=FIXTURES_DIR / "synthetic_fce_turkish.xml",
            l1_code="tur",
            l1_name_in_corpus="tur",
        )
        import hashlib

        expected = hashlib.sha256(
            (FIXTURES_DIR / "synthetic_fce_turkish.xml").read_bytes()
        ).hexdigest()

        assert loader.validate_checksum(expected) is True

    def test_mismatching_checksum_returns_false(self) -> None:
        loader = FCECorpusLoader(
            source_path=FIXTURES_DIR / "synthetic_fce_turkish.xml",
            l1_code="tur",
            l1_name_in_corpus="tur",
        )
        assert loader.validate_checksum("0" * 64) is False
