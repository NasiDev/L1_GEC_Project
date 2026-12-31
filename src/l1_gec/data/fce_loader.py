"""Concrete data loader for the FCE Public Corpus (Yannakoudakis et al., 2011).

CONFIRMED FCE XML STRUCTURE
---------------------------
The real corpus files inspected for this project use the following hierarchy.
Each <script> has one <learner>, a <results> element, and one or more
<answer*> elements. Answers belong to the script that contains them; they are
NOT siblings of <script> at the corpus root.

  <train> (or <dev> / <test>)
    <script>
      <learner l1="tr" .../>          <!-- L1 is an ATTRIBUTE -->
      <results s="19"/>
      <answer q="1">
        <text>
          ... <e type="..."><i>original</i><c>correction</c></e> ...
        </text>
      </answer>
      <answer q="3">...</answer>
    </script>
    <script>...</script>
  </train>

The Turkish L1 attribute value confirmed in the downloaded corpus is "tr".
The internal project/profile code remains "tur"; these are different fields:
l1_name_in_corpus="tr" selects corpus XML, while l1_code="tur" labels records.

<e> marks an annotated edit, <i> holds the original (incorrect) text
(absent for pure insertions), and <c> holds the corrected text (absent for
pure deletions). An <unknown> tag also appears in real files; its exact
semantics are not confirmed and it is deliberately not special-cased.

Parsing is scoped to each <script>: only answers belonging to a script whose
single <learner l1="..."> matches l1_name_in_corpus are loaded. This prevents
answers from other L1 populations in the same XML file from entering the
selected dataset.
"""

from __future__ import annotations

import hashlib
import logging
import xml.etree.ElementTree as ET
from pathlib import Path

from l1_gec.data.base_loader import BaseLearnerCorpusLoader
from l1_gec.data.preprocessing import normalize_whitespace, segment_into_sentences
from l1_gec.data.schema import LearnerRecord

logger = logging.getLogger(__name__)

# Tag/attribute names confirmed against a real FCE corpus file via
# inspect_xml_structure() — see module docstring for the correction history.
# Centralized here (not scattered through parsing logic) so any future
# schema surprise requires editing only these constants.
_SCRIPT_TAG = "script"
_LEARNER_TAG = "learner"
_L1_ATTRIBUTE = "l1"
_ERROR_TAG = "e"
_INCORRECT_TAG = "i"
_CORRECT_TAG = "c"
_TEXT_TAG = "text"
_ANSWER_TAG_PREFIX = "answer"
_UNKNOWN_TAG = (
    "unknown"  # seen in real files; semantics unconfirmed, not special-cased — see module docstring
)


class FCEXMLStructureError(Exception):
    """Raised when a corpus file does not match this parser's expected structure.

    Distinct from generic parsing exceptions so that callers (and tests) can
    specifically detect "the schema assumption documented at the top of this
    module doesn't hold for this file" rather than an unrelated I/O or XML
    syntax error.
    """


def _extract_text(element: ET.Element, mode: str) -> str:
    """Recursively reconstruct source or target text from an XML element
    containing inline <e><i>...</i><c>...</c></e> error annotations
    (tag confirmed against a real corpus file; see module docstring).

    Parameters
    ----------
    element:
        An XML element (e.g., a <text> block) potentially containing
        nested <e> error-annotation tags.
    mode:
        Either ``"source"`` (reconstruct the original, uncorrected text
        using <i> content) or ``"target"`` (reconstruct the gold-corrected
        text using <c> content).

    Returns
    -------
    str
        The reconstructed text for the requested mode. An <e> tag with no
        <i> child (mode="source") represents a pure insertion and
        contributes empty string; an <e> tag with no <c> child
        (mode="target") represents a pure deletion and contributes empty
        string.

    Raises
    ------
    ValueError
        If ``mode`` is not ``"source"`` or ``"target"``.
    """
    if mode not in ("source", "target"):
        raise ValueError(f"mode must be 'source' or 'target', got {mode!r}")

    tag_to_use = _INCORRECT_TAG if mode == "source" else _CORRECT_TAG

    parts: list[str] = []
    if element.text:
        parts.append(element.text)

    for child in element:
        if child.tag == _ERROR_TAG:
            sub_element = child.find(tag_to_use)
            if sub_element is not None:
                # Recurse in case of nested <e> tags (overlapping annotations).
                parts.append(_extract_text(sub_element, mode))
                if sub_element.text and not len(sub_element):
                    pass  # already captured via recursion above
        else:
            parts.append(_extract_text(child, mode))

        if child.tail:
            parts.append(child.tail)

    return "".join(parts)


def inspect_xml_structure(sample_path: Path | str) -> dict[str, list[str]]:
    """Print and return the tag structure found in a sample corpus file.

    Run this against one real, downloaded corpus file BEFORE trusting
    :class:`FCECorpusLoader` on the full dataset, since this parser's tag
    assumptions could not be verified against the actual licensed file
    while building this module (see module docstring).

    Parameters
    ----------
    sample_path:
        Path to a single FCE corpus XML file.

    Returns
    -------
    dict[str, list[str]]
        Maps each distinct tag name found to a list of up to 3 example
        attribute-dicts (as strings), to help a human quickly compare
        against this module's assumed tag names.
    """
    tree = ET.parse(sample_path)
    root = tree.getroot()

    tag_examples: dict[str, list[str]] = {}
    for elem in root.iter():
        examples = tag_examples.setdefault(elem.tag, [])
        if len(examples) < 3:
            examples.append(str(elem.attrib))

    print(f"--- XML structure inspection: {sample_path} ---")
    for tag, examples in sorted(tag_examples.items()):
        print(f"  <{tag}>  (attrs seen: {examples})")
    print(
        "--- Compare the above against _LEARNER_TAG / _L1_ATTRIBUTE / _ERROR_TAG / "
        "_INCORRECT_TAG / _CORRECT_TAG / _TEXT_TAG constants in fce_loader.py ---"
    )

    return tag_examples


class FCECorpusLoader(BaseLearnerCorpusLoader):
    """Loads and preprocesses the FCE Public Corpus, filtered to a single L1.

    Implements :class:`~l1_gec.data.base_loader.BaseLearnerCorpusLoader`.
    Produces one :class:`~l1_gec.data.schema.LearnerRecord` per *sentence*
    (not per document) — see :meth:`load` for the segmentation step.
    """

    def __init__(
        self,
        source_path: Path | str,
        l1_code: str,
        l1_name_in_corpus: str,
    ) -> None:
        """
        Parameters
        ----------
        source_path:
            Path to a directory containing FCE corpus XML files (each file
            may contain multiple scripts), or a single XML file.
        l1_code:
            ISO 639-3 code for the target L1, matching a
            ``configs/l1_profiles/*.yaml`` entry (e.g., ``"tur"``).
        l1_name_in_corpus:
            The exact value of the corpus's ``<learner l1="...">`` attribute
            for the target L1. The real Turkish corpus value verified for
            this project is ``"tr"``; the internal ``l1_code`` remains
            ``"tur"``. This is a corpus code, not a full language name.
        """
        super().__init__(source_path, l1_code)
        self.l1_name_in_corpus = l1_name_in_corpus

    def _iter_xml_files(self) -> list[Path]:
        if self.source_path.is_file():
            return [self.source_path]
        if self.source_path.is_dir():
            xml_files = sorted(self.source_path.rglob("*.xml"))
            if not xml_files:
                raise FileNotFoundError(
                    f"No .xml files found under directory '{self.source_path}'."
                )
            return xml_files
        raise FileNotFoundError(f"Source path does not exist: '{self.source_path}'")

    def _parse_single_document(self, xml_path: Path) -> list[LearnerRecord]:
        """Parse one FCE XML file, loading only answers from matching-L1 scripts.

        The learner and its answers are associated through their containing
        <script> element. Answer indices are global within the XML file so
        record and answer-group identifiers remain unique across scripts.
        """
        try:
            tree = ET.parse(xml_path)
        except ET.ParseError as exc:
            logger.warning("Skipping malformed XML file '%s': %s", xml_path, exc)
            return []

        root = tree.getroot()
        script_elements = list(root.iter(_SCRIPT_TAG))
        if not script_elements:
            raise FCEXMLStructureError(
                f"No <{_SCRIPT_TAG}> elements found in '{xml_path}'. "
                "Expected FCE scripts containing learner and answer elements."
            )

        learner_elements = list(root.iter(_LEARNER_TAG))
        if not learner_elements:
            raise FCEXMLStructureError(
                f"No <{_LEARNER_TAG}> element found in '{xml_path}'. "
                "Expected one learner element inside each script containing answers."
            )

        unknown_count = sum(1 for _ in root.iter(_UNKNOWN_TAG))
        if unknown_count:
            logger.info(
                "Document '%s' contains %d <%s> element(s), not specially handled "
                "by this parser — see module docstring.",
                xml_path.stem,
                unknown_count,
                _UNKNOWN_TAG,
            )

        records: list[LearnerRecord] = []
        next_answer_idx = 0
        matching_script_count = 0
        matching_answer_count = 0

        for script_idx, script_elem in enumerate(script_elements):
            answer_elements = [
                elem
                for elem in script_elem.iter()
                if elem is not script_elem and elem.tag.startswith(_ANSWER_TAG_PREFIX)
            ]
            if not answer_elements:
                continue

            script_learners = [child for child in script_elem if child.tag == _LEARNER_TAG]
            if len(script_learners) != 1:
                raise FCEXMLStructureError(
                    f"Expected exactly one direct <{_LEARNER_TAG}> child in script "
                    f"{script_idx} of '{xml_path}', found {len(script_learners)}. "
                    "Cannot safely associate this script's answers with an L1."
                )

            learner_elem = script_learners[0]
            if _L1_ATTRIBUTE not in learner_elem.attrib:
                raise FCEXMLStructureError(
                    f"Script {script_idx} in '{xml_path}' has a <{_LEARNER_TAG}> "
                    f"element without the required {_L1_ATTRIBUTE!r} attribute."
                )

            script_l1 = learner_elem.attrib[_L1_ATTRIBUTE].strip().lower()
            is_matching_script = script_l1 == self.l1_name_in_corpus.strip().lower()
            if is_matching_script:
                matching_script_count += 1

            for answer_elem in answer_elements:
                answer_idx = next_answer_idx
                next_answer_idx += 1

                if not is_matching_script:
                    continue

                matching_answer_count += 1
                answer_group_id = f"{xml_path.name}::a{answer_idx}"

                for para_idx, para_elem in enumerate(answer_elem.iter(_TEXT_TAG)):
                    source_para = normalize_whitespace(_extract_text(para_elem, "source"))
                    target_para = normalize_whitespace(_extract_text(para_elem, "target"))

                    if not source_para or not target_para:
                        logger.debug(
                            "Skipping empty paragraph (doc=%s, answer=%d, para=%d).",
                            xml_path.stem,
                            answer_idx,
                            para_idx,
                        )
                        continue

                    source_sentences = segment_into_sentences(source_para)
                    target_sentences = segment_into_sentences(target_para)

                    metadata_base = {
                        "source_file": xml_path.name,
                        "answer_idx": answer_idx,
                        "answer_group_id": answer_group_id,
                    }

                    if len(source_sentences) != len(target_sentences):
                        # Independently segmented source/target sequences may not
                        # align 1:1 when an edit changes sentence-ending punctuation.
                        # Preserve the paragraph as one record rather than silently
                        # creating incorrect sentence pairs.
                        logger.warning(
                            "Sentence count mismatch after segmentation (doc=%s, "
                            "answer=%d, para=%d): %d source vs %d target sentences. "
                            "Falling back to one paragraph-level record.",
                            xml_path.stem,
                            answer_idx,
                            para_idx,
                            len(source_sentences),
                            len(target_sentences),
                        )
                        record_id = (
                            f"fce_{self.l1_code}_{xml_path.stem}" f"_a{answer_idx}_p{para_idx}"
                        )
                        records.append(
                            LearnerRecord(
                                record_id=record_id,
                                l1_code=self.l1_code,
                                source_text=source_para,
                                target_text=target_para,
                                metadata={
                                    **metadata_base,
                                    "granularity": "paragraph",
                                },
                            )
                        )
                        continue

                    for sent_idx, (src_sent, tgt_sent) in enumerate(
                        zip(source_sentences, target_sentences, strict=True)
                    ):
                        record_id = (
                            f"fce_{self.l1_code}_{xml_path.stem}"
                            f"_a{answer_idx}_p{para_idx}_s{sent_idx}"
                        )
                        records.append(
                            LearnerRecord(
                                record_id=record_id,
                                l1_code=self.l1_code,
                                source_text=src_sent,
                                target_text=tgt_sent,
                                metadata={
                                    **metadata_base,
                                    "granularity": "sentence",
                                },
                            )
                        )

        if matching_script_count > 0 and matching_answer_count == 0:
            logger.warning(
                "Found %d script(s) matching L1=%r in '%s', but none contained " "answer elements.",
                matching_script_count,
                self.l1_name_in_corpus,
                xml_path,
            )

        return records

    def load(self) -> list[LearnerRecord]:
        """Load all sentence-level records for ``self.l1_code`` across every
        XML file under ``self.source_path``.

        See class and module docstrings for the parsing assumptions and the
        required verification step against a real downloaded corpus file.

        Design note on error handling: a single document raising
        :class:`FCEXMLStructureError` (e.g., one corrupted file missing its
        ``<learner l1="...">`` element) is logged and skipped, exactly like
        a malformed-XML file — it should not crash ingestion of the other
        documents in the corpus. However, if EVERY file in the batch
        raises this error, that is a much stronger signal that this
        module's tag-name assumptions (module docstring) are wrong for the
        actual corpus you downloaded, and this method raises rather than
        silently returning an empty dataset in that case.

        Returns
        -------
        list[LearnerRecord]

        Raises
        ------
        FileNotFoundError
            If ``self.source_path`` doesn't exist or contains no XML files.
        FCEXMLStructureError
            If every single XML file in the batch is missing the expected
            ``<learner l1="...">`` element, indicating the schema
            assumption does not hold at all for this corpus — see module
            docstring for the ``inspect_xml_structure()`` verification
            step to run next.
        """
        xml_files = self._iter_xml_files()
        logger.info(
            "Found %d XML file(s) under '%s'; filtering for L1=%r.",
            len(xml_files),
            self.source_path,
            self.l1_name_in_corpus,
        )

        all_records: list[LearnerRecord] = []
        matched_documents = 0
        structure_error_count = 0

        for xml_path in xml_files:
            try:
                doc_records = self._parse_single_document(xml_path)
            except FCEXMLStructureError as exc:
                structure_error_count += 1
                logger.warning(
                    "Schema-structure error in '%s', skipping this document: %s",
                    xml_path,
                    exc,
                )
                continue

            if doc_records:
                matched_documents += 1
                all_records.extend(doc_records)

        logger.info(
            "Loaded %d record(s) from %d matching document(s) out of %d total files "
            "(%d file(s) skipped due to structure errors).",
            len(all_records),
            matched_documents,
            len(xml_files),
            structure_error_count,
        )

        if xml_files and structure_error_count == len(xml_files):
            raise FCEXMLStructureError(
                f"All {len(xml_files)} file(s) under '{self.source_path}' were missing "
                f'a <{_LEARNER_TAG} {_L1_ATTRIBUTE}="..."> element. This strongly '
                "suggests this parser's tag-name assumptions (see fce_loader.py module "
                "docstring) do not match your actual corpus. Run inspect_xml_structure() "
                "on one of your real files before proceeding."
            )

        if matched_documents == 0 and structure_error_count == 0:
            logger.warning(
                "Zero documents matched l1_name_in_corpus=%r. This likely means "
                "either (a) the corpus subset you downloaded does not include this "
                "L1, or (b) the code does not match exactly — run "
                "inspect_xml_structure() on a sample file to check the exact "
                'value used in <%s %s="...">.',
                self.l1_name_in_corpus,
                _LEARNER_TAG,
                _L1_ATTRIBUTE,
            )
        return all_records

    def validate_checksum(self, expected_sha256: str) -> bool:
        """Verify the raw source matches an expected SHA256 checksum.

        If ``self.source_path`` is a directory, computes a combined checksum
        over the sorted concatenation of all XML files' contents, so the
        check is sensitive to any file being added, removed, or modified.

        Parameters
        ----------
        expected_sha256:
            Expected hex-digest checksum, as recorded in ``data/README.md``.

        Returns
        -------
        bool
        """
        hasher = hashlib.sha256()
        for xml_path in self._iter_xml_files():
            hasher.update(xml_path.read_bytes())

        actual = hasher.hexdigest()
        matches = actual == expected_sha256
        if not matches:
            logger.warning(
                "Checksum mismatch: expected %s, got %s. Data may differ from "
                "the version used to produce previously reported results.",
                expected_sha256,
                actual,
            )
        return matches


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        print("Usage: python -m l1_gec.data.fce_loader <path_to_sample_xml_file>")
        sys.exit(1)

    inspect_xml_structure(sys.argv[1])
