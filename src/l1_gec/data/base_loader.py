"""Abstract interface for learner-corpus data loaders.

This is the extensibility point referenced throughout ``docs/RESEARCH_SPEC.md``:
adding support for a new corpus or L1 population requires implementing this
interface once, not modifying the annotation, evaluation, or reporting
pipelines. See ``configs/l1_profiles/turkish.yaml`` for the profile
consumed by the (Step 2) concrete implementation, ``FCECorpusLoader``.

This module defines the contract only. Concrete loaders (e.g.,
``FCECorpusLoader``) are implemented in Step 2, once this interface has
been reviewed and approved — see ``docs/RESEARCH_SPEC.md``, Section 13,
Week 1.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from l1_gec.data.schema import LearnerRecord


class BaseLearnerCorpusLoader(ABC):
    """Abstract base class that every corpus-specific loader must implement.

    A concrete loader is responsible for reading a raw corpus file, applying
    any corpus-specific filtering (e.g., selecting a single L1 subset), and
    returning a list of validated :class:`~l1_gec.data.schema.LearnerRecord`
    instances. All downstream modules (ERRANT annotation, model evaluation,
    reporting) depend only on this interface, never on a concrete loader
    directly — this is what makes adding a new L1 population a data-layer
    change rather than a pipeline-wide change.
    """

    def __init__(self, source_path: Path | str, l1_code: str) -> None:
        """
        Parameters
        ----------
        source_path:
            Path to the raw or pre-filtered corpus file on disk.
        l1_code:
            ISO 639-3 code identifying which L1 subset to load, matching
            the corresponding entry in ``configs/l1_profiles/``.
        """
        self.source_path = Path(source_path)
        self.l1_code = l1_code

    @abstractmethod
    def load(self) -> list[LearnerRecord]:
        """Load and return all records for this loader's L1 subset.

        Implementations must:
        1. Read the raw corpus file at ``self.source_path``.
        2. Filter to records matching ``self.l1_code``.
        3. Construct and return a list of :class:`LearnerRecord` instances,
           relying on ``LearnerRecord.__post_init__`` validation to reject
           malformed rows rather than re-implementing validation locally.

        Returns
        -------
        list[LearnerRecord]
            All valid records for the requested L1 subset. Implementations
            should log (via ``l1_gec.logging_config``) how many raw rows
            were read versus how many valid records were produced, so data
            loss during filtering/validation is visible, not silent.

        Raises
        ------
        FileNotFoundError:
            If ``self.source_path`` does not exist. Implementations should
            not silently return an empty list for a missing source file.
        """
        raise NotImplementedError

    @abstractmethod
    def validate_checksum(self, expected_sha256: str) -> bool:
        """Verify the raw source file matches an expected SHA256 checksum.

        This supports the dataset-versioning approach described in
        ADR 0002 (checksum-based versioning instead of DVC): callers can
        verify they have byte-identical data before running an experiment,
        without needing a dedicated data-versioning tool.

        Parameters
        ----------
        expected_sha256:
            The expected hex-digest SHA256 checksum, as recorded in
            ``data/README.md`` once populated in Step 2.

        Returns
        -------
        bool:
            ``True`` if the computed checksum of ``self.source_path``
            matches ``expected_sha256``, ``False`` otherwise.
        """
        raise NotImplementedError
