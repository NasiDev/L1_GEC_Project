"""Data loading and schema definitions for l1-gec.

Implemented (Step 1 architecture + Step 2 concrete loader):
- :mod:`l1_gec.data.schema` — the standardized :class:`LearnerRecord` contract.
- :mod:`l1_gec.data.base_loader` — the abstract loader interface.
- :mod:`l1_gec.data.preprocessing` — whitespace normalization + sentence segmentation.
- :mod:`l1_gec.data.fce_loader` — concrete :class:`FCECorpusLoader` for the Turkish-FCE subset.
"""

from __future__ import annotations

from l1_gec.data.base_loader import BaseLearnerCorpusLoader
from l1_gec.data.fce_loader import FCECorpusLoader, FCEXMLStructureError, inspect_xml_structure
from l1_gec.data.schema import LearnerRecord

__all__ = [
    "LearnerRecord",
    "BaseLearnerCorpusLoader",
    "FCECorpusLoader",
    "FCEXMLStructureError",
    "inspect_xml_structure",
]
