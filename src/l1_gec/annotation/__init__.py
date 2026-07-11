"""Error annotation for l1-gec.

Implemented (Step 3): :mod:`l1_gec.annotation.errant_wrapper` — a wrapper
around ERRANT (Bryant, Felice & Briscoe, 2017) that extracts edit
operations between source and target text and classifies them into this
project's L1-transfer category taxonomy (article, preposition, word order,
plus spelling/punctuation as controls), per ``configs/l1_profiles/turkish.yaml``.

**Verification status:** written and reviewed, but not executed in the
development sandbox (no network access for `pip install errant` /
spaCy model download). See the module docstring in ``errant_wrapper.py``
and ``scripts/verify_errant_wrapper.py`` before relying on this module.
"""

from __future__ import annotations

from l1_gec.annotation.errant_wrapper import (
    AnnotatedRecord,
    EditAnnotation,
    annotate_pair,
    annotate_record,
    annotate_records,
    category_distribution,
    load_annotator,
    map_errant_type_to_l1_category,
)

__all__ = [
    "AnnotatedRecord",
    "EditAnnotation",
    "annotate_pair",
    "annotate_record",
    "annotate_records",
    "category_distribution",
    "load_annotator",
    "map_errant_type_to_l1_category",
]
