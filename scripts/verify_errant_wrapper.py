#!/usr/bin/env python3
"""Standalone verification script for l1_gec.annotation.errant_wrapper.

WHY THIS SCRIPT EXISTS
----------------------
errant_wrapper.py was written against ERRANT's documented public API but
could not be executed during development (no network access in that
sandbox to `pip install errant` or download the spaCy model). This script
is the fastest way to check whether the code's assumptions actually hold
in a real environment — faster than running the full pytest suite, and it
prints raw diagnostic info (not just pass/fail) so any mismatch is easy to
debug together.

HOW TO RUN
----------
    pip install errant
    python -m spacy download en_core_web_sm
    python scripts/verify_errant_wrapper.py

Paste the FULL output back for debugging if anything looks wrong —
especially if you see a Python traceback rather than the expected printed
sections below.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running this script directly without `pip install -e .` first.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from l1_gec.annotation.errant_wrapper import (  # noqa: E402
    annotate_pair,
    category_distribution,
    load_annotator,
    map_errant_type_to_l1_category,
)
from l1_gec.annotation.errant_wrapper import annotate_record  # noqa: E402
from l1_gec.data.schema import LearnerRecord  # noqa: E402


def section(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def main() -> int:
    section("STEP 1: Loading ERRANT annotator")
    try:
        annotator = load_annotator("en")
        print("OK: annotator loaded successfully.")
    except (ImportError, RuntimeError) as e:
        print(f"FAILED to load annotator: {e}")
        print("\nFix the above (install errant / download the spaCy model), then re-run.")
        return 1

    section("STEP 2: Official ERRANT README example (known expected output)")
    print("Source:  'This are gramamtical sentence .'")
    print("Target:  'This is a grammatical sentence .'")
    print("Expected edit types (per ERRANT's own README): M:DET, R:SPELL, R:VERB:SVA\n")

    edits = annotate_pair(
        annotator, "This are gramamtical sentence .", "This is a grammatical sentence ."
    )
    print(f"Got {len(edits)} edit(s):")
    for e in edits:
        print(
            f"  type={e.errant_type!r:15} o_str={e.o_str!r:15} c_str={e.c_str!r:15} "
            f"-> l1_category={e.l1_category!r}"
        )

    expected_types = {"M:DET", "R:SPELL", "R:VERB:SVA"}
    got_types = {e.errant_type for e in edits}
    if got_types == expected_types:
        print("\nMATCH: got exactly the documented edit types.")
    else:
        print(
            f"\nMISMATCH: expected {expected_types}, got {got_types}. "
            "This likely means your installed ERRANT version behaves differently "
            "than its README documents, or errant_wrapper.py's Edit-object "
            "attribute assumptions (see its module docstring) don't hold. "
            "Paste this output back for debugging."
        )

    section("STEP 3: Raw Edit object attributes (for debugging attribute names)")
    if edits:
        print("vars() of the first edit's underlying data (via EditAnnotation):")
        print(f"  {edits[0]}")
    else:
        print("No edits returned — see mismatch warning above if unexpected.")

    section("STEP 4: Turkish L1-transfer example sentences (from our synthetic fixtures)")
    turkish_examples = [
        ("I am go to school every day.", "I am going to school every day."),
        ("She book is on the table.", "She the book is on a table."),
        ("This sentence has no errors at all.", "This sentence has no errors at all."),
    ]
    all_annotated = []
    for src, tgt in turkish_examples:
        record = LearnerRecord(record_id=f"verify_{len(all_annotated)}", l1_code="tur",
                                source_text=src, target_text=tgt)
        annotated = annotate_record(annotator, record)
        all_annotated.append(annotated)
        print(f"\nSRC: {src!r}\nTGT: {tgt!r}\nis_noop={annotated.is_noop}")
        for e in annotated.edits:
            print(f"    {e.errant_type:15} -> {e.l1_category}")

    section("STEP 5: Category distribution across the Turkish examples")
    dist = category_distribution(all_annotated)
    for category, count in sorted(dist.items()):
        print(f"  {category:25} {count}")

    section("DONE — paste this entire output back if anything looks unexpected")
    return 0


if __name__ == "__main__":
    sys.exit(main())
