"""l1-gec: L1-transfer-aware grammatical error correction.

A research framework for evaluating and adapting grammatical error correction
(GEC) systems with respect to L1-transfer error patterns in underrepresented
learner populations. See ``docs/RESEARCH_SPEC.md`` for the full research
design, hypotheses, and methodology, and ``docs/adr/`` for the reasoning
behind engineering decisions in this package.

Implementation status: architecture scaffold complete (Step 1). Subpackages
(``data``, ``annotation``, ``models``, ``evaluation``, ``reporting``) are
implemented incrementally per the milestone plan in
``docs/RESEARCH_SPEC.md``, Section 13.
"""

from __future__ import annotations

from l1_gec.logging_config import configure_logging

__version__ = "0.1.0"
__all__ = ["configure_logging", "__version__"]
