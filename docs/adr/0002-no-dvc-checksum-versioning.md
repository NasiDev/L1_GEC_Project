# ADR 0002: Checksum-Based Dataset Versioning Instead of DVC

## Status
Accepted

## Context
Reproducible experiments require that every reported result be traceable to an exact
dataset version. DVC (Data Version Control) is the standard tool for this in ML research
repositories.

## Decision
Use a documented download/preprocessing procedure plus a SHA256 checksum of the resulting
processed dataset file, recorded in `data/README.md`, instead of adopting DVC.

## Rationale
DVC is genuinely valuable for larger, evolving datasets with a longer project lifetime and
more contributors. For this project — a single, static, small (~75-document) processed
dataset with one contributor and a fixed deadline — DVC's setup and learning cost is not
repaid by its benefit. A documented preprocessing script plus a checksum gives the same
core guarantee that matters here (anyone reproducing the pipeline can verify they have
byte-identical data) without introducing a new tool dependency under time pressure.

## Consequences
- `data/README.md` must be kept accurate and is the single source of truth for data
  provenance — there is no tool enforcing this, so it is a documentation discipline
  requirement, not an automated one.
- If the project is extended post-application (e.g., adding Persian/Azerbaijani data,
  multiple contributors, or iterative dataset changes), DVC should be reconsidered — this
  decision is explicitly scoped to the current single-dataset, single-researcher phase.
