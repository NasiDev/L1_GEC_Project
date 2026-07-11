# ADR 0003: requirements.txt as Pinned Source of Truth; pyproject.toml as Abstract Dependencies

## Status
Accepted

## Context
Python packaging conventions allow dependencies to be declared in `pyproject.toml`
(PEP 621), in `requirements.txt`, or both. Declaring them in both risks version drift
if maintained independently.

## Decision
- `pyproject.toml` declares abstract, loosely lower-bounded dependencies (`>=` constraints),
  used when the package is installed as a library (`pip install -e .`).
- `requirements.txt` pins exact versions and is the source of truth used by the Dockerfile
  and CI, guaranteeing byte-for-byte-reproducible environments for experiment runs.

## Rationale
This mirrors standard practice in ML research repositories: the package's abstract API
compatibility (pyproject) is a different concern from exact experimental reproducibility
(requirements.txt pinned lock file). Collapsing them into one file would either force
overly strict pins on the installable package (bad for anyone using `l1-gec` as a library)
or leave experiment reproducibility under-specified (bad for research validity).

## Consequences
- When a dependency version is deliberately upgraded, both files must be checked for
  consistency (the CI smoke test partially guards against silent incompatibility).
- This split needs to be documented (this ADR) precisely because it is not the only
  reasonable choice — a reviewer should not need to guess why two dependency lists exist.
