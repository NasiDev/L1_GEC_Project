# Contributing to l1-gec

This is currently a solo research project developed as part of an MSc application
portfolio, but it is deliberately structured to support future collaboration — for
example, a supervising lab adding a new L1 population, or a co-author extending the
evaluation to additional architectures. This document describes the standards that
apply regardless of who is contributing.

## Before You Start

Read, in this order:
1. [`docs/RESEARCH_SPEC.md`](docs/RESEARCH_SPEC.md) — the frozen research design. Architectural changes require a new ADR (see below), not silent deviation.
2. [`docs/adr/`](docs/adr/) — why the current engineering choices were made.
3. This file.

## Coding Standards

- **Python 3.10+**, type-hinted throughout (`mypy` config in `pyproject.toml`).
- **Formatting:** `black` (line length 100). **Linting:** `ruff`. Run `make format` before committing.
- **Docstrings:** every public function/class/module gets a NumPy-style docstring explaining purpose, parameters, returns, and raised exceptions — see `src/l1_gec/data/schema.py` or `fce_loader.py` for the expected level of detail.
- **No hardcoded experiment parameters in code** — all experiment- and data-specific values belong in `configs/` (see [ADR 0004](docs/adr/0004-config-driven-experiments.md)).
- **No placeholder implementations.** A function that isn't implemented yet should not exist with a fake body — see how `src/l1_gec/annotation/__init__.py` documents "not yet implemented" instead of providing a stub that silently does nothing.

## Adding a New L1 Population

This is the primary extension point the framework is designed around:

1. Add `configs/l1_profiles/<language>.yaml` (see `persian.yaml` / `azerbaijani.yaml` for the stub format, and `turkish.yaml` for the implemented example).
2. Implement a loader class in `src/l1_gec/data/` that subclasses `BaseLearnerCorpusLoader` (`base_loader.py`) and returns `LearnerRecord` instances — see `fce_loader.py` as the reference implementation.
3. Document the data source's provenance and license in `data/README.md`, following the existing FCE entry's format.
4. Write unit tests using synthetic fixtures — **never commit real, licensed corpus data to this repository.**
5. No changes should be needed in `annotation/`, `models/`, `evaluation/`, or `reporting/` — if you find yourself needing to modify those layers to support a new L1, that's a signal the abstraction has a gap worth raising as an issue before working around it.

## Architecture Decision Records (ADRs)

Any non-obvious engineering decision (choice of tool, library, or design pattern where
a reasonable alternative exists) should be documented as a new ADR in `docs/adr/`,
following the numbering and format of the existing entries. State the decision, the
context, the rationale, and the accepted trade-off — see any file in `docs/adr/` as a
template.

## Testing

- Every new module needs corresponding tests in `tests/`, mirroring the `src/l1_gec/`
  structure.
- Run `make ci` before opening a pull request — this mirrors exactly what GitHub Actions
  will run.
- Prefer testing against small, synthetic, hand-constructed fixtures over real data,
  both for licensing reasons (see above) and so tests remain fast and fully reproducible.

## Commit and PR Conventions

- One logical change per commit; commit messages follow `type: short description`
  (e.g., `feat: add ERRANT annotation wrapper`, `fix: handle malformed XML gracefully`,
  `docs: update README architecture diagram`).
- Reference the relevant milestone step from `docs/RESEARCH_SPEC.md`, Section 13, in
  the PR description.
- CI (lint + test) must pass before merge.
