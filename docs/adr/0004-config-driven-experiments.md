# ADR 0004: Config-Driven Experiments, Not Hardcoded Parameters

## Status
Accepted

## Context
Every experiment (data loading, fine-tuning, baseline evaluation) has parameters —
learning rate, batch size, checkpoint name, L1 profile — that could be hardcoded in
Python scripts or externalized into configuration files.

## Decision
All experiment- and data-specific parameters are defined in versioned YAML files under
`configs/`, loaded at runtime. No experiment parameter is hardcoded inside `src/l1_gec/`.

## Rationale
This project's core scientific claim rests on comparing systems fairly under identical,
auditable conditions. Config-driven design gives three concrete benefits: (1) every
reported number in the eventual technical report can be traced to a specific, committed
config file rather than "whatever the script happened to have at the time it was run";
(2) adding a new L1 population (the framework's stated extensibility goal) requires only
a new `l1_profiles/*.yaml` file, not a code change; (3) it makes code review straightforward
for anyone (including a professor evaluating the repository) — the logic is separated from
the specific numbers being tested.

## Consequences
- Slightly more upfront structure than inline parameters, but this cost is paid once
  and is the same pattern used in most published ML research code.
- Config schemas must be validated (see `tests/`) so that a malformed config fails loudly
  and early rather than silently producing an invalid experiment.
