# Architecture Decision Records (ADR)

This directory records the reasoning behind non-obvious engineering choices in `l1-gec`,
following the lightweight ADR format (Nygard, 2011). Each ADR states the decision,
the context that motivated it, and the trade-off accepted.

| ID | Title | Status |
|----|-------|--------|
| [0001](0001-single-dockerfile-not-compose.md) | Single Dockerfile instead of docker-compose | Accepted |
| [0002](0002-no-dvc-checksum-versioning.md) | Checksum-based dataset versioning instead of DVC | Accepted |
| [0003](0003-dependency-source-of-truth.md) | requirements.txt as pinned source of truth; pyproject.toml as abstract deps | Accepted |
| [0004](0004-config-driven-experiments.md) | All experiment parameters live in versioned YAML configs, not code | Accepted |
| [0005](0005-inference-only-baselines.md) | Only one model (T5-base) is fine-tuned; others are inference-only baselines | Accepted |
