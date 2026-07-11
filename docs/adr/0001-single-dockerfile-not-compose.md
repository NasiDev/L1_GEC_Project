# ADR 0001: Single Dockerfile Instead of docker-compose

## Status
Accepted

## Context
Reproducibility requires an environment definition that pins Python, CUDA, and library
versions exactly. A multi-service `docker-compose` setup (separate GPU training container
and CPU evaluation container) was considered, since it would let evaluation be reproduced
without GPU access.

## Decision
Use a single `Dockerfile` covering both fine-tuning and evaluation.

## Rationale
This is a solo-researcher project with a fixed application deadline. A two-service compose
setup adds real, ongoing maintenance cost (two build contexts, inter-service networking if
ever needed, more surface area for drift) for a benefit — GPU/CPU separation — that is not
actually required: evaluation-only runs can simply skip the GPU flag (`docker run` without
`--gpus`) inside the same image. The single-Dockerfile approach delivers the same
reproducibility guarantee (identical pinned environment for anyone who clones the repo)
at roughly half the setup and maintenance cost.

## Consequences
- Simpler `docker run` invocation; no `docker-compose.yml` to maintain.
- If the project later grows to need genuinely separate service boundaries (e.g., a served
  API endpoint distinct from training), this decision should be revisited — it is not
  treated as permanent, only as correct for the current scope.
