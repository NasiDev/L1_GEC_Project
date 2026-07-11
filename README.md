# l1-gec

### L1-Transfer-Aware Grammatical Error Correction — A Multi-Architecture Research Framework

[![CI](https://github.com/<owner>/l1-gec/actions/workflows/ci.yml/badge.svg)](https://github.com/<owner>/l1-gec/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Status: Step 7 of 8 complete (Steps 1-4 confirmed on real hardware)](https://img.shields.io/badge/status-Step%207%2F8%20complete-brightgreen.svg)](IMPLEMENTATION_STATUS.md)

> **Note on badges:** the CI badge above will render correctly once this repository is pushed to GitHub under `<owner>/l1-gec` — replace `<owner>` with the actual GitHub username/organization. It is left as a placeholder here rather than pointing at a URL that doesn't exist yet, since a badge claiming a passing build with no corresponding repository would be misleading.

---

## Table of Contents

- [Overview](#overview)
- [Why This Project](#why-this-project)
- [Architecture](#architecture)
- [Pipeline Workflow](#pipeline-workflow)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Verification Workflow](#verification-workflow)
- [Quickstart](#quickstart)
- [Development Workflow](#development-workflow)
- [Testing](#testing)
- [Project Roadmap](#project-roadmap)
- [Research Design](#research-design)
- [Contributing](#contributing)
- [License](#license)
- [Citation](#citation)
- [Acknowledgments](#acknowledgments)

---

## Overview

`l1-gec` evaluates and adapts Grammatical Error Correction (GEC) systems with respect to **L1-transfer error patterns** — the systematic error tendencies a learner's native language produces in their English writing. Off-the-shelf GEC tools (Grammarly, GPT-family models, generic T5-based correctors) are trained on error distributions dominated by a narrow set of L1 backgrounds and do not explicitly model transfer effects for underrepresented populations.

This repository implements a **multi-architecture comparative study** for Turkish-L1 English learners — comparing a fine-tuned transformer, a GEC-specific edit-tagger, an instruction-tuned LLM, and a commercial baseline against gold-standard ERRANT-annotated error categories — and is architected for extension to additional L1 populations (Persian, Azerbaijani) in future work.

Full research motivation, formal hypotheses, and methodology: **[`docs/RESEARCH_SPEC.md`](docs/RESEARCH_SPEC.md)**.

## Why This Project

Alisoy (2025) showed that a GEC model fine-tuned on L1-specific data outperforms generic tools for Azerbaijani EFL learners. No equivalent study exists for Turkish, despite its long-standing presence in learner corpora (FCE, TOEFL11). `l1-gec` fills that specific, verifiable gap — and does so as **reusable infrastructure** rather than a single-use script, so that extending to a new L1 population is a data-layer change, not a pipeline rewrite (see [ADR 0004](docs/adr/0004-config-driven-experiments.md)).

## Architecture

```mermaid
flowchart TB
    subgraph Config["Configuration Layer (versioned YAML — ADR 0004)"]
        L1P["L1 Profiles<br/>(turkish.yaml / persian.yaml / azerbaijani.yaml)"]
        EXP["Experiment Configs<br/>(finetune_t5 / eval_gector / eval_llm / eval_api)"]
    end

    subgraph Data["Data Layer"]
        BASE["base_loader.py<br/>(abstract interface)"]
        FCE["fce_loader.py<br/>(FCECorpusLoader — implemented)"]
        SCHEMA["schema.py<br/>(LearnerRecord contract)"]
        PREP["preprocessing.py<br/>(normalize + segment)"]
    end

    subgraph Annotation["Annotation Layer — Step 3"]
        ERRANT["errant_wrapper.py<br/>(edit extraction + error typing)"]
    end

    subgraph Models["Model Layer — Steps 4-5"]
        FT["finetune_encoder_decoder.py<br/>(T5-base — the ONE trained model)"]
        GECTOR["run_gector.py<br/>(inference-only baseline)"]
        LLM["run_instruct_llm.py<br/>(inference-only baseline)"]
        API["run_api_baseline.py<br/>(inference-only, optional)"]
    end

    subgraph Evaluation["Evaluation Layer — Steps 4 & 6"]
        METRICS["errant_metrics.py + bleu_chrf.py"]
        SIG["bootstrap_significance.py"]
        BREAKDOWN["error_breakdown.py"]
    end

    subgraph Reporting["Reporting Layer — Steps 6-7"]
        REPORT["report_generator.py"]
    end

    L1P --> FCE
    FCE -.implements.-> BASE
    FCE --> SCHEMA
    FCE --> PREP
    SCHEMA --> ERRANT
    EXP --> FT
    EXP --> GECTOR
    EXP --> LLM
    EXP --> API
    ERRANT --> METRICS
    FT --> METRICS
    GECTOR --> METRICS
    LLM --> METRICS
    API --> METRICS
    METRICS --> SIG
    METRICS --> BREAKDOWN
    SIG --> REPORT
    BREAKDOWN --> REPORT

    style Data fill:#e8f4ea,stroke:#4a7c59
    style Annotation fill:#fdf3e7,stroke:#c98a2c
    style Models fill:#fdf3e7,stroke:#c98a2c
    style Evaluation fill:#fdf3e7,stroke:#c98a2c
    style Reporting fill:#fdf3e7,stroke:#c98a2c
    style Config fill:#eef1f7,stroke:#4a5a7c
```

Green = implemented (Steps 1–2). Yellow = code complete but execution unverified (Step 3 — see `IMPLEMENTATION_STATUS.md`). Orange = planned, not yet implemented (Steps 4–7) — see [Project Roadmap](#project-roadmap). This diagram is kept honest deliberately: it reflects the milestone plan in `docs/RESEARCH_SPEC.md`, Section 13, not an aspirational end-state presented as current.

## Pipeline Workflow

```mermaid
sequenceDiagram
    participant Raw as Raw FCE Corpus (licensed, not redistributed)
    participant Loader as FCECorpusLoader
    participant Records as LearnerRecord[]
    participant Annot as ERRANT (Step 3)
    participant Base as Baselines (Step 4)
    participant FT as Fine-tuned T5 (Step 5)
    participant Eval as Evaluation (Steps 4 & 6)
    participant Report as Technical Report (Step 7)

    Raw->>Loader: XML files, filtered by <language>
    Loader->>Loader: inspect_xml_structure() [schema verification]
    Loader->>Records: sentence-level source/target pairs
    Records->>Annot: edit extraction + error-category tagging
    Records->>Base: zero/few-shot inference (no training)
    Records->>FT: train/val/test split, fine-tuning
    Annot->>Eval: gold error categories
    Base->>Eval: predicted corrections
    FT->>Eval: predicted corrections
    Eval->>Eval: ERRANT P/R/F0.5, BLEU/ChrF, bootstrap CIs
    Eval->>Report: per-category comparison table
```

## Repository Structure

```
l1-gec/
├── configs/                    # All experiment/data configuration (ADR 0004)
│   ├── logging.yaml
│   ├── l1_profiles/            # turkish.yaml (implemented), persian.yaml / azerbaijani.yaml (stubs)
│   └── experiment_configs/     # finetune_t5, eval_gector, eval_llm, eval_api
├── src/l1_gec/                 # Installable package (`pip install -e .`)
│   ├── data/                   # ✅ Implemented: schema, base_loader, fce_loader, preprocessing
│   ├── annotation/              # ⚠️ Step 3: ERRANT wrapper (code complete, unverified)
│   ├── models/                  # ✅ finetune_encoder_decoder.py CONFIRMED (real run). ⚠️ run_gector/run_instruct_llm/run_api_baseline: dependency-free logic verified, execution pending
│   ├── evaluation/               # ✅ errant_metrics, bootstrap_significance, error_breakdown all complete + verified. bleu_chrf.py unverified (needs sacrebleu)
│   └── reporting/                # ✅ plot_training_curves, render_comparison_table_markdown, render_bootstrap_summary_markdown — all complete + verified
├── tests/                       # pytest suite + synthetic fixtures (real corpus not redistributed)
├── docs/
│   ├── RESEARCH_SPEC.md         # Frozen research design (hypotheses, methodology, limitations)
│   ├── adr/                     # Architecture Decision Records
│   ├── related_work.md
│   └── results_analysis.md      # Populated in Step 6
├── data/README.md               # Dataset provenance, download + schema-verification steps
├── results/                     # Generated outputs (Step 4: comparison table now written by finetune_encoder_decoder.py)
├── .github/workflows/ci.yml
├── Dockerfile
├── Makefile
├── pyproject.toml
├── requirements.txt
└── .gitignore
```

## Installation

**Prerequisites:** Python 3.10+ (tested with 3.10, 3.11, and 3.13), or Docker.

### Option A — Local virtual environment (pip)

```bash
git clone https://github.com/<owner>/l1-gec.git && cd l1-gec
python -m venv .venv && source .venv/bin/activate
make setup
```

### Option A2 — Local virtual environment (uv)

```bash
git clone https://github.com/<owner>/l1-gec.git && cd l1-gec
uv sync
```

**Important uv-specific note:** `uv sync` installs the project's runtime dependencies plus
the `[dependency-groups]` `dev` group (pytest, pytest-cov, coverage, ruff, black, mypy)
*automatically* — this is a special case for the `dev` group specifically (see
[uv's dependency groups docs](https://docs.astral.sh/uv/concepts/projects/dependencies/)).
Development tools declared only under `[project.optional-dependencies]` are **not**
installed by `uv sync` without an explicit `--extra dev` flag. An earlier version of this
repository declared dev tools only as an optional-dependency extra, which silently dropped
pytest/pytest-cov/coverage after `uv sync` — fixed by adding the proper `[dependency-groups]`
table in `pyproject.toml`. If you still don't see them after `uv sync`, run
`uv sync --all-groups` to confirm, and check you're on a uv version that supports PEP 735
dependency groups.

### Option B — Docker (recommended for exact reproducibility)

```bash
make docker-build
make docker-run
```

See [ADR 0001](docs/adr/0001-single-dockerfile-not-compose.md) for why this is a single image rather than a multi-service `docker-compose` setup.

## Verification Workflow

This repository distinguishes **code-complete** from **verified** throughout — see the
[Project Roadmap](#project-roadmap) and `IMPLEMENTATION_STATUS.md` for the current status
of each component. Verification scripts, in the order they become relevant:

| Script | What it checks | Cost |
|---|---|---|
| `scripts/verify_errant_wrapper.py` | ERRANT integration (Step 3) | Requires `errant` + spaCy model, no large downloads |
| `scripts/verify_training_pipeline.py` | T5 fine-tuning pipeline (Step 4) | Uses `t5-small` (~250MB), ~1 minute on CPU |
| `scripts/verify_baselines.py` | Baseline runners (Step 5) | **Lightweight by design** — the instruction-tuned LLM check is fully mocked (`unittest.mock`), so it downloads nothing and runs no real inference; it verifies the code's control flow only. GECToR (optional) still requires its own package + a small vocab file if you choose to test it. The API baseline is skipped unless you pass `--run-api` (costs real money). |

None of these scripts are a substitute for running the real pipeline on real data — they
exist to catch API-usage bugs cheaply before a multi-hour (or, in the LLM case, multi-GB)
real run.

## Quickstart

The following example uses only the components implemented so far (Steps 1–2). It will grow as later steps land — see [Project Roadmap](#project-roadmap).

```python
from l1_gec import configure_logging
from l1_gec.data import FCECorpusLoader, inspect_xml_structure

configure_logging()

# Before running against a real download, verify this parser's tag
# assumptions match your actual corpus file (see data/README.md):
inspect_xml_structure("path/to/one_real_fce_file.xml")

# Load the Turkish-L1 subset as standardized LearnerRecord objects:
loader = FCECorpusLoader(
    source_path="path/to/fce_corpus_directory",
    l1_code="tur",
    l1_name_in_corpus="Turkish",
)
records = loader.load()

for record in records[:3]:
    print(f"[{record.record_id}]")
    print(f"  source: {record.source_text}")
    print(f"  target: {record.target_text}")
    print(f"  unchanged: {record.is_unchanged}")
```

> **Status recap:** `l1_gec.annotation` (Step 3, ERRANT) and `l1_gec.models.finetune_encoder_decoder` (Step 4, T5 fine-tuning) are both **confirmed working on real hardware** — 122 tests passed, 1 skipped (full suite, after Step 6), following two real bugs found and fixed (a `nlp=` parameter omission in `load_annotator`, and a `pyproject.toml` dependency-declaration gap that caused `uv sync` to remove the spaCy model on every run). `l1_gec.evaluation` (`errant_metrics`, `bootstrap_significance`, `error_breakdown`) and `l1_gec.reporting.report_generator` (all functions, including the two new Step 7 additions) are **complete and fully verified** — all pure Python/numpy, no ML stack needed. `l1_gec.models.run_gector` / `run_instruct_llm` / `run_api_baseline` (Step 5 baselines) have verified dependency-free logic but unverified model-calling code — pending your run of `scripts/verify_baselines.py`. `l1_gec.evaluation.bleu_chrf` remains unverified (needs `sacrebleu`). The Step 7 paper draft (`docs/report.md`) is structurally complete with an honest, unpopulated Results section. See `IMPLEMENTATION_STATUS.md`.

## Development Workflow

```bash
make help      # list all commands
make lint      # ruff + black --check
make format    # auto-fix + reformat
make test      # run pytest with coverage
make ci        # lint + test (mirrors GitHub Actions exactly)
```

## Testing

28 test functions currently pass (manually verified in the development sandbox; CI runs the canonical `pytest` invocation on push):
- 7 for `LearnerRecord` schema validation (Step 1)
- 9 for text preprocessing utilities (Step 2)
- 12 for `FCECorpusLoader`, using hand-constructed synthetic XML fixtures — **the real FCE Public Corpus is not redistributed here**, per its research-use license (see [`data/README.md`](data/README.md))

## Project Roadmap

| Step | Deliverable | Status |
|---|---|---|
| 1 | Repository architecture | ✅ Complete |
| 2 | Data ingestion & preprocessing | ✅ Complete |
| 3 | ERRANT error annotation | ✅ **Confirmed** — 14/14 ERRANT tests pass on real hardware (Python 3.13.14, spaCy 3.8.14, ERRANT 3.0.2) |
| 4 | T5-base fine-tuning | ✅ **Confirmed** — ran successfully on a real machine (Python 3.13.14, torch 2.12.1, transformers 5.13.0) |
| 5 | Baseline evaluation (GECToR, instruct-LLM, API) | ⚠️ Code complete, dependency-free logic verified; execution pending your run of `scripts/verify_baselines.py` |
| 6 | Statistical analysis & error breakdown | ✅ **Complete, fully verified** (pure Python + numpy, no ML deps needed) |
| 7 | Technical report / paper draft | ✅ **Draft complete** — full 9-section structure in `docs/report.md`; Results section is an honest, explicitly-labeled placeholder pending real experiment execution |
| 8 | Portfolio integration (CV/SOP/outreach) | ⬜ Planned |

Full week-by-week milestones with concrete "definition of done" criteria: [`docs/RESEARCH_SPEC.md`, Section 13](docs/RESEARCH_SPEC.md).

Training pipeline control-flow diagram (colored by verification status, not results): [`docs/figures/step4_training_pipeline.md`](docs/figures/step4_training_pipeline.md).

Technical report draft (BEA Workshop format, 9 sections, honest unpopulated Results section): [`docs/report.md`](docs/report.md), with citations in [`docs/report/references.bib`](docs/report/references.bib).

## Research Design

- **Formal hypotheses, experimental design, error taxonomy methodology:** [`docs/RESEARCH_SPEC.md`](docs/RESEARCH_SPEC.md)
- **Engineering decisions and their rationale:** [`docs/adr/`](docs/adr/)
- **Literature review:** [`docs/related_work.md`](docs/related_work.md)
- **Results (populated once Steps 4–6 land):** [`docs/results_analysis.md`](docs/results_analysis.md)

## Contributing

This is currently a solo research project built toward an MSc application portfolio, but it's structured to be genuinely extensible — see [`CONTRIBUTING.md`](CONTRIBUTING.md) for coding standards, the ADR process, and how a future collaborator (e.g., a lab supervisor or co-author) would add support for a new L1 population.

## License

[MIT](LICENSE)

## Citation

If referencing this work before formal publication:

```bibtex
@misc{dadashrostamisales2026l1gec,
  author = {Dadashrostami Sales, Nastaran},
  title  = {l1-gec: L1-Transfer-Aware Grammatical Error Correction for Underrepresented Learner Populations},
  year   = {2026},
  note   = {Unpublished research prototype},
  howpublished = {\url{https://github.com/<owner>/l1-gec}}
}
```

## Acknowledgments

This project's framing directly builds on and cites Alisoy (2025)'s work on Azerbaijani EFL learners, and uses the FCE Public Corpus (Yannakoudakis, Briscoe & Medlock, 2011) and the ERRANT toolkit (Bryant, Felice & Briscoe, 2017). Full citations: [`docs/related_work.md`](docs/related_work.md).
