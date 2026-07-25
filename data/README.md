# l1-gec

### L1-Transfer-Aware Grammatical Error Correction — A Multi-Architecture Research Framework

[![CI](https://github.com/NasiDev/L1_GEC_Project/actions/workflows/ci.yml/badge.svg)](https://github.com/NasiDev/L1_GEC_Project/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Status: Step 8/8 executed on real data (2026-07-21)](https://img.shields.io/badge/status-Step%208%2F8%20executed-brightgreen.svg)](IMPLEMENTATION_STATUS.md)

>> > **Note on badges:** The CI badge points to the GitHub repository `NasiDev/L1_GEC_Project`. It will display once GitHub Actions is enabled for this repository. `NasiDev/L1_GEC_Project`. It will display once GitHub Actions is enabled for this repository.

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

This repository implements a **multi-architecture comparative study** for Turkish-L1 English learners, and is architected for extension to additional L1 populations (Persian, Azerbaijani) in future work.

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

    subgraph Annotation["Annotation Layer"]
        ERRANT["errant_wrapper.py<br/>(edit extraction + error typing)"]
    end

    subgraph Models["Model Layer"]
        FT["finetune_encoder_decoder.py<br/>(T5-base — the ONE trained model)"]
        LT["run_languagetool.py<br/>(inference-only baseline)"]
        GECTOR["run_gector.py<br/>(inference-only baseline)"]
        LLM["run_instruct_llm.py<br/>(inference-only baseline)"]
        API["run_api_baseline.py<br/>(inference-only, optional)"]
    end

    subgraph Evaluation["Evaluation Layer"]
        METRICS["errant_metrics.py + bleu_chrf.py"]
        SIG["bootstrap_significance.py"]
        BREAKDOWN["error_breakdown.py"]
    end

    subgraph Reporting["Reporting Layer"]
        REPORT["report_generator.py"]
    end

    L1P --> FCE
    FCE -.implements.-> BASE
    FCE --> SCHEMA
    FCE --> PREP
    SCHEMA --> ERRANT
    EXP --> FT
    EXP --> LT
    EXP --> GECTOR
    EXP --> LLM
    EXP --> API
    ERRANT --> METRICS
    FT --> METRICS
    LT --> METRICS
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

**This diagram shows module layout, not per-step completion status** — see [Project Roadmap](#project-roadmap) and the Status Recap under [Quickstart](#quickstart) for what has actually been run against real data. As of 2026-07-21, the Data, Annotation, Models (T5 fine-tuning + LanguageTool baseline), Evaluation, and Reporting layers have each been exercised end-to-end at least once against the real Turkish-FCE corpus. The GECToR module (`run_gector.py`) and the commercial API baseline (`run_api_baseline.py`) have not yet been executed against real data; the instruction-tuned LLM baseline was deliberately skipped for the 2026-07-21 run (`--skip-llm`, hardware constraints). See `IMPLEMENTATION_STATUS.md` for exact, per-component verification status.

> **Open question, not resolved in this update:** `docs/RESEARCH_SPEC.md` (frozen v2.1, Section 5) specifies GECToR as the GEC-specific-tagger baseline condition. The 2026-07-21 run instead used a LanguageTool baseline (`run_languagetool.py`), which does not appear in the frozen research spec's Model Stack table. This repository's own convention is to freeze the architecture and flag deviations rather than silently reconcile them — so this discrepancy is noted here rather than resolved. You'll want to decide whether to (a) update `RESEARCH_SPEC.md` to formally add LanguageTool as a fifth condition or replace GECToR with it, or (b) still run GECToR separately so the original frozen spec is satisfied as originally written.

## Pipeline Workflow

```mermaid
sequenceDiagram
    participant Raw as Raw FCE Corpus (licensed, not redistributed)
    participant Loader as FCECorpusLoader
    participant Records as LearnerRecord[]
    participant Annot as ERRANT
    participant Base as Baselines (LanguageTool / GECToR / LLM / API)
    participant FT as Fine-tuned T5
    participant Eval as Evaluation
    participant Report as Technical Report

    Raw->>Loader: XML files, filtered by <language>
    Loader->>Loader: inspect_xml_structure() [schema verification]
    Loader->>Records: sentence-level source/target pairs
    Records->>Annot: edit extraction + error-category tagging
    Records->>Base: zero/few-shot inference (no training) — LanguageTool + T5 confirmed run 2026-07-21
    Records->>FT: train/val/test split, fine-tuning
    Annot->>Eval: gold error categories
    Base->>Eval: predicted corrections
    FT->>Eval: predicted corrections
    Eval->>Eval: ERRANT P/R/F0.5, BLEU/ChrF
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
│   ├── data/                   # ✅ schema, base_loader, fce_loader, preprocessing
│   ├── annotation/              # ✅ ERRANT wrapper — confirmed on real hardware (14/14 tests)
│   ├── models/                  # ✅ finetune_encoder_decoder.py and run_languagetool.py confirmed via real run (2026-07-21). GECToR and the API baseline have not been executed against real data; run_instruct_llm was deliberately skipped for that run.
│   ├── evaluation/               # ✅ errant_metrics, bleu_chrf, error_breakdown all confirmed via the real run. bootstrap_significance.py is implemented and unit-tested but was NOT invoked on the real results (see Limitations, docs/report.md).
│   └── reporting/                # ✅ plot_training_curves, render_comparison_table_markdown, render_bootstrap_summary_markdown — all confirmed
├── tests/                       # pytest suite + synthetic fixtures (real corpus not redistributed)
├── docs/
│   ├── RESEARCH_SPEC.md         # Frozen research design (hypotheses, methodology, limitations) — see the open question flagged above regarding the LanguageTool baseline
│   ├── report.md                # Results section populated from the real 2026-07-21 run
│   ├── adr/                     # Architecture Decision Records
│   ├── related_work.md
│   └── results_analysis.md
├── data/README.md               # Dataset provenance, download + schema-verification steps
├── results/                     # Real outputs from the 2026-07-21 run: turkish_fce/baseline_comparison.csv, predictions/, cache/
├── experiments/                 # finetune_t5_turkish_fce_20260715T191550Z/ — real T5 checkpoint + training logs
├── logs/                        # l1_gec.log — full run log, including BLEU/ChrF values not written to any CSV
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
git clone https://github.com/NasiDev/L1_GEC_Project.git
cd L1_GEC_Project
```

### Option A2 — Local virtual environment (uv)

```bash
git clone https://github.com/NasiDev/L1_GEC_Project.git
cd L1_GEC_Project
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

This repository distinguishes **code-complete** from **verified against real data**
throughout — see [Project Roadmap](#project-roadmap) and `IMPLEMENTATION_STATUS.md` for
the current status of each component. Verification scripts, in the order they become
relevant:

| Script | What it checks | Cost |
|---|---|---|
| `scripts/verify_errant_wrapper.py` | ERRANT integration | Requires `errant` + spaCy model, no large downloads |
| `scripts/verify_training_pipeline.py` | T5 fine-tuning pipeline (smoke test on `t5-small`) | ~250MB, ~1 minute on CPU |
| `scripts/verify_baselines.py` | Baseline runners | **Lightweight by design** — the instruction-tuned LLM check is fully mocked (`unittest.mock`), so it downloads nothing and runs no real inference; it verifies the code's control flow only. GECToR (optional) still requires its own package + a small vocab file if you choose to test it. The API baseline is skipped unless you pass `--run-api` (costs real money). |
| `scripts/run_full_pipeline.py` | The full end-to-end pipeline against real data (data → annotation → baselines → evaluation → report artifacts) | Requires the real FCE corpus and the full ML stack (torch/transformers/spaCy/ERRANT). Run and confirmed 2026-07-21 — see `IMPLEMENTATION_STATUS.md`. |

None of the first three scripts are a substitute for `run_full_pipeline.py` on real data —
they exist to catch API-usage bugs cheaply before a multi-hour (or, in the LLM case,
multi-GB) real run.

## Quickstart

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

To reproduce the full 2026-07-21 evaluation run against your own copy of the real corpus:

```bash
python scripts/run_full_pipeline.py \
    --data-path <path to your FCE corpus> \
    --l1-name Turkish \
    --skip-llm
```
(`--skip-llm` matches the flags actually used for the run reported in `docs/report.md`
Section 6; add `--run-gector` and/or `--run-api` if you also want those baselines
included, at the costs noted in [Verification Workflow](#verification-workflow).)

> **Status recap (as of 2026-07-21):**
> - `l1_gec.annotation` (ERRANT) and `l1_gec.models.finetune_encoder_decoder` (T5 fine-tuning) are **confirmed working on real hardware** — the T5 checkpoint at `experiments/finetune_t5_turkish_fce_20260715T191550Z/checkpoints/best/` was trained on the real corpus and used to produce real predictions.
> - `l1_gec.models.run_languagetool` is **confirmed** — real predictions at `results/predictions/languagetool_baseline.json`.
> - `l1_gec.evaluation.errant_metrics` and `l1_gec.evaluation.bleu_chrf` are **confirmed against real data** — see `results/turkish_fce/baseline_comparison.csv` and the BLEU/ChrF lines in `logs/l1_gec.log`.
> - `l1_gec.evaluation.bootstrap_significance` and the multilingual robustness comparison are implemented and unit-tested (Step 6) but were **not invoked on the real results** in the 2026-07-21 run — explicitly left as future work in `docs/report.md` (Discussion, Limitations).
> - `l1_gec.models.run_gector` and `l1_gec.models.run_api_baseline` have verified dependency-free logic (see `IMPLEMENTATION_STATUS.md`) but have **not been executed against real data** — GECToR was not passed via `--run-gector`, and the API baseline was not enabled (cost).
> - `l1_gec.models.run_instruct_llm` has verified dependency-free logic; the real-checkpoint inference path was **deliberately skipped** in the 2026-07-21 run (`--skip-llm`, hardware constraints), not run and failed.
>
> See `IMPLEMENTATION_STATUS.md` for the full, dated history of what's been verified and how.

## Development Workflow

```bash
make help      # list all commands
make lint      # ruff + black --check
make format    # auto-fix + reformat
make test      # run pytest with coverage
make ci        # lint + test (mirrors GitHub Actions exactly)
```

## Testing

Test counts documented step-by-step in `IMPLEMENTATION_STATUS.md`, sourced from actual
recorded pytest runs:
- 7 tests — `LearnerRecord` schema validation
- 9 tests — text preprocessing utilities
- 12 tests — `FCECorpusLoader`, using hand-constructed synthetic XML fixtures (**the real
  FCE Public Corpus is not redistributed here**, per its research-use license — see
  [`data/README.md`](data/README.md))
- 14 tests — ERRANT wrapper, confirmed passing on real hardware
- 7 tests — instruction-tuned LLM prompt construction / correction extraction
- 4 tests — API baseline safety-gating logic
- 12 tests — ERRANT metrics (`errant_metrics.py`)
- 7 tests — bootstrap significance (`bootstrap_significance.py`)
- 9 tests — error breakdown (`error_breakdown.py`)
- 7 tests — report generator additions (`report_generator.py`, Step 7)

These sum to more than the "106 passed, 1 skipped" and "122 passed, 1 skipped" full-suite
figures recorded at different points in `IMPLEMENTATION_STATUS.md`, because that file's
running totals were captured at specific points in time and the individual counts above
overlap with them partially. **Rather than asserting a single current total here, run:**

```bash
pytest
```

...and treat that output as the authoritative current count — this project's own
practice throughout has been to report only numbers actually produced by running the
suite, not numbers inferred or added up after the fact.

## Project Roadmap

| Step | Deliverable | Status |
|---|---|---|
| 1 | Repository architecture | ✅ Complete |
| 2 | Data ingestion & preprocessing | ✅ Complete |
| 3 | ERRANT error annotation | ✅ **Confirmed** — 14/14 ERRANT tests pass on real hardware (Python 3.13.14, spaCy 3.8.14, ERRANT 3.0.2) |
| 4 | T5-base fine-tuning | ✅ **Confirmed** — trained on the real Turkish-FCE corpus (2026-07-15); checkpoint at `experiments/finetune_t5_turkish_fce_20260715T191550Z/` |
| 5 | Baseline evaluation | ⚠️ **Partial** — LanguageTool baseline confirmed run against real data (2026-07-21); GECToR and the commercial API baseline have dependency-free logic verified but have not been executed against real data; the instruction-tuned LLM baseline was deliberately skipped for the 2026-07-21 run |
| 6 | Statistical analysis & error breakdown | ⚠️ **Tooling complete, fully unit-tested** (pure Python + numpy) — **not yet invoked on the real results**; bootstrap significance and the multilingual robustness comparison remain open work per `docs/report.md` |
| 7 | Technical report / paper draft | ✅ **Complete** — Results section (Section 6) populated with the real LanguageTool vs. fine-tuned-T5 comparison from the 2026-07-21 run, cross-verified against `results/turkish_fce/baseline_comparison.csv` and `logs/l1_gec.log` |
| 8 | Full pipeline execution on real data | ✅ **Complete** (2026-07-21, commit `5df1352`) — see `IMPLEMENTATION_STATUS.md` for the exact scope run |

Full week-by-week milestones with concrete "definition of done" criteria: [`docs/RESEARCH_SPEC.md`, Section 13](docs/RESEARCH_SPEC.md).

Technical report (BEA Workshop format, 9 sections, Results section populated from the real run): [`docs/report.md`](docs/report.md), with citations in [`docs/report/references.bib`](docs/report/references.bib).

## Research Design

- **Formal hypotheses, experimental design, error taxonomy methodology:** [`docs/RESEARCH_SPEC.md`](docs/RESEARCH_SPEC.md)
- **Engineering decisions and their rationale:** [`docs/adr/`](docs/adr/)
- **Literature review:** [`docs/related_work.md`](docs/related_work.md)
- **Results:** [`docs/report.md`](docs/report.md) (Section 6) and [`docs/results_analysis.md`](docs/results_analysis.md)

## Contributing

This is currently a solo research project built toward an MSc application portfolio, but it's structured to be genuinely extensible — see [`CONTRIBUTING.md`](CONTRIBUTING.md) for coding standards, the ADR process, and how a future collaborator (e.g., a lab supervisor or co-author) would add support for a new L1 population.

## License

[MIT](LICENSE)

## Citation

If referencing this work before formal publication:

```bibtex
@misc{dadashrostamisales2026l1gec,
  author = {Dadashrostamisales, Nastaran},
  title  = {l1-gec: L1-Transfer-Aware Grammatical Error Correction for Underrepresented Learner Populations},
  year   = {2026},
  note   = {Unpublished research prototype},
  howpublished = {\url{https://github.com/NasiDev/L1_GEC_Project}}
}
```

## Acknowledgments

This project's framing directly builds on and cites Alisoy (2025)'s work on Azerbaijani EFL learners, and uses the FCE Public Corpus (Yannakoudakis, Briscoe & Medlock, 2011) and the ERRANT toolkit (Bryant, Felice & Briscoe, 2017). Full citations: [`docs/related_work.md`](docs/related_work.md).
