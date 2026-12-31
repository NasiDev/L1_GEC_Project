# Quantifying L1-Transfer Error Patterns in Turkish-English Interlanguage: A Multi-Architecture Evaluation and Targeted Adaptation Study

**Author:** Nastaran Dadashrostamisales
**Status:** ARCHITECTURE FROZEN (v2.1) — this document is the final design. Further work proceeds under the Implementation Plan (Section 13) rather than further redesign.
**Target audience:** NLP-focused AI/ML research groups (e.g., KAIST AI School,UNIST, SNU, POSTECH GSAI)

---

## Abstract

Grammatical Error Correction (GEC) systems — both commercial (Grammarly) and general-purpose LLMs (GPT-family) — are trained on error distributions dominated by a narrow set of L1 backgrounds and do not explicitly model L1-transfer effects. Alisoy (2025) showed that a model fine-tuned on L1-specific data outperforms generic tools for Azerbaijani EFL learners; no comparable study exists for **Turkish**, despite its long-standing presence in learner corpora (FCE, TOEFL11). This project (1) systematically evaluates four categories of modern GEC approaches — a fine-tuned transformer encoder-decoder, a GEC-specific edit-tagging baseline, an instruction-tuned LLM under zero/few-shot prompting, and a commercial/API baseline — against gold-standard ERRANT-annotated error categories for Turkish-L1 learners, and (2) demonstrates whether targeted, low-resource fine-tuning meaningfully improves performance on the specific error categories generic systems miss. The framework is architected for extension to additional underrepresented L1 populations (Persian, Azerbaijani) in future work.

---

## 1. Problem Statement

Generic GEC systems optimize for aggregate performance across dominant L1 groups (Chinese, Japanese, Spanish) in their training distributions. This creates a measurable equity and accuracy gap for learners from underrepresented L1 backgrounds whose error patterns — driven by specific typological features (e.g., Turkish's lack of articles, agglutinative case-marking replacing English prepositions, SOV word order) — are statistically rare in training data. This gap has been demonstrated for Azerbaijani (Alisoy, 2025) but not systematically characterized for Turkish, nor evaluated across the current generation of instruction-tuned and LLM-based correction systems.

## 2. Formal Hypotheses

- **H1:** Off-the-shelf GEC systems (fine-tuned encoder-decoder, GEC-specific taggers, instruction-tuned LLMs, commercial tools) exhibit significantly lower F₀.₅ on Turkish-L1-characteristic error categories (article, preposition, word order) than on error categories not associated with L1 transfer (spelling, punctuation).
- **H2:** A model fine-tuned on a small, L1-specific dataset achieves measurably higher F₀.₅ on L1-characteristic error categories than larger, general-purpose baselines evaluated zero-shot, despite the data-scale disadvantage.
- **H3 (exploratory, framed accordingly given sample size):** The magnitude of the gap in H1 correlates with the typological distance between Turkish and the L1 distribution of the baseline models' training data.

## 3. Experimental Design

**Design type:** Comparative system evaluation + targeted intervention (fine-tuning), with error-category-stratified analysis.

**Independent variable:** GEC system/architecture (4 conditions, Section 5).
**Dependent variables:** ERRANT-based Precision/Recall/F₀.₅ (overall and per error category); secondary fluency metrics (BLEU, ChrF) for cases requiring holistic rewrite quality assessment.
**Controlled variables:** identical test set (held-out Turkish-FCE split), identical ERRANT annotation pipeline, identical scoring configuration across all systems.
**Data partitioning:** Preserve the corpus-provided FCE train, dev, and test XML files. The loader associates answers only with the learner in their containing script, and all sentence/paragraph records derived from one answer remain in the same partition. No record-level random repartitioning is performed. The test partition is reserved for final evaluation.

**Significance testing:** Bootstrap resampling (1,000 iterations) over the test set to produce 95% confidence intervals on F₀.₅ differences between systems. Results are exploratory, not confirmatory hypothesis tests.

## 4. Error Taxonomy Analysis Methodology

1. Automatic edit extraction and categorization via **ERRANT** (Bryant, Felice & Briscoe, 2017) on all source/target pairs.
2. Manual validation of a random 15% sample of ERRANT's automatic categorizations, following standard practice in GEC error-analysis papers, to report inter-annotator/tool agreement.
3. Categories mapped explicitly to the Turkish L1-transfer literature (article, preposition/case, word order, verb tense, subject-verb agreement, spelling/punctuation as a non-L1-transfer control group).
4. Per-category performance compared across all four system types, with the article/preposition/word-order categories treated as the primary hypothesis-relevant categories and spelling/punctuation as an internal control for "does this system just fail generally, or specifically on L1-transfer categories."

## 5. Model Stack

| # | Category | Model | Role | Compute reality |
|---|---|---|---|---|
| 1 | Fine-tuned encoder-decoder | `t5-base` (or `bart-base`) | Trained on Turkish-FCE train split | Fine-tuned on Colab free-tier GPU; this is the one model actually trained from your own data |
| 2 | GEC-specific edit-tagger | GECToR (Omelianchuk et al., 2020), pretrained public checkpoint | Zero-shot inference baseline | No training — public checkpoint, inference only |
| 3 | Instruction-tuned LLM | `Qwen2.5-1.5B-Instruct` or `Gemma-2-2B-it` (open weights) | Zero/few-shot prompted correction | Inference only, runs on free-tier GPU or even CPU |
| 4 | Commercial/API baseline | GPT-4o-mini (or GPT-3.5, budget-dependent) and/or Grammarly | Reference baseline, matches Alisoy (2025)'s comparison set | API calls only; budget-limited, clearly labeled as optional if cost is a constraint |

**Explicit note on scope:** Condition 1 is the only model that is actually trained on your data. Conditions 2–4 are **evaluated, not fine-tuned** — this is the honest and standard way multi-architecture GEC comparisons are done in the literature (e.g., the original BEA-2019 shared task compared trained systems against off-the-shelf baselines this way). Framing all four as "trained architectures" would be inaccurate and would not survive a technical question from a professor.

## 6. System Architecture

```
l1-gec/
├── configs/
│   ├── l1_profiles/{turkish.yaml, persian.yaml, azerbaijani.yaml}
│   └── experiment_configs/{finetune_t5.yaml, eval_gector.yaml, eval_llm.yaml, eval_api.yaml}
├── src/
│   ├── data/{base_loader.py, fce_loader.py, schema.py, dvc_tracking/}
│   ├── annotation/errant_wrapper.py
│   ├── models/{finetune_encoder_decoder.py, run_gector.py, run_instruct_llm.py, run_api_baseline.py}
│   ├── evaluation/{errant_metrics.py, bleu_chrf.py, bootstrap_significance.py, error_breakdown.py}
│   └── reporting/report_generator.py
├── notebooks/01_exploratory_analysis.ipynb
├── tests/                     # pytest unit tests for data schema, metric functions
├── .github/workflows/ci.yml   # GitHub Actions: lint + unit tests on every push
├── Dockerfile                 # single reproducible environment, pinned CUDA/Python/library versions
├── data/README.md             # exact download instructions + SHA256 checksum of the processed dataset
├── requirements.txt / environment.yml
├── mlflow_tracking/           # or wandb/ — experiment logs, all runs versioned
└── README.md
```

**Reproducibility environment:** A single `Dockerfile` pins Python, PyTorch/CUDA, and all library versions exactly, covering both fine-tuning and evaluation. This was simplified from a two-service `docker-compose` setup — one container is enough to make the pipeline reproducible, and it avoids maintenance overhead that doesn't add real value for a solo researcher on a deadline.

**CI pipeline (`.github/workflows/ci.yml`):** runs on every push — linting (`ruff`/`flake8`), unit tests for the data schema and metric functions, and a smoke test that runs the pipeline on a tiny synthetic sample to catch breakage early. This is genuinely lightweight to set up and materially signals engineering maturity.

**Dataset versioning:** Rather than adopting DVC (a real but nontrivial tool to learn under time pressure), `data/README.md` documents the exact source, download steps, preprocessing script, and a SHA256 checksum of the resulting processed file. This gives most of DVC's reproducibility benefit — anyone can verify they have the identical dataset — without the setup cost. DVC remains a reasonable upgrade later if the project continues past your application deadline.

**Experiment tracking:** MLflow (self-hosted, free) or Weights & Biases (free tier) logs every training/evaluation run automatically — hyperparameters, metrics, and artifacts.

## 7. Training Pipeline (Condition 1 only — the fine-tuned model)

1. Load Turkish-FCE data via `FCECorpusLoader` → standardized schema.
2. Preserve the official FCE train/dev/test partitions; keep all records from one answer in a single partition.
3. Format as text-to-text (`"grammar: {source}" → "{target}"`).
4. Fine-tune `t5-base` via HuggingFace `Seq2SeqTrainer`; log every run to MLflow/W&B.
5. Hyperparameters (learning rate, batch size, epochs) stored in versioned YAML configs, not hardcoded.
6. Model checkpoint versioned via DVC and optionally published to a personal HuggingFace Hub repo with a model card documenting training data, limitations, and intended use.

## 8. Evaluation Design

- **Primary:** ERRANT-based Precision/Recall/F₀.₅, overall and per error category, for all four system conditions.
- **Secondary:** BLEU and ChrF as holistic fluency metrics, reported alongside ERRANT (not as a replacement — ERRANT is the field standard for GEC specifically; BLEU/ChrF contextualize overall rewrite quality).
- **Significance:** Bootstrap resampling (1,000 iterations) for 95% CIs on F₀.₅ differences between the fine-tuned model and each baseline, explicitly labeled exploratory given test-set size.
- **Robustness/L1-transfer analysis:** Compare per-category F₀.₅ against a non-Turkish control subset (e.g., a matched-size sample from another FCE L1 group) to isolate whether observed gaps are Turkish-specific or general baseline weaknesses.

## 9. Expected Contributions

1. The first systematic, ERRANT-category-level evaluation of modern GEC architectures (fine-tuned transformer, GEC-specific tagger, instruction-tuned LLM, commercial baseline) specifically on Turkish-L1 English learner data.
2. Empirical evidence (exploratory, given data scale) on whether small-scale, targeted fine-tuning can close L1-transfer-specific gaps that larger, general-purpose systems exhibit.
3. A reusable, documented, versioned open-source framework (`l1-gec`) architected for extension to additional underrepresented L1 populations.

## 10. Risks and Limitations (stated explicitly, not left for a reviewer to find)

- **Test-set size and granularity** limit statistical power; all significance claims are exploratory. The official FCE partitions, rather than a new random 70/15/15 split, define the evaluation boundary.
- **Fine-tuning is single-architecture (T5-base)** due to realistic solo-researcher compute constraints; broader architecture search is future work.
- **ERRANT's automatic categorization is validated on only a 15% manual sample**, not the full set, due to time constraints — stated as a limitation, not hidden.
- **No Persian/Azerbaijani implementation yet** — the framework's extensibility claim is an architectural design goal validated by one implementation (Turkish), not a proven multilingual result.

## 11. Publication Roadmap

1. **Primary near-term target: BEA (Building Educational Applications) Workshop**, co-located with ACL — this is the actual, correct venue for GEC/learner-corpus research (it hosted the BEA-2019 GEC shared task and is the field's standard venue). This is a realistic, well-matched target, not an inflated one.
2. **Fallback/parallel target:** a national or regional NLP conference (matching the tier of your existing four papers), if BEA timing doesn't align with your application cycle.
3. **B.Sc. thesis:** propose this project formally to your department as your thesis topic — this is very likely feasible given the scope and would produce a faculty advisor and a formal evaluation.
4. **Future extension (explicitly future work, not claimed now):** add Persian and Azerbaijani implementations under the existing framework, potentially as a follow-up paper once you're in a Korean MSc program with lab support and compute access.

## 12. Positioning Statement

This project is presented as an independently-initiated research prototype, developed prior to graduate admission, intended to demonstrate research readiness for a funded MSc position — not as coursework, and not as a finished, peer-reviewed contribution. That framing is accurate and is also the strongest possible framing: professors read overclaimed undergraduate projects skeptically, and a precisely-scoped, honestly-limited, well-engineered prototype reads as more credible than an inflated one.

---

## 13. Implementation Plan (Frozen Architecture — Execution Only From Here)

No further architecture changes below this line. Each week has a fixed deliverable, a concrete GitHub commit/PR checkpoint, and a "definition of done" so progress is verifiable rather than open-ended.

### Week 1 — Repo Scaffolding & Data Ingestion
**Tasks:**
- Create GitHub repo `l1-gec`, MIT or Apache-2.0 license, initial README with project abstract (from Section abstract above)
- Scaffold directory structure exactly as in Section 6
- Write `data/README.md` with FCE access/download instructions + SHA256 checksum process
- Implement `src/data/base_loader.py` (abstract interface) and `src/data/schema.py`
- Implement `src/data/fce_loader.py` for the Turkish subset
- Write `tests/test_data_schema.py` (validates loader output matches schema)
- Set up `.github/workflows/ci.yml` (lint + pytest on push)
**Definition of done:** `pytest` passes locally and in CI; running the loader produces a correctly-schema'd dataframe/JSON of Turkish-FCE records.
**Commit checkpoint:** `feat: initial repo scaffold + FCE Turkish data loader (#1)`

### Week 2 — Error Annotation Pipeline
**Tasks:**
- Install and wrap ERRANT in `src/annotation/errant_wrapper.py`
- Run ERRANT on the full Turkish-FCE set; produce per-sentence edit + category annotations
- Manually validate a random 15% sample against ERRANT's automatic output; log agreement rate
- Write up literature review notes (Alisoy 2025, ERRANT paper, FCE paper) into `docs/related_work.md`
**Definition of done:** A committed, versioned annotation output file (e.g., `results/turkish_fce/errant_annotations.jsonl`) plus a short markdown summary of category distribution and manual-validation agreement rate.
**Commit checkpoint:** `feat: ERRANT annotation pipeline + manual validation sample (#2)`

### Week 3 — Baseline Evaluation (Conditions 2–4: inference-only)
**Tasks:**
- Implement `src/models/run_gector.py` (pretrained GECToR checkpoint, inference only)
- Implement `src/models/run_instruct_llm.py` (Qwen2.5-1.5B-Instruct or Gemma-2-2B-it, zero/few-shot prompting)
- Implement `src/models/run_api_baseline.py` (GPT-4o-mini and/or Grammarly, clearly optional/budget-gated)
- Implement `src/evaluation/errant_metrics.py` and `src/evaluation/bleu_chrf.py`
- Run all baselines on the held-out test split; log to MLflow/W&B
**Definition of done:** A results table (committed as `results/turkish_fce/baseline_comparison.csv`) with Precision/Recall/F0.5/BLEU/ChrF for each baseline, overall and per error category.
**Commit checkpoint:** `feat: multi-baseline evaluation (GECToR, instruct-LLM, API) (#3)`

### Week 4 — Fine-Tuning (Condition 1: the one trained model)
**Tasks:**
- Implement `src/models/finetune_encoder_decoder.py` (T5-base, HuggingFace `Seq2SeqTrainer`)
- Fixed seed, versioned config (`configs/experiment_configs/finetune_t5.yaml`)
- Train on Turkish-FCE train split; validate; log all runs to MLflow/W&B
- Evaluate fine-tuned model with the same evaluation code from Week 3 for a fair, identical comparison
**Definition of done:** Trained checkpoint saved + evaluated; added as a row to `baseline_comparison.csv`.
**Commit checkpoint:** `feat: T5-base fine-tuning on Turkish-FCE + evaluation (#4)`

### Week 5 — Analysis, Significance Testing, Error Breakdown
**Tasks:**
- Implement `src/evaluation/bootstrap_significance.py` (1,000-iteration bootstrap, 95% CIs)
- Implement `src/evaluation/error_breakdown.py` (per-category comparison across all 4 conditions)
- Produce the robustness/control comparison (Turkish subset vs. a matched non-Turkish L1 subset from FCE)
- Draft `docs/results_analysis.md` with tables/figures
**Definition of done:** Every claim in Sections 9 (Expected Contributions) either supported with a number + CI, or explicitly marked unsupported/future work.
**Commit checkpoint:** `feat: significance testing + error-category analysis (#5)`

### Week 6 — Technical Report / Paper Draft
**Tasks:**
- Write the technical report using the Abstract → Problem Statement → Methodology → Results → Limitations structure already defined in this spec (Sections 1–10 become the paper skeleton almost directly)
- Format as a short paper draft (BEA Workshop style/length) even if not submitted immediately
- Finalize `README.md` with full reproduction instructions, results summary, and citation block
**Definition of done:** A complete PDF/markdown technical report committed to `docs/report.md` (or `.pdf`), and a repo README a stranger could follow to reproduce your results.
**Commit checkpoint:** `docs: technical report draft + finalized README (#6)`

### Week 7 — Portfolio Integration
**Tasks:**
- Extract a 150-word project summary for your CV
- Extract 2–3 sentences for SOP integration (this is where we pick up next, per your original sequencing)
- Prepare a one-paragraph version for professor outreach emails, referencing the specific finding (not just "I built a project")
**Definition of done:** Three ready-to-use text blocks (CV, SOP, outreach) grounded in your actual results — no placeholder claims.
**Commit checkpoint:** `docs: add portfolio summary artifacts (#7)`

### Week 8 — Buffer
Reserved for slippage, department conversation about thesis adoption, or (if time allows) a first pass at the Persian/Azerbaijani extension stub — not full implementation, just confirming the `base_loader.py` interface actually accommodates a second L1 profile without modification, which is the concrete test of the "extensibility" claim in Section 9.

### Tracking discipline
One GitHub Issue per week's task list, closed only when its "definition of done" is met; one PR per week merged to `main`. This gives you a clean, verifiable commit history — itself a credibility signal for professors who check GitHub activity, since a realistic, steadily-built history reads as more genuine than a single large commit dump.

---

## Addendum (Execution Status – 2026-07-21)

**This addendum documents implementation status only.** It does not rewrite the
hypotheses (Section 2), change the methodology (Sections 3–4), or modify the
experimental design (Section 3) described above. Sections 1–13 remain the frozen v2.1
architecture, unedited. Nothing in this addendum replaces or edits the Model Stack
table in Section 5 — GECToR remains listed there exactly as originally specified.

**The planned experiment has now been executed.** As of 2026-07-21, the pipeline
described in Sections 6–7 was run end-to-end against the real Turkish-L1 subset of the
FCE Public Corpus, using the same data pipeline, error taxonomy, and evaluation metrics
(ERRANT-based Precision/Recall/F0.5, BLEU/ChrF) defined in Sections 3–5 above. The
implementation follows the original design in that respect: the corpus, the error
categories, the metrics, and the fine-tuning procedure for Condition 1 (T5-base) all
match what is specified above.

**Systems evaluated in this execution:**
- LanguageTool baseline
- Fine-tuned T5 model (Condition 1, as specified in Section 5)

**Outside the scope of this execution:** GECToR (Condition 2 as listed in Section 5),
the instruction-tuned LLM baseline (Condition 3), and the commercial API baseline
(Condition 4) were not part of this execution and remain outside what has actually been
run. Their presence in Section 5's Model Stack table is unchanged and unaffected by this
addendum.
