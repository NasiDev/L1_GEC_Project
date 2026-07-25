# Changelog

## v1.0.0 — 2026-07-21

### Final research milestone — full pipeline executed on real data

`scripts/run_full_pipeline.py` was run end-to-end against the real Turkish-L1 subset
of the FCE Public Corpus, completing Step 8.

**Executed and evaluated:**
- Fine-tuned T5-base, trained on the real Turkish-FCE corpus, evaluated on the
  held-out test split.
- LanguageTool baseline, evaluated on the same held-out test split.
- ERRANT-based Precision/Recall/F0.5, computed per error category, for both systems.
- BLEU and ChrF fluency metrics, computed for both systems. All of the above are real
  experimental results, not placeholders or projected values.

**Artifacts generated from this run:**
- `results/turkish_fce/baseline_comparison.csv` — the per-category ERRANT comparison
  table.
- `docs/report.docx` — Results section (Section 6) populated with the real metrics
  above.
- `logs/l1_gec.log` — full run log, including the BLEU/ChrF computation lines.

**Not executed in this run — remain optional, not run yet:**
- GECToR baseline.
- Instruction-tuned LLM baseline (`--skip-llm` was passed for this run).
- Commercial API baseline (not enabled; optional and budget-gated by design).
- Bootstrap significance analysis (`bootstrap_significance.py` is implemented and
  unit-tested from Step 6, but was not invoked against these real results).

**Docs synchronized with this run:** `IMPLEMENTATION_STATUS.md` and `README.md` now
reflect Step 8 as executed, with the same scope noted above (LanguageTool and T5 run;
GECToR/LLM/API baseline and bootstrap significance still open).

---

## v0.7.0 — Step 7: Technical Report Draft (structurally complete)

Step 6 confirmed on your real machine: 122 passed, 1 skipped, no regressions.

**New:**
- `docs/report.md` — full 9-section BEA-Workshop-format paper draft, built and reviewed
  incrementally section by section. The Results section is an explicit, honest
  placeholder — no fabricated numbers, ever, consistent with every prior step's standard.
  The Discussion section uses a pre-registration-style structure, stating in advance how
  each hypothesis (H1/H2/H3) will be judged once real data exists, specifically to avoid
  post-hoc rationalization.
- `docs/report/references.bib` — 4 BibTeX entries, matching every citation already used
  throughout the codebase's docstrings and ADRs.
- `report_generator.py`: two new functions (`render_comparison_table_markdown`,
  `render_bootstrap_summary_markdown`) to auto-populate the Results section once real
  experiments run — both verified to return honest placeholders rather than fabricated
  example output when no data exists yet. 7 new tests, all passing.

**Fixed in passing:** `reporting/__init__.py` was discovered stale (still claimed
"not yet implemented" despite Step 4's `plot_training_curves` existing) — corrected while
already touching the file for this step's exports; not a new bug from this session.

**Untouched:** all Step 1–6 code — no reproducible bug was found in any of it.

---

## v0.6.0 — Step 6: Statistical Analysis & Error Breakdown (complete, fully verified)

Step 5 is now genuinely closed: confirmed on your real machine after the `pyproject.toml`
fix (`en-core-web-sm` declared as a direct-URL dependency, per uv's exact-sync behavior) —
106 passed, 1 skipped. Frozen per your instruction; nothing in it was touched this session.

**Step 6, entirely new and fully verified** (pure Python + numpy — no ML stack needed,
unlike most of this project's other components):
- `bootstrap_significance.py`: 1,000-iteration bootstrap resampling for 95% CIs on F0.5
  differences between systems. Every result is permanently marked exploratory
  (`is_exploratory=True` as a real field, not just a docstring note), matching this
  project's small-test-set limitation stated in `docs/RESEARCH_SPEC.md`, Section 3.
- `error_breakdown.py`: cross-system comparison table builder and weakest-category
  finder — the latter is the direct empirical test of H1 (do generic systems
  specifically underperform on Turkish L1-transfer categories?).
- 16 new test functions across two files, all genuinely executed, zero bugs found.
- `docs/results_analysis.md` updated to describe the tooling — explicitly not populated
  with fabricated results, since no baseline has run against real data yet.

**No code that already passes tests was modified**, per your instruction. No new external
dependencies required.

---

## v0.5.3 — Stop Masking, Start Exposing: Full Diagnostic Instrumentation

Follow-up to v0.5.2, after you correctly reported that the fix moved the failure point
(`spacy.load("en_core_web_sm")` itself now raised) rather than resolving it, and refused
another speculative fix.

**Changes to `load_annotator()` (the only function touched, per your instruction):**
- Added `_spacy_diagnostics_report()`: Python executable, Python version, full `sys.path`,
  spaCy version/location, `import en_core_web_sm` status, direct `spacy.load()` probe —
  each check independently wrapped so one failure doesn't suppress the others.
- `spacy.load()` exceptions are now caught broadly (not narrowed to `OSError`), logged with
  `logger.exception` showing the exact type/message/traceback, before attempting spaCy's
  own documented fallback (`import en_core_web_sm; en_core_web_sm.load()`).
- If the fallback succeeds, that fact is itself diagnostic (isolates the problem to
  `spacy.load()`'s resolution specifically) and the run proceeds using it.
- If both fail, the raised error embeds both exceptions' literal type/message plus the
  full diagnostic report — no guessed explanation.
- **`errant.load()` failures no longer get wrapped in a new `RuntimeError` at all** — bare
  `raise` after logging, so its exact original exception is what you see, unaltered.

**Verified via mocking** (real spaCy/ERRANT still unavailable in this sandbox): 3 scenarios
with real assertions — normal success, spaCy-fallback-recovers, and both-mechanisms-fail
with a deliberately distinctive fake exception message proven to appear verbatim in the
final raised error (not replaced or reworded). All passed.

**Next step:** re-run `pytest`, paste back the diagnostic dump this version now prints —
that output is what actually root-causes your specific environment's failure, which
mocking alone can't reveal.

---

## v0.5.2 — Root-Cause Fix: `errant.load()` Misdiagnosed as Missing Model

A real bug, found by you during local testing and correctly identified as a bug rather
than a missing-install issue (spaCy's own `validate` command confirmed `en_core_web_sm`
was installed, yet `load_annotator()` still raised "model not downloaded").

**Root cause:** `errant.load(lang, nlp=None)` resolves `nlp` itself when not provided, by
calling `spacy.load(lang)` internally — i.e. `spacy.load("en")`. spaCy 3.x removed the
shortcut model names spaCy 2.x supported; `"en"` is not a valid installed package name
under spaCy 3.x, only `"en_core_web_sm"` is. So `errant.load("en")` raised a genuine
`OSError [E050]` regardless of whether the real model was installed — the previous code
caught that `OSError` and reported it as "model not downloaded," a wrong diagnosis for
this specific case.

**Fix:** `load_annotator()` now explicitly loads `spacy.load("en_core_web_sm")` and passes
the result into `errant.load(lang, nlp=nlp)`, per ERRANT's own documented recommended
usage. The `spacy.load` and `errant.load` calls are now in separate `try` blocks with
distinct, accurate error messages; every exception is re-raised with `raise ... from exc`,
preserving the original cause and traceback in all cases.

**Scope:** only `src/l1_gec/annotation/errant_wrapper.py` was modified (the `load_annotator`
function and both docstrings), exactly as instructed. No other files, no architecture, no
other research logic touched.

**Verification:** the fix's control-flow logic was verified via mocking (fake `spacy`/
`errant` modules injected into `sys.modules`) across 3 scenarios — correct model name used,
`nlp=` passed explicitly, and accurate error attribution for both a genuine missing-model
case and an unrelated `errant.load()` failure. The real spaCy/ERRANT path itself still
requires your confirmation: please re-run `scripts/verify_errant_wrapper.py` and the full
`pytest` suite.

---

## v0.5.1 — Verification & Dependency Fixes (post-v0.5.0-rc local testing)

Two real issues found during your local verification of v0.5.0-rc, both fixed here.
Architecture unchanged; no research logic modified — see the frozen-spec constraint honored
throughout.

**Issue 1 — `verify_baselines.py` downloaded a 3GB model during verification.**
The instruction-tuned LLM smoke test previously called the real
`run_instruct_llm_inference` with `Qwen/Qwen2.5-1.5B-Instruct`, defeating the purpose of a
lightweight local check. Fixed by mocking `transformers.AutoTokenizer.from_pretrained` and
`transformers.AutoModelForCausalLM.from_pretrained` (via `unittest.mock`), so the function's
real control flow (tokenize → generate → decode → extract_correction) is still genuinely
exercised, but with zero downloads and zero real inference. The real checkpoints in
`configs/experiment_configs/eval_llm.yaml` are untouched and only load during an actual
experiment run. GECToR's verification (a much smaller download) was left as-is, since it
wasn't flagged as an issue.

**Issue 2 — `pytest`/`pytest-cov`/`coverage` vanished after `uv sync`.**
Root cause confirmed via research: `uv sync` installs the special-cased `[dependency-groups]`
`dev` group automatically, but does **not** install `[project.optional-dependencies]` extras
without an explicit `--extra` flag. Dev tools were only declared as an optional-dependency
extra, so `uv sync` correctly (if unhelpfully, for this project's intent) skipped them. Fixed
by adding a proper `[dependency-groups]` table to `pyproject.toml` with pytest, pytest-cov,
`coverage` (added explicitly rather than relying on pytest-cov's transitive pull), ruff,
black, and mypy — kept the `optional-dependencies` extra too, for pip-only workflows.
`Makefile` and `README.md` updated with a `make setup-uv` target and an explicit note about
this uv/pip distinction, so it doesn't resurface silently for future contributors.

**Verification performed this session:** every previously-verified dependency-free
component (schema, splitting, FCE loader, ERRANT category-mapping logic, experiment
utilities, ERRANT metrics scoring, LLM prompt logic, API safety gates, report generation)
was re-run after these edits — zero regressions. The new mocked LLM smoke-test logic itself
could not be executed in this sandbox (no torch here), so it's reviewed carefully but not
proven to run — same honesty standard as everything else in this project. Please run
`python scripts/verify_baselines.py` again on your machine to confirm.

---

## v0.5.0-rc — Step 5: Baseline Evaluation (GECToR, Instruction-Tuned LLM, API)

**Not a finished release** — same `-rc` convention as before. Baseline runners are
code-complete; dependency-free logic is fully verified; the actual model-calling code
(GECToR, LLM generation, API call) has not been executed.

**v0.4.0 is now confirmed** (promoted from `-rc`): you ran `scripts/verify_training_pipeline.py`
on a real machine (Python 3.13.14, torch 2.12.1+cpu, transformers 5.13.0, spaCy 3.8.14,
ERRANT 3.0.2, datasets 5.0.0, mlflow 3.14.0) and it passed end-to-end — dependency imports,
splitting, tokenization, training loop, evaluation, and loss-curve generation all confirmed.

**Fully verified in this session (pure Python/logic, no ML deps needed):**
- `errant_metrics.compute_prf_from_edit_sets` / `compute_prf_per_category` — 12 scenarios, including the zero-edit case (no division-by-zero) and category isolation
- `run_instruct_llm.build_prompt` / `extract_correction` — 7 scenarios (zero-shot, few-shot, echoing vs. non-echoing model output)
- `run_api_baseline`'s safety gates (`build_api_prompt`, `get_api_key`, disabled-config guard, missing-key guard) — 4 scenarios, confirmed no network call happens before all gates pass

**Code complete, execution unverified:**
- `run_gector.py` — written against the **confirmed real API** of `gotutiyan/gector` (verified via its own README during this session, not guessed)
- `run_instruct_llm.run_instruct_llm_inference` — the actual generation call
- `run_api_baseline.run_api_baseline_inference` — the actual API call
- `bleu_chrf.py` — requires `sacrebleu`, not available in the dev sandbox

**Bugs found and fixed this session:** none — every dependency-free component passed on first attempt. Stated plainly rather than implied as a trend: this reflects that Step 5's riskiest parts (external API correctness) haven't been executed yet, not that the code is inherently more reliable than Steps 2/4 where real bugs were found.

**Important correction made during this session:** an earlier draft of this update briefly claimed `errant_wrapper.py` was "verified" by inference from Step 4's success. That was wrong — Step 4's smoke test never calls `errant_wrapper.py` at all. Caught and corrected before being presented as fact; `scripts/verify_errant_wrapper.py` genuinely still needs its own run.

**Next action:** run `python scripts/verify_baselines.py` locally (GECToR needs an extra install step — see the script's docstring) and report back.

---

## v0.4.0-rc — Step 4: Model Training and Experimental Pipeline

**Not a finished release** — same convention as v0.3.0-rc below. The T5 fine-tuning
pipeline is code-complete and its dependency-free logic is fully verified, but the
actual training loop has never been executed (no torch/transformers in this sandbox).

**Fully verified (genuinely run in this sandbox):**
- `split_records()` — dataset splitting with stratification, 9 scenarios, all pass
- `experiment_utils.py` — seeding, experiment-folder management, config/metrics I/O, all pass
- `report_generator.plot_training_curves()` — matplotlib is available here, so this was actually run against synthetic (clearly labeled, non-real) log data, 6 scenarios, all pass
- `finetune_encoder_decoder.py`'s dependency-free helpers (`_require`, `load_l1_profile`, `_append_to_comparison_table`)

**Code complete, execution unverified:**
- `finetune_encoder_decoder.py`'s actual training loop (`run_training`, `build_training_arguments`, `tokenize_records`) — requires torch/transformers/datasets
- `scripts/verify_training_pipeline.py` provided as a fast (t5-small, ~1 minute) smoke test to run before a full training run

**Bugs found and fixed this session** (via static review, since the torch-dependent code can't be executed here — see `IMPLEMENTATION_STATUS.md`):
1. `l1_code` bug — L1 profile file path was passed where the actual `l1_code` string was expected
2. Hardcoded `logging_steps=10` — now correctly config-driven (ADR 0004)
3. Dead `load_and_split_data` function removed
4. `output.results_file` config field now actually used (`_append_to_comparison_table`)

**Also still pending from v0.3.0-rc:** ERRANT wrapper execution verification (`scripts/verify_errant_wrapper.py`) — independent of this release, not blocking it.

**Next action:** run `scripts/verify_training_pipeline.py` locally and report back before this becomes `v0.4.0`.

---

# v0.3.0-rc — Release Candidate Summary

**Not a finished release.** Labeled `-rc` (release candidate) deliberately: everything
below is code-complete and reviewed, but the ERRANT-dependent portion (the core of
Step 3) has not been executed in any environment, by me or by you, as of this summary.
Tag this as `v0.3.0` only after `scripts/verify_errant_wrapper.py` passes in your
environment — see `IMPLEMENTATION_STATUS.md` for exactly what to run.

## What's in this release candidate

**Step 1 — Repository Architecture** (fully verified)
- Complete scaffold: configs, logging, CI, Docker, Makefile, 5 ADRs
- `LearnerRecord` schema + `BaseLearnerCorpusLoader` interface — 7 tests, all passing

**Step 2 — Data Ingestion** (fully verified)
- `FCECorpusLoader`: XML parsing, sentence segmentation, checksum validation
- `inspect_xml_structure()` schema-verification tool
- 21 tests against synthetic fixtures, all passing
- 1 bug found and fixed during testing (batch load crashed on a single malformed document — now isolated per-document, only escalates if the schema assumption fails systemically)

**Step 3 — Error Annotation** (code complete; **execution unverified**)
- `errant_wrapper.py`: ERRANT integration, L1-transfer category mapping (article, preposition, word order, plus spelling/punctuation controls), built against ERRANT's documented API and its own README example
- `scripts/verify_errant_wrapper.py`: standalone verification tool for your environment
- 12 new tests, gated with `pytest.importorskip("errant")`
- Dependency-free portions (category mapping logic, dataclasses, aggregation) verified manually — 6/6 checks passed, twice, no regressions
- **The actual ERRANT-dependent code path has never been executed, by me or anyone**, because this development sandbox has no network access to install `errant` or a spaCy model (confirmed via direct attempt, not assumed)

## Test Coverage Summary

| Area | Test functions | Verified by me | Verified by you |
|---|---|---|---|
| Schema | 7 | ✅ | — |
| FCE Loader | 12 | ✅ | — |
| Preprocessing | 9 | ✅ | — |
| ERRANT wrapper | 12 | ⚠️ partial (non-ERRANT logic only) | ⬜ pending |

## Honesty Notes Carried Into This Release

- XML tag-name assumptions in `fce_loader.py` are based on documented literature, not direct inspection of the licensed corpus — verification tooling (`inspect_xml_structure()`) is provided rather than a false guarantee.
- ERRANT's `DET` category is mapped to `article_omission` as a documented approximation (Turkish lacks articles, but ERRANT's `DET` covers all determiners) — flagged for the planned 15% manual-validation step once real data is available.
- No model has been trained. No baseline has been evaluated. Nothing in this release supports any claim about the project's actual GEC performance — that begins at Step 4/5.

## Next Action

Run the verification command in `IMPLEMENTATION_STATUS.md`, paste back the output, and only then does this become `v0.3.0` (not `-rc`) and Step 4 begins.
