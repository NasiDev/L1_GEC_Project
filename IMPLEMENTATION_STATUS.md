# Implementation Status

**Current phase:** Step 8 — Full Pipeline Execution — ✅ **COMPLETE** (executed 2026-07-21,
commit `5df1352` — "Complete Step 8 evaluation pipeline and baseline caching").

## Step 8 Summary (this update — supersedes the "BLOCKED" entry immediately below)

**Why this update exists:** this file was not edited in the same commit as the actual
Step 8 run, so the "BLOCKED, not started" entry below was left stale. It was accurate
on 2026-07-11 (the last time this file was touched) but not after 2026-07-21, when the
pipeline was actually executed. That entry is preserved unedited below, as project
history, per this project's standing practice of never deleting prior status entries —
only this new entry is added on top.

**What was run:** the real Turkish-FCE corpus was obtained and
`scripts/run_full_pipeline.py` was executed end-to-end against it (not a synthetic
fixture). Verified against three independent, mutually consistent artifacts on disk,
all timestamped 2026-07-21:

- `results/turkish_fce/baseline_comparison.csv` — per-category ERRANT
  Precision/Recall/F0.5 for every system that produced predictions.
- `logs/l1_gec.log` — full run log, including the BLEU/ChrF lines
  (`l1_gec.evaluation.bleu_chrf`) not written to any CSV.
- `experiments/finetune_t5_turkish_fce_20260715T191550Z/checkpoints/best/` — the
  actual fine-tuned T5 checkpoint (`model.safetensors`, ~242MB) used to produce the
  T5 predictions, trained 2026-07-15.

**Systems evaluated against the held-out test split (3,064 sentences):**

- **LanguageTool baseline** — predictions cached at
  `results/predictions/languagetool_baseline.json`. Overall: BLEU=76.54, ChrF=87.91
  (`logs/l1_gec.log`, `bleu_chrf.py:63`).
- **Fine-tuned T5-base** — predictions cached at
  `results/predictions/t5_base_finetuned.json`, produced from the checkpoint above.
  Overall: BLEU=66.19, ChrF=78.09 (same log source).

Both figures were independently reproduced three separate times across the 2026-07-20
and 2026-07-21 runs recorded in the log, with identical values each time.

**Skipped, as explicitly documented in `docs/report.md` Section 6:**

- GECToR baseline — `--run-gector` not passed to `run_full_pipeline.py`.
- Instruction-tuned LLM baseline — `--skip-llm` passed (hardware constraints).
- Commercial API baseline — `--run-api` not passed (avoids incurring cost).

**Results artifact:** `results/turkish_fce/baseline_comparison.csv`, generated
2026-07-21 22:58, rendered into `docs/report.md` Section 6 via
`render_comparison_table_markdown`. Every number in that section was cross-checked
against this CSV and the log file, row by row — no value was rounded, edited, or
otherwise altered in transcription.

**Reproducibility caches used:** `results/cache/train_val_test.pkl`,
`results/cache/gold_edits.pkl` — both let re-runs skip re-loading/re-annotating the
full corpus.

**Explicitly NOT done in this run**, per `docs/report.md` Section 6 and Section 7:
bootstrap significance testing (`bootstrap_significance.py` is implemented and unit-
tested per Step 6, but was not invoked on the real results) and the multilingual
robustness/control comparison against a non-Turkish L1 subset. These remain open,
not silently dropped — see the Discussion and Limitations sections of `docs/report.md`.

**Known gap identified during this review:** BLEU/ChrF values currently exist only as
log lines in `logs/l1_gec.log`, not in any structured output file. Recommended
follow-up (not yet done): extend `stage_evaluate` / `stage_generate_report_artifacts`
in `scripts/run_full_pipeline.py` to also write these to
`results/turkish_fce/fluency_scores.csv`, so future verification doesn't require
grepping a multi-megabyte log file.

---

**Current phase:** Step 8 — Full Pipeline Execution — **BLOCKED, not started.**

## Why Step 8 Is Blocked (explained plainly, per your rule 7)

Two separate blockers, checked explicitly rather than assumed:

1. **The real Turkish-FCE corpus has never been downloaded**, by either of us, at any
   point in this project. Every test throughout Steps 2–7 used hand-built synthetic
   fixtures specifically because the real corpus is license-restricted (see
   `data/README.md`) and cannot be redistributed. This blocks Step 8's objectives 1–5
   entirely, independent of any compute question — nothing can run without real data.
2. **This development sandbox has no compute/network access** — no `torch`,
   `transformers`, `spaCy`, `errant`, or `gector` installed, confirmed repeatedly
   throughout this project. Execution must happen on your machine, as it has since Step 4.

**What was prepared instead:** `scripts/run_full_pipeline.py`, a new orchestration script
chaining every already-verified component (Steps 2–7) into one runnable pipeline: load
real data → annotate gold → run baselines (each independently skippable/failable, per
ADR 0005) → fine-tune T5 → evaluate all systems → write the comparison CSV → render the
Results-section Markdown. It computes nothing itself — every number would come from
already-tested modules. **This script has never been run, by me or anyone** — it contains
new orchestration logic (stage sequencing, argument passing, error handling between
stages) that is unverified until executed against real data.

**To actually run Step 8:**
1. Download the real FCE corpus per `data/README.md` and confirm its structure with
   `python -m l1_gec.data.fce_loader <a_real_file.xml>`.
2. `python scripts/run_full_pipeline.py --data-path <your corpus path>` (add
   `--run-gector` and/or `--run-api` if you want those baselines included).
3. Paste back the full output — especially any traceback, since this is the first real
   end-to-end run of code that's only been tested in pieces.

**docs/report.md's Results section remains an honest placeholder.** No metric, table,
confidence interval, or discussion point has been added — nothing to add yet.

---


**Current phase:** Step 7 — Technical Report Draft — **structurally complete**. Step 6
confirmed on your machine (122 passed, 1 skipped). Step 8 not started, awaiting approval.

## Step 7 Summary

**Files created:**
- `docs/report.md` — full 9-section BEA-Workshop-format paper draft (Title, Abstract,
  Keywords, Introduction, Related Work, Methodology, Experimental Setup, Evaluation
  Metrics, Results [honest placeholder], Discussion [pre-registration-style
  interpretation plan], Limitations, Conclusion, Acknowledgements, References). Built
  incrementally, section by section, per your review process. Results section contains
  no fabricated numbers — explicitly states what will populate it and how.
- `docs/report/references.bib` — 4 BibTeX entries matching every citation used
  throughout the project (Alisoy 2025, Bryant et al. 2017, Omelianchuk et al. 2020,
  Yannakoudakis et al. 2011). Structurally validated (balanced braces, correct entry
  count).

**Files modified, and why:**
- `src/l1_gec/reporting/report_generator.py` — added `render_comparison_table_markdown`
  and `render_bootstrap_summary_markdown`, purely additive (no existing function
  signature changed). Both explicitly return an honest "no data yet" placeholder when
  given no real results, rather than fabricating example output — verified via 7 test
  scenarios, all passing.
- `src/l1_gec/reporting/__init__.py` — updated exports. **Note:** this file was
  discovered to be stale (it still said "not yet implemented" despite
  `plot_training_curves` having existed since Step 4) — fixed as part of this update
  since I was already touching the file; not a new bug introduced this session.
- `tests/test_report_generator.py` — 7 new test functions added (purely additive,
  existing tests untouched), covering both new functions including the "no data yet"
  and "empty file" edge cases explicitly.
- `README.md` — status badge, roadmap table, directory tree comment, status recap
  paragraph, and a new pointer to `docs/report.md`/`references.bib`.
- `CHANGELOG.md`, `IMPLEMENTATION_STATUS.md` — this update.

**No Step 1–6 code was modified** — no reproducible bug was found in any of it this
session, so nothing there was touched, per your standing instruction.

## Verification Performed (same process as every prior step)

- Syntax check across every `.py` file in the repository: pass.
- Full package import sweep (`l1_gec`, all six subpackages): pass, zero ML dependencies
  needed.
- `docs/report/references.bib`: balanced braces, exactly 4 entries confirmed.
- `render_comparison_table_markdown`: verified with (a) missing file → honest
  placeholder, no fabricated table; (b) header-only empty file → honest placeholder;
  (c) real CSV rows → correct Markdown table output. All 3 scenarios pass.
- `render_bootstrap_summary_markdown`: verified with (a) empty dict → honest placeholder;
  (b) single real `BootstrapResult` → correct output with exploratory label always
  present; (c) multiple comparisons → all rendered. All 3 scenarios pass.
- Zero bugs found this session (unlike Steps 2, 4, and the `errant_wrapper.py`/
  `pyproject.toml` investigations) — stated plainly, not implied as a trend, since this
  step's new code is simpler (pure string/CSV formatting) than those steps' integration
  points.

---


**Current phase:** Step 6 — Statistical Analysis & Error Breakdown — **complete and fully
verified** (pure Python + numpy, no ML dependencies needed for any of it).
**Step 5 status:** ✅ **Fully confirmed** on your real local machine — 106 passed, 1
skipped, after the `pyproject.toml` fix (declaring `en-core-web-sm` as a direct-URL
dependency so `uv sync` stops removing it). Frozen per your instruction; not revisited.

## Step 6 Summary

**Files created:**
- `src/l1_gec/evaluation/bootstrap_significance.py` — 1,000-iteration bootstrap
  resampling for 95% CIs on F0.5 differences between systems. `BootstrapResult` carries
  `is_exploratory=True` as a permanent field, not just documentation prose.
- `src/l1_gec/evaluation/error_breakdown.py` — cross-system comparison table builder,
  weakest-category finder (the direct empirical test of H1), and CSV writer.
- `tests/test_bootstrap_significance.py` (7 tests), `tests/test_error_breakdown.py`
  (9 tests) — all genuinely run in this sandbox, all pass on first attempt, zero bugs
  found.

**Files modified, and why:**
- `src/l1_gec/evaluation/__init__.py` — export the two new modules.
- `docs/results_analysis.md` — populated with the tooling description per the frozen
  spec's Step 6 deliverable, explicitly NOT populated with fabricated results, since no
  baseline system has been run against real data yet and the T5 pipeline has only had a
  synthetic smoke test.

**No existing passing code was touched** — `errant_wrapper.py`, `fce_loader.py`,
`finetune_encoder_decoder.py`, the `run_*.py` baseline runners, and all their tests are
untouched, per your explicit instruction to freeze Step 5.

**External dependencies added:** none — numpy and pandas were already declared.

---


**Current phase:** Step 5 — ✅ **CONFIRMED COMPLETE AND FROZEN.** Verified on your real
local machine: `uv sync` completes cleanly, `en_core_web_sm` persists across syncs,
`spacy validate` reports `en_core_web_sm 3.8.0 ✔`, ERRANT wrapper tests: 14 passed, full
suite: **106 passed, 1 skipped**, no runtime errors. Per your instruction, Step 5 will not
be revisited or refactored unless a real reproducible bug appears.

**Root cause chain, for the record (all confirmed, not guessed, in the end):**
1. `errant.load(lang)` without `nlp=` caused ERRANT to internally call `spacy.load("en")` —
   invalid under spaCy 3.x, which removed shortcut model names. Fixed by loading
   `en_core_web_sm` explicitly and passing it via `nlp=`.
2. `uv sync` performs exact syncing by default and removes any package not declared in
   `pyproject.toml` — `en_core_web_sm` had only ever been installed out-of-band via
   `spacy download`, so it was invisible to uv and removed on every sync. Fixed by
   declaring it as a direct-URL dependency (spaCy's own documented mechanism).
3. One process bug on my end, twice: I explained fixes without actually packaging and
   delivering the changed files. Both times you caught it by testing against what you
   actually had, not what I claimed to have given you.

---


**Current phase:** v0.5.3 — `load_annotator()` no longer masks any exception; full
diagnostic instrumentation added per your explicit request. Step 6 still **not started**.

## This Session: No More Masking — Real Exceptions Now Fully Surfaced

**Your report:** after the v0.5.2 fix, `spacy.load("en_core_web_sm")` itself started
failing inside the wrapper — despite `spacy validate` confirming the model installed, and
99/106 other tests passing. You correctly refused a second speculative fix and asked for
the actual exception, not another guess.

**What changed in `load_annotator()` (only this function + its two helpers, nothing else):**
1. Added `_spacy_diagnostics_report()` — gathers Python executable, Python version, full
   `sys.path`, spaCy version/location, `import en_core_web_sm` status, and a direct
   `spacy.load()` probe, all defensively wrapped so one failing check doesn't block the
   others from reporting.
2. `spacy.load()` failures are now caught as bare `Exception` (not narrowed to `OSError`,
   which was itself part of the earlier wrong assumption), logged via `logger.exception`
   with the **exact type and message**, then a fallback (`import en_core_web_sm;
   en_core_web_sm.load()` — spaCy's own documented alternative loading path) is attempted.
3. If the fallback succeeds, that's itself diagnostic: it proves the model is fine and
   isolates the problem to `spacy.load()`'s name-resolution specifically — logged as a
   warning with the original exception's exact details, and the run proceeds.
4. If **both** fail, the raised `RuntimeError` embeds both exceptions' real type/message
   plus the full diagnostic report — this is fact-reporting, not a guessed explanation.
5. **This session's addition:** the `errant.load()` call itself no longer wraps failures in
   a new `RuntimeError` at all — it now does a bare `raise` after logging, so if it fails,
   you see its exact, unaltered exception. This closes the last place that still
   constructed a new exception message instead of exposing the original.

**Verification performed:** real spaCy/ERRANT still aren't installed in this sandbox, so I
mocked `spacy`/`errant` at the `sys.modules` level and tested three real scenarios with
actual assertions: (A) normal success still works and passes `nlp=` correctly; (B)
`spacy.load()` fails but the fallback succeeds — that nlp is used, original exception
logged; (C) **both** mechanisms fail — confirmed the raised message contains the literal,
unaltered exception type and text (tested with a deliberately distinctive fake error,
`ValueError: ...XYZ123`, to prove nothing was substituted or guessed). All three passed.
This proves the *logic* is sound; it does not replace running it for real — **please
re-run `pytest` and paste back whatever the diagnostic dump now shows**, since that's the
actual next step in root-causing your specific environment's failure.

**Only `src/l1_gec/annotation/errant_wrapper.py` was modified**, as instructed.

---


**Current phase:** v0.5.2 — Real root-cause bug fixed in `errant_wrapper.py` (found by you
during local testing). Step 6 still **not started**, waiting for approval.

## This Session: Root-Cause Bug Fixed in `load_annotator()`

**Your report:** spaCy model confirmed installed (`en_core_web_sm 3.8.0 ✔` via
`spacy validate`), yet `errant.load('en')` raised a `RuntimeError` claiming the model
wasn't downloaded. You correctly identified this as a real bug, not a missing install, and
asked for the actual root cause rather than a reinstall suggestion.

**Root cause, confirmed via ERRANT's own documentation:** `errant.load(lang, nlp=None)`
resolves `nlp` itself when not given one, by internally calling `spacy.load(lang)` —
i.e., `spacy.load("en")`, not `spacy.load("en_core_web_sm")`. spaCy 3.x removed the old
shortcut model names that spaCy 2.x supported; `"en"` alone is no longer a valid installed
package name. So `errant.load("en")` raised a genuine `OSError [E050]` ("Can't find model
'en'") **even with `en_core_web_sm` correctly installed**, because it was never asking for
that model — it was asking for one literally named `"en"`. The previous version of
`load_annotator()` caught that `OSError` and reported "model not downloaded," which was a
plausible-sounding but factually wrong diagnosis for this specific, common failure mode.

**Fix (in `src/l1_gec/annotation/errant_wrapper.py` only, as instructed):**
- `load_annotator()` now explicitly calls `spacy.load("en_core_web_sm")` itself and passes
  the result into `errant.load(lang, nlp=nlp)` — the pattern ERRANT's own README
  documents as the recommended usage, rather than relying on ERRANT's internal (and, for
  spaCy 3.x, incorrect) resolution of the bare language code.
- The `spacy.load()` call and the `errant.load()` call are now in **separate** `try` blocks
  with **distinct** error messages, so a genuine missing-model error (at the `spacy.load`
  step) is never conflated with a different failure inside `errant.load()` itself.
- Every exception is re-raised with `raise ... from exc`, preserving the original
  traceback and `__cause__` in both cases — nothing is swallowed.
- Module docstring's "API assumptions" section corrected to state the real, verified
  behavior instead of the earlier (wrong) assumption.

**Verification performed:** the real ERRANT/spaCy path still can't be executed in this
sandbox (not installed here), but the fix's *logic* was verified precisely via mocking —
injecting fake `spacy`/`errant` modules into `sys.modules` and confirming, with real
assertions: (1) `spacy.load` is called with `"en_core_web_sm"`, never the bare `"en"`;
(2) `errant.load` is called with `nlp=` explicitly passed; (3) a genuine `spacy.load`
failure produces a message correctly blaming `spacy.load`, with the original `OSError`
preserved as `__cause__`; (4) an unrelated failure inside `errant.load()` itself is
correctly distinguished from the missing-model case, with its original exception also
preserved. All three scenarios passed. This is real logic verification, not a substitute
for running it against your actual installed packages — **please re-run
`scripts/verify_errant_wrapper.py` and the full `pytest` suite to confirm.**

**Only one file changed:** `src/l1_gec/annotation/errant_wrapper.py` (the `load_annotator`
function body and docstring, plus the module-level docstring's API-assumptions section).
No other files touched, per your instruction.

---


**Current phase:** v0.5.1 — Verification & dependency fixes applied to Step 5's output.
Step 6 (bootstrap significance testing, error breakdown) has **not started** — waiting for
your approval per your explicit instruction.

## This Session: Two Bugs Fixed (found by you, during real local testing)

1. **`verify_baselines.py` downloaded Qwen2.5-1.5B-Instruct (~3GB) during verification.**
   Fixed: the LLM smoke test now uses `unittest.mock` to patch
   `transformers.AutoTokenizer.from_pretrained` and
   `transformers.AutoModelForCausalLM.from_pretrained`, exercising
   `run_instruct_llm_inference`'s real control flow with zero downloads and zero real
   inference. **I could not execute this fix myself** — no torch in this sandbox, and the
   target function does an unconditional `import torch` internally, so even the mocked
   version can't run here. Reviewed carefully, not proven — please re-run
   `scripts/verify_baselines.py` to confirm.
2. **`pytest`/`pytest-cov`/`coverage` disappeared after `uv sync`.** Root cause confirmed
   via research (not guessed): `uv sync` auto-installs the PEP 735 `[dependency-groups]`
   `dev` group, but does **not** install `[project.optional-dependencies]` extras without
   `--extra dev`. Dev tools were only in the latter. Fixed by adding a proper
   `[dependency-groups]` table to `pyproject.toml`, with `coverage` listed explicitly
   rather than assumed via pytest-cov's transitive dependency. **This fix could not be
   tested with real `uv` either** (not installed in this sandbox) — verified only that the
   resulting `pyproject.toml` is valid TOML and contains the expected keys. Please confirm
   with `uv sync && uv run pytest --version && uv run coverage --version`.

## Regression Check (this session)

Every previously-verified dependency-free component was re-run after both fixes:
`LearnerRecord` schema, `split_records`, `FCECorpusLoader` (synthetic fixtures),
`errant_wrapper`'s category-mapping logic, `experiment_utils.set_seed`,
`errant_metrics.compute_prf_from_edit_sets`, `run_instruct_llm.build_prompt`/
`extract_correction`, `run_api_baseline`'s safety gates, and
`report_generator.plot_training_curves`. **Zero regressions** — all still pass exactly as
in v0.5.0-rc.

## No Architecture or Research Logic Changed

Per your instruction: no ADRs were touched, no research design was modified, no completed
model/data/annotation/evaluation logic was altered. Only `scripts/verify_baselines.py`
(verification tooling), `pyproject.toml` (dependency declaration), `Makefile` (added a
`setup-uv` convenience target), and documentation were changed.

---


**Architecture:** Frozen v2.1 (`docs/RESEARCH_SPEC.md`) — no redesign this phase.
**Step 5 note:** Baseline Evaluation (GECToR, instruction-tuned LLM, API) — code complete, partially verified (see table below).
**Step 4 status:** ✅ **Verified on a real local machine** (Python 3.13.14, torch 2.12.1+cpu,
transformers 5.13.0, spaCy 3.8.14, ERRANT 3.0.2, datasets 5.0.0, mlflow 3.14.0).
`scripts/verify_training_pipeline.py` passed end-to-end: dependency imports, dataset
splitting, L1 profile loading, tokenizer/model loading, training loop, evaluation, and
loss curve generation all confirmed working. Step 4 is closed out.
**Sequencing note:** Step 5 as directed covers baseline evaluation (originally "Step 4 /
Week 3" in `docs/RESEARCH_SPEC.md`, Section 13, deferred when fine-tuning was implemented
first as directed). This is an implementation-order change, not an architecture change.

## Completed

| File | Status | Verified how |
|---|---|---|
| `README.md`, `LICENSE`, `pyproject.toml`, `requirements.txt`, `.gitignore`, `Dockerfile`, `Makefile`, `.github/workflows/ci.yml` | Done (Step 1) | Manually reviewed; YAML/Docker syntax valid |
| `docs/adr/0001`–`0005` | Done (Step 1) | N/A (documentation) |
| `configs/logging.yaml`, `configs/l1_profiles/*.yaml`, `configs/experiment_configs/*.yaml` | Done (Step 1) | All parse as valid YAML |
| `src/l1_gec/logging_config.py` | Done (Step 1) | Ran end-to-end |
| `src/l1_gec/data/schema.py` (`LearnerRecord`) | Done (Step 1) | 7 unit tests, all pass |
| `src/l1_gec/data/base_loader.py` | Done (Step 1) | Abstract-class enforcement verified |
| `src/l1_gec/data/preprocessing.py` | Done (Step 2) | 9 unit tests, all pass |
| `src/l1_gec/data/fce_loader.py` | Done (Step 2) | 12 unit tests against synthetic fixtures, all pass. 1 bug found and fixed. |
| `src/l1_gec/annotation/errant_wrapper.py` | Real bug fixed this session, **execution still awaiting your confirmation** | Root cause found and fixed: `load_annotator()` was calling `errant.load(lang)` without `nlp=`, causing ERRANT to internally try `spacy.load("en")` (invalid under spaCy 3.x) instead of `spacy.load("en_core_web_sm")`. Fix verified via mocking (3 scenarios: correct model name used, `nlp=` passed explicitly, error messages correctly attributed) — **the real spaCy/ERRANT path itself still needs your re-run of `scripts/verify_errant_wrapper.py`** to confirm against your actual environment. |
| `src/l1_gec/data/splitting.py` | Done, fully verified | 9 scenarios, sandbox + confirmed working in your real training run |
| `src/l1_gec/models/experiment_utils.py` | Done, fully verified | Sandbox-verified; confirmed working in your real training run |
| `src/l1_gec/reporting/report_generator.py` | Done, fully verified | Sandbox-verified with synthetic data; confirmed working (real loss curve generated) in your real training run |
| `src/l1_gec/models/finetune_encoder_decoder.py` | **✅ Fully verified** | **Ran successfully end-to-end on your local machine via `scripts/verify_training_pipeline.py`** — training loop, evaluation, checkpointing, and loss-curve generation all confirmed |
| `src/l1_gec/evaluation/errant_metrics.py` (`compute_prf_from_edit_sets`, `compute_prf_per_category`) | **Done, fully verified** | Pure Python — 12 scenarios run manually in sandbox, all pass, including zero-division safety and match_type behavior |
| `src/l1_gec/evaluation/bleu_chrf.py` | Code complete, unverified | Requires `sacrebleu`, not installed in sandbox; thin wrapper around documented API |
| `src/l1_gec/models/run_gector.py` | Code complete, unverified | Written against the **confirmed real API** of `gotutiyan/gector` (verified via its own README, not guessed) — but never executed; requires git-installed package + manual vocab file download |
| `src/l1_gec/models/run_instruct_llm.py` | `build_prompt`/`extract_correction` **fully verified**; model-calling code unverified | Prompt construction and correction-extraction logic run manually in sandbox, 7 scenarios, all pass. `run_instruct_llm_inference` requires torch/transformers. |
| `src/l1_gec/models/run_api_baseline.py` | Safety-gating logic **fully verified**; actual API call unverified | `build_api_prompt`, `get_api_key`, and the disabled/missing-key guards all run manually in sandbox — confirmed they block network calls before any cost is incurred |
| `scripts/verify_baselines.py` | Complete | Syntax-checked; runs all three baselines on synthetic sentences, isolated so one failure doesn't block checking the others — **awaiting your run** |

## Bugs Found and Fixed During Step 5 Implementation (prior session)

None — every dependency-free component in Step 5 passed manual verification on the first attempt (12 ERRANT-metrics scenarios, 7 LLM-prompt scenarios, 4 API-safety scenarios). This is a different outcome from Steps 2 and 4, where bugs were found; stated plainly rather than implying Step 5's code is inherently more reliable — it simply hasn't been tested against the actual GECToR/LLM/API dependencies yet, which is where Step 2 and 4's bugs were found. (See the top of this document for the 2 bugs found in *this* session, during your real local testing.)

## Remaining in Step 5 (blocked on you)

1. **New, from this session's fixes:** confirm `uv sync && uv run pytest --version && uv run coverage --version` all work now.
2. **New, from this session's fixes:** re-run `python scripts/verify_baselines.py` — should now complete the LLM check in seconds with no download, and print "OK (mocked)".
3. Run `python scripts/verify_baselines.py` in your local environment (the one that already has torch/transformers/spaCy/ERRANT working).
4. For GECToR specifically: `pip install git+https://github.com/gotutiyan/gector` and download `data/verb-form-vocab.txt` first (see `run_gector.py`'s module docstring for the exact command).
5. The API baseline is skipped by default (`--run-api` to enable) since it costs real money — only run it once you're ready to spend on it.
6. Paste the output back, especially any traceback.
7. Separately, still recommend an explicit run of `scripts/verify_errant_wrapper.py` — this is a genuinely separate check from Step 4, not something Step 4's success already covers (see the correction in the table above).

## Not Started

Step 6 (bootstrap significance testing, cross-system error breakdown), Step 7 (technical report), Step 8 (portfolio integration).
