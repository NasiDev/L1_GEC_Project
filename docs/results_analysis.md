# Results Analysis

**Status: real evaluation executed 2026-07-21.** LanguageTool and fine-tuned T5-base
were evaluated against ERRANT-annotated gold edits on the held-out Turkish-FCE test
split (3,064 sentences). All numbers below are read directly from
`results/turkish_fce/baseline_comparison.csv` and the BLEU/ChrF lines in
`logs/l1_gec.log`; none are estimated or projected. Bootstrap significance testing has
**not yet been executed** — see "What Has Not Yet Been Done" below.

## Overall Comparison: LanguageTool vs. Fine-tuned T5

| System | BLEU | ChrF |
|---|---|---|
| LanguageTool | 76.54 | 87.91 |
| Fine-tuned T5 | 66.19 | 78.09 |

LanguageTool scores higher on both fluency metrics. Aggregated across all six ERRANT
categories, fine-tuned T5 has the higher F0.5 in five of six (article omission,
preposition substitution, punctuation, word-order transfer, other); LanguageTool has
the higher F0.5 only in spelling. This split — LanguageTool ahead on whole-sentence
surface similarity, T5 ahead on edit-level correction quality in most categories — is
discussed below.

## Category-Level ERRANT Comparison

| Category | System | Precision | Recall | F0.5 | TP | FP | FN | Gold edits |
|---|---|---|---|---|---|---|---|---|
| Article omission | LanguageTool | 0.466 | 0.033 | 0.128 | 27 | 31 | 794 | 821 |
| Article omission | T5 | 0.476 | 0.073 | 0.226 | 60 | 66 | 761 | 821 |
| Preposition substitution | LanguageTool | 0.537 | 0.028 | 0.114 | 22 | 19 | 778 | 800 |
| Preposition substitution | T5 | 0.487 | 0.096 | 0.269 | 77 | 81 | 723 | 800 |
| Spelling | LanguageTool | 0.552 | 0.574 | 0.556 | 365 | 296 | 271 | 636 |
| Spelling | T5 | 0.684 | 0.208 | 0.469 | 132 | 61 | 504 | 636 |
| Punctuation | LanguageTool | 0.074 | 0.074 | 0.074 | 4 | 50 | 50 | 54 |
| Punctuation | T5 | 0.214 | 0.056 | 0.136 | 3 | 11 | 51 | 54 |
| Word-order transfer | LanguageTool | 0.667 | 0.021 | 0.093 | 2 | 1 | 94 | 96 |
| Word-order transfer | T5 | 0.833 | 0.052 | 0.208 | 5 | 1 | 91 | 96 |
| Other | LanguageTool | 0.216 | 0.068 | 0.150 | 363 | 1316 | 4996 | 5359 |
| Other | T5 | 0.246 | 0.083 | 0.177 | 447 | 1373 | 4912 | 5359 |

*(Gold-edit totals are TP+FN, computed here for reference — LanguageTool and T5 are
scored against the identical gold set per category, and the totals agree between the
two rows in every category, which is a useful internal consistency check on the
evaluation itself.)*

### Article omission (821 gold edits)
T5 roughly doubles LanguageTool's recall (0.073 vs. 0.033) and true positives (60 vs.
27), at essentially the same precision (0.476 vs. 0.466). F0.5 rises from 0.128 to
0.226. Both systems still miss the large majority of gold article edits (761–794 false
negatives out of 821), so this remains a weak category overall — T5 is meaningfully
better, not good in absolute terms.

### Preposition substitution (800 gold edits)
T5's recall more than triples LanguageTool's (0.096 vs. 0.028; 77 vs. 22 true
positives), while precision drops only slightly (0.487 vs. 0.537). Because F0.5
weights precision more than recall but recall more than doubles here, F0.5 still more
than doubles (0.114 → 0.269) — T5's recall gain outweighs its small precision cost.

### Spelling (636 gold edits)
The one category where LanguageTool is clearly stronger: recall of 0.574 vs. T5's
0.208 (365 vs. 132 true positives), and F0.5 of 0.556 vs. 0.469 despite T5's higher
precision (0.684 vs. 0.552). This is consistent with what LanguageTool is — a
rule-based/dictionary-driven checker for which spelling correction is a core,
well-covered case — versus T5, a generative model fine-tuned on a comparatively small
corpus, which recovers fewer of the gold spelling edits even when its own edits are
more often correct.

### Punctuation (54 gold edits — the smallest category)
T5 makes far fewer false-positive edits than LanguageTool (11 vs. 50), giving it much
higher precision (0.214 vs. 0.074) even though it also has slightly lower recall (3
vs. 4 true positives). F0.5 nearly doubles for T5 (0.074 → 0.136) because F0.5 weights
precision heavily and T5's restraint on this category is rewarded. With only 54 gold
edits total, single-digit differences in true positives move the metrics substantially
— read this category's numbers as indicative, not as strong evidence on their own.

### Word-order transfer (96 gold edits — the second-smallest category)
Both systems catch very few of the 96 gold word-order edits (2 for LanguageTool, 5 for
T5), but T5's small absolute gain (+3 true positives) more than doubles both recall
(0.021 → 0.052) and F0.5 (0.093 → 0.208), while also having higher precision (0.833
vs. 0.667). As with punctuation, the small sample size means these figures should be
read cautiously.

### Other (5,359 gold edits — the largest category by far)
T5 is modestly ahead on all three metrics — precision (0.246 vs. 0.216), recall
(0.083 vs. 0.068), and F0.5 (0.177 vs. 0.150) — with substantially more true positives
(447 vs. 363). Both systems miss the large majority of this category's 5,359 gold
edits (4,912–4,996 false negatives), by far the largest source of missed corrections
for either system. Because "other" is explicitly not one of the three L1-transfer
categories or the two controls, this is evidence of a shared general weakness rather
than something specific to Turkish L1 transfer.

## Where T5 Improves Recall

T5 has higher recall than LanguageTool in five of six categories: article omission
(0.073 vs. 0.033), preposition substitution (0.096 vs. 0.028), word-order transfer
(0.052 vs. 0.021), and other (0.083 vs. 0.068). The clearest gains are in article
omission and preposition substitution, the two error types most directly tied to
Turkish's lack of an article system and its case-marking-instead-of-prepositions
structure (Section 1, `docs/RESEARCH_SPEC.md`).

## Where LanguageTool Remains Stronger

LanguageTool has higher recall and higher F0.5 in exactly one category: spelling
(0.556 vs. 0.469). It also has higher recall (though lower precision and lower F0.5)
in punctuation. Both are categories well-suited to rule-based/dictionary matching
rather than generative correction, which plausibly explains why the rule-based system
holds its ground there specifically.

## Why BLEU/ChrF Favors LanguageTool

BLEU and ChrF measure surface (n-gram / character) overlap between the system's output
and the gold reference sentence — they reward outputs that stay close to the reference
text as a whole, not just outputs that make the "right" edits. LanguageTool is a
conservative, rule-based corrector: it only edits where it has high confidence, leaving
most of each sentence — including the parts that already match the reference — visibly
unchanged. T5, as a generative sequence-to-sequence model, can rewrite more of the
sentence than strictly necessary to fix a given error, which lowers n-gram/character
overlap with the reference even when the correction itself is reasonable. This is why a
system can trail on BLEU/ChrF while leading on ERRANT F0.5 in most categories: the two
metric families measure different things (whole-sentence surface similarity to the
reference vs. precise recovery of the specific edit operations ERRANT scores against
gold).

## Why F0.5 Favors T5 for Transfer-Sensitive Categories

In article omission, preposition substitution, and word-order transfer — the three
categories most directly tied to Turkish L1-transfer effects (Section 3.2,
`docs/report.md`) — T5's F0.5 lead comes primarily from a large recall gain at little
or no precision cost (article omission, preposition substitution) or from a precision
gain alongside a small recall gain (word-order transfer). LanguageTool, being
rule-based, appears to have limited rule coverage for the specific edit types these
categories require (missing articles, incorrect/missing prepositions, word-order
corrections), whereas T5's fine-tuning on the Turkish-FCE training split gives it more
exposure to exactly these transfer-characteristic error patterns.

## What Has Not Yet Been Done

- **Bootstrap significance testing has not yet been executed.** No confidence
  intervals or p-values have been computed for any of the differences described above.
  `l1_gec.evaluation.bootstrap_significance.bootstrap_f0_5_difference` is implemented
  and unit-tested (Step 6) but has not been run against these real results. Every
  comparison above should be read as a descriptive difference in the observed numbers,
  not as a statistically confirmed effect.
- **No confidence intervals are reported anywhere in this document.** None have been
  computed.
- **The robustness/control comparison against a matched non-Turkish L1 subset has not
  been performed.** No additional experiments beyond the LanguageTool-vs-T5 comparison
  above have been run.
- **A formal H1/H2/H3 verdict (`docs/RESEARCH_SPEC.md`, Section 2) has not been
  written.** The category-level pattern above — T5 ahead on the three transfer-specific
  categories and lagging only on spelling — is directionally consistent with what H1
  and H2 would predict, but confirming that requires the bootstrap analysis above,
  which has not been run. Stating a hypothesis verdict without it would overstate what
  these descriptive numbers support.

---

## Original Step 6 Tooling Description (preserved for reference)

The section below was written when Step 6's analysis tooling was complete but no
baseline had yet been run against real data. It is preserved here unedited as project
history; the sections above supersede it now that real results exist.

**Status: tooling complete (Step 6); no real results yet.** No baseline system
(GECToR/instruct-LLM/API) has been executed against real data, and the T5 fine-tuning
pipeline has only been run as a smoke test (t5-small, synthetic data) — not on the real
Turkish-FCE corpus. This document describes the analysis tooling now available and
exactly what it will produce once real experiments are run; it does not contain
fabricated numbers.

### Tooling Available

- **`l1_gec.evaluation.bootstrap_significance.bootstrap_f0_5_difference`** — given two
  systems' per-sentence edits and gold edits, returns a `BootstrapResult` with the
  observed F0.5 difference and a 1,000-iteration-resampled 95% CI. Every `BootstrapResult`
  carries `is_exploratory=True` as a permanent, non-optional field — not just a caveat in
  prose — given this project's small test-set size (~11 held-out documents; see
  `docs/RESEARCH_SPEC.md`, Section 3).
- **`l1_gec.evaluation.error_breakdown.build_comparison_table`** — flattens multiple
  systems' per-category `PRFScore` results into row-oriented records for reporting.
- **`l1_gec.evaluation.error_breakdown.find_weakest_category_per_system`** — identifies
  each system's weakest-performing error category, which is the direct empirical
  question behind H1 (do generic systems specifically underperform on Turkish
  L1-transfer categories — article, preposition, word order — versus generic categories
  like spelling/punctuation?).
- **`l1_gec.evaluation.error_breakdown.write_comparison_table_csv`** — writes the
  flattened table to CSV for inclusion in the technical report (Step 7).

All of the above are pure Python + numpy, with zero ML dependencies, and were fully
unit-tested and verified during development (13 test functions across
`tests/test_bootstrap_significance.py` and `tests/test_error_breakdown.py`).

### What Will Populate This Document Once Real Experiments Run

- The full baseline comparison table (Precision/Recall/F0.5/BLEU/ChrF, overall and per
  ERRANT error category) for all four system conditions, read from
  `results/turkish_fce/baseline_comparison.csv`.
- Bootstrap 95% CIs on F0.5 differences between the fine-tuned model and each baseline,
  reported with the exploratory caveat intact, not stripped out for a cleaner-looking
  table.
- The robustness/control comparison against a matched non-Turkish L1 subset.
- An honest assessment of which of H1/H2/H3 (`docs/RESEARCH_SPEC.md`, Section 2) are
  supported, partially supported, or not supported — written only once real numbers
  exist, following the same standard applied throughout this project.
