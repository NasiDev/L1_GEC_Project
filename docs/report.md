# Quantifying L1-Transfer Error Patterns in Turkish-English Interlanguage: A Multi-Architecture Evaluation and Targeted Adaptation Study

**Status: DRAFT — Section 1 of N, under review.** Only Title, Abstract, Keywords, and
Introduction are finalized below. Methodology, Experimental Setup, Results, Limitations,
Conclusion, and References are paused pending sign-off on this section, per the current
review process — not deleted, and will be reintroduced incrementally.

**Author:** Nastaran Dadashrostami Sales
**Target venue:** BEA (Building Educational Applications) Workshop, co-located with ACL.

---

## Abstract

Grammatical Error Correction (GEC) systems — commercial tools and general-purpose large
language models alike — are trained on error distributions dominated by a narrow set of
first-language (L1) backgrounds, and do not explicitly model L1-transfer effects. Alisoy
(2025) showed that a model fine-tuned on L1-specific data outperforms generic tools for
Azerbaijani EFL learners; no comparable study exists for Turkish, despite its long-standing
presence in learner corpora. We present a systematic, ERRANT-category-level evaluation of
four categories of GEC approach — a fine-tuned transformer encoder-decoder, a GEC-specific
edit-tagging model, an instruction-tuned large language model under zero- and few-shot
prompting, and a commercial baseline — against gold-standard error annotations for
Turkish-L1 English learners. We measure whether targeted, low-resource fine-tuning closes
the performance gap that generic systems exhibit on error categories characteristic of
Turkish L1 transfer. *[Results pending real experiment execution — see project status.]*

**Keywords:** grammatical error correction; L1 transfer; learner corpora; Turkish EFL;
low-resource NLP; error annotation; ERRANT

## 1. Introduction

Off-the-shelf grammatical error correction (GEC) systems optimize for aggregate
performance across the first-language (L1) groups most represented in their training
data — predominantly speakers of Chinese, Japanese, and Spanish. This creates a
measurable accuracy gap for learners from underrepresented L1 backgrounds, whose error
patterns are shaped by specific typological features of their native language rather than
by English grammar in the abstract. Turkish is a clear case: it has no article system, it
marks grammatical roles through case-marking suffixes rather than prepositions, and it
follows subject-object-verb word order, in contrast to English's subject-verb-object
structure. Each of these differences predicts a distinct, recurring category of transfer
error.

Alisoy (2025) quantified an analogous gap for Azerbaijani EFL learners and showed that a
small, L1-specific fine-tuning intervention measurably improves correction quality
precisely on the error categories that generic systems miss. Turkish — a related but
distinct Turkic language, present in general learner corpora such as the FCE Public
Corpus and TOEFL11 for over a decade — has no equivalent, dedicated study, despite this
long-standing data availability.

This paper addresses two questions. First, do current-generation GEC systems, evaluated
across several architecturally distinct approaches, systematically underperform on
Turkish L1-transfer-characteristic error categories relative to generic categories such as
spelling and punctuation? Second, can small-scale, targeted fine-tuning meaningfully close
that gap, despite a substantial data-scale disadvantage relative to the general-purpose
baselines it is compared against?

**Contributions.** (1) The first systematic, ERRANT-category-level evaluation of modern
GEC architectures — a fine-tuned encoder-decoder, a GEC-specific tagger, an
instruction-tuned LLM, and a commercial baseline — specifically on Turkish-L1 English
learner data. (2) Empirical evidence, reported with explicit statistical caveats given the
available data scale, on whether targeted fine-tuning closes L1-transfer-specific
performance gaps. (3) A reusable, tested, openly documented evaluation framework
architected for extension to further underrepresented L1 populations.

## 2. Related Work

**L1-aware grammatical error correction.** Alisoy (2025) is the most directly relevant
prior work: a bespoke GEC model fine-tuned on 3,000 annotated Azerbaijani-learner
sentence pairs, shown to outperform Grammarly and GPT-3.5 on error categories specific to
Azerbaijani L1 transfer. That dataset has not been made publicly available, and — to our
knowledge — no equivalent, dedicated study exists for Turkish, a related but typologically
distinct Turkic language.

**GEC evaluation methodology.** ERRANT (Bryant, Felice & Briscoe, 2017) automatically
extracts and categorizes the edit operations between a source sentence and its correction,
and is the field-standard scoring toolkit for GEC research, including the BEA-2019 shared
task. We use ERRANT for both error annotation and system scoring throughout this work
(Section 3.2).

**Learner corpora.** The FCE Public Corpus (Yannakoudakis, Briscoe & Medlock, 2011)
provides gold-annotated English examination scripts spanning sixteen L1 backgrounds,
including Turkish, and serves as our data source (Section 3.1). Its continued use as a
GEC benchmark over more than a decade makes results on it directly comparable to prior
published work, even though no prior work has isolated its Turkish-L1 subset for a
dedicated L1-transfer study.

**GEC system architectures.** GECToR (Omelianchuk et al., 2020) reformulates GEC as a
sequence-tagging problem rather than sequence-to-sequence generation, trading generative
flexibility for inference speed and interpretability of individual edits. We include a
pretrained GECToR checkpoint as one of our evaluated baseline architectures (Section 3.3),
alongside an instruction-tuned large language model and a commercial system, to compare
across architecturally distinct approaches to the same underlying task rather than across
variations of a single approach.

## 3. Methodology

### 3.1 Data

We use the Turkish-L1 subset of the FCE Public Corpus (approximately 75 documents),
sentence-segmented and paired with gold-standard corrections derived from the corpus's
inline error annotations. Full provenance and access instructions are documented in the
project repository (`data/README.md`) rather than reproduced here, since the corpus is
distributed under a research-use license and is not redistributed with this work. The
data is split 70/15/15 into training, validation, and test sets, stratified by CEFR
proficiency level where that metadata is available, using a fixed random seed to ensure
the split is exactly reproducible.

### 3.2 Error Taxonomy

Edits between each learner sentence and its gold correction are automatically extracted
and categorized using ERRANT. Categories are then mapped onto three that are
characteristic of Turkish L1 transfer — article omission, preposition substitution, and
word-order transfer — motivated directly by the typological differences described in
Section 1, plus two control categories not associated with L1 transfer — spelling and
punctuation — included so that a system's performance on transfer-relevant categories can
be assessed relative to its general performance, rather than in isolation.

### 3.3 Model Stack

We compare four system conditions, only one of which is fine-tuned on our data; the
rationale for this asymmetry is discussed in Section 6 (Limitations).

| Condition | Model | Trained on our data? |
|---|---|---|
| Fine-tuned encoder-decoder | T5-base | Yes — the only trained model in this study |
| GEC-specific tagger | GECToR (pretrained checkpoint) | No — inference only |
| Instruction-tuned LLM | Qwen2.5-1.5B-Instruct / Gemma-2-2B-it | No — zero/few-shot only |
| Commercial baseline | GPT-4o-mini (optional) | No — inference only |

### 3.4 Training Procedure

T5-base is fine-tuned on the training split using a text-to-text formulation
(`"grammar: {source}" → "{target}"`), with early stopping on validation loss and mixed
precision where GPU hardware permits. Every hyperparameter is defined in a versioned
configuration file rather than hardcoded, so that any reported result can be traced back
to the exact settings that produced it (see the project repository's
`docs/adr/0004-config-driven-experiments.md` for the rationale).

## 4. Experimental Setup

All experiments are implemented in a single open-source repository (`l1-gec`) with a
frozen, versioned architecture (see the repository's `docs/RESEARCH_SPEC.md` and
`docs/adr/` for the design rationale behind each engineering decision). Software
environment: Python 3.13, PyTorch 2.12, Hugging Face `transformers` 5.13, spaCy 3.8.14,
and ERRANT 3.0.2 — confirmed working end-to-end on real hardware after resolving two
environment-specific issues encountered during development (an `errant.load()` API-usage
bug and a package-manager dependency-declaration gap; both are documented in the
repository's `IMPLEMENTATION_STATUS.md` for transparency).

**Reproducibility measures.** Every experiment reads its hyperparameters from a versioned
YAML configuration file rather than from hardcoded values in code, and each run saves an
exact snapshot of the configuration that produced it alongside its results. Random seeds
are fixed for data splitting, model initialization, and training. A single Dockerfile
pins the full software environment for anyone reproducing this work.

**Fine-tuning configuration.** T5-base is trained with a learning rate of 3×10⁻⁴, an
effective batch size of 16 (achieved via gradient accumulation), for up to 5 epochs with
early stopping (patience of 2 epochs) on validation loss, and mixed-precision training
enabled automatically when a CUDA-capable GPU is available.

**Baseline inference configuration.** GECToR is run with its default 5 iterative
correction rounds. The instruction-tuned LLM is evaluated under both zero-shot and
3-example few-shot prompting, with few-shot examples drawn exclusively from the training
split to avoid any leakage from the evaluation data. The commercial baseline, where used,
is queried at temperature 0 for maximally deterministic output and is treated as an
optional condition given its monetary cost per query.

## 5. Evaluation Metrics

**Primary metric.** Precision, Recall, and F₀.₅ are computed via ERRANT's standard
edit-matching methodology: edits are extracted independently between (source, system
output) and (source, gold reference), and scored by exact-match comparison between the
two edit sets. F₀.₅, which weights precision more heavily than recall, is the
field-standard metric for GEC and is used here rather than F₁ for direct comparability
with prior work, including Alisoy (2025) and the BEA-2019 shared task.

**Per-category breakdown.** Scores are computed both overall and separately for each
error category defined in Section 3.2, which is what allows this study to distinguish a
system that fails generally from one that fails specifically on Turkish
L1-transfer-characteristic categories — the central empirical question motivating this
work.

**Secondary metric.** BLEU and ChrF are reported alongside ERRANT scores to give a
holistic measure of output fluency, since a correction can be edit-accurate by ERRANT's
criteria while still reading awkwardly, or vice versa. These are treated as
supplementary context, not a substitute for the ERRANT-based primary metric.

**Statistical significance.** Given the modest size of the held-out test set
(approximately 11 documents), we do not report classical significance tests, which would
overstate the confidence such a sample can support. Instead, we report 95% confidence
intervals on F₀.₅ differences between systems via bootstrap resampling (1,000 iterations),
and these results are labeled exploratory throughout — including at the level of the code
itself, where the result object carries a non-optional `is_exploratory` flag rather than
relying on a caveat that could be dropped from a table during editing.

## 6. Results

**Pending real experiment execution.** No baseline system has yet been evaluated against
real data, and the T5 fine-tuning pipeline has only been exercised as a synthetic smoke
test (see the repository's `IMPLEMENTATION_STATUS.md` for exact verification status of
each component). This section will report, once real experiments are run:

- The full comparison table (Precision/Recall/F₀.₅/BLEU/ChrF, overall and per error
  category) for all four system conditions, generated automatically from
  `results/turkish_fce/baseline_comparison.csv` via the project's
  `l1_gec.evaluation.error_breakdown` module.
- Bootstrap 95% confidence intervals on F₀.₅ differences between the fine-tuned model and
  each baseline, via `l1_gec.evaluation.bootstrap_significance`.
- A robustness comparison against a matched non-Turkish L1 control subset drawn from the
  same corpus.

No number will be written into this section until it is produced by real code running
against real data. This is a deliberate placeholder, not a draft to be filled in by
estimation or example values.

## 7. Discussion

Because Section 6 is not yet populated, this section states in advance how results will
be interpreted once they exist — a pre-registration-style approach intended to avoid
post-hoc rationalization of whatever the numbers turn out to show.

**On H1** (whether generic systems underperform specifically on Turkish
L1-transfer-characteristic categories): support for this hypothesis would look like a
consistent, category-specific gap — lower F₀.₅ on article, preposition, and word-order
categories than on the spelling/punctuation control categories, across multiple
architecturally distinct baselines. A finding where all categories perform similarly
poorly (or similarly well) would indicate that any observed weakness is general rather
than L1-transfer-specific, which would be reported as such rather than reframed to fit
the hypothesis.

**On H2** (whether targeted fine-tuning closes that gap): support would look like the
fine-tuned T5 model showing a meaningfully higher F₀.₅ specifically on the categories
where baselines were shown (under H1) to be weak, despite its substantial data-scale
disadvantage. A null or negative result here — the small fine-tuning dataset failing to
outperform larger general-purpose systems — is a genuinely plausible outcome given the
scale involved, and would itself be a reportable, useful finding about the data
efficiency (or lack thereof) of this approach at this scale, not a failure of the study.

**On H3** (typological-distance correlation, explicitly exploratory per Section 8): given
only one L1 population is implemented, this hypothesis cannot be meaningfully tested in
the current study and will be reported as out of scope pending the Persian/Azerbaijani
extensions described in Section 8.

## 8. Limitations

- **Test-set size** (approximately 11 held-out documents) limits statistical power; all
  significance claims are exploratory, not confirmatory, and are reported with that
  label attached at the code level, not only in prose.
- **Only one architecture is fine-tuned** (T5-base); GECToR, the instruction-tuned LLM,
  and the commercial baseline are evaluated using pretrained weights only, reflecting
  realistic solo-researcher compute constraints rather than a claim that fine-tuning
  would not benefit those architectures too. This mirrors the asymmetric comparison
  design used in the original BEA-2019 shared task.
- **ERRANT's automatic error categorization** is validated against a 15% manually
  reviewed sample, not the full dataset, due to time constraints.
- **Single L1 population.** The evaluation framework is architected for extension to
  Persian and Azerbaijani learner populations (see the repository's
  `configs/l1_profiles/`), but this extensibility is currently a design goal validated by
  one implementation, not a demonstrated multilingual result.
- **Corpus scope.** Findings are specific to FCE-style examination writing at
  intermediate-to-upper-intermediate proficiency levels and may not generalize to other
  registers, task types, or proficiency ranges.

## 9. Conclusion

This paper set out to ask whether current-generation grammatical error correction
systems systematically underperform on error categories characteristic of Turkish L1
transfer, and whether small-scale, targeted fine-tuning can close that gap. We have
described a complete, reproducible experimental framework — data pipeline, error
taxonomy, four-system comparison, and a pre-registered interpretation plan (Section 7) —
built specifically to answer these questions honestly, including the possibility that the
answer to the second question is no. What remains is execution: running the four systems
against the held-out test set and reporting whatever the numbers show. We see this
combination of a substantively motivated question, a related but under-examined language
(Turkish, alongside Alisoy's 2025 work on Azerbaijani), and a fully engineered,
tested pipeline as a meaningful, if modest, contribution regardless of the specific
outcome — and as a foundation extensible to Persian and Azerbaijani in future work.

## Acknowledgements

This work builds directly on open-source and openly published research infrastructure:
the ERRANT toolkit (Bryant, Felice & Briscoe, 2017), the FCE Public Corpus
(Yannakoudakis, Briscoe & Medlock, 2011), the GECToR architecture and its open
implementation (Omelianchuk et al., 2020), and the Hugging Face `transformers` and
`datasets` libraries. We are grateful to the maintainers of all of these projects. No
institutional funding, supervision, or affiliation is claimed for this work at the time
of writing; it was conducted independently as part of a graduate-school application
portfolio.

## References

Alisoy, H. (2025). Training a Bespoke Grammatical Error Correction Model for Azerbaijani
EFL Learners: A Low-Resource NLP Innovation for Educational Enhancement. *EuroGlobal
Journal of Linguistics and Language Education*.

Bryant, C., Felice, M., & Briscoe, T. (2017). Automatic Annotation and Evaluation of
Error Types for Grammatical Error Correction. In *Proceedings of the 55th Annual Meeting
of the Association for Computational Linguistics* (ACL 2017).

Omelianchuk, K., Atrasevych, V., Chernodub, A., & Skurzhanskyi, O. (2020). GECToR —
Grammatical Error Correction: Tag, Not Rewrite. In *Proceedings of the Fifteenth Workshop
on Innovative Use of NLP for Building Educational Applications* (BEA 2020).

Yannakoudakis, H., Briscoe, T., & Medlock, B. (2011). A New Dataset and Method for
Automatically Grading ESOL Texts. In *Proceedings of the 49th Annual Meeting of the
Association for Computational Linguistics* (ACL 2011).
