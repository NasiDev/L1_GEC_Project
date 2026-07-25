Implementation note (2026-07-21): The research design remains unchanged. The first experimental execution reported in this repository evaluates the fine-tuned T5 system against LanguageTool. Planned GECToR, instruction-tuned LLM, and commercial API baselines remain future work and are documented in IMPLEMENTATION_STATUS.md.

# Related Work

Status: core citations incorporated into `errant_wrapper.py` docstrings and
`configs/l1_profiles/turkish.yaml` (Step 3). Broader literature survey below
still to be expanded per the original Week 2 plan.

## Confirmed relevant sources (found during initial project scoping)

- **Alisoy, H. (2025).** *Training a Bespoke Grammatical Error Correction Model for
  Azerbaijani EFL Learners.* — Directly motivates this project's framing; this project
  extends the same L1-aware GEC approach to Turkish rather than duplicating Azerbaijani
  coverage. Their dataset (3,000 annotated sentence pairs) is not publicly available.
- **Bryant, C., Felice, M., & Briscoe, T. (2017).** *Automatic Annotation and Evaluation
  of Error Types for Grammatical Error Correction.* Proceedings of ACL 2017. — Introduces
  ERRANT, the error-annotation/scoring toolkit used throughout this project.
- **Yannakoudakis, H., Briscoe, T., & Medlock, B. (2011).** *A New Dataset and Method for
  Automatically Grading ESOL Texts.* Proceedings of ACL 2011. — Introduces the FCE Public
  Corpus used as the data source.
- **Omelianchuk, K., Atrasevych, V., Chernodub, A., & Skurzhanskyi, O. (2020).** *GECToR
  — Grammatical Error Correction: Tag, Not Rewrite.* Proceedings of the BEA Workshop 2020.
  — The GEC-specific edit-tagging architecture used as one baseline.

## Future work

- Broader survey of L1-transfer error typology for Turkish learners of English
  (second-language acquisition literature).
- - The instruction-tuned LLM pipeline was smoke-tested (checkpoint loading verified), but no inference or benchmark evaluation was performed. Consequently, it was intentionally excluded from the experimental comparison reported in the paper.
- BEA-2019 shared task overview paper, for methodological comparison.
