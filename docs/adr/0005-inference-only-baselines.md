# ADR 0005: Only One Model (T5-base) Is Fine-Tuned; Others Are Inference-Only Baselines

## Status
Accepted

## Context
The research design compares four categories of GEC approach: a fine-tuned encoder-decoder,
a GEC-specific edit-tagger (GECToR), an instruction-tuned LLM, and a commercial/API system.
Fine-tuning all four would require substantially more compute (particularly for an
instruction-tuned LLM) than is available to a solo researcher on free-tier infrastructure
within the project timeline.

## Decision
Fine-tune only the T5-base encoder-decoder model on the Turkish-FCE training split.
GECToR, the instruction-tuned LLM, and the commercial/API baseline are evaluated using
their publicly released, pretrained weights (zero/few-shot prompting where applicable),
with no additional training.

## Rationale
This is standard, defensible practice in the GEC literature — the original BEA-2019 shared
task itself compared trained systems against off-the-shelf baselines using this same
asymmetric structure. Attempting to fine-tune every architecture would either be
computationally infeasible within the timeline or would require cutting corners
(e.g., truncated training runs) that would produce less trustworthy results than a single,
properly-executed fine-tuning run compared honestly against strong existing baselines.

## Consequences
- The paper/report must state this asymmetry explicitly (it is stated in
  `docs/RESEARCH_SPEC.md`, Section 5) — presenting all four as "trained models" would be
  inaccurate and would not withstand a technical question from a reviewer.
- The central empirical claim (H2) is specifically about whether *targeted* fine-tuning
  on a small L1-specific dataset can close gaps that larger, general-purpose *zero-shot*
  systems exhibit — which is precisely what this asymmetric design is suited to test.
