"""Instruction-tuned LLM baseline runner (inference-only, per ADR 0005).

VERIFICATION STATUS — read before running
-------------------------------------------
Written against the standard, well-documented HuggingFace
``AutoModelForCausalLM`` + ``AutoTokenizer`` + ``generate()`` API. **Has not
been executed** in the development sandbox (no torch/transformers there).
This is lower-risk than run_gector.py since it uses only mainstream,
stable transformers APIs rather than a third-party package's custom
interface — but "lower-risk" is not "verified"; see
scripts/verify_baselines.py for the local check to run before trusting this.

Per ADR 0005 and configs/experiment_configs/eval_llm.yaml, no fine-tuning
is performed — this tests zero-shot and few-shot prompting only.
"""

from __future__ import annotations

import logging

from l1_gec.data.schema import LearnerRecord

logger = logging.getLogger(__name__)


def build_prompt(
    source_text: str,
    prompt_template: str,
    few_shot_examples: list[tuple[str, str]] | None = None,
) -> str:
    """Construct a correction prompt, optionally with few-shot examples.

    Kept separate from the model-calling code so prompt construction can be
    unit tested without loading any model (see
    tests/test_run_instruct_llm.py).

    Parameters
    ----------
    source_text:
        The learner sentence to correct.
    prompt_template:
        A template string with a ``{source_text}`` placeholder, from
        ``configs/experiment_configs/eval_llm.yaml``'s
        ``prompting.prompt_template`` field.
    few_shot_examples:
        Optional list of ``(source, corrected)`` pairs to prepend as
        in-context examples. Per the experiment config's documented
        constraint, these must be drawn from the training split only,
        never from the test set being evaluated — this function doesn't
        enforce that itself (it has no notion of splits), so the caller
        is responsible for only passing train-split examples.

    Returns
    -------
    str
        The complete prompt to pass to the model.
    """
    if not few_shot_examples:
        return prompt_template.format(source_text=source_text)

    example_blocks = []
    for example_src, example_tgt in few_shot_examples:
        example_blocks.append(
            f"{prompt_template.format(source_text=example_src)}\n{example_tgt}"
        )

    prompt = "\n\n".join(example_blocks) + "\n\n" + prompt_template.format(source_text=source_text)
    return prompt


def extract_correction(raw_generation: str, prompt: str) -> str:
    """Extract just the corrected sentence from a model's raw generated text.

    Handles the common case where the model echoes the prompt before its
    answer (typical of base ``generate()`` calls without a chat template).

    Parameters
    ----------
    raw_generation:
        The full decoded output from the model.
    prompt:
        The exact prompt that was passed in, so it can be stripped from
        the start of the generation if the model echoed it.

    Returns
    -------
    str
        The extracted correction, stripped of leading/trailing whitespace.
        Returns the full generation unchanged (stripped) if it doesn't
        start with the prompt — this is a heuristic, not a guarantee of
        correctness, and is exactly the kind of thing
        scripts/verify_baselines.py exists to sanity-check against real
        model output before trusting it at scale.
    """
    if raw_generation.startswith(prompt):
        return raw_generation[len(prompt):].strip()
    return raw_generation.strip()


def run_instruct_llm_inference(
    records: list[LearnerRecord],
    model_checkpoint: str,
    prompt_template: str,
    few_shot_examples: list[tuple[str, str]] | None = None,
    max_new_tokens: int = 64,
) -> list[str]:
    """Run zero/few-shot correction inference with an instruction-tuned LLM.

    Parameters
    ----------
    records:
        Records whose ``source_text`` will be corrected.
    model_checkpoint:
        A HuggingFace Hub checkpoint, e.g. one of
        ``configs/experiment_configs/eval_llm.yaml``'s
        ``model.candidate_checkpoints``.
    prompt_template:
        See :func:`build_prompt`.
    few_shot_examples:
        See :func:`build_prompt`. ``None`` or empty for zero-shot.
    max_new_tokens:
        Generation length cap.

    Returns
    -------
    list[str]
        Extracted corrections, one per input record, in order.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Loading LLM checkpoint %r on device=%s...", model_checkpoint, device)

    tokenizer = AutoTokenizer.from_pretrained(model_checkpoint)
    model = AutoModelForCausalLM.from_pretrained(model_checkpoint).to(device)
    model.eval()

    corrections: list[str] = []
    for record in records:
        prompt = build_prompt(record.source_text, prompt_template, few_shot_examples)
        inputs = tokenizer(prompt, return_tensors="pt").to(device)

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,  # deterministic decoding for reproducibility
                pad_token_id=tokenizer.eos_token_id,
            )

        raw_output = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        corrections.append(extract_correction(raw_output, prompt))

    logger.info("LLM inference complete on %d records.", len(records))
    return corrections
