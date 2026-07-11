"""Unit tests for l1_gec.models.run_instruct_llm.

build_prompt and extract_correction are pure string logic and were
genuinely executed during development (see IMPLEMENTATION_STATUS.md).
run_instruct_llm_inference itself requires torch/transformers and is
gated separately below.
"""

from __future__ import annotations

import pytest

from l1_gec.models.run_instruct_llm import build_prompt, extract_correction

TEMPLATE = (
    "Correct the grammatical errors in the following sentence written by a "
    "Turkish-speaking learner of English. Return only the corrected sentence.\n"
    "Sentence: {source_text}"
)


class TestBuildPrompt:
    def test_zero_shot_substitutes_source_text(self) -> None:
        prompt = build_prompt("I am go to school.", TEMPLATE)
        assert "I am go to school." in prompt
        assert "{source_text}" not in prompt

    def test_few_shot_includes_all_examples_before_query(self) -> None:
        examples = [
            ("She go to market.", "She goes to the market."),
            ("He have book.", "He has a book."),
        ]
        prompt = build_prompt("I am go to school.", TEMPLATE, few_shot_examples=examples)
        assert prompt.count("Correct the grammatical errors") == 3
        assert "She goes to the market." in prompt
        assert "He has a book." in prompt
        assert prompt.rstrip().endswith("I am go to school.")

    def test_empty_few_shot_list_behaves_like_zero_shot(self) -> None:
        prompt_empty_list = build_prompt("x", TEMPLATE, few_shot_examples=[])
        prompt_none = build_prompt("x", TEMPLATE, few_shot_examples=None)
        assert prompt_empty_list == prompt_none


class TestExtractCorrection:
    def test_strips_echoed_prompt(self) -> None:
        prompt = build_prompt("I am go to school.", TEMPLATE)
        raw = prompt + "\nI am going to school."
        assert extract_correction(raw, prompt) == "I am going to school."

    def test_handles_non_echoing_model_output(self) -> None:
        prompt = build_prompt("I am go to school.", TEMPLATE)
        raw = "I am going to school."
        assert extract_correction(raw, prompt) == "I am going to school."

    def test_strips_surrounding_whitespace(self) -> None:
        prompt = "Fix: x"
        raw = prompt + "\n\n   corrected text   \n"
        assert extract_correction(raw, prompt) == "corrected text"


# ---------------------------------------------------------------------------
# Requires torch/transformers — gated, not executed in the dev sandbox.
# ---------------------------------------------------------------------------
torch = pytest.importorskip("torch")


class TestRunInstructLLMInference:
    """Placeholder for integration-style tests once a real environment is
    available — loading an actual LLM checkpoint in a unit test is slow and
    would need a tiny model choice; left for local verification via
    scripts/verify_baselines.py rather than the automated suite, to keep
    `make test` fast."""

    def test_placeholder_marks_this_as_intentionally_manual(self) -> None:
        pytest.skip(
            "Full LLM inference is verified via scripts/verify_baselines.py, "
            "not an automated unit test, to keep the test suite fast."
        )
