#!/usr/bin/env python3
"""Local verification script for Step 5's baseline runners.

WHY THIS SCRIPT EXISTS
----------------------
run_gector.py, run_instruct_llm.py, and run_api_baseline.py were written
against documented APIs but never executed (no torch/gector/spaCy in the
dev sandbox). This script exercises each one on a handful of synthetic
sentences, isolated so a failure in one doesn't block checking the others.

LIGHTWEIGHT-VERIFICATION GUARANTEE
------------------------------------
This script never downloads a large model. The instruction-tuned LLM check
uses `unittest.mock` to exercise run_instruct_llm_inference's real control
flow (tokenize -> generate -> decode -> extract_correction) without loading
any checkpoint at all — fixed after an earlier version of this script
attempted to download Qwen2.5-1.5B-Instruct (~3GB) just to verify the code
runs, which defeats the purpose of a fast local check. The real checkpoints
configured in configs/experiment_configs/eval_llm.yaml are only ever loaded
during an actual experiment run (see l1_gec.models.run_instruct_llm), never
here. GECToR's checkpoint (a few hundred MB) is not mocked, since it was
not flagged as an issue — it still requires the manual setup below, and is
cleanly skipped (not failed) if you haven't installed `gector`.

HOW TO RUN
----------
    # GECToR (optional — requires the extra setup below; skips cleanly if absent):
    pip install git+https://github.com/gotutiyan/gector
    mkdir -p data
    wget -O data/verb-form-vocab.txt \\
        https://github.com/grammarly/gector/raw/master/data/verb-form-vocab.txt

    # Instruction-tuned LLM: fully mocked, no setup, no download, no network needed

    # API baseline (optional, costs money — skipped by default):
    export OPENAI_API_KEY=<your-key>
    python scripts/verify_baselines.py --run-api

Paste the full output back, including any traceback.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from l1_gec.data.schema import LearnerRecord  # noqa: E402

SYNTHETIC_RECORDS = [
    LearnerRecord(record_id=f"verify_{i}", l1_code="tur", source_text=src, target_text=tgt)
    for i, (src, tgt) in enumerate([
        ("I am go to school every day.", "I am going to school every day."),
        ("She book is on the table.", "The book is on the table."),
        ("This sentence has no errors at all.", "This sentence has no errors at all."),
    ])
]


def section(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def verify_gector() -> bool:
    section("BASELINE 1/3: GECToR")
    try:
        from l1_gec.models.run_gector import run_gector_inference

        corrections = run_gector_inference(SYNTHETIC_RECORDS)
        for record, correction in zip(SYNTHETIC_RECORDS, corrections):
            print(f"  SRC: {record.source_text!r}\n  OUT: {correction!r}\n")
        print("GECToR: OK")
        return True
    except ImportError as e:
        print(f"GECToR: SKIPPED (not installed) — {e}")
        return True  # not a failure, just not set up
    except Exception:
        import traceback

        print("GECToR: FAILED")
        traceback.print_exc()
        return False


def verify_instruct_llm() -> bool:
    """Smoke-test the LLM baseline's control flow WITHOUT downloading any model.

    FIX (this version): the previous version of this script called the real
    ``run_instruct_llm_inference`` with a live checkpoint
    (``Qwen/Qwen2.5-1.5B-Instruct``, ~3GB), which is exactly the kind of
    heavyweight download verification should never require. This version
    mocks ``transformers.AutoTokenizer.from_pretrained`` and
    ``transformers.AutoModelForCausalLM.from_pretrained`` so the function's
    actual control flow (tokenize -> generate -> decode -> extract_correction)
    is genuinely exercised, but with zero network access and zero real
    inference. The real checkpoints in
    ``configs/experiment_configs/eval_llm.yaml`` are unaffected — they're
    only ever loaded during a real experiment run, never during this
    verification script.
    """
    section("BASELINE 2/3: Instruction-tuned LLM (mocked smoke test — no model download)")
    try:
        import torch
        from unittest.mock import MagicMock, patch

        class _FakeEncoding(dict):
            """Minimal stand-in for a HuggingFace BatchEncoding: needs to
            support both `.to(device)` and `**inputs` unpacking."""

            def to(self, device):  # noqa: ANN001, ARG002
                return self

        fake_tokenizer = MagicMock()
        fake_tokenizer.side_effect = lambda text, return_tensors=None: _FakeEncoding(  # noqa: ARG005
            {"input_ids": torch.tensor([[1, 2, 3]])}
        )
        fake_tokenizer.eos_token_id = 0
        fake_tokenizer.decode = MagicMock(return_value="MOCKED_CORRECTED_OUTPUT")

        fake_model = MagicMock()
        fake_model.to.return_value = fake_model
        fake_model.eval.return_value = None
        fake_model.generate.return_value = torch.tensor([[1, 2, 3, 4, 5]])

        # Patching the real transformers classes' from_pretrained (not a
        # local alias) so this works regardless of where run_instruct_llm.py
        # imports them from — it uses a deferred `from transformers import
        # ...` inside the function, which still picks up this patch since
        # it's applied to the underlying class method, not a name binding.
        with patch("transformers.AutoTokenizer.from_pretrained", return_value=fake_tokenizer), \
             patch("transformers.AutoModelForCausalLM.from_pretrained", return_value=fake_model):
            from l1_gec.models.run_instruct_llm import run_instruct_llm_inference

            template = (
                "Correct the grammatical errors in the following sentence. "
                "Return only the corrected sentence.\nSentence: {source_text}"
            )
            corrections = run_instruct_llm_inference(
                SYNTHETIC_RECORDS,
                model_checkpoint="mocked-checkpoint-never-actually-downloaded",
                prompt_template=template,
            )

        assert len(corrections) == len(SYNTHETIC_RECORDS), (
            f"Expected {len(SYNTHETIC_RECORDS)} corrections, got {len(corrections)}"
        )
        assert all(c == "MOCKED_CORRECTED_OUTPUT" for c in corrections), (
            f"Expected all mocked outputs, got: {corrections}"
        )

        print(f"OK: mocked inference path executed end-to-end for {len(corrections)} records.")
        print(
            "This verifies run_instruct_llm_inference's control flow "
            "(tokenize -> generate -> decode -> extract_correction) with ZERO "
            "model download and ZERO real inference."
        )
        print(
            "Real checkpoints (Qwen2.5-1.5B-Instruct / Gemma-2-2B-it) are only "
            "loaded during an actual experiment run — never during verification."
        )
        print("Instruction-tuned LLM smoke test: OK (mocked)")
        return True
    except Exception:
        import traceback

        print("Instruction-tuned LLM smoke test: FAILED")
        traceback.print_exc()
        return False


def verify_api_baseline(run_api: bool) -> bool:
    section("BASELINE 3/3: Commercial API")
    if not run_api:
        print("SKIPPED (pass --run-api to enable; costs real money).")
        return True

    try:
        from l1_gec.models.run_api_baseline import run_api_baseline_inference

        config = {
            "enabled": True,
            "model": {"model_name": "gpt-4o-mini", "api_key_env_var": "OPENAI_API_KEY"},
            "prompting": {
                "prompt_template": (
                    "Correct the grammatical errors in the following sentence. "
                    "Return only the corrected sentence.\nSentence: {source_text}"
                )
            },
            "cost_control": {"max_requests": 3},
        }
        corrections = run_api_baseline_inference(SYNTHETIC_RECORDS, config)
        for record, correction in zip(SYNTHETIC_RECORDS, corrections):
            print(f"  SRC: {record.source_text!r}\n  OUT: {correction!r}\n")
        print("API baseline: OK")
        return True
    except Exception:
        import traceback

        print("API baseline: FAILED")
        traceback.print_exc()
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-api", action="store_true", help="Also run the paid API baseline.")
    args = parser.parse_args()

    results = [
        verify_gector(),
        verify_instruct_llm(),
        verify_api_baseline(args.run_api),
    ]

    section("SUMMARY")
    if all(results):
        print("All checked baselines passed (or were cleanly skipped). Paste this back.")
        return 0
    print("At least one baseline FAILED. Paste the full output back, including tracebacks.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
