#!/usr/bin/env python3
"""Fast smoke test for the T5 fine-tuning pipeline.

WHY THIS SCRIPT EXISTS
----------------------
finetune_encoder_decoder.py has never been executed — this development
sandbox has no network access to install torch/transformers/datasets (see
IMPLEMENTATION_STATUS.md). This script runs the ENTIRE pipeline end to end
on a tiny synthetic dataset (6 examples, 1 epoch, t5-small instead of
t5-base) so it finishes in under a minute and surfaces any API-usage bugs
immediately — before you commit to a multi-hour real run on the actual
Turkish-FCE data.

This does NOT use the real FCE corpus (not redistributed, per its license)
or produce any meaningful model — it exists purely to prove the code path
runs without crashing.

HOW TO RUN
----------
    pip install -r requirements.txt
    python scripts/verify_training_pipeline.py

Paste the FULL output back if you see a traceback rather than "SMOKE TEST
PASSED" at the end.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from l1_gec.data.schema import LearnerRecord  # noqa: E402
from l1_gec.models.experiment_utils import set_seed  # noqa: E402


def section(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


SYNTHETIC_RECORDS = [
    LearnerRecord(record_id=f"smoke_{i}", l1_code="tur",
                  source_text=src, target_text=tgt)
    for i, (src, tgt) in enumerate([
        ("I am go to school.", "I am going to school."),
        ("She go to market every day.", "She goes to the market every day."),
        ("This are a good idea.", "This is a good idea."),
        ("He have three book.", "He has three books."),
        ("They is happy today.", "They are happy today."),
        ("No errors in this one.", "No errors in this one."),
    ])
]


def main() -> int:
    section("STEP 1: Checking required packages are importable")
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        import datasets  # noqa: F401
        import mlflow  # noqa: F401
        print("OK: torch, transformers, datasets, mlflow all importable.")
    except ImportError as e:
        print(f"MISSING PACKAGE: {e}\nRun: pip install -r requirements.txt")
        return 1

    section("STEP 2: Dependency-free logic (should already be verified, re-checking)")
    from l1_gec.data.splitting import split_records
    from l1_gec.models.finetune_encoder_decoder import load_l1_profile

    set_seed(42)
    train, val, test = split_records(SYNTHETIC_RECORDS, 0.7, 0.15, 0.15, seed=42, stratify_by=None)
    print(f"OK: split into train={len(train)}, val={len(val)}, test={len(test)}")

    profile = load_l1_profile({"l1_profile": "configs/l1_profiles/turkish.yaml"})
    print(f"OK: loaded L1 profile, l1_code={profile['l1_code']!r}")

    section("STEP 3: Tokenization (t5-small, for speed)")
    from transformers import T5Tokenizer
    from l1_gec.models.finetune_encoder_decoder import tokenize_records

    tokenizer = T5Tokenizer.from_pretrained("t5-small")
    train_ds = tokenize_records(train, tokenizer, task_prefix="grammar: ", max_length=32)
    val_ds = tokenize_records(val if val else train[:1], tokenizer, task_prefix="grammar: ", max_length=32)
    print(f"OK: tokenized train ({len(train_ds)} examples), columns={train_ds.column_names}")

    section("STEP 4: Tiny training run (t5-small, 1 epoch, CPU-friendly)")
    from transformers import (
        DataCollatorForSeq2Seq,
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        T5ForConditionalGeneration,
    )

    tmp_dir = Path(tempfile.mkdtemp(prefix="l1gec_smoke_"))
    try:
        model = T5ForConditionalGeneration.from_pretrained("t5-small")
        args = Seq2SeqTrainingArguments(
            output_dir=str(tmp_dir / "checkpoints"),
            per_device_train_batch_size=2,
            per_device_eval_batch_size=2,
            num_train_epochs=1,
            learning_rate=3e-4,
            logging_steps=1,
            eval_strategy="epoch",
            save_strategy="no",
            report_to=[],
            predict_with_generate=True,
        )
        collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)
        trainer = Seq2SeqTrainer(
            model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
            data_collator=collator,
        )
        trainer.train()
        print("OK: training loop completed without error.")

        section("STEP 5: Automatic evaluation + loss curve plotting")
        metrics = trainer.evaluate()
        print(f"OK: evaluate() returned: {metrics}")

        from l1_gec.reporting.report_generator import plot_training_curves

        curve_path = tmp_dir / "loss_curve.png"
        plot_training_curves(trainer.state.log_history, curve_path, title="Smoke Test")
        assert curve_path.is_file()
        print(f"OK: loss curve saved to {curve_path} ({curve_path.stat().st_size} bytes)")

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    section("SMOKE TEST PASSED — the pipeline runs end to end without error")
    print(
        "This does NOT validate model quality or the real Turkish-FCE data path — "
        "only that the code executes. Run the real training via "
        "`python -m l1_gec.models.finetune_encoder_decoder --data-path <your corpus>` next."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
