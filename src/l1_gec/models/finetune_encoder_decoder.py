"""T5-base fine-tuning pipeline for Turkish-FCE L1-transfer GEC.

VERIFICATION STATUS — read before running
-------------------------------------------
This module requires ``torch``, ``transformers``, and ``datasets``, none of
which are installable in the development sandbox used to write this project
(no network access — confirmed by direct attempt, see IMPLEMENTATION_STATUS.md).
**This entire module has never been executed, by me or anyone, as of this
version.** It is written carefully against the documented HuggingFace
``Seq2SeqTrainer`` API, but has not been proven to run.

Run ``scripts/verify_training_pipeline.py`` in your own environment (with
network access) before trusting this on the real dataset — it runs a tiny,
fast smoke test (2-3 examples, 1 epoch) specifically designed to surface
any API-usage bugs quickly, before a multi-hour real run.

Design summary
--------------
Per ADR 0005, this is the ONLY model in the study that is actually
fine-tuned; GECToR, the instruction-tuned LLM, and the API baseline
(``src/l1_gec/models/run_*.py``, not yet implemented) are evaluated with
their pretrained weights only. Every hyperparameter here is read from
``configs/experiment_configs/finetune_t5.yaml`` (ADR 0004) — nothing is
hardcoded.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

from l1_gec.data.fce_loader import FCECorpusLoader
from l1_gec.data.schema import LearnerRecord
from l1_gec.data.splitting import split_records
from l1_gec.models.experiment_utils import (
    create_experiment_dir,
    load_experiment_config,
    save_config_snapshot,
    save_metrics_summary,
    set_seed,
)
from l1_gec.reporting.report_generator import plot_training_curves

logger = logging.getLogger(__name__)


class TrainingConfigError(ValueError):
    """Raised when the experiment config is missing required fields."""


def _require(config: dict[str, Any], *keys: str) -> Any:  # noqa: ANN401
    """Navigate nested config keys, raising a clear error if any are missing.

    Fails loudly on a malformed config rather than raising an opaque
    ``KeyError`` deep inside training setup (ADR 0004: configs are the
    interface, so they deserve validation, not just optimistic access).
    """
    node: Any = config
    path: list[str] = []
    for key in keys:
        path.append(key)
        if not isinstance(node, dict) or key not in node:
            raise TrainingConfigError(
                f"Missing required config field: {'.'.join(path)}. "
                f"Check configs/experiment_configs/finetune_t5.yaml."
            )
        node = node[key]
    return node


def _append_to_comparison_table(
    results_file: Path | str, model_name: str, experiment_dir: Path, metrics: dict[str, Any]
) -> Path:
    """Append one model's results as a row to the shared multi-model comparison
    table (``results/turkish_fce/baseline_comparison.csv``, per
    ``docs/RESEARCH_SPEC.md``, Section 8).

    Deliberately uses a fixed, simple schema (model name, experiment
    directory, and the full metrics dict as a JSON string) rather than
    dynamic per-metric columns, since the exact metric set differs between
    this fine-tuning run and the future baseline-evaluation runs (Step 4's
    original scope: GECToR, instruct-LLM, API) — a fixed schema means this
    function doesn't need to change when those are implemented, and the
    reporting stage (Step 6-7) parses the JSON column rather than assuming
    a fixed set of metric columns exist.

    This function has no torch/transformers dependency and is fully
    testable in isolation (see tests/test_finetune_encoder_decoder.py's
    dependency-free test class).

    Parameters
    ----------
    results_file:
        Path to the shared CSV, from the experiment config's
        ``output.results_file`` field.
    model_name:
        Identifier for this model/run (e.g., ``"t5_base_finetuned"``).
    experiment_dir:
        This run's experiment directory, for traceability back to the
        exact checkpoint and config snapshot that produced these metrics.
    metrics:
        The metrics dict to record (e.g., from ``trainer.evaluate()``).

    Returns
    -------
    Path
        The resolved path to the results file.
    """
    import csv
    import json

    resolved_path = Path(results_file)
    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = resolved_path.is_file()

    with resolved_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["model_name", "experiment_dir", "metrics_json"])
        writer.writerow([model_name, str(experiment_dir), json.dumps(metrics, sort_keys=True)])

    logger.info("Appended %s results to %s", model_name, resolved_path)
    return resolved_path


def load_l1_profile(config: dict[str, Any]) -> dict[str, Any]:
    """Load the L1 profile YAML referenced by an experiment config.

    Separated into its own function because it's used for two distinct
    purposes in :func:`run_training`: getting ``l1_code`` for the loader,
    and (implicitly, via the same file) documenting which known transfer
    patterns this run is being evaluated against.

    Parameters
    ----------
    config:
        The loaded experiment configuration, containing an ``l1_profile``
        key pointing at a file under ``configs/l1_profiles/``.

    Returns
    -------
    dict[str, Any]
        The loaded L1 profile (see ``configs/l1_profiles/turkish.yaml``).
    """
    l1_profile_path = _require(config, "l1_profile")
    return load_experiment_config(l1_profile_path)


def build_training_arguments(config: dict[str, Any], experiment_dir: Path):  # noqa: ANN201
    """Construct HuggingFace ``Seq2SeqTrainingArguments`` from the config.

    Kept as a separate function (rather than inlined in ``main``) so the
    mapping from YAML config to library-specific argument names is in one
    reviewable place, and so this function alone needs updating if the
    transformers API changes across versions.
    """
    import torch
    from transformers import Seq2SeqTrainingArguments

    training_cfg = _require(config, "training")
    logging_cfg = config.get("logging", {})
    fp16_requested = training_cfg.get("fp16", False)
    fp16_actual = fp16_requested and torch.cuda.is_available()
    if fp16_requested and not fp16_actual:
        logger.warning(
            "fp16=true requested in config but no CUDA GPU is available; "
            "falling back to fp32. Training will be slower but will not fail."
        )

    return Seq2SeqTrainingArguments(
        output_dir=str(experiment_dir / "checkpoints"),
        learning_rate=_require(training_cfg, "learning_rate"),
        per_device_train_batch_size=_require(training_cfg, "per_device_train_batch_size"),
        per_device_eval_batch_size=_require(training_cfg, "per_device_eval_batch_size"),
        gradient_accumulation_steps=_require(training_cfg, "gradient_accumulation_steps"),
        num_train_epochs=_require(training_cfg, "num_train_epochs"),
        weight_decay=_require(training_cfg, "weight_decay"),
        warmup_ratio=_require(training_cfg, "warmup_ratio"),
        seed=_require(training_cfg, "seed"),
        fp16=fp16_actual,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=logging_cfg.get("log_every_n_steps", 10),
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to=["mlflow"] if logging_cfg.get("tracking_backend") == "mlflow" else [],
        predict_with_generate=True,
    )


def tokenize_records(
    records: list[LearnerRecord], tokenizer, task_prefix: str, max_length: int = 128
):  # noqa: ANN001, ANN201
    """Tokenize a list of :class:`LearnerRecord` into a HuggingFace ``Dataset``.

    Parameters
    ----------
    records:
        Records to tokenize (one split: train, val, or test).
    tokenizer:
        A loaded ``T5Tokenizer`` (or compatible).
    task_prefix:
        T5's text-to-text task prefix, from config (e.g., ``"grammar: "``).
    max_length:
        Maximum token sequence length; sequences are truncated, not erroring,
        since learner sentences are short (see docs/RESEARCH_SPEC.md) and
        truncation here should be rare — but silent truncation of the rare
        long sentence is preferred over a hard crash mid-training.
    """
    from datasets import Dataset

    inputs = [task_prefix + r.source_text for r in records]
    targets = [r.target_text for r in records]

    model_inputs = tokenizer(inputs, max_length=max_length, truncation=True, padding="max_length")
    labels = tokenizer(targets, max_length=max_length, truncation=True, padding="max_length")
    model_inputs["labels"] = labels["input_ids"]

    return Dataset.from_dict(model_inputs)


def run_training(config_path: Path | str, data_path: Path | str, l1_name_in_corpus: str) -> Path:
    """Run the full fine-tuning pipeline end to end.

    Parameters
    ----------
    config_path:
        Path to the experiment YAML config
        (``configs/experiment_configs/finetune_t5.yaml``).
    data_path:
        Local filesystem path to your downloaded FCE corpus (NOT committed
        to this repository — see ``data/README.md``).
    l1_name_in_corpus:
        Exact language-name string as it appears in the corpus (e.g.,
        ``"Turkish"``) — see ``FCECorpusLoader`` and
        ``inspect_xml_structure()`` in ``data/fce_loader.py``.

    Returns
    -------
    Path
        The experiment directory containing checkpoints, logs, figures,
        and the final metrics summary.
    """
    import mlflow
    from transformers import (
        DataCollatorForSeq2Seq,
        EarlyStoppingCallback,
        Seq2SeqTrainer,
        T5ForConditionalGeneration,
        T5Tokenizer,
    )

    config = load_experiment_config(config_path)
    experiment_name = _require(config, "experiment_name")
    training_cfg = _require(config, "training")

    set_seed(training_cfg["seed"])

    experiment_dir = create_experiment_dir("experiments", experiment_name)
    save_config_snapshot(config, experiment_dir)

    logger.info("Loading FCE corpus from '%s' (L1=%r)...", data_path, l1_name_in_corpus)
    l1_profile = load_l1_profile(config)
    l1_code = _require(l1_profile, "l1_code")
    loader = FCECorpusLoader(
        source_path=data_path,
        l1_code=l1_code,
        l1_name_in_corpus=l1_name_in_corpus,
    )
    records = loader.load()
    logger.info("Loaded %d records.", len(records))

    data_cfg = _require(config, "data")
    train_records, val_records, test_records = split_records(
        records,
        train_frac=_require(data_cfg, "train_split"),
        val_frac=_require(data_cfg, "val_split"),
        test_frac=_require(data_cfg, "test_split"),
        seed=_require(data_cfg, "split_seed"),
        stratify_by=data_cfg.get("stratify_by"),
    )

    model_cfg = _require(config, "model")
    checkpoint_name = _require(model_cfg, "base_checkpoint")
    task_prefix = _require(model_cfg, "task_prefix")

    logger.info("Loading tokenizer and model from checkpoint '%s'...", checkpoint_name)
    tokenizer = T5Tokenizer.from_pretrained(checkpoint_name)
    model = T5ForConditionalGeneration.from_pretrained(checkpoint_name)

    train_dataset = tokenize_records(train_records, tokenizer, task_prefix)
    val_dataset = tokenize_records(val_records, tokenizer, task_prefix)

    # ============================================================
    # QUICK TRAINING MODE (CPU development)
    # ============================================================
    train_dataset = train_dataset.select(range(min(1000, len(train_dataset))))
    val_dataset = val_dataset.select(range(min(200, len(val_dataset))))

    logger.info(
         "Quick mode dataset: train=%d val=%d",
         len(train_dataset),
         len(val_dataset),
)

    test_dataset = tokenize_records(test_records, tokenizer, task_prefix)

    training_args = build_training_arguments(config, experiment_dir)
    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)

    early_stopping_patience = training_cfg.get("early_stopping_patience", 2)
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=early_stopping_patience)],
    )

    tracking_backend = config.get("logging", {}).get("tracking_backend")
    if tracking_backend == "mlflow":
        mlflow.set_experiment(experiment_name)
        mlflow.start_run(run_name=experiment_dir.name)

    try:
        logger.info("Starting training...")
        trainer.train()

        logger.info("Training complete. Running automatic evaluation on the test split...")
        test_metrics = trainer.evaluate(eval_dataset=test_dataset, metric_key_prefix="test")
        logger.info("Test metrics: %s", test_metrics)

        curve_path = experiment_dir / "figures" / "loss_curve.png"
        plot_training_curves(
            trainer.state.log_history, curve_path, title=f"{experiment_name} — Loss"
        )

        save_metrics_summary(test_metrics, experiment_dir)
        _append_to_comparison_table(
            results_file=_require(config, "output", "results_file"),
            model_name="t5_base_finetuned",
            experiment_dir=experiment_dir,
            metrics=test_metrics,
        )

        best_checkpoint_dir = experiment_dir / "checkpoints" / "best"
        trainer.save_model(str(best_checkpoint_dir))
        tokenizer.save_pretrained(str(best_checkpoint_dir))
        logger.info("Saved best model checkpoint to %s", best_checkpoint_dir)

    finally:
        if tracking_backend == "mlflow":
            mlflow.end_run()

    return experiment_dir


def main() -> int:
    """CLI entry point.

    Example
    -------
    python -m l1_gec.models.finetune_encoder_decoder \\
        --config configs/experiment_configs/finetune_t5.yaml \\
        --data-path /path/to/your/downloaded/fce_corpus \\
        --l1-name Turkish
    """
    from l1_gec.logging_config import configure_logging

    configure_logging()

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/experiment_configs/finetune_t5.yaml")
    )
    parser.add_argument(
        "--data-path", type=Path, required=True,
        help="Local path to your downloaded FCE corpus (not committed to this repo).",
    )
    parser.add_argument("--l1-name", type=str, default="Turkish")
    args = parser.parse_args()

    try:
        experiment_dir = run_training(args.config, args.data_path, args.l1_name)
        print(f"Training complete. Results in: {experiment_dir}")
        return 0
    except Exception:
        logger.exception("Training failed.")
        return 1


if __name__ == "__main__":
    import sys

    sys.exit(main())
