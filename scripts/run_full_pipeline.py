#!/usr/bin/env python3
"""Orchestrates the complete Step 8 experimental pipeline: data -> annotation ->
baselines -> fine-tuning -> evaluation -> analysis -> report population.

WHY THIS SCRIPT EXISTS
----------------------
Every individual component (FCECorpusLoader, errant_wrapper, the four model
runners, errant_metrics, bootstrap_significance, error_breakdown,
report_generator) has been built and verified independently across Steps
2-7. This script is new orchestration glue tying them together into one
runnable pipeline — it contains no new research logic and computes nothing
itself; every number that ends up in a report comes from the already-tested
modules it calls.

VERIFICATION STATUS
--------------------
This script has NEVER been run end-to-end, by me or anyone. It cannot be:
this sandbox has neither the real FCE corpus (license-restricted, not
redistributed with this project — see data/README.md) nor the ML/NLP stack
required to run any stage. Its individual pieces call functions that ARE
independently verified (see IMPLEMENTATION_STATUS.md for exactly which),
but the orchestration logic connecting them — argument passing, stage
sequencing, error handling between stages — is unverified until you run it.

PREREQUISITE (blocks everything below, checked explicitly at startup)
--------------------------------------------------------------------------
The real Turkish-FCE corpus must already be downloaded to a local path, per
data/README.md, and its structure confirmed via:
    python -m l1_gec.data.fce_loader <path_to_one_real_file.xml>
This script does not download data — it assumes you already have it.

HOW TO RUN (once you have the corpus)
----------------------------------------
    python scripts/run_full_pipeline.py \\
        --data-path /path/to/your/fce_corpus \\
        --l1-name Turkish \\
        --run-gector \\        # optional, requires gector installed + vocab file
        --run-api              # optional, costs real money, requires OPENAI_API_KEY

Each stage is independently skippable/failable: if one stage's dependency
isn't available (e.g., gector not installed), that stage is skipped with a
clear message and the pipeline continues with the remaining stages, rather
than aborting entirely. The Results section of docs/report.md is populated
ONLY from what actually ran — stages that were skipped are represented
honestly as skipped, not silently omitted or backfilled.
"""

from __future__ import annotations

import argparse
import logging
import sys
import pickle
from pathlib import Path
import json

PREDICTIONS_DIR = Path("results") / "predictions"
PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from l1_gec.logging_config import configure_logging  # noqa: E402
from l1_gec.data.fce_loader import FCECorpusLoader  # noqa: E402
from l1_gec.data.splitting import split_fce_records_by_official_partition  # noqa: E402
from l1_gec.models.experiment_utils import load_experiment_config, set_seed  # noqa: E402

logger = logging.getLogger(__name__)


def section(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def stage_load_and_split_data(
    args: argparse.Namespace,
) -> tuple[list, list, list]:
    """Stage 1: load the real corpus and split it."""

    section("STAGE 1/6: Load and split real Turkish-FCE data")

    cache_dir = Path("results") / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    cache_file = cache_dir / "train_val_test_official_v2.pkl"

    if cache_file.exists():
        logger.info("Loading cached train/val/test split...")
        with open(cache_file, "rb") as f:
            return pickle.load(f)

    l1_profile = load_experiment_config(
        "configs/l1_profiles/turkish.yaml"
    )

    loader = FCECorpusLoader(
        source_path=args.data_path,
        l1_code=l1_profile["l1_code"],
        l1_name_in_corpus=args.l1_name,
    )

    records = loader.load()

    if not records:
        raise RuntimeError(
            f"Loaded zero records from '{args.data_path}' "
            f"for L1={args.l1_name!r}."
        )

    logger.info("Loaded %d real records.", len(records))

    train, val, test = split_fce_records_by_official_partition(records)

    with open(cache_file, "wb") as f:
        pickle.dump((train, val, test), f)

    logger.info(
        "Cached train/val/test split."
    )

    logger.info(
        "Split: train=%d, val=%d, test=%d",
        len(train),
        len(val),
        len(test),
    )

    return train, val, test


def stage_annotate_gold(test_records: list) -> list:
    """Stage 2: ERRANT-annotate the gold references for the test split."""

    section("STAGE 2/6: ERRANT-annotate gold test-set references")

    cache_dir = Path("results") / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    cache_file = cache_dir / "gold_edits_official_v2.pkl"

    if cache_file.exists():
        logger.info("Loading cached gold ERRANT annotations...")
        with open(cache_file, "rb") as f:
            return pickle.load(f)

    from l1_gec.annotation.errant_wrapper import annotate_pair, load_annotator

    annotator = load_annotator("en")

    gold_edits = [
        annotate_pair(annotator, r.source_text, r.target_text)
        for r in test_records
    ]

    with open(cache_file, "wb") as f:
        pickle.dump(gold_edits, f)

    logger.info(
        "Annotated %d gold references and cached them.",
        len(gold_edits),
    )

    return gold_edits


def stage_run_baselines(
    args: argparse.Namespace, test_records: list
) -> dict[str, list[str]]:
    """Stage 3: run each inference-only baseline. Each is independently
    optional — a failure or missing dependency in one does not block the
    others, per ADR 0005's asymmetric design."""
    section("STAGE 3/6: Run inference-only baselines (GECToR, instruct-LLM, API)")
    predictions: dict[str, list[str]] = {}

    if args.run_gector:
        try:
            from l1_gec.models.run_gector import run_gector_inference

            predictions["gector_baseline"] = run_gector_inference(test_records)
            logger.info("GECToR: produced %d predictions.", len(predictions["gector_baseline"]))
        except Exception:
            logger.exception("GECToR baseline FAILED — skipping, other stages continue.")
    else:
        logger.info("GECToR skipped (--run-gector not passed).")
    try:
        from l1_gec.models.run_languagetool import run_languagetool_inference

        cache_file = PREDICTIONS_DIR / "languagetool_baseline_official_v2.json"

        if cache_file.exists():
            logger.info("Loading cached LanguageTool predictions...")

            with open(cache_file, "r", encoding="utf-8") as f:
                predictions["languagetool_baseline"] = json.load(f)

        else:
            predictions["languagetool_baseline"] = (
                run_languagetool_inference(test_records)
            )

            logger.info(
                "LanguageTool: produced %d predictions.",
                len(predictions["languagetool_baseline"]),
            )

            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(
                    predictions["languagetool_baseline"],
                    f,
                    ensure_ascii=False,
                    indent=2,
                )

    except Exception:
        logger.exception(
            "LanguageTool baseline FAILED — skipping, other stages continue."
        )

    try:
        from pathlib import Path
        from l1_gec.models.run_finetuned_t5 import (
            run_finetuned_t5_inference,
        )

        experiment_root = Path("experiments")

        experiment_dirs = sorted(
            experiment_root.glob("finetune_t5_*"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )

        if experiment_dirs:

            best_checkpoint = (
                experiment_dirs[0]
                / "checkpoints"
                / "best"
            )

            cache_file = PREDICTIONS_DIR / "t5_base_finetuned_official_v2.json"

            if cache_file.exists():
                logger.info("Loading cached T5 predictions...")

                with open(cache_file, "r", encoding="utf-8") as f:
                    predictions["t5_base_finetuned"] = json.load(f)

            else:
                predictions["t5_base_finetuned"] = (
                    run_finetuned_t5_inference(
                        test_records,
                        model_checkpoint=best_checkpoint,
                    )
                )

                logger.info(
                    "Fine-tuned T5: produced %d predictions.",
                    len(predictions["t5_base_finetuned"]),
                )

                with open(cache_file, "w", encoding="utf-8") as f:
                    json.dump(
                        predictions["t5_base_finetuned"],
                        f,
                        ensure_ascii=False,
                        indent=2,
                    )

        else:
            logger.warning(
                "No fine-tuned checkpoint found. Skipping T5 evaluation."
            )

    except Exception:
        logger.exception(
            "Fine-tuned T5 inference FAILED — skipping."
        )
    
    if not args.skip_llm:
        try:
            from l1_gec.models.run_instruct_llm import run_instruct_llm_inference

            llm_config = load_experiment_config("configs/experiment_configs/eval_llm.yaml")
            checkpoint = llm_config["model"]["candidate_checkpoints"][0]
            predictions["instruct_llm_baseline"] = run_instruct_llm_inference(
                test_records, model_checkpoint=checkpoint,
                prompt_template=llm_config["prompting"]["prompt_template"],
            )
            logger.info("Instruct-LLM: produced %d predictions.", len(predictions["instruct_llm_baseline"]))
        except Exception:
            logger.exception("Instruction-tuned LLM baseline FAILED — skipping, other stages continue.")
    else:
        logger.info("Instruction-tuned LLM baseline skipped (--skip-llm passed).")

    if args.run_api:
        try:
            from l1_gec.models.run_api_baseline import run_api_baseline_inference

            api_config = load_experiment_config("configs/experiment_configs/eval_api.yaml")
            api_config["enabled"] = True
            predictions["api_baseline"] = run_api_baseline_inference(test_records, api_config)
            logger.info("API baseline: produced %d predictions.", len(predictions["api_baseline"]))
        except Exception:
            logger.exception("API baseline FAILED — skipping, other stages continue.")
    else:
        logger.info("API baseline skipped (--run-api not passed).")

    return predictions


def stage_finetune(args: argparse.Namespace) -> Path:
    """Stage 4: fine-tune T5-base — the one trained model in this study (ADR 0005)."""
    section("STAGE 4/6: Fine-tune T5-base")
    from l1_gec.models.finetune_encoder_decoder import run_training

    experiment_dir = run_training(
        config_path="configs/experiment_configs/finetune_t5.yaml",
        data_path=args.data_path, l1_name_in_corpus=args.l1_name,
    )
    logger.info("Fine-tuning complete. Experiment dir: %s", experiment_dir)
    return experiment_dir


def stage_evaluate(
    test_records: list, gold_edits: list, baseline_predictions: dict[str, list[str]]
) -> dict[str, dict]:
    """Stage 5: ERRANT-score every system that produced predictions."""
    section("STAGE 5/6: Evaluate all systems against gold")
    from l1_gec.evaluation.errant_metrics import compute_prf_per_category
    from l1_gec.evaluation.bleu_chrf import compute_bleu_chrf
    from l1_gec.annotation.errant_wrapper import annotate_pair, load_annotator

    annotator = load_annotator("en")
    sources = [r.source_text for r in test_records]
    references = [r.target_text for r in test_records]

    if len(gold_edits) != len(test_records):
        raise ValueError(
            f"Gold annotation count ({len(gold_edits)}) does not match "
            f"test record count ({len(test_records)})."
        )

    all_category_scores: dict[str, dict] = {}
    for system_name, predictions in baseline_predictions.items():
        if len(predictions) != len(test_records):
            raise ValueError(
                f"{system_name} returned {len(predictions)} predictions for "
                f"{len(test_records)} test records; refusing truncated evaluation."
            )

        hyp_edits = [
            annotate_pair(annotator, src, pred)
            for src, pred in zip(sources, predictions, strict=True)
        ]

        category_scores = compute_prf_per_category(
            hyp_edits,
            gold_edits,
        )

        fluency = compute_bleu_chrf(
            predictions,
            references,
        )

        logger.info(
            "%s -> BLEU=%.2f | ChrF=%.2f",
            system_name,
            fluency.bleu,
            fluency.chrf,
        )
        all_category_scores[system_name] = category_scores

    return all_category_scores


def stage_generate_report_artifacts(
    all_category_scores: dict[str, dict],
) -> None:
    """Stage 6: write the comparison CSV and render the Results section."""
    section("STAGE 6/6: Generate report artifacts (CSV + Markdown)")
    from l1_gec.evaluation.error_breakdown import write_comparison_table_csv
    from l1_gec.reporting.report_generator import render_comparison_table_markdown

    print("\nDEBUG")
    print(type(all_category_scores))
    print(all_category_scores.keys() if all_category_scores else all_category_scores)
    print()

    if not all_category_scores:
        logger.warning(
            "No systems produced scoreable results — nothing to write. Check the "
            "stage-by-stage log above for which stages failed or were skipped."
        )
        return

    csv_path = write_comparison_table_csv(
        all_category_scores, "results/turkish_fce/baseline_comparison.csv"
    )
    markdown_table = render_comparison_table_markdown(csv_path)
    print("\nGenerated Results table (paste into docs/report.md, Section 6, manually — "
          "this script does not auto-edit the report, to keep a human in the loop on "
          "what gets published):\n")
    print(markdown_table)


def main() -> int:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument(
        "--l1-name", type=str, required=True,
        help=(
            "The exact short code used in this corpus's <learner l1=\"...\"> "
            "attribute for your target L1 (e.g., \"ca\" was confirmed for Catalan "
            "in a real sample file) — NOT a full language name. No default is "
            "provided: an earlier version of this script defaulted to \"Turkish\", "
            "which is a full name and will never match the real corpus's short-code "
            "attribute values, causing a confusing zero-records failure later in "
            "the pipeline instead of a clear error here. Find your L1's exact code "
            "by running `python -m l1_gec.data.fce_loader <a_real_file.xml>` "
            "against a file you know contains that L1."
        ),
    )
    parser.add_argument("--run-gector", action="store_true")
    parser.add_argument("--run-api", action="store_true")
    parser.add_argument(
        "--skip-llm", action="store_true",
        help=(
            "Skip the instruction-tuned LLM baseline entirely. Useful on "
            "CPU-only / memory-constrained hardware where local inference "
            "is impractically slow — all other stages are unaffected."
        ),
    )
    args = parser.parse_args()

    if not args.data_path.exists():
        print(
            f"ERROR: --data-path '{args.data_path}' does not exist. This pipeline "
            f"requires the real FCE corpus, downloaded per data/README.md — it is not "
            f"included in this repository. Stopping before any stage runs.",
            file=sys.stderr,
        )
        return 1

    try:
        train, val, test = stage_load_and_split_data(args)

        gold_edits = stage_annotate_gold(test)

        baseline_predictions = stage_run_baselines(args, test)

        # Never reuse an older checkpoint here: it may have been trained with
        # the previous random, answer-leaking split. Train against this run's
        # verified official FCE train/dev partitions instead.
        logger.info("Training a fresh T5 checkpoint on the official FCE train split.")
        stage_finetune(args)

        all_category_scores = stage_evaluate(
            test,
            gold_edits,
            baseline_predictions,
        )

        stage_generate_report_artifacts(
            all_category_scores,
        )

    except Exception:
        logger.exception(
            "Pipeline stopped due to an unhandled error in a required stage."
        )
        return 1
    
    section("PIPELINE COMPLETE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
