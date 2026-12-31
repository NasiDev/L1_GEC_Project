"""Unit tests for l1_gec.models.finetune_encoder_decoder.

Split deliberately into two classes:
- TestDependencyFreeLogic: no torch/transformers needed, executed during
  development (see IMPLEMENTATION_STATUS.md for the manual run this mirrors).
- TestTrainingRequiresTorch: gated with pytest.importorskip("torch"); these
  exercise build_training_arguments, tokenize_records, and run_training,
  none of which have been executed in the development sandbox.
"""

from __future__ import annotations

import csv
import json

import pytest

from l1_gec.models.finetune_encoder_decoder import (
    TrainingConfigError,
    _append_to_comparison_table,
    _require,
    load_l1_profile,
)


class TestRequireHelper:
    def test_navigates_nested_keys_successfully(self) -> None:
        config = {"a": {"b": {"c": 42}}}
        assert _require(config, "a", "b", "c") == 42

    def test_single_level_key(self) -> None:
        assert _require({"x": 1}, "x") == 1

    def test_missing_top_level_key_raises_with_clear_path(self) -> None:
        with pytest.raises(TrainingConfigError, match="a"):
            _require({}, "a")

    def test_missing_nested_key_raises_with_full_path(self) -> None:
        with pytest.raises(TrainingConfigError, match=r"a\.b\.missing"):
            _require({"a": {"b": {}}}, "a", "b", "missing")

    def test_non_dict_intermediate_value_raises(self) -> None:
        with pytest.raises(TrainingConfigError):
            _require({"a": "not_a_dict"}, "a", "b")


class TestLoadL1Profile:
    def test_loads_turkish_profile_with_correct_l1_code(self) -> None:
        config = {"l1_profile": "configs/l1_profiles/turkish.yaml"}
        profile = load_l1_profile(config)
        assert profile["l1_code"] == "tur"
        assert profile["status"] == "implemented"

    def test_missing_l1_profile_key_raises(self) -> None:
        with pytest.raises(TrainingConfigError):
            load_l1_profile({})


class TestAppendToComparisonTable:
    def test_creates_file_with_header_on_first_call(self, tmp_path) -> None:
        results_file = tmp_path / "results.csv"
        _append_to_comparison_table(results_file, "model_a", tmp_path / "exp1", {"loss": 1.0})

        with results_file.open() as f:
            rows = list(csv.reader(f))
        assert rows[0] == ["model_name", "experiment_dir", "metrics_json"]
        assert len(rows) == 2

    def test_appends_without_duplicating_header(self, tmp_path) -> None:
        results_file = tmp_path / "results.csv"
        _append_to_comparison_table(results_file, "model_a", tmp_path / "exp1", {"loss": 1.0})
        _append_to_comparison_table(results_file, "model_b", tmp_path / "exp2", {"loss": 0.5})

        with results_file.open() as f:
            rows = list(csv.reader(f))
        assert len(rows) == 3  # header + 2 data rows
        assert sum(1 for r in rows if r == ["model_name", "experiment_dir", "metrics_json"]) == 1

    def test_metrics_are_recoverable_via_json(self, tmp_path) -> None:
        results_file = tmp_path / "results.csv"
        metrics = {"eval_loss": 1.23, "test_bleu": 45.6, "nested": {"a": 1}}
        _append_to_comparison_table(results_file, "model_a", tmp_path / "exp1", metrics)

        with results_file.open() as f:
            rows = list(csv.reader(f))
        recovered = json.loads(rows[1][2])
        assert recovered == metrics

    def test_different_models_can_have_different_metric_keys(self, tmp_path) -> None:
        """This is exactly why metrics are stored as JSON rather than fixed
        CSV columns — different model types (fine-tuned vs. baseline) will
        report different metric sets once Step 4's baseline evaluation is
        implemented."""
        results_file = tmp_path / "results.csv"
        _append_to_comparison_table(
            results_file, "t5_finetuned", tmp_path / "e1", {"eval_loss": 1.0}
        )
        _append_to_comparison_table(
            results_file, "gector_baseline", tmp_path / "e2", {"errant_f0_5": 0.65}
        )

        with results_file.open() as f:
            rows = list(csv.reader(f))
        assert json.loads(rows[1][2]) == {"eval_loss": 1.0}
        assert json.loads(rows[2][2]) == {"errant_f0_5": 0.65}


# ---------------------------------------------------------------------------
# Everything below requires torch/transformers/datasets, none of which are
# installed in the development sandbox (confirmed via direct pip install
# attempt — see IMPLEMENTATION_STATUS.md). These tests are gated so they
# skip cleanly rather than fail where the ML stack isn't present.
# ---------------------------------------------------------------------------
torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from l1_gec.data.schema import LearnerRecord  # noqa: E402
from l1_gec.models.finetune_encoder_decoder import (  # noqa: E402
    build_training_arguments,
    tokenize_records,
)


class TestBuildTrainingArguments:
    def test_reads_all_values_from_config_not_hardcoded(self, tmp_path) -> None:
        config = {
            "training": {
                "learning_rate": 1e-4,
                "per_device_train_batch_size": 4,
                "per_device_eval_batch_size": 4,
                "gradient_accumulation_steps": 1,
                "num_train_epochs": 2,
                "weight_decay": 0.01,
                "warmup_ratio": 0.05,
                "seed": 123,
                "fp16": False,
            },
            "logging": {"tracking_backend": None, "log_every_n_steps": 5},
        }
        args = build_training_arguments(config, tmp_path)
        assert args.learning_rate == 1e-4
        assert args.seed == 123
        assert args.logging_steps == 5

    def test_fp16_falls_back_to_false_without_cuda(self, tmp_path) -> None:
        config = {
            "training": {
                "learning_rate": 1e-4,
                "per_device_train_batch_size": 4,
                "per_device_eval_batch_size": 4,
                "gradient_accumulation_steps": 1,
                "num_train_epochs": 1,
                "weight_decay": 0.0,
                "warmup_ratio": 0.0,
                "seed": 1,
                "fp16": True,
            },
            "logging": {},
        }
        args = build_training_arguments(config, tmp_path)
        if not torch.cuda.is_available():
            assert args.fp16 is False


class TestTokenizeRecords:
    def test_produces_dataset_with_labels(self) -> None:
        from transformers import T5Tokenizer

        tokenizer = T5Tokenizer.from_pretrained("t5-small")
        records = [
            LearnerRecord(
                record_id="1", l1_code="tur", source_text="I am go.", target_text="I am going."
            ),
        ]
        dataset = tokenize_records(records, tokenizer, task_prefix="grammar: ", max_length=16)
        assert "input_ids" in dataset.column_names
        assert "labels" in dataset.column_names
        assert len(dataset) == 1
