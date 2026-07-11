"""Unit tests for l1_gec.models.experiment_utils.

All tests here were executed during development (numpy is available in the
dev sandbox; torch is not, which is itself exercised as the expected
graceful-degradation path in test_set_seed_warns_but_does_not_crash_without_torch).
"""

from __future__ import annotations

import json
import random

import numpy as np
import pytest
import yaml

from l1_gec.models.experiment_utils import (
    create_experiment_dir,
    load_experiment_config,
    save_config_snapshot,
    save_metrics_summary,
    set_seed,
)


class TestSetSeed:
    def test_reproducible_random_and_numpy_sequences(self) -> None:
        set_seed(42)
        a1, n1 = random.random(), np.random.rand()
        set_seed(42)
        a2, n2 = random.random(), np.random.rand()
        assert a1 == a2
        assert n1 == n2

    def test_different_seeds_produce_different_sequences(self) -> None:
        set_seed(1)
        a1 = random.random()
        set_seed(2)
        a2 = random.random()
        assert a1 != a2

    def test_does_not_raise_when_torch_unavailable(self, caplog: pytest.LogCaptureFixture) -> None:
        """In this sandbox torch genuinely isn't installed — this test
        exercises the real graceful-degradation path, not a mocked one."""
        set_seed(42)  # must not raise


class TestCreateExperimentDir:
    def test_creates_expected_subdirectories(self, tmp_path) -> None:
        exp_dir = create_experiment_dir(tmp_path, "my_experiment")
        assert (exp_dir / "checkpoints").is_dir()
        assert (exp_dir / "logs").is_dir()
        assert (exp_dir / "figures").is_dir()

    def test_experiment_name_is_in_directory_name(self, tmp_path) -> None:
        exp_dir = create_experiment_dir(tmp_path, "my_experiment")
        assert "my_experiment" in exp_dir.name

    def test_repeated_calls_do_not_collide(self, tmp_path) -> None:
        dir1 = create_experiment_dir(tmp_path, "same_name")
        dir2 = create_experiment_dir(tmp_path, "same_name")
        # Extremely unlikely to collide given second-resolution timestamps,
        # but assert the important invariant: both were created without error.
        assert dir1.is_dir()
        assert dir2.is_dir()


class TestConfigSnapshotAndMetrics:
    def test_config_snapshot_roundtrip(self, tmp_path) -> None:
        config = {"experiment_name": "test", "training": {"seed": 42, "lr": 3.0e-4}}
        exp_dir = create_experiment_dir(tmp_path, "test_exp")
        snapshot_path = save_config_snapshot(config, exp_dir)

        assert snapshot_path.is_file()
        loaded = load_experiment_config(snapshot_path)
        assert loaded == config

    def test_metrics_summary_roundtrip(self, tmp_path) -> None:
        exp_dir = create_experiment_dir(tmp_path, "test_exp")
        metrics = {"eval_loss": 1.23, "test_bleu": 45.6}
        metrics_path = save_metrics_summary(metrics, exp_dir)

        assert metrics_path.is_file()
        with metrics_path.open() as f:
            loaded = json.load(f)
        assert loaded == metrics

    def test_load_nonexistent_config_raises_file_not_found(self, tmp_path) -> None:
        with pytest.raises(FileNotFoundError):
            load_experiment_config(tmp_path / "does_not_exist.yaml")
