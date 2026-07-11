"""Unit tests for l1_gec.models.run_api_baseline.

All tests here are genuinely executed (pure string/env-var logic, no
network or API key needed) — see IMPLEMENTATION_STATUS.md.
"""

from __future__ import annotations

import pytest

from l1_gec.data.schema import LearnerRecord
from l1_gec.models.run_api_baseline import (
    APIBaselineDisabledError,
    MissingAPIKeyError,
    build_api_prompt,
    get_api_key,
    run_api_baseline_inference,
)


class TestBuildAPIPrompt:
    def test_substitutes_source_text(self) -> None:
        assert build_api_prompt("I am go.", "Fix: {source_text}") == "Fix: I am go."


class TestGetAPIKey:
    def test_missing_env_var_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("TEST_API_KEY_VAR_XYZ", raising=False)
        with pytest.raises(MissingAPIKeyError):
            get_api_key("TEST_API_KEY_VAR_XYZ")

    def test_present_env_var_returns_value(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("TEST_API_KEY_VAR_XYZ", "sk-fake-for-testing")
        assert get_api_key("TEST_API_KEY_VAR_XYZ") == "sk-fake-for-testing"

    def test_empty_string_env_var_treated_as_missing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("TEST_API_KEY_VAR_XYZ", "")
        with pytest.raises(MissingAPIKeyError):
            get_api_key("TEST_API_KEY_VAR_XYZ")


class TestRunAPIBaselineInferenceGating:
    """These test the safety gates ONLY — no real API call is ever made in
    these tests, since disabled=False (the default) or a missing key both
    raise before any network code executes."""

    def test_disabled_config_raises_before_any_network_call(self) -> None:
        records = [LearnerRecord(record_id="1", l1_code="tur", source_text="x", target_text="y")]
        with pytest.raises(APIBaselineDisabledError):
            run_api_baseline_inference(records, {"enabled": False})

    def test_enabled_but_missing_key_raises_before_any_network_call(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("TEST_MISSING_KEY_VAR", raising=False)
        records = [LearnerRecord(record_id="1", l1_code="tur", source_text="x", target_text="y")]
        config = {"enabled": True, "model": {"api_key_env_var": "TEST_MISSING_KEY_VAR"}}
        with pytest.raises(MissingAPIKeyError):
            run_api_baseline_inference(records, config)
