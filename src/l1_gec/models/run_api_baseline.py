"""Commercial/API baseline runner (inference-only, optional, per ADR 0005).

VERIFICATION STATUS
--------------------
The prompt-formatting logic is pure Python and fully testable (see
tests/test_run_api_baseline.py). The actual API call requires a valid
``OPENAI_API_KEY`` and network access, so it has not been executed here.

This baseline is explicitly optional (``enabled: false`` by default in
configs/experiment_configs/eval_api.yaml) — H1/H2 (docs/RESEARCH_SPEC.md,
Section 2) are already testable via the GECToR and instruction-tuned LLM
baselines without this one. Only enable it if the cost estimate in the
config has been reviewed.
"""

from __future__ import annotations

import logging
import os

from l1_gec.data.schema import LearnerRecord

logger = logging.getLogger(__name__)


class APIBaselineDisabledError(RuntimeError):
    """Raised when attempting to run this baseline while it's disabled in config."""


class MissingAPIKeyError(RuntimeError):
    """Raised when the configured environment variable has no API key set."""


def build_api_prompt(source_text: str, prompt_template: str) -> str:
    """Format the correction prompt for the API call.

    Pure string formatting, kept separate from the API-calling code so it's
    testable without network access or an API key.
    """
    return prompt_template.format(source_text=source_text)


def get_api_key(env_var_name: str) -> str:
    """Read the API key from the configured environment variable.

    Never reads a hardcoded key or a key from a config file — per standard
    security practice and this project's config
    (``configs/experiment_configs/eval_api.yaml``'s ``api_key_env_var``
    field), API keys live only in environment variables.

    Raises
    ------
    MissingAPIKeyError
        If the environment variable is unset or empty.
    """
    key = os.environ.get(env_var_name, "")
    if not key:
        raise MissingAPIKeyError(
            f"Environment variable '{env_var_name}' is not set. Set it before "
            f"running this baseline: export {env_var_name}=<your-key>"
        )
    return key


def run_api_baseline_inference(
    records: list[LearnerRecord],
    config: dict,
) -> list[str]:
    """Run the commercial API baseline on a batch of records.

    Parameters
    ----------
    records:
        Records whose ``source_text`` will be corrected.
    config:
        The loaded ``configs/experiment_configs/eval_api.yaml`` dict.

    Returns
    -------
    list[str]
        Model corrections, one per record, in order.

    Raises
    ------
    APIBaselineDisabledError
        If ``config["enabled"]`` is not ``True`` — this baseline must be
        explicitly opted into, since it costs real money (see
        ``cost_control`` in the config).
    MissingAPIKeyError
        If the configured API key environment variable is unset.
    """
    if not config.get("enabled", False):
        raise APIBaselineDisabledError(
            "This baseline is disabled in config (enabled: false). Review "
            "the cost estimate in configs/experiment_configs/eval_api.yaml "
            "and set enabled: true deliberately before running."
        )

    model_cfg = config["model"]
    api_key = get_api_key(model_cfg["api_key_env_var"])

    max_requests = config.get("cost_control", {}).get("max_requests")
    if max_requests is not None and len(records) > max_requests:
        logger.warning(
            "Requested %d records but cost_control.max_requests=%d; "
            "truncating to avoid exceeding the configured budget.",
            len(records),
            max_requests,
        )
        records = records[:max_requests]

    import openai

    client = openai.OpenAI(api_key=api_key)
    prompt_template = config["prompting"]["prompt_template"]

    corrections: list[str] = []
    for record in records:
        prompt = build_api_prompt(record.source_text, prompt_template)
        response = client.chat.completions.create(
            model=model_cfg["model_name"],
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,  # deterministic-as-possible for reproducibility
        )
        corrections.append(response.choices[0].message.content.strip())

    logger.info("API baseline inference complete on %d records.", len(corrections))
    return corrections
