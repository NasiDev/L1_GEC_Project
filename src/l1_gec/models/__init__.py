"""Model runners for l1-gec.

Implemented (Step 4): :mod:`l1_gec.models.finetune_encoder_decoder` —
T5-base fine-tuning, the one trained model in this study (ADR 0005), and
:mod:`l1_gec.models.experiment_utils` — reproducible seeding and
experiment-directory management.

Implemented (Step 5, inference-only baselines per ADR 0005):
- :mod:`l1_gec.models.run_gector` — GECToR pretrained-checkpoint inference.
  Verified checkpoint/API via the gotutiyan/gector project's own
  documentation; execution itself not run (requires a git-installed
  package + manually downloaded vocab file).
- :mod:`l1_gec.models.run_instruct_llm` — instruction-tuned LLM zero/few-shot
  inference. Prompt-construction logic fully verified; model-calling code
  requires torch/transformers, not executed.
- :mod:`l1_gec.models.run_api_baseline` — optional commercial/API baseline.
  Safety-gating logic (disabled-by-default, API-key-from-env-only) fully
  verified; the actual API call requires a real key, not executed.

**Verification status overall:** dependency-free logic across all Step 4-5
modules was executed and verified during development. Every torch/spaCy/
gector/API-dependent code path requires your local environment — see
IMPLEMENTATION_STATUS.md and scripts/verify_baselines.py.
"""

from __future__ import annotations

from l1_gec.models.experiment_utils import (
    create_experiment_dir,
    load_experiment_config,
    save_config_snapshot,
    save_metrics_summary,
    set_seed,
)
from l1_gec.models.finetune_encoder_decoder import (
    TrainingConfigError,
    load_l1_profile,
    run_training,
)
from l1_gec.models.run_api_baseline import (
    APIBaselineDisabledError,
    MissingAPIKeyError,
    build_api_prompt,
    get_api_key,
)
from l1_gec.models.run_gector import GECToRSetupError
from l1_gec.models.run_instruct_llm import build_prompt, extract_correction

__all__ = [
    "set_seed",
    "create_experiment_dir",
    "save_config_snapshot",
    "save_metrics_summary",
    "load_experiment_config",
    "TrainingConfigError",
    "load_l1_profile",
    "run_training",
    "GECToRSetupError",
    "build_prompt",
    "extract_correction",
    "APIBaselineDisabledError",
    "MissingAPIKeyError",
    "build_api_prompt",
    "get_api_key",
]
