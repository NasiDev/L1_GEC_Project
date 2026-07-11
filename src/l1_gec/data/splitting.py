"""Train/validation/test splitting for learner-corpus records.

Kept separate from the training script (`finetune_encoder_decoder.py`) so
this logic — which has no dependency on torch/transformers — can be unit
tested independently in any environment, including one without the ML
stack installed (see tests/test_splitting.py).
"""

from __future__ import annotations

import logging
import random
from collections import defaultdict

from l1_gec.data.schema import LearnerRecord

logger = logging.getLogger(__name__)


class SplitConfigError(ValueError):
    """Raised when split fractions or inputs are invalid."""


def split_records(
    records: list[LearnerRecord],
    train_frac: float,
    val_frac: float,
    test_frac: float,
    seed: int,
    stratify_by: str | None = "cefr_level",
) -> tuple[list[LearnerRecord], list[LearnerRecord], list[LearnerRecord]]:
    """Split records into train/validation/test sets, optionally stratified.

    Parameters
    ----------
    records:
        The full set of records to split (e.g., all Turkish-FCE records
        for one L1 profile).
    train_frac, val_frac, test_frac:
        Split proportions. Must sum to 1.0 (within floating-point tolerance).
        Matches ``configs/experiment_configs/finetune_t5.yaml``'s
        ``data.train_split`` / ``val_split`` / ``test_split`` fields —
        pass those values directly rather than hardcoding here (ADR 0004).
    seed:
        Random seed for reproducible splitting. The same seed with the
        same input records always produces the same split.
    stratify_by:
        Name of a :class:`LearnerRecord` attribute to stratify by (e.g.,
        ``"cefr_level"``). Records are grouped by this attribute's value
        and each group is split proportionally, so the resulting splits
        have a similar distribution of that attribute. If ``None``, or if
        the attribute is missing/``None`` for all records, falls back to
        a single unstratified split (logged as a warning, not silent).

    Returns
    -------
    tuple[list[LearnerRecord], list[LearnerRecord], list[LearnerRecord]]
        ``(train_records, val_records, test_records)``.

    Raises
    ------
    SplitConfigError
        If the fractions don't sum to ~1.0, if any fraction is negative,
        or if ``records`` is empty.
    """
    if not records:
        raise SplitConfigError("Cannot split an empty list of records.")

    total_frac = train_frac + val_frac + test_frac
    if not (0.999 <= total_frac <= 1.001):
        raise SplitConfigError(
            f"train_frac + val_frac + test_frac must sum to 1.0, got {total_frac} "
            f"(train={train_frac}, val={val_frac}, test={test_frac})."
        )
    if min(train_frac, val_frac, test_frac) < 0:
        raise SplitConfigError("Split fractions must be non-negative.")

    rng = random.Random(seed)

    groups: dict[str | None, list[LearnerRecord]]
    if stratify_by is None:
        groups = {"__all__": list(records)}
    else:
        groups = defaultdict(list)
        for record in records:
            key = getattr(record, stratify_by, None)
            if key is None:
                key = getattr(record, "metadata", {}).get(stratify_by)
            groups[key].append(record)

        if len(groups) == 1 and None in groups:
            logger.warning(
                "stratify_by=%r requested but no record has this attribute set; "
                "falling back to a single unstratified split.",
                stratify_by,
            )

    train: list[LearnerRecord] = []
    val: list[LearnerRecord] = []
    test: list[LearnerRecord] = []

    for key, group in groups.items():
        shuffled = list(group)
        rng.shuffle(shuffled)
        n = len(shuffled)

        n_train = round(n * train_frac)
        n_val = round(n * val_frac)
        # Remainder goes to test, to guarantee every record is assigned
        # exactly once even with rounding (rather than n_train + n_val + n_test
        # potentially over/under-shooting n due to independent rounding).
        n_test = n - n_train - n_val

        if n < 3 and stratify_by is not None:
            logger.debug(
                "Stratum %r has only %d record(s); proportional split may be "
                "degenerate (e.g., all going to one split).",
                key, n,
            )

        train.extend(shuffled[:n_train])
        val.extend(shuffled[n_train : n_train + n_val])
        test.extend(shuffled[n_train + n_val :])
        assert n_train + n_val + n_test == n  # noqa: S101 — internal invariant, not user input

    # Shuffle the final concatenated lists so records aren't grouped by
    # stratum in memory order (irrelevant for training correctness, but
    # avoids accidental order-dependent bugs downstream).
    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)

    logger.info(
        "Split %d records into train=%d, val=%d, test=%d (stratify_by=%r, seed=%d).",
        len(records), len(train), len(val), len(test), stratify_by, seed,
    )

    return train, val, test
