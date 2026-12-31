"""GECToR baseline runner (inference-only, per ADR 0005).

VERIFICATION STATUS — read before running
-------------------------------------------
Written against the confirmed public API of the unofficial `gotutiyan/gector`
PyTorch implementation of GECToR (Omelianchuk et al., 2020, BEA Workshop),
verified via its own README/documentation. **This module has not been
executed** — `gector` requires a git-based install and a manually downloaded
vocabulary file (see below), neither available in the development sandbox.

Setup required before running (not automated, since it involves a one-time
external file download):

    pip install git+https://github.com/gotutiyan/gector
    mkdir -p data
    wget -O data/verb-form-vocab.txt \\
        https://github.com/grammarly/gector/raw/master/data/verb-form-vocab.txt

Per ADR 0005, this model is evaluated with its publicly released pretrained
weights only — no fine-tuning is performed here.
"""

from __future__ import annotations

import logging
from pathlib import Path

from l1_gec.data.schema import LearnerRecord

logger = logging.getLogger(__name__)

DEFAULT_VERB_VOCAB_PATH = Path("data/verb-form-vocab.txt")


class GECToRSetupError(RuntimeError):
    """Raised when GECToR's required external files/package are missing."""


def load_gector_model(
    checkpoint: str = "gotutiyan/gector-roberta-base-5k",
    verb_vocab_path: Path | str = DEFAULT_VERB_VOCAB_PATH,
):
    """Load a pretrained GECToR model, tokenizer, and verb-form dictionary.

    Parameters
    ----------
    checkpoint:
        A HuggingFace Hub model ID for a GECToR checkpoint published by
        gotutiyan/gector (e.g., the default, confirmed via its README).
        Per its license, these checkpoints are for non-commercial use.
    verb_vocab_path:
        Local path to ``verb-form-vocab.txt``, required by GECToR's
        verb-form transformation tags and not bundled with the pip package.

    Returns
    -------
    tuple
        ``(model, tokenizer, encode_fn, decode_fn, device)``.

    Raises
    ------
    ImportError
        If the ``gector`` package is not installed.
    GECToRSetupError
        If ``verb_vocab_path`` does not exist locally.
    """
    try:
        import torch
        from gector import GECToR, load_verb_dict
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "The 'gector' package is required but not installed. Install with: "
            "pip install git+https://github.com/gotutiyan/gector"
        ) from exc

    resolved_vocab_path = Path(verb_vocab_path)
    if not resolved_vocab_path.is_file():
        raise GECToRSetupError(
            f"Verb-form vocabulary not found at '{resolved_vocab_path}'. Download it with:\n"
            f"  mkdir -p {resolved_vocab_path.parent}\n"
            f"  wget -O {resolved_vocab_path} "
            f"https://github.com/grammarly/gector/raw/master/data/verb-form-vocab.txt"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GECToR.from_pretrained(checkpoint).to(device)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    encode_fn, decode_fn = load_verb_dict(str(resolved_vocab_path))

    logger.info("Loaded GECToR checkpoint %r on device=%s", checkpoint, device)
    return model, tokenizer, encode_fn, decode_fn, device


def run_gector_inference(
    records: list[LearnerRecord],
    checkpoint: str = "gotutiyan/gector-roberta-base-5k",
    verb_vocab_path: Path | str = DEFAULT_VERB_VOCAB_PATH,
    n_iteration: int = 5,
    batch_size: int = 32,
) -> list[str]:
    """Run GECToR inference on a batch of records' source text.

    Parameters
    ----------
    records:
        Records whose ``source_text`` will be corrected. ``target_text``
        is not used here (this is inference, not training) but is expected
        to be used by the caller for subsequent evaluation.
    checkpoint, verb_vocab_path:
        See :func:`load_gector_model`.
    n_iteration:
        Number of GECToR's iterative correction rounds (its own default is 5).
    batch_size:
        Inference batch size.

    Returns
    -------
    list[str]
        GECToR's corrected sentence for each input record, in the same order.

    Raises
    ------
    ImportError, GECToRSetupError
        See :func:`load_gector_model`.
    """
    from gector import predict

    model, tokenizer, encode_fn, decode_fn, _device = load_gector_model(checkpoint, verb_vocab_path)

    source_texts = [r.source_text for r in records]
    logger.info("Running GECToR inference on %d records...", len(source_texts))

    corrected = predict(
        model,
        tokenizer,
        source_texts,
        encode_fn,
        decode_fn,
        keep_confidence=0.0,
        min_error_prob=0.0,
        n_iteration=n_iteration,
        batch_size=batch_size,
    )

    logger.info("GECToR inference complete.")
    return corrected
