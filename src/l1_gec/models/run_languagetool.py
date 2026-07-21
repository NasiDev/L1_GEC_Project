from __future__ import annotations

from typing import List

import language_tool_python


def run_languagetool_inference(test_records: list) -> List[str]:
    """
    Run LanguageTool as a grammatical-error-correction baseline.

    Parameters
    ----------
    test_records
        List of LearnerRecord objects.

    Returns
    -------
    list[str]
        Corrected sentences.
    """

    tool = language_tool_python.LanguageTool("en-US")

    predictions = []

    for record in test_records:
        corrected = tool.correct(record.source_text)
        predictions.append(corrected)

    return predictions