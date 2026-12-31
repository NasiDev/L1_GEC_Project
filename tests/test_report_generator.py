"""Unit tests for l1_gec.reporting.report_generator.

Uses hand-constructed synthetic log_history data, structurally matching what
transformers.Trainer produces, but NOT from a real training run (no model
has been trained yet — see IMPLEMENTATION_STATUS.md). These tests were
executed during development, since matplotlib (unlike torch/transformers)
is available in the dev sandbox.
"""

# Ruff I001 repeatedly flags this valid first-party import block.
# Keep imports explicit and scope the suppression to this test module.
# ruff: noqa: I001


from __future__ import annotations

from l1_gec.reporting.report_generator import (
    EmptyLogHistoryError,
    plot_training_curves,
    render_bootstrap_summary_markdown,
    render_comparison_table_markdown,
)

SYNTHETIC_LOG_HISTORY = [
    {"epoch": 1, "loss": 2.5},
    {"epoch": 1, "eval_loss": 2.3},
    {"epoch": 2, "loss": 1.8},
    {"epoch": 2, "eval_loss": 1.9},
    {"epoch": 3, "loss": 1.2},
    {"epoch": 3, "eval_loss": 1.6},
]


class TestPlotTrainingCurves:
    def test_creates_a_file_at_the_given_path(self, tmp_path) -> None:
        output_path = tmp_path / "curve.png"
        result = plot_training_curves(SYNTHETIC_LOG_HISTORY, output_path)
        assert result == output_path
        assert output_path.is_file()
        assert output_path.stat().st_size > 0

    def test_creates_parent_directories_if_missing(self, tmp_path) -> None:
        output_path = tmp_path / "nested" / "dir" / "curve.png"
        plot_training_curves(SYNTHETIC_LOG_HISTORY, output_path)
        assert output_path.is_file()

    def test_train_loss_only_still_produces_a_plot(self, tmp_path) -> None:
        train_only = [{"epoch": 1, "loss": 2.5}, {"epoch": 2, "loss": 1.8}]
        output_path = tmp_path / "train_only.png"
        plot_training_curves(train_only, output_path)
        assert output_path.is_file()

    def test_eval_loss_only_still_produces_a_plot(self, tmp_path) -> None:
        eval_only = [{"epoch": 1, "eval_loss": 2.3}, {"epoch": 2, "eval_loss": 1.9}]
        output_path = tmp_path / "eval_only.png"
        plot_training_curves(eval_only, output_path)
        assert output_path.is_file()

    def test_empty_log_history_raises(self, tmp_path) -> None:
        import pytest

        with pytest.raises(EmptyLogHistoryError):
            plot_training_curves([], tmp_path / "empty.png")

    def test_log_history_with_irrelevant_keys_only_raises(self, tmp_path) -> None:
        import pytest

        """Entries with neither 'loss' nor 'eval_loss' (e.g., only
        learning-rate logs) should be treated as having nothing to plot."""
        with pytest.raises(EmptyLogHistoryError):
            plot_training_curves([{"epoch": 1, "learning_rate": 0.0003}], tmp_path / "lr_only.png")


class TestRenderComparisonTableMarkdown:
    def test_missing_file_returns_honest_placeholder_not_fabricated_data(self, tmp_path) -> None:
        result = render_comparison_table_markdown(tmp_path / "does_not_exist.csv")
        assert "No results available yet" in result
        assert "|" not in result  # must not resemble a table with fake rows

    def test_empty_file_with_header_only_returns_placeholder(self, tmp_path) -> None:
        csv_path = tmp_path / "empty.csv"
        csv_path.write_text("system,category,f0_5\n")
        result = render_comparison_table_markdown(csv_path)
        assert "contains no rows yet" in result

    def test_real_rows_render_as_valid_markdown_table(self, tmp_path) -> None:
        csv_path = tmp_path / "results.csv"
        csv_path.write_text(
            "system,category,f0_5\n"
            "t5_finetuned,article_omission,0.75\n"
            "gector_baseline,article_omission,0.38\n"
        )
        result = render_comparison_table_markdown(csv_path)
        assert "| system | category | f0_5 |" in result
        assert "| t5_finetuned | article_omission | 0.75 |" in result
        assert "| gector_baseline | article_omission | 0.38 |" in result


class TestRenderBootstrapSummaryMarkdown:
    def test_empty_dict_returns_honest_placeholder(self) -> None:
        result = render_bootstrap_summary_markdown({})
        assert "No bootstrap significance results" in result

    def test_real_result_includes_exploratory_label(self) -> None:
        from l1_gec.evaluation.bootstrap_significance import BootstrapResult

        result = BootstrapResult(
            observed_difference=0.37, ci_lower=0.10, ci_upper=0.60, n_iterations=1000
        )
        rendered = render_bootstrap_summary_markdown({"t5 vs gector": result})
        assert "exploratory" in rendered
        assert "t5 vs gector" in rendered
        assert "+0.3700" in rendered

    def test_multiple_comparisons_all_rendered(self) -> None:
        from l1_gec.evaluation.bootstrap_significance import BootstrapResult

        r1 = BootstrapResult(
            observed_difference=0.1, ci_lower=-0.05, ci_upper=0.25, n_iterations=1000
        )
        r2 = BootstrapResult(
            observed_difference=-0.2, ci_lower=-0.4, ci_upper=-0.05, n_iterations=1000
        )
        rendered = render_bootstrap_summary_markdown({"a vs b": r1, "a vs c": r2})
        assert "a vs b" in rendered
        assert "a vs c" in rendered
