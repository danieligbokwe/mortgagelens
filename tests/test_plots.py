"""Tests for mortgagelens.plots: each chart draws one labeled bar per group or step, or one
curve per model.

Charts are drawn on matplotlib's Agg backend, which renders without a screen. The tables come
from the real-row fixture (see tests/conftest.py).
"""

import matplotlib.pyplot as plt
import pandas as pd
import pytest
from matplotlib.colors import to_hex

from mortgagelens import clean, config, eda, evaluate, fairness, features, plots, train


@pytest.fixture(autouse=True)
def agg_backend():
    """Draw without a screen, and close every figure after each test."""
    plt.switch_backend("Agg")
    yield
    plt.close("all")


def test_plot_denial_rates_draws_one_labeled_bar_per_group(lar_clean):
    rates = eda.denial_rate_by(lar_clean, lar_clean["loan_type"], config.LOAN_TYPE_LABELS)

    ax = plots.plot_denial_rates(
        lar_clean, rates, "Title", "Loan type", highlight=("FHA",), comparison=("Conventional",)
    )

    bars = ax.containers[0]
    assert len(bars) == len(rates)
    assert [label.get_text() for label in ax.get_yticklabels()] == rates.index.tolist()
    expected_labels = [
        f"{rate:.1%} of {count:,}"
        for rate, count in zip(rates["denial_rate"], rates["applications"], strict=True)
    ]
    assert [text.get_text() for text in ax.texts] == expected_labels
    colors = dict(zip(rates.index, [to_hex(bar.get_facecolor()) for bar in bars], strict=True))
    assert colors["FHA"] == plots.ACCENT_COLOR
    assert colors["Conventional"] == plots.COMPARISON_COLOR
    assert colors["VA"] == plots.CONTEXT_COLOR


def test_plot_cleaning_funnel_draws_one_bar_per_step(lar_staged):
    funnel = clean.cleaning_funnel(lar_staged)

    ax = plots.plot_cleaning_funnel(funnel)

    bars = ax.containers[0]
    assert len(bars) == len(funnel)
    assert [label.get_text() for label in ax.get_yticklabels()] == funnel.index.tolist()
    assert to_hex(bars[-1].get_facecolor()) == plots.ACCENT_COLOR
    assert f"{funnel['rows_left'].iloc[-1]:,}" in ax.get_title(loc="left")


def test_plot_denial_rates_names_the_overall_rate(lar_clean):
    rates = eda.denial_rate_by(lar_clean, lar_clean["loan_type"], config.LOAN_TYPE_LABELS)

    default_ax = plots.plot_denial_rates(lar_clean, rates, "Title", "Loan type")
    named_ax = plots.plot_denial_rates(
        lar_clean, rates, "Title", "Loan type", overall_label="all home purchases"
    )

    overall_rate = f"{lar_clean['denied'].mean():.1%}"
    assert default_ax.get_xlabel() == f"Denial rate (dashed line: all applications, {overall_rate})"
    assert "all home purchases" in named_ax.get_xlabel()


def test_plot_denial_rates_draws_on_given_axes(lar_clean):
    _, (left_ax, right_ax) = plt.subplots(1, 2)
    purpose_rates = eda.denial_rate_by(lar_clean, lar_clean["loan_purpose"])
    type_rates = eda.denial_rate_by(lar_clean, lar_clean["loan_type"])

    plots.plot_denial_rates(lar_clean, purpose_rates, "Purpose", "Loan purpose", ax=left_ax)
    plots.plot_denial_rates(lar_clean, type_rates, "Type", "Loan type", ax=right_ax)

    assert len(plt.get_fignums()) == 1
    assert len(left_ax.containers[0]) == len(purpose_rates)
    assert len(right_ax.containers[0]) == len(type_rates)


def test_plot_score_bars_puts_the_largest_score_on_top_with_the_reference_line(lar_clean):
    rates = eda.denial_rate_by(lar_clean, lar_clean["loan_type"], config.LOAN_TYPE_LABELS)
    scores = rates["denial_rate"]
    overall = lar_clean["denied"].mean()

    ax = plots.plot_score_bars(
        scores, "Title", "Denial rate", highlight=("FHA",), reference=overall, reference_label="all"
    )

    largest_first = scores.sort_values(ascending=False)
    assert [label.get_text() for label in ax.get_yticklabels()] == largest_first.index.tolist()
    assert [text.get_text() for text in ax.texts] == [f"{rate:.3f}" for rate in largest_first]
    bar_colors = [to_hex(bar.get_facecolor()) for bar in ax.containers[0]]
    colors = dict(zip(largest_first.index, bar_colors, strict=True))
    assert colors["FHA"] == plots.ACCENT_COLOR
    assert colors["Conventional"] == plots.CONTEXT_COLOR
    assert ax.lines[0].get_xdata()[0] == overall
    assert f"all, {overall:.3f}" in ax.get_xlabel()


def test_plot_calibration_before_after_draws_both_curves_and_the_diagonal(lar_clean):
    X, y = features.split_features_target(lar_clean)
    tables = [
        evaluate.calibration_table(
            y, train.build_logit_pipeline(weight).fit(X, y).predict_proba(X)[:, 1]
        )
        for weight in [None, "balanced"]
    ]

    ax = plots.plot_calibration_before_after(*tables, "Title")

    diagonal, before_line, after_line = ax.lines
    assert to_hex(before_line.get_color()) == plots.COMPARISON_COLOR
    assert to_hex(after_line.get_color()) == plots.ACCENT_COLOR
    assert list(after_line.get_xdata()) == tables[1]["mean_predicted"].tolist()
    top = max(table[["mean_predicted", "observed_rate"]].to_numpy().max() for table in tables)
    assert diagonal.get_xdata()[-1] == top


def _rates_with_intervals(lar_clean) -> pd.DataFrame:
    """Denial rate by loan type with Wilson intervals, as plot_interval_dots expects."""
    rates = eda.denial_rate_by(lar_clean, lar_clean["loan_type"], config.LOAN_TYPE_LABELS)
    lower, upper = fairness.wilson_interval(rates["denials"], rates["applications"])
    return pd.DataFrame(
        {"estimate": rates["denial_rate"], "lower": lower, "upper": upper}, index=rates.index
    )


def test_plot_interval_dots_draws_one_dot_per_group_in_order(lar_clean):
    estimates = _rates_with_intervals(lar_clean)
    context = estimates["estimate"] / 2

    ax = plots.plot_interval_dots(
        estimates, "Title", "Denial rate", "Rate", context=context, context_label="Half"
    )

    assert [label.get_text() for label in ax.get_yticklabels()] == estimates.index.tolist()
    error_dots = ax.containers[0].lines[0]
    assert list(error_dots.get_xdata()) == estimates["estimate"].tolist()
    assert to_hex(error_dots.get_color()) == plots.ACCENT_COLOR
    context_dots = ax.collections[0]
    assert list(context_dots.get_offsets()[:, 0]) == context.tolist()
    assert [text.get_text() for text in ax.get_legend().get_texts()] == ["Half", "Rate"]
    assert ax.figure.get_suptitle() == "Title"


def test_plot_interval_dots_draws_comparison_groups_in_dark_gray(lar_clean):
    estimates = _rates_with_intervals(lar_clean)
    comparison = estimates.index[0]

    ax = plots.plot_interval_dots(estimates, "Title", "Rate", "Rate", comparison=(comparison,))

    accent_dots, comparison_dots = (container.lines[0] for container in ax.containers)
    assert to_hex(accent_dots.get_color()) == plots.ACCENT_COLOR
    assert to_hex(comparison_dots.get_color()) == plots.COMPARISON_COLOR
    assert list(comparison_dots.get_ydata()) == [0]
    assert list(accent_dots.get_ydata()) == list(range(1, len(estimates)))


def test_plot_interval_dots_writes_log_ticks_as_plain_numbers(lar_clean):
    estimates = _rates_with_intervals(lar_clean)

    ax = plots.plot_interval_dots(
        estimates, "Title", "Rate (log scale)", "Rate", reference=0.1, log_scale=True
    )
    ax.figure.canvas.draw()

    assert ax.get_xscale() == "log"
    assert ax.lines[0].get_xdata()[0] == 0.1
    tick_labels = [label.get_text() for label in ax.get_xticklabels() if label.get_text()]
    assert tick_labels
    assert all("$" not in label for label in tick_labels)
