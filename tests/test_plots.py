"""Tests for mortgagelens.plots: each chart draws one labeled bar per group or step.

Charts are drawn on matplotlib's Agg backend, which renders without a screen. The tables come
from the real-row fixture (see tests/conftest.py).
"""

import matplotlib.pyplot as plt
import pytest
from matplotlib.colors import to_hex

from mortgagelens import clean, config, eda, plots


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
