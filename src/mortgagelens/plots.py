"""Charts for the notebooks and model reports: denial rates by group, the cleaning funnel, the
models' calibration and precision-recall curves, scores compared across models or inputs, and
estimates with confidence intervals for the fairness analysis.

The charts use light gray for context,
dark gray for a group we compare against, one accent color for the point, labels on the bars
instead of axis ticks, and a title that states the takeaway. The matplotlib calls (barh,
bar_label) follow the matplotlib docs; the precision-recall curve uses scikit-learn's
PrecisionRecallDisplay
(https://scikit-learn.org/stable/modules/generated/sklearn.metrics.PrecisionRecallDisplay.html).

Reads:  tables from mortgagelens.eda.denial_rate_by, mortgagelens.clean.cleaning_funnel,
        mortgagelens.evaluate.calibration_table and mortgagelens.fairness; outcomes and
        predicted probabilities.
Writes: nothing; each function draws a figure and returns its axes.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.ticker import LogLocator, NullFormatter
from sklearn.metrics import PrecisionRecallDisplay

CONTEXT_COLOR = "#b3b3b3"
COMPARISON_COLOR = "#666666"
ACCENT_COLOR = "#1f5fa8"

# Figure sizes in inches. A bar chart grows by one bar height per group, plus room for the
# title and axis label, so charts with few and many groups keep the same bar thickness.
CHART_WIDTH_INCHES = 8
BAR_HEIGHT_INCHES = 0.3
TITLE_AND_LABEL_HEIGHT_INCHES = 1.4
FUNNEL_FIGURE_SIZE_INCHES = (9, 3.8)
CURVE_FIGURE_SIZE_INCHES = (6, 5)
# Resolution of the report charts saved to reports/figures/
FIGURE_DPI = 120
# The x-axis runs this many times past the longest bar, leaving room for the bar labels; the
# funnel's labels are longer, so it needs more room
RATE_LABEL_ROOM = 1.5
FUNNEL_LABEL_ROOM = 1.9


def set_chart_style() -> None:
    """Set the matplotlib defaults every notebook chart uses."""
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False
    # Without this, a label with two dollar signs, such as "$50k to $75k", is drawn as a formula
    plt.rcParams["text.parse_math"] = False


def _bar_colors(
    groups: pd.Index, highlight: tuple[str, ...], comparison: tuple[str, ...]
) -> list[str]:
    """Pick each bar's color: accent, dark gray for comparison groups, light gray otherwise.

    Args:
        groups: The group names, in bar order.
        highlight: Groups drawn in the accent color.
        comparison: Groups drawn in dark gray.

    Returns:
        One color per group.
    """
    colors = []
    for group in groups:
        if group in highlight:
            colors.append(ACCENT_COLOR)
        elif group in comparison:
            colors.append(COMPARISON_COLOR)
        else:
            colors.append(CONTEXT_COLOR)
    return colors


def _drop_x_axis(ax: Axes) -> None:
    """Hide the x-axis ticks and line, which would only repeat the bar labels."""
    ax.tick_params(axis="x", bottom=False, labelbottom=False)
    ax.spines["bottom"].set_visible(False)


def plot_denial_rates(
    lar: pd.DataFrame,
    rates: pd.DataFrame,
    title: str,
    ylabel: str,
    highlight: tuple[str, ...] = (),
    comparison: tuple[str, ...] = (),
    overall_label: str = "all applications",
    ax: Axes | None = None,
) -> Axes:
    """Draw denial rates as horizontal bars, with a dashed line at the rate for all of lar.

    Args:
        lar: The table the rates come from, used for the overall denial rate.
        rates: A table from eda.denial_rate_by.
        title: The chart title, which states the takeaway.
        ylabel: What the groups are, shown on the y-axis.
        highlight: Group names to draw in the accent color.
        comparison: Group names to draw in dark gray, the groups the highlighted ones are
            compared with. All other groups are light gray.
        overall_label: What lar holds, named in the x-axis label next to its overall rate.
        ax: Axes to draw on, for a figure with several charts; by default a new figure.

    Returns:
        The chart's axes.
    """
    if ax is None:
        figure_height = BAR_HEIGHT_INCHES * len(rates) + TITLE_AND_LABEL_HEIGHT_INCHES
        _, ax = plt.subplots(figsize=(CHART_WIDTH_INCHES, figure_height), layout="constrained")
    overall_rate = lar["denied"].mean()
    # zorder=0 draws the line behind the bars and their labels
    ax.axvline(overall_rate, color="black", linestyle="--", linewidth=1, zorder=0)
    colors = _bar_colors(rates.index, highlight, comparison)
    bars = ax.barh(rates.index, rates["denial_rate"], color=colors)
    bar_labels = [
        f"{rate:.1%} of {count:,}"
        for rate, count in zip(rates["denial_rate"], rates["applications"], strict=True)
    ]
    # A white box behind each label stops the dashed line from crossing the text
    ax.bar_label(
        bars,
        labels=bar_labels,
        padding=3,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0},
    )
    # The first row at the top, so ordered bands read from top to bottom
    ax.invert_yaxis()
    ax.set_xlim(0, rates["denial_rate"].max() * RATE_LABEL_ROOM)
    _drop_x_axis(ax)
    ax.set_xlabel(f"Denial rate (dashed line: {overall_label}, {overall_rate:.1%})")
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")
    return ax


def plot_cleaning_funnel(funnel: pd.DataFrame) -> Axes:
    """Draw the rows left after each row filter, labeled with the denial rate and lenders left.

    Args:
        funnel: The table from clean.cleaning_funnel.

    Returns:
        The chart's axes.
    """
    rows_start = funnel["rows_left"].iloc[0]
    rows_kept = funnel["rows_left"].iloc[-1]
    _, ax = plt.subplots(figsize=FUNNEL_FIGURE_SIZE_INCHES, layout="constrained")
    # The last bar is the table that is kept, so it gets the accent color
    colors = [CONTEXT_COLOR] * (len(funnel) - 1) + [ACCENT_COLOR]
    bars = ax.barh(funnel.index, funnel["rows_left"], color=colors)
    bar_labels = [
        f"{rows:,} rows, {rate:.1%} denied, {lenders} lenders"
        for rows, rate, lenders in zip(
            funnel["rows_left"], funnel["denial_rate"], funnel["lenders_left"], strict=True
        )
    ]
    ax.bar_label(bars, labels=bar_labels, padding=3)
    ax.invert_yaxis()
    ax.set_xlim(0, rows_start * FUNNEL_LABEL_ROOM)
    _drop_x_axis(ax)
    ax.set_xlabel("Rows left after each step (denial rates count decided applications only)")
    ax.set_title(
        f"Cleaning keeps {rows_kept:,} of the {rows_start:,} staged rows "
        f"({rows_kept / rows_start:.0%})",
        loc="left",
    )
    return ax


def _new_curve_axes(ax: Axes | None) -> Axes:
    """Return ax, or the axes of a new square-ish figure for a curve."""
    if ax is None:
        _, ax = plt.subplots(figsize=CURVE_FIGURE_SIZE_INCHES, layout="constrained")
    return ax


def plot_calibration(calibration: pd.DataFrame, title: str, ax: Axes | None = None) -> Axes:
    """Draw predicted against actual denial rates, with the diagonal a perfect model follows.

    Args:
        calibration: A table from evaluate.calibration_table.
        title: The chart title, which states the takeaway.
        ax: Axes to draw on; by default a new figure.

    Returns:
        The chart's axes.
    """
    ax = _new_curve_axes(ax)
    top = max(calibration["mean_predicted"].max(), calibration["observed_rate"].max())
    ax.plot([0, top], [0, top], color=CONTEXT_COLOR, linestyle="--", label="Perfect calibration")
    ax.plot(
        calibration["mean_predicted"],
        calibration["observed_rate"],
        color=ACCENT_COLOR,
        marker="o",
        label="Model, one dot per tenth of applications",
    )
    ax.set_xlabel("Predicted chance of denial")
    ax.set_ylabel("Share actually denied")
    ax.xaxis.set_major_formatter("{x:.0%}")
    ax.yaxis.set_major_formatter("{x:.0%}")
    ax.legend(frameon=False, loc="upper left")
    ax.set_title(title, loc="left")
    return ax


def plot_precision_recall(
    y_true: np.ndarray, p_denied: np.ndarray, title: str, ax: Axes | None = None
) -> Axes:
    """Draw the precision-recall curve, with the denial rate a random guess would score.

    Args:
        y_true: Outcomes, 1 denied and 0 approved.
        p_denied: Predicted probabilities of denial.
        title: The chart title, which states the takeaway.
        ax: Axes to draw on; by default a new figure.

    Returns:
        The chart's axes.
    """
    ax = _new_curve_axes(ax)
    denial_rate = float(np.mean(y_true))
    ax.axhline(
        denial_rate,
        color=CONTEXT_COLOR,
        linestyle="--",
        label=f"Random guess (denial rate, {denial_rate:.1%})",
    )
    PrecisionRecallDisplay.from_predictions(
        y_true, p_denied, ax=ax, name="Model", curve_kwargs={"color": ACCENT_COLOR}
    )
    ax.set_xlabel("Recall (share of denials flagged)")
    ax.set_ylabel("Precision (share of flags that were denials)")
    ax.xaxis.set_major_formatter("{x:.0%}")
    ax.yaxis.set_major_formatter("{x:.0%}")
    ax.legend(frameon=False, loc="upper right")
    ax.set_title(title, loc="left")
    return ax


def plot_score_bars(
    scores: pd.Series,
    title: str,
    xlabel: str,
    highlight: tuple[str, ...] = (),
    reference: float | None = None,
    reference_label: str = "",
    ax: Axes | None = None,
) -> Axes:
    """Draw one score per group as horizontal bars, largest at the top.

    Args:
        scores: Scores indexed by group name, such as each model's PR-AUC.
        title: The chart title, which states the takeaway.
        xlabel: What the score is.
        highlight: Group names to draw in the accent color; the rest are light gray.
        reference: A value to mark with a dashed line, such as a random guess's PR-AUC.
        reference_label: What the dashed line is, added to the x-axis label.
        ax: Axes to draw on; by default a new figure.

    Returns:
        The chart's axes.
    """
    scores = scores.sort_values(ascending=False)
    if ax is None:
        figure_height = BAR_HEIGHT_INCHES * len(scores) + TITLE_AND_LABEL_HEIGHT_INCHES
        _, ax = plt.subplots(figsize=(CHART_WIDTH_INCHES, figure_height), layout="constrained")
    if reference is not None:
        ax.axvline(reference, color="black", linestyle="--", linewidth=1, zorder=0)
        xlabel = f"{xlabel} (dashed line: {reference_label}, {reference:.3f})"
    bars = ax.barh(scores.index, scores, color=_bar_colors(scores.index, highlight, ()))
    ax.bar_label(bars, labels=[f"{score:.3f}" for score in scores], padding=3)
    ax.invert_yaxis()
    ax.set_xlim(0, scores.max() * RATE_LABEL_ROOM)
    _drop_x_axis(ax)
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left")
    return ax


def plot_calibration_before_after(
    before: pd.DataFrame, after: pd.DataFrame, title: str, ax: Axes | None = None
) -> Axes:
    """Draw two calibration curves: before recalibration in gray, after in the accent color.

    Args:
        before: A table from evaluate.calibration_table, for the uncalibrated model.
        after: The same table for the calibrated model.
        title: The chart title, which states the takeaway.
        ax: Axes to draw on; by default a new figure.

    Returns:
        The chart's axes.
    """
    ax = _new_curve_axes(ax)
    tables = pd.concat([before, after])
    top = max(tables["mean_predicted"].max(), tables["observed_rate"].max())
    ax.plot([0, top], [0, top], color=CONTEXT_COLOR, linestyle="--", label="Perfect calibration")
    for table, color, label in [
        (before, COMPARISON_COLOR, "Before calibration"),
        (after, ACCENT_COLOR, "After isotonic calibration"),
    ]:
        ax.plot(
            table["mean_predicted"], table["observed_rate"], color=color, marker="o", label=label
        )
    ax.set_xlabel("Predicted chance of denial (one dot per tenth of applications)")
    ax.set_ylabel("Share actually denied")
    ax.xaxis.set_major_formatter("{x:.0%}")
    ax.yaxis.set_major_formatter("{x:.0%}")
    ax.legend(frameon=False, loc="upper left")
    ax.set_title(title, loc="left")
    return ax


def _draw_interval_dots(
    ax: Axes, estimates: pd.DataFrame, positions: np.ndarray, color: str, label: str | None
) -> None:
    """Draw dots with interval arms at the given y positions, in one color."""
    # A bootstrap interval can sit just to one side of its estimate, so the arms are clipped at 0
    arms = np.clip(
        [estimates["estimate"] - estimates["lower"], estimates["upper"] - estimates["estimate"]],
        0,
        None,
    )
    ax.errorbar(estimates["estimate"], positions, xerr=arms, fmt="o", color=color, label=label)


def plot_interval_dots(
    estimates: pd.DataFrame,
    title: str,
    xlabel: str,
    estimate_label: str,
    context: pd.Series | None = None,
    context_label: str = "",
    comparison: tuple[str, ...] = (),
    reference: float | None = None,
    log_scale: bool = False,
    ax: Axes | None = None,
) -> Axes:
    """Draw one dot per group with its confidence interval, in the table's order from the top.

    Args:
        estimates: One row per group, indexed by the group's name, with estimate, lower and
            upper.
        title: The chart title, which states the takeaway. It is drawn at the figure's left
            edge, because long group names push the axes to the right.
        xlabel: What the estimate is, with units.
        estimate_label: The legend entry for the dots and intervals.
        context: A second value per group, indexed like estimates, drawn as light gray dots
            without an interval, such as the same rate before an adjustment.
        context_label: The legend entry for the context dots.
        comparison: Group names drawn in dark gray, the groups the others are compared with;
            the rest are in the accent color.
        reference: A value to mark with a dashed line, such as an odds ratio of 1.
        log_scale: Draw the x-axis on a log scale, for ratios.
        ax: Axes to draw on; by default a new figure.

    Returns:
        The chart's axes.
    """
    if ax is None:
        figure_height = BAR_HEIGHT_INCHES * len(estimates) + TITLE_AND_LABEL_HEIGHT_INCHES
        _, ax = plt.subplots(figsize=(CHART_WIDTH_INCHES, figure_height), layout="constrained")
    positions = np.arange(len(estimates))
    if reference is not None:
        ax.axvline(reference, color="black", linestyle="--", linewidth=1, zorder=0)
    if context is not None:
        ax.scatter(
            context.reindex(estimates.index), positions, color=CONTEXT_COLOR, label=context_label
        )
    is_comparison = estimates.index.isin(comparison)
    _draw_interval_dots(
        ax, estimates[~is_comparison], positions[~is_comparison], ACCENT_COLOR, estimate_label
    )
    if is_comparison.any():
        _draw_interval_dots(
            ax, estimates[is_comparison], positions[is_comparison], COMPARISON_COLOR, None
        )
    ax.set_yticks(positions, estimates.index)
    ax.invert_yaxis()
    if log_scale:
        ax.set_xscale("log")
        # Ticks at 0.5, 1, 2, 5 and so on, written as plain numbers: the default labels are
        # formulas such as 10^0, which set_chart_style turns off
        ax.xaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
        ax.xaxis.set_major_formatter("{x:g}")
        ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(xlabel)
    # Above the axes, so the legend never covers a dot
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1))
    ax.figure.suptitle(title, x=0.01, ha="left", fontsize=plt.rcParams["axes.titlesize"])
    return ax
