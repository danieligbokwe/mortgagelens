"""Charts for the notebooks: denial rates by group and the cleaning funnel.

The look follows Storytelling with Data (Knaflic, chapters 3 to 5): light gray for context,
dark gray for a group we compare against, one accent color for the point, labels on the bars
instead of axis ticks, and a title that states the takeaway. The matplotlib calls (barh,
bar_label) follow the matplotlib docs.

Reads:  tables from mortgagelens.eda.denial_rate_by and mortgagelens.clean.cleaning_funnel.
Writes: nothing; each function draws a figure and returns its axes.
"""

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes

CONTEXT_COLOR = "#b3b3b3"
COMPARISON_COLOR = "#666666"
ACCENT_COLOR = "#1f5fa8"

# Figure sizes in inches. A bar chart grows by one bar height per group, plus room for the
# title and axis label, so charts with few and many groups keep the same bar thickness.
CHART_WIDTH_INCHES = 8
BAR_HEIGHT_INCHES = 0.3
TITLE_AND_LABEL_HEIGHT_INCHES = 1.4
FUNNEL_FIGURE_SIZE_INCHES = (9, 3.8)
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
