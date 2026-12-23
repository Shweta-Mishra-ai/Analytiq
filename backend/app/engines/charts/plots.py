"""
engines/charts/plots.py — drawing one chart.

Each function here turns a frame and a pair of columns into PNG bytes.
What a chart shows is worked out in figures.py, how it looks is decided in
style.py, and which charts a report should contain is selection.py's job.

A picture carries no title and no caption. The page prints those as text,
from `title` and from the sentence stored in the file: a heading inside a
picture as well said everything twice, in another typeface.
"""
from __future__ import annotations

import logging
import re

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.ticker import FuncFormatter, MaxNLocator

from app.engines.charts import figures
from app.engines.charts.style import (
    WIDE, _canvas, _look, _pretty, fig_to_bytes, reader, redrawable,
)
from app.engines.palette import CATEGORICAL_DARK, CATEGORICAL_LIGHT
from app.engines.pdf_primitives import truncate_label
from app.engines.present import value as _value

logger = logging.getLogger(__name__)

SMALL = 7.5
TEXT = 8.5


# ══════════════════════════════════════════════════════════
#  BARS
# ══════════════════════════════════════════════════════════

_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep",
           "oct", "nov", "dec")
_DAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
_STEPS = ("very low", "low", "medium", "moderate", "mid", "high", "very high")
_SIZES = ("xs", "s", "m", "l", "xl", "xxl")


def _natural_order(names):
    """The names in the order anybody would list them, or None.

    Months, weekdays, bands and grades have an order of their own. Ranked
    by size they read as shuffled: "Mar, Nov, Jan, Aug".
    """
    low = [str(n).strip().lower() for n in names]
    for known in (_MONTHS, _DAYS):
        if all(n[:3] in known for n in low):
            return sorted(range(len(low)), key=lambda i: known.index(low[i][:3]))
    for known in (_STEPS, _SIZES):
        if all(n in known for n in low):
            return sorted(range(len(low)), key=lambda i: known.index(low[i]))
    # "18-25", "Under 18", "65+", "0 - 5 years", "Q1".
    bands = [re.match(r"^(<|under |below |up to |q)?\s*(\d+(?:\.\d+)?)"
                      r"\s*(?:(?:-|\u2013|to)\s*\d+(?:\.\d+)?|\+|$|\s)", n)
             for n in low]
    if all(bands):
        return sorted(range(len(low)), key=lambda i: (
            float(bands[i].group(2)),
            0 if bands[i].group(1) in ("<", "under ", "below ") else 1))
    return None


def _halo(look):
    """Lets a number stand on a line without being struck through by it."""
    return {"facecolor": look["paper"], "edgecolor": "none", "pad": 0.8}


def _bars(shown: "figures.Grouped", theme_name: str, title: str) -> bytes:
    look = _look(theme_name)
    values = shown.values.head(shown.drawn)
    write = reader(values, shown.share)
    order = _natural_order(values.index)
    if order is not None:
        values = values.iloc[order]
    names = [_value(n) for n in values.index]
    numbers = values.to_numpy(dtype=float)
    where = np.arange(len(names))

    # Columns only for groups that run in an order and whose names fit
    # under them; anything else is a list, and a list is read downwards.
    upright = order is not None and 4 <= len(names) <= 12 and \
        max(len(n) for n in names) <= 48 // len(names) + 2

    if upright:
        fig, ax = _canvas(look, 2.7)
        ax.bar(where, numbers, width=0.62, color=look["mark"])
        ax.set_xticks(where, names)
        ax.tick_params(axis="x", labelsize=TEXT, colors=look["ink"])
        ax.set_yticks([])
        ax.axhline(0, color=look["rule"], lw=0.8, zorder=3)
        ax.axhline(shown.reference, color=look["soft"], lw=0.9,
                   ls=(0, (4, 3)), zorder=2)
        ax.annotate("{}\n{}".format(shown.reference_label,
                                    write(shown.reference)),
                    xy=(1, shown.reference), xycoords=("axes fraction", "data"),
                    xytext=(4, 0), textcoords="offset points", va="center",
                    fontsize=SMALL, color=look["soft"])
        for x, v in zip(where, numbers):
            ax.annotate(write(v), xy=(x, v), xytext=(0, 3 if v >= 0 else -3),
                        textcoords="offset points", ha="center",
                        va="bottom" if v >= 0 else "top", fontsize=TEXT,
                        color=look["ink"], bbox=_halo(look), zorder=4)
        ax.set_ylabel(shown.measure, fontsize=SMALL, color=look["soft"])
        ax.margins(x=0.02, y=0.12)
    else:
        n = len(names)
        fig, ax = _canvas(look, 0.62 + (0.32 if n <= 6 else 0.28
                                        if n <= 10 else 0.265) * n)
        ax.barh(where, numbers, height=0.62, color=look["mark"])
        ax.set_yticks(where, [truncate_label(name, 34) for name in names])
        ax.tick_params(axis="y", labelsize=TEXT, colors=look["ink"])
        ax.set_ylim(n - 0.45, -0.55)
        ax.set_xticks([])
        ax.axvline(0, color=look["rule"], lw=0.8, zorder=3)
        ax.axvline(shown.reference, color=look["soft"], lw=0.9,
                   ls=(0, (4, 3)), zorder=2)
        ax.annotate("{} {}".format(shown.reference_label,
                                   write(shown.reference)),
                    xy=(shown.reference, 1), xycoords=("data",
                                                       "axes fraction"),
                    xytext=(0, 3), textcoords="offset points", ha="center",
                    va="bottom", fontsize=SMALL, color=look["soft"])
        for y, v in zip(where, numbers):
            ax.annotate(write(v), xy=(v, y), xytext=(4 if v >= 0 else -4, 0),
                        textcoords="offset points", va="center",
                        ha="left" if v >= 0 else "right", fontsize=TEXT,
                        color=look["ink"], bbox=_halo(look), zorder=4)
        label = shown.measure
        if len(shown.values) > len(names):
            label += "  (the {} largest of {} groups)".format(
                len(names), len(shown.values))
        ax.set_xlabel(label, fontsize=SMALL, color=look["soft"], loc="left")
        ax.margins(x=0.01)
        if numbers.min() < 0:
            # Its value stands to the left of it, over the names.
            low, high = ax.get_xlim()
            ax.set_xlim(low - 0.10 * (high - low), high)
    return fig_to_bytes(fig, said=shown.finding())


@redrawable
def make_bar_chart(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str = "",
    theme_name: str = "Corporate Light",
    top_n: int = 15,
) -> bytes:
    """One measure across the groups of a column: totals of what adds up,
    averages of what does not, rates of a yes-or-no column."""
    shown = figures.by_group(df, x_col, y_col, top_n)
    if shown is None or len(shown.values) < 2:
        return None
    return _bars(shown, theme_name, title)


def make_ranked_bar_chart(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str = "",
    theme_name: str = "Corporate Light",
) -> bytes:
    """The same chart, of the fifteen largest. It sorted the other way and
    took the first fifteen, so of thirty groups it showed the smallest."""
    return make_bar_chart(df, x_col, y_col, title, theme_name)


# ══════════════════════════════════════════════════════════
#  LINES
# ══════════════════════════════════════════════════════════

def _time_axis(ax, look, names):
    step = max(1, int(np.ceil(len(names) / 8)))
    at = list(range(0, len(names), step))
    ax.set_xticks(at, [names[i] for i in at])
    ax.spines["bottom"].set_visible(True)
    ax.spines["bottom"].set_color(look["rule"])


def _value_axis(ax, look, write):
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _pos: write(v)))
    ax.grid(True, axis="y", color=look["rule"], lw=0.5)


def _from_zero(numbers) -> bool:
    """Whether a line can start from nothing and still show its shape. A
    rating that lives between 3.9 and 4.2 would be drawn flat along the
    top."""
    low, high = float(np.min(numbers)), float(np.max(numbers))
    return low >= 0 and low <= 0.7 * high


def _heights(ax, numbers, room: float):
    """Where the value axis starts and stops, with room over the highest
    point: pinned to zero first, the axis stopped at the line's own top
    and cut the thickness of it off."""
    low, high = float(np.min(numbers)), float(np.max(numbers))
    if _from_zero(numbers):
        ax.set_ylim(0, (high or 1.0) * (1 + room))
    else:
        reach = (high - low) or abs(high) or 1.0
        ax.set_ylim(low - room * reach, high + room * reach)
    ax.margins(x=0.02)


@redrawable
def make_line_chart(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str = "",
    theme_name: str = "Corporate Light",
) -> bytes:
    """A measure over time, by the day, week, month, quarter or year that
    suits how long the file runs."""
    shown = figures.over_time(df, x_col, y_col)
    if shown is None:
        return None
    look = _look(theme_name)
    names, numbers = list(shown.values.index), shown.values.to_numpy(float)
    where = np.arange(len(numbers))
    write = reader(numbers, shown.share)

    fig, ax = _canvas(look, 2.7)
    ax.plot(where, numbers, color=look["mark"], lw=1.8,
            solid_capstyle="round", solid_joinstyle="round")
    if _from_zero(numbers):
        ax.fill_between(where, numbers, 0, color=look["mark"], alpha=0.10,
                        lw=0)
    _time_axis(ax, look, names)
    _value_axis(ax, look, write)
    # The two ends are what the sentence above the chart compares.
    for i, side in ((0, "left"), (len(numbers) - 1, "right")):
        ax.plot([where[i]], [numbers[i]], "o", ms=5, color=look["mark"],
                mec=look["paper"], mew=1.0, zorder=5)
        inner = numbers[1] if i == 0 else numbers[-2]
        above = numbers[i] >= inner
        ax.annotate(write(numbers[i]), xy=(where[i], numbers[i]),
                    xytext=(0, 6 if above else -6),
                    textcoords="offset points", ha=side,
                    va="bottom" if above else "top", fontsize=TEXT,
                    color=look["ink"], bbox=_halo(look), zorder=6)
    _heights(ax, numbers, 0.14)
    ax.set_ylabel(shown.measure, fontsize=SMALL, color=look["soft"])
    if shown.left_out:
        ax.set_xlabel("Left out as the file holds only part of it: "
                      + ", ".join(shown.left_out), fontsize=SMALL,
                      color=look["soft"], loc="left")
    return fig_to_bytes(fig, said=shown.finding())


@redrawable
def make_forecast_chart(fc, theme_name: str = "Corporate Light") -> bytes:
    """What was recorded, what is projected, and how sure that is."""
    if fc is None or not fc.usable or not fc.points or len(fc.history) < 2:
        return None
    look = _look(theme_name)
    past = [(str(name), float(v)) for name, v in fc.history[-24:]]
    names = [n for n, _ in past] + [str(p.period) for p in fc.points]
    was = np.array([v for _, v in past])
    last = len(was) - 1
    ahead = np.arange(last, last + len(fc.points) + 1)
    middle = np.array([was[-1]] + [p.value for p in fc.points], dtype=float)
    low = np.array([was[-1]] + [p.lower for p in fc.points], dtype=float)
    high = np.array([was[-1]] + [p.upper for p in fc.points], dtype=float)
    every = np.concatenate([was, low, high])
    write = reader(every)
    fig, ax = _canvas(look, 2.7)
    ax.fill_between(ahead, low, high, color=look["mark"], alpha=0.16, lw=0)
    ax.plot(np.arange(len(was)), was, color=look["mark"], lw=1.8,
            solid_capstyle="round")
    ax.plot(ahead, middle, color=look["mark"], lw=1.8, ls=(0, (3, 2)))
    _time_axis(ax, look, names)
    _value_axis(ax, look, write)
    ax.axvline(last, color=look["rule"], lw=0.9)
    ax.annotate("Recorded", xy=(last, 1), xycoords=("data", "axes fraction"),
                xytext=(-5, -2), textcoords="offset points", ha="right",
                va="top", fontsize=SMALL, color=look["soft"],
                bbox=_halo(look))
    ax.annotate("Projected", xy=(last, 1), xycoords=("data", "axes fraction"),
                xytext=(5, -2), textcoords="offset points", ha="left",
                va="top", fontsize=SMALL, color=look["soft"],
                bbox=_halo(look))
    ax.annotate(write(middle[-1]), xy=(ahead[-1], middle[-1]),
                xytext=(5, 0), textcoords="offset points", va="center",
                fontsize=TEXT, color=look["ink"])
    _heights(ax, every, 0.18)
    end = fc.points[-1]
    said = "{} is projected at {} for {}, with a 95% interval of {} to " \
           "{}.".format(_pretty(fc.column), write(end.value), end.period,
                        write(end.lower), write(end.upper))
    return fig_to_bytes(fig, said=said)


# ══════════════════════════════════════════════════════════
#  SPREAD
# ══════════════════════════════════════════════════════════

@redrawable
def make_histogram(
    df: pd.DataFrame,
    col: str,
    title: str = "",
    theme_name: str = "Corporate Light",
    bins: int = 24,
) -> bytes:
    shown = figures.spread(df, col, bins)
    if shown is None:
        return None
    look = _look(theme_name)
    fig, ax = _canvas(look, 2.6)
    # Whole numbers are separate answers, so their bars stand apart.
    apart = shown.edges[1] - shown.edges[0] == 1
    ax.hist(shown.shown, bins=shown.edges, color=look["mark"],
            edgecolor=look["paper"], linewidth=0.8,
            rwidth=0.72 if apart else None)
    ax.spines["bottom"].set_visible(True)
    ax.spines["bottom"].set_color(look["rule"])
    ax.yaxis.set_major_locator(MaxNLocator(4, integer=True))
    ax.yaxis.set_major_formatter(FuncFormatter(
        lambda v, _pos: "{:,.0f}".format(v)))
    ax.grid(True, axis="y", color=look["rule"], lw=0.5)
    write = reader([shown.limit])
    if apart and len(shown.edges) <= 13:
        ax.set_xticks(shown.edges[:-1] + 0.5)
    else:
        ax.xaxis.set_major_locator(MaxNLocator(7))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _pos: write(v)))

    # Named above the bars, away from each other: whichever is lower has
    # its name to the left of its line, so they cannot run together.
    middle, mean = float(shown.values.median()), float(shown.values.mean())
    say = reader([middle, mean])
    lines = ((middle, "Median", "-", mean),
             (mean, "Mean", (0, (4, 3)), middle))
    if say(middle) == say(mean):
        lines = ((middle, "Median and mean", "-", mean + 1),)
    for v, name, dash, other in lines:
        if v > shown.limit:
            continue
        ax.axvline(v, color=look["ink"], lw=1.1, ls=dash)
        lower = v < other or (v == other and name == "Median")
        ax.annotate("{} {}".format(name, say(v)), xy=(v, 1),
                    xycoords=("data", "axes fraction"),
                    xytext=(-1 if lower else 1, 3),
                    textcoords="offset points", va="bottom",
                    ha="right" if lower else "left", fontsize=SMALL,
                    color=look["ink"])
    ax.set_ylabel("Records", fontsize=SMALL, color=look["soft"])
    label = _pretty(col)
    if shown.beyond:
        label += "  ({:,} records above {} are not shown)".format(
            shown.beyond, write(shown.limit))
    ax.set_xlabel(label, fontsize=SMALL, color=look["soft"], loc="left")
    ax.margins(x=0.01)
    return fig_to_bytes(fig, said=shown.finding())


# ══════════════════════════════════════════════════════════
#  GRIDS
# ══════════════════════════════════════════════════════════

def _ramp(look, *stops):
    return LinearSegmentedColormap.from_list("page", stops)


def _ink_on(colour, look) -> str:
    """Whichever of white and near-black can be read on this fill."""
    r, g, b = to_rgb(colour)
    lit = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
           for c in (r, g, b)]
    light = 0.2126 * lit[0] + 0.7152 * lit[1] + 0.0722 * lit[2]
    return "#FFFFFF" if 1.05 / (light + 0.05) >= (light + 0.05) / 0.058 \
        else "#16202E"


def _cells(ax, look, colours, words):
    """A grid of filled cells with a hairline of paper between them."""
    rows, cols = len(words), len(words[0])
    for i in range(rows):
        for j in range(cols):
            if words[i][j] is None:
                continue
            fill = colours[i][j]
            ax.add_patch(_box(j, i, fill or look["quiet"], look["paper"]))
            ax.text(j, i, words[i][j], ha="center", va="center",
                    fontsize=TEXT - 0.5, linespacing=1.15,
                    color=_ink_on(fill, look) if fill else look["soft"])
    ax.set_xlim(-0.5, cols - 0.5)
    ax.set_ylim(rows - 0.5, -0.5)


def _box(x, y, fill, edge):
    from matplotlib.patches import Rectangle
    return Rectangle((x - 0.5, y - 0.5), 1, 1, facecolor=fill, edgecolor=edge,
                     linewidth=1.6)


def _wrapped(name: str, width: int) -> str:
    """A column heading over two lines rather than tilted or cut."""
    words, lines = str(name).split(), [""]
    for word in words:
        if lines[-1] and len(lines[-1]) + 1 + len(word) > width:
            lines.append(word)
        else:
            lines[-1] = (lines[-1] + " " + word).strip()
    if len(lines) > 2:
        lines = [lines[0], truncate_label(" ".join(lines[1:]), width)]
    return "\n".join(truncate_label(line, width) for line in lines)


@redrawable
def make_correlation_heatmap(
    df: pd.DataFrame,
    title: str = "Correlation Matrix",
    theme_name: str = "Corporate Light",
) -> bytes:
    """How closely each pair of measures moves together. Each pair once:
    the other half of the square is the same numbers again."""
    matrix = figures.correlated(df)
    if matrix is None or len(matrix) < 3:
        return None
    # A grid of zeros took a third of a page to say that there is nothing
    # to see in it. The statistics section says so in a sentence.
    if not figures.matrix_finding(matrix):
        return None
    look = _look(theme_name)
    apart, together = (CATEGORICAL_DARK if look["dark"]
                       else CATEGORICAL_LIGHT)[1::-1]
    ramp = _ramp(look, apart, look["quiet"], together)
    names = [_pretty(c) for c in matrix.columns]
    n = len(names)
    words, fills = [], []
    for i in range(1, n):
        row = [float(matrix.iloc[i, j]) if j < i else None
               for j in range(n - 1)]
        words.append([None if r is None else "{:.2f}".format(r)
                      .replace("-0.00", "0.00").replace("-", "\u2212")
                      for r in row])
        fills.append([None if r is None else ramp((r + 1) / 2) for r in row])
    cell = (WIDE - 1.7) / (n - 1)
    fig, ax = _canvas(look, 0.45 + 0.31 * (n - 1), fixed=0.45, least=0.7)
    _cells(ax, look, fills, words)
    ax.set_xticks(range(n - 1), [_wrapped(name, max(8, int(cell * 14)))
                                 for name in names[:-1]])
    ax.set_yticks(range(n - 1), [truncate_label(name, 26)
                                 for name in names[1:]])
    ax.tick_params(colors=look["ink"], labelsize=8)
    return fig_to_bytes(fig, said=figures.matrix_finding(matrix))


@redrawable
def make_risk_heatmap(
    df: pd.DataFrame, target_col: str, dim_a: str, dim_b: str,
    theme_name: str = "Corporate Light", event_label: str = "event",
) -> bytes:
    """How often the outcome happens for every combination of two
    segments. A cell of a few records is left uncoloured: one case moves
    its rate by more than the difference being pointed at."""
    try:
        from app.engines.predictive import _to_binary
        happened = _to_binary(df[target_col])
    except Exception:
        logger.debug("no outcome to grid", exc_info=True)
        return None
    if happened is None:
        return None
    work = pd.DataFrame({
        "a": df[dim_a].map(_value), "b": df[dim_b].map(_value),
        "e": pd.Series(np.asarray(happened, dtype=float), index=df.index),
    }).dropna()
    grid = work.pivot_table(index="a", columns="b", values="e",
                            aggfunc="mean") * 100
    count = work.pivot_table(index="a", columns="b", values="e",
                             aggfunc="count")
    if grid.size < 2 or grid.shape[0] > 12 or grid.shape[1] > 12:
        return None
    rows_are, cols_are = dim_a, dim_b
    if grid.shape[1] > grid.shape[0]:
        grid, count, rows_are, cols_are = grid.T, count.T, dim_b, dim_a
    for axis in (0, 1):
        order = _natural_order(grid.axes[axis])
        if order is not None:
            grid = grid.iloc[order] if axis == 0 else grid.iloc[:, order]
    count = count.loc[grid.index, grid.columns]

    look = _look(theme_name)
    ramp = _ramp(look, look["quiet"], look["mark"])
    steady = count >= figures.STEADY
    most = float(np.nanmax(grid.where(steady).to_numpy())) \
        if steady.to_numpy().any() else 0.0
    words, fills = [], []
    for i in range(grid.shape[0]):
        words.append([None if pd.isna(grid.iloc[i, j]) else "{:.0f}%\nn = "
                      "{:,.0f}".format(grid.iloc[i, j], count.iloc[i, j])
                      for j in range(grid.shape[1])])
        fills.append([ramp(float(grid.iloc[i, j]) / most)
                      if most and bool(steady.iloc[i, j]) else None
                      for j in range(grid.shape[1])])
    cell = (WIDE - 1.9) / grid.shape[1]
    fig, ax = _canvas(look, 0.55 + 0.42 * grid.shape[0], fixed=0.55,
                      least=0.85)
    _cells(ax, look, fills, words)
    ax.set_xticks(range(grid.shape[1]),
                  [_wrapped(c, max(8, int(cell * 14))) for c in grid.columns])
    ax.set_yticks(range(grid.shape[0]),
                  [truncate_label(str(r), 28) for r in grid.index])
    ax.tick_params(colors=look["ink"], labelsize=TEXT)
    ax.set_xlabel(_pretty(cols_are), fontsize=SMALL, color=look["soft"])
    ax.set_ylabel(_pretty(rows_are), fontsize=SMALL, color=look["soft"])

    said = ""
    if most:
        worst = grid.where(steady).stack().idxmax()
        said = "The highest {} rate is {:.0f}%, where {} is {} and {} is " \
               "{}, against {:.0f}% overall.".format(
                   _pretty(event_label), most, _pretty(rows_are), worst[0],
                   _pretty(cols_are), worst[1], work["e"].mean() * 100)
    return fig_to_bytes(fig, said=said)


@redrawable
def make_driver_importance_chart(
    drivers,                       # list of (name, importance_pct)
    theme_name: str = "Corporate Light",
    title: str = "",
    target_label: str = "",
) -> bytes:
    """What a model relies on most, longest first."""
    drivers = [(str(n), float(v)) for n, v in list(drivers)[:8]]
    if not drivers:
        return None
    look = _look(theme_name)
    where = np.arange(len(drivers))
    fig, ax = _canvas(look, 0.35 + 0.30 * len(drivers), fixed=0.35)
    ax.barh(where, [v for _, v in drivers], height=0.62, color=look["mark"])
    ax.set_yticks(where, [truncate_label(_pretty(n), 34) for n, _ in drivers])
    ax.tick_params(axis="y", labelsize=TEXT, colors=look["ink"])
    ax.set_ylim(len(drivers) - 0.45, -0.55)
    ax.set_xticks([])
    ax.axvline(0, color=look["rule"], lw=0.8, zorder=3)
    for y, (_, v) in zip(where, drivers):
        ax.annotate("{:.1f}%".format(v), xy=(v, y), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=TEXT,
                    color=look["ink"])
    ax.set_xlabel("Share of the model's predictive weight", fontsize=SMALL,
                  color=look["soft"], loc="left")
    said = "{} carries the most weight, {:.0f}% of it".format(
        _pretty(drivers[0][0]), drivers[0][1])
    if len(drivers) > 1:
        said += ", ahead of {} at {:.0f}%".format(
            _pretty(drivers[1][0]), drivers[1][1])
    return fig_to_bytes(fig, said=said + ".")
