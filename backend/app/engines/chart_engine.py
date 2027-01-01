import functools
import json
import logging
import math
import threading

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

from app.services.columns import covered, time_order
from app.services.dtypes import is_categorical_like

logger = logging.getLogger(__name__)

# How many points a scatter draws, and categories a chart shows.
MAX_POINTS, MAX_BARS = 3000, 25
MOST_TIMES = 60              # months, quarters or years, which are not ranked by size


class ChartError(ValueError):
    """A chart that cannot be drawn, in words for the reader."""


PALETTE  = ["#5b8def", "#2dd4a7", "#f0a44a", "#a78bfa", "#f4676b", "#38bdf8", "#fb7185", "#facc15"]
TEMPLATE = "plotly_dark"

# Plotly Express reads the shared template object in a way that is not
# thread-safe: the dashboard requests its tiles at once, they are built on
# parallel threads, and they failed with plotly's "ValueError: Invalid
# value". Figures are drawn one at a time; each takes milliseconds. The
# figures in them are worked out before, or one client's long table would
# keep everybody's charts waiting.
PLOTLY_LOCK = threading.RLock()


def _serial(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with PLOTLY_LOCK:
            return fn(*args, **kwargs)
    return wrapper


def _lab(col) -> str:
    """'tenure_years' → 'Tenure years' for axis titles."""
    from app.engines.chart_exporter import _label
    return _label(col)


def _style(fig, title: str = ""):
    """The app's look: transparent background so a chart sits in its tile,
    the app's typeface, quiet gridlines. A chart shown under a tile header
    gets no title of its own — it printed the same words twice."""
    fig.update_layout(
        title=dict(text=title, x=0, xanchor="left", font=dict(size=13)) if title else None,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="IBM Plex Sans, system-ui, sans-serif", color="#c9d1dc", size=12),
        margin=dict(l=10, r=10, t=40 if title else 10, b=10),
        coloraxis_showscale=False,
        hoverlabel=dict(font_family="IBM Plex Mono, monospace"),
    )
    fig.update_xaxes(gridcolor="#22262e", zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor="#22262e", zeroline=False, automargin=True)
    return fig


def as_json(fig) -> dict:
    """The figure as the page draws it."""
    with PLOTLY_LOCK:
        return json.loads(pio.to_json(fig))


def _is_date(s) -> bool:
    return pd.api.types.is_datetime64_any_dtype(s)


def _axis(col, data) -> str:
    """An axis title, saying what the chart leaves out."""
    left_out = data.attrs.get("left_out")
    return "{} ({})".format(_lab(col), left_out) if left_out else _lab(col)


# ── grouping ─────────────────────────────────────────────────────────────

_PERIODS = {"D": "day", "W": "week", "ME": "month", "QE": "quarter", "YE": "year"}


def _rule_for(dates: pd.DatetimeIndex) -> str:
    """Days, weeks, months, quarters or years to add a date's figures up by:
    no finer than the file has dates. Five months dated on the 1st were drawn
    by week, and fell to nothing three weeks in four."""
    rules = list(_PERIODS)
    span = (dates.max() - dates.min()).days
    # Monthly beyond six months: two years of weekly points was a line of
    # noise in which no trend could be read.
    fine = 0 if span <= 62 else 1 if span <= 183 else 2
    days = pd.Series(dates.normalize().unique()).sort_values()
    gap = days.diff().median().days if len(days) > 1 else 0
    given = 4 if gap > 300 else 3 if gap > 80 else 2 if gap > 25 else 1 if gap > 5 else 0
    return rules[max(fine, given)]


def period_name(t, period: str) -> str:
    """A day, week, month, quarter or year as a reader names it: the week by
    its last day."""
    if period == "month":
        return "{:%B %Y}".format(t)
    if period in ("quarter", "year"):
        return ("Q{} {}".format(t.quarter, t.year) if period == "quarter" else str(t.year))
    day = "{} {:%B %Y}".format(t.day, t)
    return "the week to " + day if period == "week" else day


def _drop_partial_periods(out: pd.DataFrame, x: str, rule: str, agg: str,
                          dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Remove a first or last week/month the data only partly covers.

    A sum or count over half a month is about half a month's worth, so a
    file ending on the 10th drew a final point that looked like revenue
    collapsing. Means and medians are not biased that way and are left
    alone, as are daily buckets. What was removed is recorded in
    `out.attrs["left_out"]` for the caller to state on the chart.
    """
    if agg not in ("sum", "count") or rule not in ("W", "ME") or len(out) < 3:
        return out
    # The rule the KPI cards, the scorecard and the forecast use, so a file
    # ending on 30 December keeps December everywhere, and one with a date for
    # each month keeps its latest.
    at = pd.to_datetime(out[x]).dt.to_period(rule[0])
    start, end = covered(dates, rule[0])
    omitted = [w for w, gone in (("first", at.iloc[0] < start), ("last", at.iloc[-1] > end)) if gone]
    trimmed = out[at.between(start, end)].reset_index(drop=True)
    if omitted:
        trimmed.attrs["left_out"] = "{} partial {} excluded".format(
            " and ".join(omitted), _PERIODS[rule])
    return trimmed


def aggregate(df: pd.DataFrame, x: str, y: str, agg: str = "sum",
              top: int = None) -> pd.DataFrame:
    """One row per group of `x`, with its `y` summed, averaged, counted…, the
    highest first (the `top` highest, if given); per day, week or month, in
    order, when `x` is a date, and as time runs when it is a month, a quarter
    or a year ("in_time"). The attributes of the result name the `period` and
    what was `left_out`."""
    if x not in df.columns or y not in df.columns:
        raise KeyError(x if x not in df.columns else y)
    # Both checks used to surface as a 500 from pandas ("cannot insert x,
    # already exists"; "datetime64 type does not support operation 'sum'").
    if x == y:
        raise ChartError("Pick different columns for x and y")
    if agg != "count" and (is_categorical_like(df[y]) or _is_date(df[y])):
        raise ChartError(f"'{y}' is not numeric, so it cannot be summarised with "
                         f"{agg} — use count, or pick a numeric column for y")
    data = df[[x, y]].dropna(subset=[x])
    if _is_date(data[x]):
        # resample by sensible period for time axes
        data = data.dropna().set_index(x).sort_index()
        if data.empty:
            raise ChartError(f"No rows have both '{x}' and '{y}'")
        rule = _rule_for(data.index)
        out = getattr(data[y].resample(rule), agg)().reset_index()
        out = _drop_partial_periods(out, x, rule, agg, data.index)
        if rule in ("ME", "QE", "YE"):
            # January's figure stood at its 31st, under the axis's "Feb".
            out[x] = pd.to_datetime(out[x]).dt.to_period(rule[0]).dt.start_time
        out.attrs["period"] = _PERIODS[rule]
        return out
    if pd.api.types.is_object_dtype(data[x]) or pd.api.types.is_bool_dtype(data[x]):
        # A mostly-numeric column keeps its non-numeric cells as text
        # ("Pending"), and grouping on mixed floats and strings fails while
        # sorting the keys. Group on the values as written.
        data = data.assign(**{x: data[x].astype(str)})
    out = (data.groupby(x, observed=True)[y].agg(agg).dropna().reset_index()
           .sort_values(y, ascending=False, kind="stable", ignore_index=True))
    if not len(out):
        raise ChartError(f"No rows have both '{x}' and '{y}'")
    at = time_order(data[x])
    if at:
        out = out.sort_values(x, key=lambda v: v.map(at), kind="stable", ignore_index=True)
        out.attrs["in_time"] = True
        if top and len(out) > max(top, MOST_TIMES):
            left_out = "{:,} latest of {:,}".format(max(top, MOST_TIMES), len(out))
            out = out.tail(max(top, MOST_TIMES)).reset_index(drop=True)
            out.attrs.update(in_time=True, left_out=left_out)
        return out
    if top and len(out) > top:
        left_out = "{:,} highest of {:,}".format(top, len(out))
        out = out.head(top)
        out.attrs["left_out"] = left_out
    return out


# ── charts of grouped figures ────────────────────────────────────────────

@_serial
def make_bar(df, x, y, title="", name=""):
    """One bar for each row of a table with a row per group. `name` says what
    the figures are, when it is more than the column they came from."""
    fig = px.bar(df, x=x, y=y, template=TEMPLATE,
                 labels={x: _axis(x, df), y: _lab(name or y)},
                 color_discrete_sequence=PALETTE[:1])
    fig.update_traces(hovertemplate="%{x}<br>%{y:,.4~g}<extra></extra>")
    if len(df) <= 12:
        # Values on the bars, as an exhibit prints them; reading each off
        # the axis gridlines was the reader's job.
        fig.update_traces(texttemplate="%{y:.3~s}", textposition="outside",
                          cliponaxis=False)
    return _style(fig, title)


@_serial
def make_line(df, x, y, title="", fill=False, name=""):
    at = time_order(df[x])
    fig = px.line(df.sort_values(x, key=(lambda v: v.map(at)) if at else None), x=x, y=y, template=TEMPLATE,
                  labels={x: _axis(x, df), y: _lab(name or y)},
                  color_discrete_sequence=PALETTE, markers=len(df) <= 40)
    said = {"month": "%b %Y", "quarter": "Q%q %Y", "year": "%Y"}.get(df.attrs.get("period"))
    if said:
        fig.update_xaxes(hoverformat=said)
    if fill:
        fig.update_traces(fill="tozeroy")
    return _style(fig, title)


# ── charts of every row ──────────────────────────────────────────────────

@_serial
def make_scatter(df, x, y, color=None, title=""):
    """One point per row; a random 3,000 of a longer table, and the axis says
    so. They were its first 3,000: the oldest rows of a file in date order."""
    data = df[list(dict.fromkeys(c for c in (x, y, color) if c))].dropna(subset=[x, y])
    if data.empty:
        raise ChartError(f"No rows have both '{x}' and '{y}'")
    if len(data) > MAX_POINTS:
        left_out = "a random {:,} of {:,} records".format(MAX_POINTS, len(data))
        data = data.sample(MAX_POINTS, random_state=0)
        data.attrs["left_out"] = left_out
    if color and is_categorical_like(data[color]):
        # Every value is a series of its own; a name column made thousands.
        named = data[color].value_counts().index[:9]
        text = data[color].astype(str)
        data = data.assign(**{color: text.where(data[color].isin(named), "Other")})
    fig = px.scatter(data, x=x, y=y, color=color, template=TEMPLATE,
                     labels={x: _axis(x, data), y: _lab(y)},
                     color_discrete_sequence=PALETTE, opacity=0.7)
    return _style(fig, title)


def _bins(v: np.ndarray, most: int):
    """The edges of at most about `most` equal steps over the values `v`, on
    round figures. A run of whole numbers short enough gets a step for each."""
    lo, hi = float(v.min()), float(v.max())
    whole = bool((v == np.floor(v)).all())
    if lo == hi or (whole and hi - lo <= most):
        return np.arange(lo - 0.5, hi + 1), True
    raw = (hi - lo) / most
    power = 10.0 ** math.floor(math.log10(raw))
    step = next(m * power for m in ((1, 2, 5, 10) if whole else (1, 2, 2.5, 5, 10))
                if m * power >= raw * (1 - 1e-9))
    # Rounded, because 3 x 0.05 is a little over 0.15 and 0.3 / 0.05 a little
    # under 6: discounts of 0.15 and 0.3 were counted with the step below.
    edges = np.arange(math.floor(lo / step + 1e-9), math.floor(hi / step + 1e-9) + 2) * step
    edges = np.round(edges, max(0, 1 - math.floor(math.log10(step))))
    return (edges if edges[0] <= lo else np.r_[edges[0] - step, edges]), False


def make_histogram(df, col, nbins=40, title=""):
    """How the values of a column spread, counted here from every row. The
    browser was sent every value, twice, to count them itself: 14 MB for one
    chart of a 600,000-row table."""
    s = df[col].dropna()
    if not len(s):
        raise ChartError(f"'{col}' has no values")
    if is_categorical_like(s) or _is_date(s):
        records = "Records" if col != "Records" else "Rows"
        return make_bar(aggregate(pd.DataFrame({col: s, records: 1}), col, records, "count",
                                  MAX_BARS), col, records, title)
    v = s.to_numpy(dtype=float, na_value=np.nan)
    v = v[np.isfinite(v)]
    if not len(v):
        raise ChartError(f"'{col}' has no values")
    from app.engines.outliers import fences
    edges, single = _bins(v, nbins)
    counts, _ = np.histogram(v, edges)
    middle, step = (edges[:-1] + edges[1:]) / 2, edges[1] - edges[0]
    names = (["{:,.10g}".format(m) for m in middle] if single else
             ["{:,.10g} to {:,.10g}".format(a, b) for a, b in zip(edges[:-1], edges[1:])])
    q1, median, q3 = (float(q) for q in np.percentile(v, [25, 50, 75]))
    low, high = fences(v) or (v.min(), v.max())
    whiskers = {"lowerfence": [float(v[v >= low].min())],
                "upperfence": [float(v[v <= high].max())], "mean": [float(v.mean())]}
    # Built from parts: px.histogram wants the values themselves.
    with PLOTLY_LOCK:
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.16, 0.84],
                            vertical_spacing=0.03)
        fig.update_layout(template=TEMPLATE, bargap=0.04, showlegend=False)
        fig.add_trace(go.Box(q1=[q1], median=[median], q3=[q3], **whiskers, orientation="h",
                             name="", marker_color=PALETTE[0]), row=1, col=1)
        fig.add_trace(go.Bar(x=middle, y=counts, width=step * 0.96, hovertext=names,
                             hovertemplate="%{hovertext}<br>%{y:,} records<extra></extra>",
                             marker_color=PALETTE[0]), row=2, col=1)
        fig.update_yaxes(showticklabels=False, row=1, col=1)
        fig.update_yaxes(title_text="Records", row=2, col=1)
        fig.update_xaxes(title_text=_lab(col), row=2, col=1)
        return _style(fig, title)


@_serial
def make_pie(df, names_col, values_col, title="", max_slices=10):
    """Shares of the whole: the largest slices, then one "Other".

    This took `.head(10)` of the groups in alphabetical order, so with more
    than ten categories the biggest could be missing — a category holding
    98.6% of the total was left out and ten others shown at 10% each.
    """
    totals = df.groupby(names_col)[values_col].sum().sort_values(ascending=False, kind="stable")
    if totals.iloc[-1] < 0:
        raise ChartError(f"Some totals of '{values_col}' are below zero, so they have no share "
                         f"of the whole — use a bar chart")
    if len(totals) > max_slices:
        top = totals.iloc[:max_slices - 1]
        other = totals.iloc[max_slices - 1:].sum()
        totals = pd.concat([top, pd.Series({"Other ({} more)".format(
            len(totals) - (max_slices - 1)): other})])
    agg = totals.rename_axis(names_col).reset_index(name=values_col)
    return _style(px.pie(
        agg, names=names_col, values=values_col,
        template=TEMPLATE, hole=0.45,
        color_discrete_sequence=PALETTE), title)


def make_heatmap(df, cols):
    """Rank correlation between the measures `cols` of a table, as every page
    and report quotes it."""
    from app.engines.domains.base import correlations, from_one_to_the_next
    cols = list(cols)
    if len(cols) < 2:
        raise ChartError("Need 2+ measure columns for a heatmap")
    grid = np.full((len(cols), len(cols)), np.nan)
    np.fill_diagonal(grid, 1.0)
    title = ""
    for e in correlations(df, min_r=0.0, of=cols):
        a, b = cols.index(e["col_a"]), cols.index(e["col_b"])
        grid[a, b] = grid[b, a] = round(e["r"], 2)
        title = "Changes" + from_one_to_the_next(e) if e["step"] else ""
    names = [_lab(c) for c in cols]
    with PLOTLY_LOCK:
        return _style(px.imshow(
            pd.DataFrame(grid, index=names, columns=names), text_auto=True,
            template=TEMPLATE,
            color_continuous_scale="RdBu_r",
            zmin=-1, zmax=1), title)
