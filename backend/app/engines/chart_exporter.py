"""
engines/chart_exporter.py — the charts printed in the PDF reports, each
with a caption computed from the very numbers it plots.

What this replaced, and why:
- Every chart summed its measure by group, so a report showed "tenure by
  department" as 1,300 years and the share of total salary as a pie. A
  measure is totalled only when a total means something (revenue, cost,
  units); otherwise it is averaged, and the axis says which.
- The text beside each chart was written separately, by guessing the
  columns back from the title, and fell back to the first numeric column —
  usually an identifier. "tenure_years over time" was described as
  "Employee Id across 4 Department groups". The caption is now built from
  the aggregated data the chart draws.
- Charts drew in their own blues whatever the report's colours, carried a
  second title inside the image, and included identifiers in the
  correlation matrix.
- A chart now appears only when it shows something: a trend needs an event
  date and four full months; a correlation matrix needs a correlation.
"""
from __future__ import annotations

import contextlib
import io
import logging
import os
import re
import threading
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from app.engines.domains.base import is_id_column  # noqa: E402
from app.i18n import column_name, month_year, tr  # noqa: E402
from app.services.dtypes import MONTH_END, text_columns  # noqa: E402

logger = logging.getLogger(__name__)


from app.services.stat_guards import p_eq  # noqa: E402

@dataclass
class ReportChart:
    title: str
    png: bytes
    caption: str
    kind: str
    columns: Tuple[str, ...] = field(default_factory=tuple)


# ── vocabulary ────────────────────────────────────────────

# A total of these means something; of anything else it does not.
_ADDITIVE = {"revenue", "sales", "amount", "cost", "costs", "expense", "expenses",
             "spend", "profit", "income", "units", "quantity", "qty", "orders",
             "volume", "budget", "opex", "capex", "payment", "payments", "fee",
             "fees", "tax", "sold", "gmv", "turnover", "bookings", "hours"}
_MONEY = {"revenue", "sales", "amount", "cost", "expense", "spend", "profit",
          "income", "budget", "gmv", "turnover", "bookings", "salary", "price"}
# Dates that mark when something began, not when an event happened: a
# trend over them plots a cohort artefact (tenure falls with hire date).
_NOT_EVENT_DATE = {"hire", "hired", "birth", "dob", "born", "join", "joined",
                   "joining", "start", "started", "founded", "opened", "since"}
_GROUP_WORDS = {"region", "department", "dept", "category", "segment", "channel",
                "team", "product", "type", "plan", "tier", "store", "branch",
                "country", "city", "division", "unit", "group", "source"}


def _words(col) -> set:
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", str(col))
    return {w for w in re.split(r"[^a-z0-9]+", spaced.lower()) if w}


def _label(col) -> str:
    """'tenure_years' → 'Tenure years' for axis labels and captions; in a
    report written in another language, the column's name in it when the
    column dictionary knows it ('वेतन')."""
    translated = column_name(col)
    if translated != str(col):
        return translated
    s = re.sub(r"[_\s]+", " ", str(col)).strip()
    return s[:1].upper() + s[1:]


def is_additive(col) -> bool:
    return bool(_words(col) & _ADDITIVE)


def fmt(x: float, money: bool = False) -> str:
    """A figure as a reader writes it: 1,250 · 3.4M · 0.42."""
    if x is None or not np.isfinite(x):
        return "—"
    a = abs(x)
    # "9.3M" is English shorthand; another language spells the magnitude
    # out in its own words (from the catalogue).
    from app import i18n
    english = i18n.current() == i18n.DEFAULT
    if a >= 1e9:
        s = ("{:.1f}B".format(x / 1e9) if english
             else tr("{n} billion", n="{:.1f}".format(x / 1e9)))
    elif a >= 1e6:
        s = ("{:.1f}M".format(x / 1e6) if english
             else tr("{n} million", n="{:.1f}".format(x / 1e6)))
    elif a >= 1e4:
        s = "{:,.0f}".format(x)
    elif a >= 100:
        s = "{:,.0f}".format(x)
    elif a >= 1:
        s = "{:,.2f}".format(x).rstrip("0").rstrip(".")
    else:
        s = "{:.2g}".format(x)
    return s


def fmt_pair(a: float, b: float) -> tuple:
    """Two figures for comparison, at one precision: "0.104 against 0.028",
    not fmt's "0.1 against 0.028", which reads as a rounder number."""
    if (a is not None and b is not None and np.isfinite(a) and np.isfinite(b)
            and max(abs(a), abs(b)) < 1):
        small = min((abs(x) for x in (a, b) if x), default=0.0)
        dec = max(2, 1 - int(np.floor(np.log10(small)))) if small else 2
        return "{:.{d}f}".format(a, d=dec), "{:.{d}f}".format(b, d=dec)
    return fmt(a), fmt(b)


def fmt_scaled(x: float, ref: float) -> str:
    """`x` on the scale `fmt` gives `ref`, so the figures of one list read
    alike: 1.0M · 0.54M rather than 1.0M · 544,604."""
    if x is None or not np.isfinite(x) or ref is None or not np.isfinite(ref):
        return fmt(x)
    r = abs(ref)
    if r >= 1e9:
        div, unit, word = 1e9, "B", "{n} billion"
    elif r >= 1e6:
        div, unit, word = 1e6, "M", "{n} million"
    else:
        return fmt(x)
    v = x / div
    n = "{:.1f}".format(v) if abs(v) >= 1 or v == 0 else "{:.2f}".format(v)
    from app import i18n
    return n + unit if i18n.current() == i18n.DEFAULT else tr(word, n=n)


def _pct(x: float) -> str:
    return "{:.0f}%".format(x) if abs(x) >= 10 else "{:.1f}%".format(x)


# ── drawing ───────────────────────────────────────────────

def _font_family() -> Optional[list]:
    from matplotlib import font_manager as fm
    from app.engines.pdf_fonts import FONT_DIR
    try:
        for f in ("Carlito-Regular.ttf", "Carlito-Bold.ttf"):
            p = os.path.join(FONT_DIR, f)
            if os.path.exists(p):
                fm.fontManager.addfont(p)
        # Hindi, Arabic and CJK labels fall back to the bundled Noto faces
        # instead of drawing as boxes.
        from app.engines.pdf_fonts import matplotlib_fallbacks
        return ["Carlito"] + matplotlib_fallbacks()
    except Exception:
        logger.debug("chart font unavailable", exc_info=True)
        return None


_FAMILY = _font_family()


def _rc(T: dict) -> dict:
    rc = {
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": T["border"], "axes.labelcolor": T["text_muted"],
        "xtick.color": T["text_muted"], "ytick.color": T["text_muted"],
        "text.color": T["text"], "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlesize": 10, "axes.labelsize": 9, "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5, "legend.fontsize": 8.5, "legend.frameon": False,
    }
    if _FAMILY:
        rc["font.family"] = _FAMILY
    return rc


_ONE_AT_A_TIME = threading.Lock()


@contextlib.contextmanager
def _drawing(T: dict):
    """The settings a chart is drawn with. Matplotlib keeps them, and the
    current figure, for the whole process and says it must not be used by two
    threads at once: two reports made at the same moment left each other's
    settings behind."""
    with _ONE_AT_A_TIME, plt.rc_context(_rc(T)):
        try:
            yield
        finally:
            plt.close("all")                     # also after a chart that failed


def _png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return buf.getvalue()


def _value_axis(ax, T, horizontal: bool):
    from matplotlib.ticker import FuncFormatter
    form = FuncFormatter(lambda v, _: fmt(v))
    (ax.xaxis if horizontal else ax.yaxis).set_major_formatter(form)
    ax.grid(axis="x" if horizontal else "y", color=T["border"], linewidth=0.6)
    ax.set_axisbelow(True)


def _bars(T, labels, values, value_label, ref=None, ref_label="",
          percent=False) -> bytes:
    """Horizontal bars, largest at the top: readable for any label length."""
    n = len(values)
    with _drawing(T):
        fig, ax = plt.subplots(figsize=(7.6, max(1.6, 0.36 * n + 0.7)))
        y = np.arange(n)[::-1]
        ax.barh(y, values, color=T["accent"], height=0.62)
        ax.set_yticks(y)
        ax.set_yticklabels([str(l)[:28] for l in labels])
        top = max(values) if len(values) else 0
        for yi, v in zip(y, values):
            ax.text(v + top * 0.01, yi, (_pct(v) if percent else fmt(v)),
                    va="center", fontsize=8.5, color=T["text"])
        if ref is not None:
            ax.axvline(ref, color=T["text_muted"], linestyle="--", linewidth=0.9)
            ax.text(ref, n - 0.35, " " + ref_label, fontsize=8, color=T["text_muted"],
                    va="bottom")
        ax.set_xlim(0, top * 1.15 if top > 0 else 1)
        ax.set_xlabel(value_label)
        _value_axis(ax, T, horizontal=True)
        if percent:
            from matplotlib.ticker import FuncFormatter
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "{:.0f}%".format(v)))
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        return _png(fig)


# ── choosing what to chart ────────────────────────────────

def _measures(df: pd.DataFrame) -> List[str]:
    """Measure columns, most useful first: money and recognised business
    measures, then anything with a known good direction, then the rest."""
    from app.engines.benchmarking import metric_direction
    scored = []
    for c in df.select_dtypes(include="number").columns:
        s = df[c]
        if pd.api.types.is_bool_dtype(s) or is_id_column(c, s):
            continue
        s = s.dropna()
        if len(s) < 5 or s.nunique() <= 2:
            continue      # constant, or a 0/1 flag — a rate, not a measure
        w = _words(c)
        score = 0.0
        if w & _MONEY:
            score += 20
        if w & _ADDITIVE:
            score += 10
        if metric_direction(c, df[c]):
            score += 5
        mean = float(s.mean())
        if mean:
            score += min(abs(float(s.std()) / mean), 2.0)
        scored.append((score, c))
    scored.sort(key=lambda t: -t[0])
    return [c for _, c in scored]


# Kept for callers that rank measures directly.
def _rank_measures(df: pd.DataFrame, cols: List[str]) -> List[str]:
    keep = set(cols)
    return [c for c in _measures(df) if c in keep]


def _group_column(df: pd.DataFrame, exclude=()) -> Optional[str]:
    best = None
    for c in text_columns(df):
        if c in exclude or is_id_column(c, df[c]):
            continue
        k = df[c].nunique(dropna=True)
        named = bool(_words(c) & _GROUP_WORDS)
        # A named grouping can have many members (a shop selling to 43
        # countries); the chart shows the 12 largest. An unnamed text column
        # with that many values is more often free text.
        if not 2 <= k <= (60 if named else 30):
            continue
        vc = df[c].value_counts()
        if vc.iloc[-1] < 5 and k > 12 and not named:
            continue
        score = (10 if _words(c) & _GROUP_WORDS else 0) + (5 if 3 <= k <= 12 else 0) \
            - (3 if k == 2 else 0)
        if best is None or score > best[0]:
            best = (score, c)
    return best[1] if best else None


def _event_date(df: pd.DataFrame) -> Optional[str]:
    for c in df.select_dtypes(include="datetime").columns:
        if _words(c) & _NOT_EVENT_DATE:
            continue
        if df[c].notna().sum() >= 20:
            return c
    return None


def _outcome(df: pd.DataFrame) -> Optional[Tuple[str, pd.Series, str]]:
    """A named two-value outcome (attrition, churn, returned…), as 0/1."""
    from app.engines.predictive import _BINARY_TARGET_NAMES, _EVENT_WORDS, _to_binary
    for c in df.columns:
        s = df[c].dropna()
        if s.nunique() != 2 or len(s) < 30:
            continue
        values = {str(v).lower().strip() for v in s.unique()}
        named = any(k in str(c).lower() for k in _BINARY_TARGET_NAMES + ("returned", "converted"))
        if not named and not (values & (_EVENT_WORDS - {"1", "1.0", "y", "t"})):
            continue
        coded = _to_binary(df[c])
        if coded is None:
            continue
        y, event = coded
        y = y.where(df[c].notna())
        if 0.02 <= y.mean() <= 0.98:
            return c, y, event
    return None


# ── the charts ────────────────────────────────────────────

def _by_group(df, T, metric, group) -> Optional[ReportChart]:
    from scipy import stats as st
    additive = is_additive(metric)
    data = df[[group, metric]].dropna()
    counts = data[group].value_counts()
    top = counts.index[:12]
    data = data[data[group].isin(top)]
    agg = data.groupby(group)[metric].agg("sum" if additive else "mean")
    agg = agg.sort_values(ascending=False)
    if len(agg) < 2:
        return None
    m_lbl = _label(metric).lower()
    what = tr("Total {measure}", measure=m_lbl) if additive \
        else tr("Average {measure}", measure=m_lbl)
    png = _bars(T, list(agg.index), agg.values, what)

    hi, lo = agg.index[0], agg.index[-1]
    gap = (agg.iloc[0] - agg.iloc[-1]) / abs(agg.iloc[-1]) * 100 if agg.iloc[-1] else float("nan")
    parts = []
    if additive:
        share = agg.iloc[0] / agg.sum() * 100 if agg.sum() else 0
        parts.append(tr("{high} has the largest total {measure} ({high_value}, {share} of "
                        "the total shown); {low} the smallest ({low_value}).",
                        high=hi, measure=m_lbl, high_value=fmt(agg.iloc[0]),
                        share=_pct(share), low=lo, low_value=fmt(agg.iloc[-1])))
    elif np.isfinite(gap):
        parts.append(tr("Average {measure} is highest in {high} ({high_value}) and lowest "
                        "in {low} ({low_value}), a {gap} difference.",
                        measure=m_lbl, high=hi, high_value=fmt(agg.iloc[0]), low=lo,
                        low_value=fmt(agg.iloc[-1]), gap=_pct(gap)))
    else:
        parts.append(tr("Average {measure} is highest in {high} ({high_value}) and lowest "
                        "in {low} ({low_value}).",
                        measure=m_lbl, high=hi, high_value=fmt(agg.iloc[0]), low=lo,
                        low_value=fmt(agg.iloc[-1])))
    groups = [g[metric].values for _, g in data.groupby(group) if len(g) >= 3]
    if len(groups) >= 2:
        try:
            p = float(st.kruskal(*groups).pvalue)
            if additive:
                # A total also grows with the number of records, so say
                # which of the two is behind the ranking.
                if p < 0.05:
                    med = data.groupby(group)[metric].median().reindex(agg.index)
                    parts.append(tr(
                        "Individual {measure} values differ between groups by more than "
                        "chance (Kruskal-Wallis p{p}): the typical record is largest in "
                        "{top} (median {top_value}) and smallest in {bottom} (median "
                        "{bottom_value}).", measure=m_lbl, p=p_eq(p),
                        top=med.idxmax(), top_value=fmt(med.max()),
                        bottom=med.idxmin(), bottom_value=fmt(med.min())))
                else:
                    parts.append(tr(
                        "Individual {measure} values do not differ between groups by more "
                        "than chance (Kruskal-Wallis p{p}); the totals differ mainly because "
                        "the groups have different numbers of records.",
                        measure=m_lbl, p=p_eq(p)))
                # The smallest total can belong to the group with the largest
                # records: "West the smallest" read as West selling less per
                # order when it sold more per order on fewer orders.
                avg = data.groupby(group)[metric].mean()
                if avg[lo] >= avg[hi]:
                    parts.append(tr(
                        "{low} has the smallest total because it has fewer records "
                        "({low_n} against {high_n} in {high}); its average record is "
                        "larger: {low_avg} against {high_avg}.",
                        low=lo, high=hi, low_n=fmt(int(counts[lo])),
                        high_n=fmt(int(counts[hi])), low_avg=fmt(avg[lo]),
                        high_avg=fmt(avg[hi])))
            else:
                parts.append(
                    tr("The groups differ by more than chance would explain (Kruskal-Wallis "
                       "p{p}).", p=p_eq(p)) if p < 0.05 else
                    tr("Differences this size are within what chance alone produces "
                       "(Kruskal-Wallis p{p}), so the ranking should not be relied on.",
                       p=p_eq(p)))
        except Exception:
            logger.debug("kruskal failed", exc_info=True)
    n_lo, n_hi = int(counts[top].min()), int(counts[top].max())
    parts.append(tr("Each group has {low}–{high} records; the 12 largest of {groups} groups "
                    "are shown.", low=fmt(n_lo), high=fmt(n_hi), groups=len(counts))
                 if len(counts) > 12 else
                 tr("Each group has {low}–{high} records.", low=fmt(n_lo), high=fmt(n_hi)))
    return ReportChart(title=tr("{what} by {group}", what=what, group=_label(group).lower()),
                       png=png,
                       caption=" ".join(parts), kind="by_group", columns=(metric, group))


def _rate_by_group(df, T, outcome, group) -> Optional[ReportChart]:
    from app.services.stat_guards import chi2_association
    col, y, event = outcome
    data = pd.DataFrame({"g": df[group], "y": y}).dropna()
    counts = data["g"].value_counts()
    data = data[data["g"].isin(counts.index[:12])]
    rate = (data.groupby("g")["y"].mean() * 100).sort_values(ascending=False)
    if len(rate) < 2:
        return None
    overall = float(data["y"].mean() * 100)
    what = "{} = {}".format(_label(col), event)
    png = _bars(T, list(rate.index), rate.values, tr("Share of records where {what}", what=what),
                ref=overall, ref_label=tr("overall {rate}", rate=_pct(overall)), percent=True)
    parts = [tr("Overall, {rate} of records have {what}. It is highest in {high} "
                "({high_rate}) and lowest in {low} ({low_rate}).",
                rate=_pct(overall), what=what, high=rate.index[0],
                high_rate=_pct(rate.iloc[0]), low=rate.index[-1], low_rate=_pct(rate.iloc[-1]))]
    test = chi2_association(pd.crosstab(data["g"], data["y"]))
    if test:
        parts.append(
            tr("The difference between groups is statistically significant "
               "(chi-square p{p}).", p=p_eq(test["p"])) if test["p"] < 0.05 else
            tr("The difference between groups is not statistically significant "
               "(chi-square p{p}).", p=p_eq(test["p"])))
    return ReportChart(title=tr("{outcome} rate by {group}", outcome=_label(col),
                                group=_label(group).lower()),
                       png=png, caption=" ".join(parts), kind="rate", columns=(col, group))


def _trend(df, T, metric, date_col) -> Optional[ReportChart]:
    additive = is_additive(metric)
    data = df[[date_col, metric]].dropna().set_index(date_col).sort_index()
    if data.empty:
        return None
    monthly = data[metric].resample(MONTH_END).agg("sum" if additive else "mean")
    days = data[metric].resample(MONTH_END).apply(lambda s: s.index.normalize().nunique())
    # A month the data only partly covers is not comparable to the others.
    first, last = data.index.min(), data.index.max()
    keep = monthly.index
    if len(keep) and first.day > 3:
        keep = keep[1:]
    # The same rule as the scorecard: a last month missing more than three
    # days is cut. "Before the 25th" kept a month ending on the 26th, four
    # days short, and a chart title read "-28% in Nov" beside a scorecard
    # that had rightly stopped at October.
    if len(keep) and ((last + pd.offsets.MonthEnd(0)).normalize() - last.normalize()).days > 3:
        keep = keep[:-1]
    monthly = monthly.loc[keep]
    monthly = monthly[days.loc[keep] > 0]
    if len(monthly) < 4:
        return None
    what = tr("Monthly total {measure}", measure=_label(metric).lower()) if additive \
        else tr("Monthly average {measure}", measure=_label(metric).lower())
    # Each point sits at the start of its month: resampling labels a month
    # by its last day, which put January's value beside the February tick.
    x = monthly.index.to_period("M").to_timestamp()
    with _drawing(T):
        fig, ax = plt.subplots(figsize=(7.6, 3.0))
        ax.plot(x, monthly.values, color=T["accent"], linewidth=1.8,
                marker="o" if len(monthly) <= 24 else None, markersize=3.2)
        ax.set_ylabel(what)
        _value_axis(ax, T, horizontal=False)
        lo = float(monthly.min())
        # A total starts from zero, or a 20% movement looks like a collapse.
        if additive and lo >= 0:
            ax.set_ylim(0, float(monthly.max()) * 1.1)
        import matplotlib.dates as mdates
        loc = mdates.AutoDateLocator(maxticks=8)
        ax.xaxis.set_major_locator(loc)
        from matplotlib.ticker import FuncFormatter
        ax.xaxis.set_major_formatter(FuncFormatter(
            lambda v, _: month_year(mdates.num2date(v)) if len(monthly) <= 36
            else str(mdates.num2date(v).year)))
        png = _png(fig)
    change = (monthly.iloc[-1] - monthly.iloc[0]) / abs(monthly.iloc[0]) * 100 \
        if monthly.iloc[0] else float("nan")
    peak = monthly.idxmax()
    caption = tr("{what} went from {first} in {first_month} to {last} in {last_month}"
                 "{change}. The highest month was {peak_month} ({peak}). Months the data "
                 "only partly covers are left out.",
                 what=what, first=fmt(monthly.iloc[0]),
                 first_month=month_year(monthly.index[0]), last=fmt(monthly.iloc[-1]),
                 last_month=month_year(monthly.index[-1]),
                 change=" ({:+.0f}%)".format(change) if np.isfinite(change) else "",
                 peak_month=month_year(peak), peak=fmt(monthly.max()))
    return ReportChart(title=what, png=png, caption=caption, kind="trend",
                       columns=(metric, date_col))


def _distribution(df, T, metric) -> Optional[ReportChart]:
    s = df[metric].dropna()
    if len(s) < 20:
        return None
    q1, med, q3 = (float(v) for v in s.quantile([0.25, 0.5, 0.75]))
    with _drawing(T):
        fig, ax = plt.subplots(figsize=(7.6, 2.9))
        bins = min(30, max(8, int(np.sqrt(len(s)))))
        if s.nunique() <= 25 and pd.api.types.is_integer_dtype(s):
            bins = np.arange(s.min() - 0.5, s.max() + 1.5, 1)
        ax.hist(s, bins=bins, color=T["accent"], alpha=0.85, edgecolor="white", linewidth=0.6)
        ax.axvline(med, color=T["primary"], linewidth=1.2, linestyle="--")
        # Headroom above the tallest bar, so the label sits on white rather
        # than printed across the bars.
        top = ax.get_ylim()[1] * 1.18
        ax.set_ylim(0, top)
        ax.text(med, top * 0.98, " " + tr("median {value}", value=fmt(med)), fontsize=8,
                color=T["primary"], va="top",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
        ax.set_xlabel(_label(metric))
        ax.set_ylabel(tr("Records"))
        _value_axis(ax, T, horizontal=False)
        from matplotlib.ticker import FuncFormatter
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt(v)))
        png = _png(fig)
    skew = float(s.skew())
    shape = ("closely bunched around the middle" if abs(skew) < 0.5 else
             "stretched towards high values, so the median is the better summary"
             if skew > 0 else "stretched towards low values, so the median is the better summary")
    caption = tr("Half the records have {measure} between {q1} and {q3} (median {median}). "
                 "The spread is {shape:t}. Range: {low} to {high}.",
                 measure=_label(metric).lower(), q1=fmt(q1), q3=fmt(q3), median=fmt(med),
                 shape=shape, low=fmt(s.min()), high=fmt(s.max()))
    return ReportChart(title=tr("Distribution of {measure}", measure=_label(metric).lower()),
                       png=png,
                       caption=caption, kind="distribution", columns=(metric,))


def _correlations(df, T, measures) -> Optional[ReportChart]:
    from app.engines.story_engine import _is_tautological_pair
    cols = measures[:8]
    if len(cols) < 3:
        return None
    corr = df[cols].corr(method="spearman")
    off = corr.where(~np.eye(len(cols), dtype=bool))
    # dropna: pandas 3 keeps the masked diagonal in stack(), and a NaN
    # pair fails every comparison, so "Quantity and quantity (r=1.00)"
    # passed the threshold below.
    pairs = off.abs().stack().dropna().sort_values(ascending=False)
    # Pairs that are arithmetic (revenue against the quantity it is
    # computed from) say nothing about the business; a grid made only of
    # them is an exhibit with no finding.
    pairs = pairs[[not _is_tautological_pair(str(a), str(b)) for a, b in pairs.index]]
    # Only pairs larger than chance, on the p adjusted for every pair tested
    # (the helper the findings use). The caption named the strongest pairs
    # as moving together with no test: on 25 rows, r=0.35 is chance.
    from app.engines.domains.base import correlations as _tested_pairs
    beyond_chance = {frozenset((e["col_a"], e["col_b"]))
                     for e in _tested_pairs(df[cols], min_r=0.0) if e.get("significant")}
    pairs = pairs[[frozenset((a, b)) in beyond_chance for a, b in pairs.index]]
    if pairs.empty or pairs.iloc[0] < 0.3:
        return None            # a grid of zeros, or of chance, tells the reader nothing
    n = len(cols)
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("t", [T["negative"], "#FFFFFF", T["accent"]])
    with _drawing(T):
        fig, ax = plt.subplots(figsize=(min(7.6, 1.0 * n + 2.4), min(6.0, 0.8 * n + 1.4)))
        ax.imshow(corr.values, cmap=cmap, vmin=-1, vmax=1)
        for i in range(n):
            for j in range(n):
                v = corr.values[i, j]
                ax.text(j, i, "{:.2f}".format(v), ha="center", va="center", fontsize=8,
                        color="white" if abs(v) > 0.6 else T["text"])
        names = [_label(c) for c in cols]
        ax.set_xticks(range(n))
        ax.set_xticklabels(names, rotation=30, ha="right")
        ax.set_yticks(range(n))
        ax.set_yticklabels(names)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
        png = _png(fig)
    seen, lines = set(), []
    for (a, b), _ in pairs.items():
        if a == b:
            continue
        if (b, a) in seen or len(lines) >= 3:
            continue
        seen.add((a, b))
        r = corr.loc[a, b]
        if abs(r) < 0.3:
            break
        lines.append(tr("{a} and {b} (move together, r={r})", a=_label(a), b=_label(b).lower(),
                        r="{:.2f}".format(r)) if r > 0 else
                     tr("{a} and {b} (move in opposite directions, r={r})", a=_label(a),
                        b=_label(b).lower(), r="{:.2f}".format(r)))
    caption = tr("Strongest relationships: {pairs}. Spearman rank correlation over {n} "
                 "records; each is larger than chance once p-values are adjusted for the "
                 "number of pairs. It shows that two measures move together, not that "
                 "one causes the other.", pairs="; ".join(lines), n=fmt(len(df)))
    return ReportChart(title=tr("How the measures relate"), png=png, caption=caption,
                       kind="correlation", columns=tuple(cols))


_ITEM_WORDS = {"product", "description", "item", "sku", "title", "name", "article",
               "stockcode", "model"}


def _item_column(df: pd.DataFrame) -> Optional[str]:
    """What is sold: a product or description column with many values."""
    for c in text_columns(df):
        w = _words(c)
        if not w & _ITEM_WORDS or w & {"customer", "client", "user", "first", "last"}:
            continue
        k = df[c].nunique(dropna=True)
        if 15 <= k <= len(df) * 0.5:
            return c
    return None


_SERVICE_LINES = (r"\b(?:postage|shipping|delivery|carriage|freight|fee|fees|charges?|"
                  r"manual|adjust(?:ment)?|discount|bank charges|samples?|"
                  r"cruk commission|amazon fee)\b")


def _plural_items(item) -> str:
    """What a reader calls the things in an item column: a "Description"
    column holds products, not "descriptions"."""
    w = _words(item)
    if w & {"description", "title", "name", "article", "stockcode", "sku", "product"}:
        return tr("products")
    label = _label(item).lower()
    return label if label.endswith("s") else label + "s"


def _top_items(df, T, metric, item) -> Optional[ReportChart]:
    """The ten items with the largest total, and their share of it."""
    data = df[[item, metric]].dropna()
    # Postage, fees and manual adjustments are lines on an invoice, not
    # things sold: "DOTCOM POSTAGE" ranked second among a retailer's
    # "products". They stay in every total, only out of this ranking.
    service = data[item].astype(str).str.contains(_SERVICE_LINES, case=False, regex=True)
    n_service = int(data.loc[service, item].nunique())
    data = data[~service]
    agg = data.groupby(item)[metric].sum()
    total = float(agg[agg > 0].sum())
    if total <= 0 or len(agg) < 15:
        return None
    top = agg.sort_values(ascending=False).iloc[:10]
    labels = [str(x)[:38] for x in top.index]
    m_lbl = _label(metric).lower()
    png = _bars(T, labels, top.values, tr("Total {measure}", measure=m_lbl))
    share = float(top.sum()) / total * 100
    items = _plural_items(item)
    caption = tr("The ten largest of {n} {items} bring {share} of total {measure}; the "
                 "largest, {first}, brings {first_share}.",
                 n=fmt(len(agg)), items=items, share=_pct(share),
                 measure=m_lbl, first=labels[0],
                 first_share=_pct(float(top.iloc[0]) / total * 100))
    if n_service:
        caption += " " + tr("Postage, fees and manual adjustments are not products and "
                            "are left out of the ranking, not the totals.")
    return ReportChart(title=tr("Top ten {items} by {measure}", items=items,
                                measure=m_lbl),
                       png=png, caption=caption, kind="top_items", columns=(metric, item))


def build_report_charts(df: pd.DataFrame, theme_name: str = "", domain: str = "general",
                        max_charts: int = 5) -> List[ReportChart]:
    """The charts worth printing for this dataset, most useful first."""
    from app.engines import report_theme
    T = report_theme.get(theme_name, domain)
    measures = _measures(df)
    # The key messages are about revenue when there is a revenue column:
    # ranked by spread alone, profit led every exhibit of a sales file whose
    # first message was "Revenue fell 7.8%".
    try:
        from app.engines.scorecard import revenue_column
        rev = revenue_column(df)
    except Exception:
        logger.warning("revenue column lookup failed", exc_info=True)
        rev = None
    if rev in measures:
        measures = [rev] + [m for m in measures if m != rev]
    outcome = _outcome(df)
    group = _group_column(df, exclude=(outcome[0],) if outcome else ())
    date_col = _event_date(df)
    primary = measures[0] if measures else None

    plan = []
    if outcome and group:
        plan.append(lambda: _rate_by_group(df, T, outcome, group))
    item = _item_column(df)
    if primary and date_col:
        plan.append(lambda: _trend(df, T, primary, date_col))
    if primary and group:
        plan.append(lambda: _by_group(df, T, primary, group))
    if primary and item and is_additive(primary):
        plan.append(lambda: _top_items(df, T, primary, item))
    if primary:
        plan.append(lambda: _distribution(df, T, primary))
    if len(measures) >= 3:
        plan.append(lambda: _correlations(df, T, measures))
    if len(measures) >= 2 and group:
        plan.append(lambda: _by_group(df, T, measures[1], group))

    charts = []
    for make in plan:
        if len(charts) >= max_charts:
            break
        try:
            c = make()
        except Exception:
            logger.warning("report chart failed", exc_info=True)
            continue
        if c is not None:
            charts.append(c)
    return charts


def generate_all_charts(df: pd.DataFrame, theme_name: str = "Corporate Light",
                        max_charts: int = 5, domain: str = "general") -> List[Tuple[str, bytes]]:
    """(title, png) pairs, for callers that print no caption."""
    return [(c.title, c.png) for c in build_report_charts(df, theme_name, domain, max_charts)]
