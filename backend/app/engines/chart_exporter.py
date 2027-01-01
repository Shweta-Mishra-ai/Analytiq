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

from app.engines.domains.base import (  # noqa: E402
    group_columns, is_calendar_number, is_id_column, labels_as_text)
from app.i18n import column_name, full_stop, month_year, tr  # noqa: E402
from app.services.columns import (  # noqa: E402
    PERSONAL, PLANS, RUNNING, _periods_from, cost_column, covered, event_date, is_rate, money_column, named,
    profit_column, summary_of, words)
from app.services.dtypes import MONTH_END, text_columns  # noqa: E402

logger = logging.getLogger(__name__)


from app.services.stat_guards import HEADLINE_P, p_eq  # noqa: E402
from app.services.wording import once  # noqa: E402

@dataclass
class ReportChart:
    title: str
    png: bytes
    caption: str
    kind: str
    columns: Tuple[str, ...] = field(default_factory=tuple)
    # False for groups that chance alone could set this far apart.
    shows: bool = True


# ── vocabulary ────────────────────────────────────────────

# A total of these means something; of anything else it does not.
_ADDITIVE = {"revenue", "sales", "amount", "cost", "costs", "expense", "expenses",
             "spend", "profit", "income", "units", "quantity", "qty", "orders",
             "volume", "budget", "opex", "capex", "payment", "payments", "fee", "amt",
             "debit", "debits", "deposit", "deposits", "withdrawal", "withdrawals",
             "fees", "tax", "sold", "gmv", "turnover", "bookings", "hours",
             # Counted: "average conversions is highest in Email" was the
             # exhibit of a campaign file.
             "clicks", "impressions", "conversions", "leads", "signups", "visits",
             "sessions", "views", "installs", "downloads", "visitors", "registrations",
             "applications", "enquiries", "inquiries", "calls", "tickets", "complaints",
             "defects", "deliveries", "shipments", "admissions", "joiners", "leavers", "hires",
             "population", "inhabitants", "households",
             # What a sheet adds up itself without saying of what (sheet_layout).
             "figures"}
_MONEY = {"revenue", "sales", "amount", "cost", "expense", "spend", "profit",
          "income", "budget", "gmv", "turnover", "bookings", "salary", "price"}
_GROUP_WORDS = {"region", "department", "dept", "category", "segment", "channel",
                "team", "product", "type", "plan", "tier", "store", "branch",
                "country", "city", "division", "unit", "group", "source"}


def _words(col) -> set:
    return set(words(col))


def _label(col) -> str:
    """'tenure_years' → 'Tenure years' for axis labels and captions; in a
    report written in another language, the column's name in it when the
    column dictionary knows it ('वेतन')."""
    translated = column_name(col)
    if translated != str(col):
        return translated
    s = re.sub(r"[_\s]+", " ", str(col)).strip()
    # "MonthlyIncome" was printed as "monthlyincome".
    s = re.sub(r"(?<=[A-Za-z][a-z])([A-Z])(?=[a-z])", lambda m: " " + m.group(1).lower(), s)
    s = re.sub(r"\bover time\b", "overtime", s, flags=re.I)
    return s[:1].upper() + s[1:]


# Kept in capitals in the middle of a sentence: "distribution of cogs".
_ACRONYMS = {"AOV", "ARPU", "ARR", "CLV", "COGS", "CPA", "CPC", "CPM", "CSAT", "CTR", "EBIT",
             "EBITDA", "GMV", "GST", "HR", "INR", "KPI", "LTV", "MRP", "MRR", "NPS", "OEE", "ROAS",
             "ROI", "SKU", "SLA", "USD", "VAT",
             # and the periods a figure is given for
             "FY", "LY", "PY", "TY", "CY", "YTD", "MTD", "QTD",
             "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
             "January", "February", "March", "April", "June", "July", "August", "September",
             "October", "November", "December"}
_NUMBERED = re.compile(r"[A-Z]{1,3}\d")              # "FY23", "Q1", "H2"


def _mid(label: str) -> str:
    """A label in the middle of a sentence: "Net revenue" as "net revenue"."""
    return " ".join(w if w in _ACRONYMS or _NUMBERED.match(w) else w.lower() for w in label.split(" "))


def is_additive(col) -> bool:
    """Whether a total of this measure means something. "Total unit cost by
    region" and "total revenue per user" are not figures anyone can use."""
    # What one person or household earns is compared, not added up.
    if named(col, "income") and named(col, *PERSONAL):
        return False
    # "Actual" beside a budget is what was spent; an "actual temperature" is not.
    # "Credit" of a bank statement is; a credit limit or a credit score is not.
    if words(col) in (("actual",), ("actuals",), ("achieved",), ("achievement",), ("credit",), ("cr",),
                      ("dr",), ("money", "in"), ("money", "out")):
        return True
    if named(col, *RUNNING):
        return False
    return bool(_words(col) & _ADDITIVE) and not is_rate(col)


def adds_up(df: pd.DataFrame, col) -> bool:
    """Whether a total of this column of `df` means something: by its name, or
    because it is the money the file is about. The scorecard added up a shop's
    'Total' as its revenue, and every exhibit, tile and forecast averaged it.
    In a table of marks the same name is not money."""
    return is_additive(col) or col == money_column(df)[0]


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
    not fmt's "0.1 against 0.028", which reads as a rounder number; "6.01
    against 2.00", not "against 2"; "1.57M against 1.60M", not "1.6M against
    1.6M"."""
    if a is not None and b is not None and np.isfinite(a) and np.isfinite(b) \
            and min(abs(a), abs(b)) >= 1e6:
        div = 1e9 if min(abs(a), abs(b)) >= 1e9 else 1e6
        gap = abs(a - b) / div
        places = 1 if gap >= 0.1 or not gap else 2 if gap >= 0.01 else 3
        if places > 1:
            return tuple(_millions(x, div, places) for x in (a, b))
    if (a is not None and b is not None and np.isfinite(a) and np.isfinite(b)
            and max(abs(a), abs(b)) < 1):
        small = min((abs(x) for x in (a, b) if x), default=0.0)
        dec = max(2, 1 - int(np.floor(np.log10(small)))) if small else 2
        return "{:.{d}f}".format(a, d=dec), "{:.{d}f}".format(b, d=dec)
    if a is not None and b is not None and np.isfinite(a) and np.isfinite(b):
        top, less = max(abs(a), abs(b)), min(abs(a), abs(b))
        if less < (1e9 if top >= 1e9 else 1e6) <= top:       # "1.1M" beside "985,370"
            return _alike(a, top), _alike(b, top)
    one, other = fmt(a), fmt(b)
    if "." in one + other and all(x is not None and .1 <= abs(x) < 100 or not x for x in (a, b)):
        return "{:.2f}".format(a), "{:.2f}".format(b)
    return one, other


def _alike(x: float, top: float) -> str:
    """`x` in the unit of `top`, the largest figure beside it, unless less than
    two digits would be left of it: 2.0M · 0.71M, but 2.0M · 9,300."""
    unit = 1e9 if abs(top) >= 1e9 else 1e6 if abs(top) >= 1e6 else np.inf
    return fmt_scaled(x, top) if x is not None and abs(x) >= 0.1 * unit else fmt(x)


def _off(x: float) -> str:
    """How far from a plan or an earlier figure: "+6.3%", "-2.4%", "0.0%"."""
    return "0.0%" if abs(x) < 0.05 else "{:+.1f}%".format(x)


def _millions(x: float, div: float, places: int) -> str:
    from app import i18n
    n = "{:.{d}f}".format(x / div, d=places)
    if i18n.current() == i18n.DEFAULT:
        return n + ("B" if div == 1e9 else "M")
    return tr("{n} billion" if div == 1e9 else "{n} million", n=n)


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


def tick_labels(values, percent: bool = False, signed: bool = False) -> List[str]:
    """The labels of one axis: one unit for all, with the decimals its steps
    need. Rounded one at a time, equal steps of 250,000 read "750,000, 1.0M,
    1.2M, 1.5M, 1.8M", and half per cent steps "0%, 0%, 1%, 2%, 2%"."""
    vals = [float(v) for v in values]
    top = max((abs(v) for v in vals), default=0.0)
    div, unit, word = 1.0, "", ""
    if not percent and top >= 1e9:
        div, unit, word = 1e9, "B", "{n} billion"
    elif not percent and top >= 1e6:
        div, unit, word = 1e6, "M", "{n} million"
    steps = [b - a for a, b in zip(vals, vals[1:]) if b > a]
    near = (min(steps) if steps else top or 1.0) / div * 1e-3
    dec = next((d for d in range(7) if all(abs(round(v / div, d) - v / div) <= near
                                           for v in vals)), None)
    if dec is None:                                    # steps below a millionth
        return ["{:.3g}".format(v) for v in vals]
    from app import i18n
    out = []
    for v in vals:
        if abs(v / div) <= near:
            out.append("0%" if percent else "0")
            continue
        n = ("{:+,.{d}f}" if signed else "{:,.{d}f}").format(v / div, d=dec)
        out.append(n + "%" if percent else n if not unit else
                   n + unit if i18n.current() == i18n.DEFAULT else tr(word, n=n))
    return out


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
    """The picture, cut to what is drawn. A label written far outside the axes
    would make it as wide: one of 60 million pixels was asked for, and one of
    8 million, which is allowed, takes 13 GB."""
    buf = io.BytesIO()
    try:
        drawn = fig.get_tightbbox(fig.canvas.get_renderer())
        wide, high = fig.get_size_inches()
        if drawn.width > 2 * wide or drawn.height > 2 * high:
            raise ValueError("a chart of {:.0f} × {:.0f} inches".format(drawn.width, drawn.height))
        fig.savefig(buf, format="png", dpi=200, bbox_inches=drawn.padded(0.08))
    finally:
        plt.close(fig)
    return buf.getvalue()


def _value_axis(ax, T, horizontal: bool, percent: bool = False, signed: bool = False):
    from matplotlib.ticker import FuncFormatter

    class Together(FuncFormatter):
        def format_ticks(self, values):
            return tick_labels(values, percent, signed)

    form = Together(lambda v, _: tick_labels([v], percent, signed)[0])
    (ax.xaxis if horizontal else ax.yaxis).set_major_formatter(form)
    ax.grid(axis="x" if horizontal else "y", color=T["border"], linewidth=0.6)
    ax.set_axisbelow(True)


def _bars(T, labels, values, value_label, ref=None, ref_label="",
          percent=False) -> bytes:
    """Horizontal bars, largest at the top: readable for any label length."""
    n = len(values)
    with _drawing(T):
        fig, ax = plt.subplots(figsize=(7.6, max(1.6, 0.31 * n + 0.7)))
        y = np.arange(n)[::-1]
        ax.barh(y, values, color=T["accent"], height=0.62)
        ax.set_yticks(y)
        ax.set_yticklabels([str(l)[:28] for l in labels])
        low, top = min([0, *values]), max([0, *values])
        span = (top - low) or 1
        for yi, v in zip(y, values):
            ax.text(v + (0.01 if v >= 0 else -0.01) * span, yi,
                    _pct(v) if percent else _alike(v, max(top, -low)),
                    va="center", ha="left" if v >= 0 else "right", fontsize=8.5, color=T["text"])
        if ref is not None:
            ax.axvline(ref, color=T["text_muted"], linestyle="--", linewidth=0.9)
            ax.text(ref, n - 0.35, " " + ref_label, fontsize=8, color=T["text_muted"],
                    va="bottom")
        ax.set_xlim(low - (0.15 * span if low < 0 else 0), top + (0.15 * span if top > 0 or low == 0 else 0))
        if low < 0:
            ax.axvline(0, color=T["text_muted"], linewidth=0.9)
        ax.set_xlabel(value_label)
        _value_axis(ax, T, horizontal=True, percent=percent)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        return _png(fig)


# ── choosing what to chart ────────────────────────────────

def _measures(df: pd.DataFrame) -> List[str]:
    """Measure columns, most useful first: money and recognised business
    measures, then anything with a known good direction, then the rest."""
    from app.engines.benchmarking import metric_direction
    scored, money = [], money_column(df)[0]
    for c in df.select_dtypes(include="number").columns:
        s = df[c]
        if pd.api.types.is_bool_dtype(s) or is_id_column(c, s) or is_calendar_number(c, s):
            continue
        if named(c, *RUNNING):
            continue
        s = s.dropna()
        if len(s) < 5 or s.nunique() <= 2:
            continue      # constant, or a 0/1 flag — a rate, not a measure
        w = _words(c)
        score = 50.0 if c == money else 0.0      # what the scorecard leads with
        if w & _MONEY:
            score += 20
        if w & _ADDITIVE:
            score += 10
        if metric_direction(c, df[c]):
            score += 5
        mean = float(s.mean())
        if mean:
            score += min(abs(float(s.std()) / mean), 2.0)
        if named(c, *PLANS):
            score -= 100               # what was meant to happen, not what did
        scored.append((score, c))
    scored.sort(key=lambda t: -t[0])
    return [c for _, c in scored]


# Kept for callers that rank measures directly.
def _rank_measures(df: pd.DataFrame, cols: List[str]) -> List[str]:
    keep = set(cols)
    return [c for c in _measures(df) if c in keep]


def _groupings(df: pd.DataFrame, exclude=()) -> List[str]:
    """The columns a chart can compare groups of, the likeliest first."""
    found = []
    for c in group_columns(df):
        if c in exclude:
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
        found.append((score, c))
    return [c for _, c in sorted(found, key=lambda t: -t[0])]


def _group_column(df: pd.DataFrame, exclude=()) -> Optional[str]:
    return next(iter(_groupings(df, exclude)), None)


def _event_date(df: pd.DataFrame) -> Optional[str]:
    return event_date(df)


def _outcome(df: pd.DataFrame) -> Optional[Tuple[str, pd.Series, str]]:
    """A two-value outcome (attrition, churn, returned…), as 0/1. A yes/no
    column only when none is named like one: "OverTime" stands before
    "Attrition" in a staff file, and was charted as its outcome."""
    from app.engines.predictive import _BINARY_TARGET_NAMES, _EVENT_WORDS, _to_binary
    by_name, other = [], []
    for c in df.columns:
        s = df[c].dropna()
        if s.nunique() != 2 or len(s) < 30:
            continue
        values = {str(v).lower().strip() for v in s.unique()}
        if named(c, *_BINARY_TARGET_NAMES, "returned", "converted"):
            by_name.append(c)
        elif values & (_EVENT_WORDS - {"1", "1.0", "y", "t"}):
            other.append(c)
    for c in by_name + other:
        coded = _to_binary(df[c])
        if coded is None:
            continue
        y, event = coded
        y = y.where(df[c].notna())
        if 0.02 <= y.mean() <= 0.98:
            return c, y, event
    return None


def _telling_factor(df: pd.DataFrame, outcome, columns) -> Optional[str]:
    """The column the outcome differs most across, by more than chance."""
    from app.engines.domains.hr import _driver_test
    from app.engines.story_engine import is_obvious_pair
    from app.services.stat_guards import significant_findings
    col, y, _ = outcome
    known = y.notna()
    happened = y[known] == 1
    tested = []
    for c in columns:
        if c != col and not is_obvious_pair(str(c), str(col)):
            tested += _driver_test(df.loc[known, c], happened, c)
    found = significant_findings(tested, HEADLINE_P)
    return max(found, key=lambda d: d["strength"])["factor"] if found else None


def _bands(s: pd.Series) -> Optional[Tuple[pd.Series, list]]:
    """A measure in up to five bands of about as many records each, named by
    the values they hold; each value for itself where there are few."""
    codes = (s.rank(method="dense") if s.nunique() <= 6
             else pd.qcut(s, 5, labels=False, duplicates="drop"))
    spans = s.groupby(codes).agg(["min", "max"])
    names = [fmt(lo) if lo == hi else tr("{low} to {high}", low=fmt(lo), high=fmt(hi))
             for lo, hi in spans.itertuples(index=False)]
    if len(names) < 2 or len(set(names)) < len(names):
        return None
    return codes.map(dict(zip(spans.index, names))), names


# ── the charts ────────────────────────────────────────────

def _by_group(df, T, metric, group, summary=None) -> Optional[ReportChart]:
    from scipy import stats as st
    additive = adds_up(df, metric)
    data = df[[group, metric]].dropna()
    counts = data[group].value_counts()
    # An average of two or three records is not the group's.
    if not additive and (counts >= 5).sum() >= 2:
        counts = counts[counts >= 5]
    top = counts.index[:12]
    data = data[data[group].isin(top)]
    agg = data.groupby(group)[metric].agg("sum" if additive else "mean")
    agg = agg.sort_values(ascending=False)
    if additive:
        agg = agg[agg != 0]                          # salaries bring in no income
    if len(agg) < 2:
        return None
    m_lbl = _mid(_label(metric))
    what = once(tr("Total {measure}", measure=m_lbl) if additive
                else tr("Average {measure}", measure=m_lbl))
    png = _bars(T, list(agg.index), agg.values, what)

    hi, lo = agg.index[0], agg.index[-1]
    high, low = fmt_pair(float(agg.iloc[0]), float(agg.iloc[-1]))
    gap = (agg.iloc[0] - agg.iloc[-1]) / abs(agg.iloc[-1]) * 100 if agg.iloc[-1] else float("nan")
    parts = []
    if additive and agg.iloc[-1] < 0:                # with a minus among them there are no shares
        parts.append(tr("{high} has the largest total {measure} ({high_value}); {low} the smallest "
                        "({low_value}).", high=hi, measure=m_lbl, high_value=high, low=lo,
                        low_value=low))
        shows = True
    elif additive:
        share = agg.iloc[0] / agg.sum() * 100 if agg.sum() else 0
        parts.append(tr("{high} has the largest total {measure} ({high_value}, {share} of "
                        "the total shown); {low} the smallest ({low_value}).",
                        high=hi, measure=m_lbl, high_value=high,
                        share=_pct(share), low=lo, low_value=low))
        shows = True
    groups = [g[metric].values for _, g in data.groupby(group) if len(g) >= 3]
    p = None
    if len(groups) >= 2:
        try:
            p = float(st.kruskal(*groups).pvalue)
        except ValueError:
            logger.debug("kruskal failed", exc_info=True)
    if additive:
        pass
    elif p is not None and p >= 0.05:
        # The conclusion first. "Highest in Yes, a 3.9% difference" was the
        # exhibit's title, and its note said not to rely on it.
        shows = False
        parts.append(tr("Average {measure} is much the same in every group: from {low_value} in "
                        "{low} to {high_value} in {high}, within what chance alone produces "
                        "(Kruskal-Wallis p{p}).",
                        measure=m_lbl, high=hi, high_value=high, low=lo, low_value=low,
                        p=p_eq(p)))
    elif p is not None and p >= HEADLINE_P:
        shows = False
        parts.append(tr("Average {measure} runs from {low_value} in {low} to {high_value} in "
                        "{high}, a difference that could still be chance (Kruskal-Wallis p{p}).",
                        measure=m_lbl, high=hi, high_value=high, low=lo, low_value=low,
                        p=p_eq(p)))
    elif np.isfinite(gap):
        shows = p is not None
        parts.append(tr("Average {measure} is highest in {high} ({high_value}) and lowest "
                        "in {low} ({low_value}), a {gap} difference.",
                        measure=m_lbl, high=hi, high_value=high, low=lo, low_value=low,
                        gap=_pct(gap)))
    else:
        shows = p is not None
        parts.append(tr("Average {measure} is highest in {high} ({high_value}) and lowest "
                        "in {low} ({low_value}).",
                        measure=m_lbl, high=hi, high_value=high, low=lo, low_value=low))
    # A row of a sheet of totals is a month of the group, not one of its records.
    if p is not None and not (additive and summary is not None):
        try:
            if additive:
                # A total also grows with the number of records, so say
                # which of the two is behind the ranking.
                if HEADLINE_P <= p < 0.05:
                    parts.append(tr(
                        "Individual {measure} values differ between groups, but that could "
                        "still be chance (Kruskal-Wallis p{p}).", measure=m_lbl, p=p_eq(p)))
                elif p < 0.05:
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
            elif p < HEADLINE_P:
                parts.append(tr("The groups differ by more than chance would explain "
                                "(Kruskal-Wallis p{p}).", p=p_eq(p)))
        except Exception:
            logger.warning("exhibit note failed", exc_info=True)
    n_lo, n_hi = int(counts[top].min()), int(counts[top].max())
    if len(counts) > 12:
        parts.append(tr("Each group has {low}–{high} records; the 12 largest of {groups} groups "
                        "are shown.", low=fmt(n_lo), high=fmt(n_hi), groups=len(counts)))
    elif summary is None:
        parts.append(tr("Each group has {n} records.", n=fmt(n_lo)) if n_lo == n_hi else
                     tr("Each group has {low}–{high} records.", low=fmt(n_lo), high=fmt(n_hi)))
    return ReportChart(title=tr("{what} by {group}", what=what, group=_mid(_label(group))),
                       png=png, shows=shows,
                       caption=" ".join(parts), kind="by_group", columns=(metric, group))


def _rate_by_group(df, T, outcome, group) -> Optional[ReportChart]:
    """How often the outcome happens in each group of a column, or in each
    band of a measure."""
    from app.services.stat_guards import chi2_association
    col, y, event = outcome
    data = pd.DataFrame({"g": df[group], "y": y}).dropna()
    in_order = None
    if pd.api.types.is_numeric_dtype(df[group]) and not pd.api.types.is_bool_dtype(df[group]):
        banded = _bands(data["g"])
        if banded is None:
            return None
        data["g"], in_order = banded
    counts = data["g"].value_counts()
    few = counts[counts < 10]
    if len(counts) - len(few) >= 2:
        counts = counts.drop(few.index)      # "100% of B" can be two records
    else:
        few = few.iloc[:0]
    data = data[data["g"].isin(counts.index[:12])]
    rate = (data.groupby("g")["y"].mean() * 100).sort_values(ascending=False)
    if len(rate) < 2:
        return None
    hi, lo = rate.index[0], rate.index[-1]
    high_rate, low_rate = _pct(rate.iloc[0]), _pct(rate.iloc[-1])
    if in_order:
        rate = rate.reindex([g for g in in_order if g in rate.index])
    overall = float(data["y"].mean() * 100)
    what = "{} = {}".format(_label(col), event)
    png = _bars(T, list(rate.index), rate.values, tr("Share of records where {what}", what=what),
                ref=overall, ref_label=tr("overall {rate}", rate=_pct(overall)), percent=True)
    test = chi2_association(pd.crosstab(data["g"], data["y"]))
    shows = bool(test and test["p"] < HEADLINE_P)
    names = dict(outcome=_label(col), group=_mid(_label(group)), high=hi, low=lo,
                 high_rate=high_rate, low_rate=low_rate)
    if shows:
        parts = [tr("{outcome} rate by {group}: highest in {high} ({high_rate}), lowest in "
                    "{low} ({low_rate}).", **names),
                 tr("The difference between groups is statistically significant "
                    "(chi-square p{p}).", p=p_eq(test["p"]))]
    elif test and test["p"] < 0.05:
        parts = [tr("{outcome} rate by {group}: from {low_rate} in {low} to {high_rate} in "
                    "{high}.", **names),
                 tr("The difference between groups could still be chance (chi-square p{p}).",
                    p=p_eq(test["p"]))]
    else:
        parts = [tr("{outcome} rate by {group}: much the same in every group, from {low_rate} in "
                    "{low} to {high_rate} in {high}.", **names)]
        if test:
            parts.append(tr("The difference between groups is not statistically significant "
                            "(chi-square p{p}).", p=p_eq(test["p"])))
    parts.append(tr("Overall, {rate} of records have {what}.", rate=_pct(overall), what=what))
    if len(few):
        parts.append(tr("Groups with fewer than 10 records are left out."))
    return ReportChart(title=tr("{outcome} rate by {group}", outcome=_label(col),
                                group=_mid(_label(group))),
                       png=png, caption=" ".join(parts), kind="rate", columns=(col, group),
                       shows=shows)


# What a line by period is called, and how far it is said to have gone.
_EACH = "{measure} by {unit}"            # the sheet's own figure, one a period
_BY = {"month": ("Monthly total {measure}", "Monthly average {measure}"),
       "quarter": ("Quarterly total {measure}", "Quarterly average {measure}"),
       "year": ("Yearly total {measure}", "Yearly average {measure}")}
_ROSE = ("{{what}} {went}{{by}}: {{first}} on average over the first {{k}} {unit}s, {{last}} over the "
         "last {{last_k}}.")
_PEAK = "The highest {unit} was {{peak_month}} ({{peak}})."
_ABOVE = ("It was above {{budget}} in all {{n}} {unit}s.",
          "It was above {{budget}} in none of the {{n}} {unit}s.",
          "It was above {{budget}} in {{k}} of {{n}} {unit}s.")


def _by_period(df, metric, date_col, summary):
    """(the totals or averages by period, each period's name, "month",
    "quarter" or "year", whether periods were left out as unfinished)."""
    how = "sum" if adds_up(df, metric) else "mean"
    if summary is not None and (summary.unit != "month" or not date_col):
        values = df[metric].groupby(summary.at).agg(how).dropna().sort_index()
        return values, [summary.names[int(k)] for k in values.index], summary.unit, False
    data = df[[date_col, metric]].dropna().set_index(date_col).sort_index()
    if data.empty:
        return data[metric], [], "month", False
    monthly = data[metric].resample(MONTH_END).agg(how)
    rows = data[metric].resample(MONTH_END).count()
    # A month the data only partly covers is not comparable to the others.
    first, last = covered(data.index)
    month = monthly.index.to_period("M")
    whole = (month >= first) & (month <= last)
    monthly = monthly[whole & (rows > 0).to_numpy()]
    return monthly, [month_year(m) for m in monthly.index], "month", not whole.all()


def _plan_by_period(plan, values, date_col, summary):
    """What was planned for each of these periods, or None: a quota for the
    quarter or the year has no month of its own."""
    if plan is None or plan.lines or not adds_up(plan.rows, plan.result):
        return None
    if summary is not None and (summary.unit != "month" or not date_col):
        if plan.once is not None:
            return None
        planned = plan.rows[plan.plan].groupby(summary.at.reindex(plan.rows.index)).sum()
    else:
        if date_col not in plan.rows or plan.once is not None and plan.once[1] != "month":
            return None
        planned = (plan.rows[[date_col, plan.plan]].dropna().set_index(date_col).sort_index()
                   [plan.plan].resample(MONTH_END).sum())
    planned = planned.reindex(values.index)
    return None if planned.isna().any() or not (planned > 0).all() else planned


def _trend(df, T, metric, date_col, plan=None, summary=None, beside=()) -> Optional[ReportChart]:
    """A measure by month (by quarter or year where the file is a summary of
    those), what was planned for it, or the costs and the profit `beside` it."""
    values, names, unit, cut = _by_period(df, metric, date_col, summary)
    if len(values) < 4:
        return None
    additive = adds_up(df, metric)
    # "Monthly average avg response hours" of a sheet with one row a month.
    own = summary is not None and len(summary.names) == len(df)
    what = _label(metric) if own else \
        once(tr(_BY[unit][0 if additive else 1], measure=_mid(_label(metric))))
    planned = _plan_by_period(plan, values, date_col, summary)
    others = {} if planned is not None else {
        c: _by_period(df, c, date_col, summary)[0].reindex(values.index) for c in beside}
    dates = isinstance(values.index, pd.DatetimeIndex)
    # Each point sits at the start of its month: resampling labels a month
    # by its last day, which put January's value beside the February tick.
    x = values.index.to_period("M").to_timestamp() if dates else values.index.to_numpy(dtype=float)
    with _drawing(T):
        fig, ax = plt.subplots(figsize=(7.6, 2.7))
        dots = dict(marker="o", markersize=3.2) if len(values) <= 24 else {}
        ax.plot(x, values.values, color=T["accent"], linewidth=1.8, label=_label(metric), **dots)
        if planned is not None:
            ax.plot(x, planned.values, color=T["text_muted"], linewidth=1.4, linestyle="--",
                    label=_label(plan.plan))
        for (c, line), color, style in zip(others.items(), (T["text_muted"], T["primary"]), ("-", "--")):
            ax.plot(x, line.values, color=color, linewidth=1.4, linestyle=style, label=_label(c))
        if planned is not None or others:
            ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, fontsize=8.5, ncol=3,
                      borderaxespad=0.2)
        ax.set_ylabel(tr("Amount") if others else what)
        _value_axis(ax, T, horizontal=False)
        drawn = [values, *others.values(), *([planned] if planned is not None else [])]
        # A total starts from zero, or a 20% movement looks like a collapse.
        if additive:
            low, high = min(v.min() for v in drawn), max(v.max() for v in drawn)
            ax.set_ylim(min(low, 0) * 1.1, max(high, 0) * 1.1)
        _period_axis(ax, x, names, dates)
        png = _png(fig)
    caption = _trend_caption(what, values, names, unit)
    from app.services.stat_guards import series_move
    steady = []
    for c, line in others.items():
        move = series_move(line.to_numpy())
        if move is None:
            steady.append(_label(c))
            continue
        by = "" if move.pct is None else " {:.0f}%".format(move.pct)
        caption += " " + (tr("{measure} rose{by} over the same time.", measure=_label(c), by=by)
                          if move.last > move.first else
                          tr("{measure} fell{by} over the same time.", measure=_label(c), by=by))
    if len(steady) == 2:
        caption += " " + tr("{measure} and {other} show no clear trend over the same time.",
                            measure=steady[0], other=_mid(steady[1]))
    elif steady:
        caption += " " + tr("{measure} shows no clear trend over the same time.", measure=steady[0])
    title = tr(_EACH, measure=what, unit=tr(unit)) if own else what
    if planned is not None:
        budget, n, above = _mid(_label(plan.plan)), len(values), int((values > planned).sum())
        title = tr("{what} against {budget}", what=what, budget=budget)
        said = _ABOVE[0 if above == n else 1 if not above else 2].format(unit=unit)
        caption += " " + tr(said, budget=budget, n=n, k=above)
    elif others:
        title = tr(_EACH, unit=tr(unit),
                   measure=", ".join([_label(metric)] + [_mid(_label(c)) for c in others]))
    if cut:
        caption += " " + tr("Months the data only partly covers are left out.")
    return ReportChart(title=title, png=png, caption=caption, kind="trend",
                       columns=(metric, date_col or unit))


def _lines_apart(T, apart) -> ReportChart:
    """The lines of a measure that went different ways, and the rest of them
    in the background."""
    told = [(w, color) for w, color in ((apart.fell, T["negative"]), (apart.rose, T["accent"])) if w]
    rest = sorted((w for w in apart.lines if all(w is not t for t, _ in told)),
                  key=lambda w: -float(w.values.abs().mean()))[:6]
    measure, unit = _label(apart.measure), apart.whole.unit
    what = _BY[unit][0 if apart.adds else 1]
    index = apart.whole.values.index
    dates = isinstance(index, pd.DatetimeIndex)

    def x(w):
        at = w.values.index
        return at.to_period("M").to_timestamp() if dates else at.to_numpy(dtype=float)

    with _drawing(T):
        fig, ax = plt.subplots(figsize=(7.6, 2.8))
        for k, w in enumerate(rest):
            ax.plot(x(w), w.values.values, color=T["text_muted"], alpha=0.45, linewidth=1.3, zorder=1,
                    label=str(w.name) if len(rest) == 1 else tr("Others") if not k else None)
        for w, color in told:
            ax.plot(x(w), w.values.values, color=color, linewidth=2.0, label=str(w.name), zorder=3)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, fontsize=8.5, ncol=3,
                  borderaxespad=0.2)
        ax.set_ylabel(once(tr(what, measure=_mid(measure))))
        _value_axis(ax, T, horizontal=False)
        low = min(float(w.values.min()) for w in apart.lines)
        high = max(float(w.values.max()) for w in apart.lines)
        ax.set_ylim(min(low, 0) * 1.1, max(high, 0) * 1.1)
        _period_axis(ax, x(apart.whole), apart.whole.names, dates)
        png = _png(fig)
    from app.engines.domains.over_time import apart_said, apart_title
    caption = tr(apart_title(apart) + ".") + " " + " ".join(tr(s) for s in apart_said(apart))
    return ReportChart(title=tr("{measure} by {unit}, by {group}", measure=measure, unit=tr(unit),
                                group=_mid(_label(apart.group))),
                       png=png, caption=caption, kind="lines_apart",
                       columns=(apart.measure, apart.group))


def _period_axis(ax, x, names, dates: bool) -> None:
    """The periods under a line: months as dates, anything else by its name."""
    if dates:
        import matplotlib.dates as mdates
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=8))
        low, high = ax.get_xlim()
        at = [t for t in ax.get_xticks() if low <= t <= high]
        days = [mdates.num2date(t) for t in at]
        said = [month_year(d) if len(names) <= 36 else str(d.year) for d in days]
    else:
        every = max(1, int(np.ceil(len(names) / 12)))
        at, said = x[::every], [n[:10] for n in names[::every]]
    # Hung from their tops, Hindi names of months stand at different heights.
    ax.set_xticks(at, said, va="baseline")
    ax.tick_params(axis="x", pad=11)


def _trend_caption(what: str, values: pd.Series, names: List[str], unit: str = "month",
                   peak: bool = True) -> str:
    """Where the line went, when it went anywhere."""
    from app.services.stat_guards import series_move
    y = values.reset_index(drop=True)
    highest_in, low = names[int(y.idxmax())], names[int(y.idxmin())]
    top = float(y.abs().max())

    def two(a, b):
        # On one scale: "952,284 to 1.7M" makes the reader convert.
        return (fmt_scaled(a, top), fmt_scaled(b, top)) if top >= 1e6 else fmt_pair(a, b)

    move = series_move(y.to_numpy())
    if move is None:
        lowest, highest = two(y.min(), y.max())
        return tr("{what} shows no clear trend: it ranged from {low} ({low_month}) to {peak} "
                  "({peak_month}).", what=what, low=lowest, low_month=low, peak=highest,
                  peak_month=highest_in)
    up, by = move.last > move.first, "" if move.pct is None else " {:.0f}%".format(move.pct)
    first, last = two(move.first, move.last)
    said = dict(what=what, by=by, first=first, last=last)
    if move.ends == 1:
        said.update(first_month=names[0], last_month=names[-1])
        return (tr("{what} rose{by}, from {first} in {first_month} to {last} in {last_month}.",
                   **said) if up else
                tr("{what} fell{by}, from {first} in {first_month} to {last} in {last_month}.",
                   **said))
    text = tr(_ROSE.format(went="rose" if up else "fell", unit=unit), k=move.ends,
              last_k=move.ends, **said)
    return text + (" " + tr(_PEAK.format(unit=unit), peak_month=highest_in, peak=fmt(y.max()))
                   if peak else "")


def _marketing(df, T, returns: bool) -> Optional[ReportChart]:
    """What each unit of spend brought in, or what a conversion cost, by
    channel: the figures a campaign report is read for. Its exhibits were the
    average clicks and average conversions of a row."""
    from app.engines.domains import marketing as m
    rep = m.analyse(df)
    c = rep.columns if rep else None
    if rep is None or not (c.revenue if returns else c.conversions):
        return None
    by, rows = (c.channel, rep.by_channel) if len(rep.by_channel) >= 2 else (c.campaign, rep.by_campaign)
    rows = [r for r in m._eligible(rows, rep.total.spend)
            if np.isfinite(r.roas if returns else r.cpa)][:12]
    if len(rows) < 2:
        return None
    rows.sort(key=lambda r: -(r.roas if returns else r.cpa))
    values = [r.roas if returns else r.cpa for r in rows]
    top, low = rows[0], rows[-1]
    overall = rep.total.roas if returns else rep.total.cpa
    what = tr("Return on ad spend") if returns else tr("Cost per conversion")
    png = _bars(T, [r.name for r in rows], values, what, ref=overall,
                ref_label=tr("overall {value}", value=fmt(overall)))
    said = dict(high=fmt(values[0]), low=fmt(values[-1]), top=top.name, bottom=low.name,
                overall=fmt(overall))
    p = m.chances(df, by, rows, c)["roas" if returns else "cpa"]
    chance = p is not None and p >= HEADLINE_P
    shows = not chance and values[0] >= 1.25 * values[-1]
    if returns:
        caption = tr("Every unit spent on {top} brought in {high} in revenue, on {bottom} {low}. "
                     "Overall it was {overall}.", **said)
        losing = sum(v < 1 for v in values)
        if losing:
            caption += " " + tr("{k} of {n} brought in less than was spent on them.",
                                k=losing, n=len(values))
    else:
        caption = tr("A conversion cost {high} through {top} and {low} through {bottom}. Overall "
                     "it was {overall}.", **said)
    if chance:
        caption += " " + tr("Differences this size are common by chance.")
    return ReportChart(
        title=(tr("Return on ad spend by {group}", group=_mid(_label(by))) if returns else
               tr("Cost per conversion by {group}", group=_mid(_label(by)))),
        png=png, caption=caption, kind="roas" if returns else "cpa",
        columns=(c.spend, c.revenue if returns else c.conversions, by), shows=shows)


def _off_bars(T, off: pd.Series, bad: pd.Series, axis: str, percent: bool = True) -> bytes:
    """A bar for each group to the left or the right of 0."""
    said, n = _off if percent else lambda v: ("+" if v > 0 else "") + fmt(v), len(off)
    with _drawing(T):
        fig, ax = plt.subplots(figsize=(7.6, max(1.6, 0.31 * n + 0.7)))
        y = np.arange(n)[::-1]
        ax.barh(y, off.values, height=0.62,
                color=[T["negative"] if b >= 10 else T["accent"] for b in bad])
        ax.set_yticks(y)
        ax.set_yticklabels([str(l)[:28] for l in off.index])
        far = max(float(off.abs().max()), 1.0)
        for yi, v in zip(y, off.values):
            ax.text(v + (0.015 if v >= 0 else -0.015) * far, yi, said(v), va="center",
                    ha="left" if v >= 0 else "right", fontsize=8.5, color=T["text"])
        ax.axvline(0, color=T["text_muted"], linewidth=0.9)
        ax.set_xlim(min(float(off.min()), 0) - 0.18 * far, max(float(off.max()), 0) + 0.18 * far)
        ax.set_xlabel(axis)
        _value_axis(ax, T, horizontal=True, percent=percent, signed=percent)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        return _png(fig)


def _what_changed(df, T, x) -> Optional[ReportChart]:
    """How far each group moved between the two periods a sheet has side by
    side, the furthest up first."""
    from app.engines.domains.plans import _OUTGOING
    from app.engines.domains.totals import statement_lines, table, told_by, whole_title
    lines = statement_lines(df)
    by = lines[0] if lines else told_by(df, x)[0]
    if by is None:
        return None
    g = table(df, x, by)
    if len(g) < 2:
        return None
    was, now = float(g["was"].sum()), float(g["now"].sum())
    g = g.loc[g[["was", "now"]].abs().max(axis=1).nlargest(12).index]
    percent = bool(g["pct"].notna().all())   # from nothing, or from a loss, there is none
    off = g["pct" if percent else "over"].sort_values(ascending=False)
    bad = -off * pd.Series([(lines[1].get(k) or -named(k, *_OUTGOING)) if lines else x.good for k in off.index],
                           index=off.index)
    bad = bad if percent else bad / max(float(g["was"].abs().sum()), 1e-9) * 100
    k, said, n = bad.idxmax() if bad.max() >= 2 else off.abs().idxmax(), _off, len(off)
    rest = off.drop(k)
    if not percent:
        k = off.abs().idxmax()
        head = (tr("{group} changed most, by {amount} more", group=k, amount=fmt(off[k])) if off[k] > 0 else
                tr("{group} changed most, by {amount} less", group=k, amount=fmt(-off[k])))
    elif off.max() - off.min() < 1:
        head = tr("All {n} changed by about as much, {pct}", n=n, pct=said(off.median()))
    else:
        head = (tr("{group} rose {pct}%", group=k, pct="{:.0f}".format(off[k])) if off[k] > 0 else
                tr("{group} fell {pct}%", group=k, pct="{:.0f}".format(-off[k])))
        head += "; " + (
            tr("{group} is at {pct}", group=rest.index[0], pct=said(rest.iloc[0])) if len(rest) == 1 else
            tr("the others run from {low} to {high}", low=said(rest.min()), high=said(rest.max())))
    whole = "" if lines else " " + tr(whole_title(x, was, now) + ".")
    return ReportChart(
        title=tr("{actual} against {budget} by {group}", actual=_label(x.after), budget=_label(x.before),
                 group=_mid(_label(by))),
        png=_off_bars(T, off, bad, tr("% change") if percent else tr("Change"), percent),
        caption=head + full_stop() + whole, kind="change",
        columns=(x.after, x.before, by))


def _against_plan(found, T, first=None) -> Optional[ReportChart]:
    """How far each group is from its plan, the furthest over first."""
    from app.engines.domains.plans import grouping
    cat, _p = grouping(found, first)
    if cat is None:
        return None
    budget, actual = found.plan, found.result
    g = found.by(cat)
    if g.empty:
        return None
    if found.apart:
        g = g.loc[g["wrong"].nlargest(12).index]
    else:
        g = g.loc[g[budget].nlargest(12).index]
    g = g.sort_values("pct", ascending=False)
    off = g["pct"]
    # Over budget is bad of a cost, short of the plan of an income.
    bad = (-g["good"] * off).where(g["good"] != 0, 0)
    said = _off
    if off.abs().max() < 2:
        far = "{:.1f}".format(off.abs().max())
        head = (tr("Every group is within {far}% of its budget", far=far) if found.noun == "budget"
                else tr("Every group is within {far}% of its plan", far=far))
    else:
        k = bad.idxmax() if bad.max() >= 2 else off.abs().idxmax()
        rest, pct = off.drop(k), "{:.0f}".format(abs(off[k]))
        cost = found.noun == "budget" and g.loc[k, "good"] < 0
        head = (tr("{group} is {pct}% over budget", group=k, pct=pct) if cost and off[k] > 0
                else tr("{group} is {pct}% under budget", group=k, pct=pct) if cost
                else tr("{group} is {pct}% above its plan", group=k, pct=pct) if off[k] > 0
                else tr("{group} is {pct}% short of its plan", group=k, pct=pct) if g.loc[k, "good"] > 0
                else tr("{group} is {pct}% below its plan", group=k, pct=pct))
        if len(rest):
            head += "; " + (
                tr("{group} is at {pct}", group=rest.index[0], pct=said(rest.iloc[0])) if len(rest) == 1
                else tr("the others run from {low} to {high}", low=said(rest.min()), high=said(rest.max())))
    png = _off_bars(T, off, bad, tr("% from budget") if found.noun == "budget" else tr("% from plan"))
    if found.lines:                # revenue and costs have no total
        caption = head + full_stop()
    else:
        caption = tr("{said}. Overall, {actual} is {total} against {budget}.", said=head,
                     actual=_mid(_label(actual)), budget=_mid(_label(budget)),
                     total=said((found.came / found.planned - 1) * 100))
    return ReportChart(
        title=tr("{actual} against {budget} by {group}", actual=_label(actual),
                 budget=_mid(_label(budget)), group=_mid(_label(cat))),
        png=png, caption=caption, kind="budget", columns=(actual, budget, cat))


def _distribution(df, T, metric) -> Optional[ReportChart]:
    s = df[metric].dropna()
    if len(s) < 20:
        return None
    q1, med, q3 = (float(v) for v in s.quantile([0.25, 0.5, 0.75]))
    with _drawing(T):
        fig, ax = plt.subplots(figsize=(7.6, 2.6))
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
                 measure=_mid(_label(metric)), q1=fmt(q1), q3=fmt(q3), median=fmt(med),
                 shape=shape, low=fmt(s.min()), high=fmt(s.max()))
    return ReportChart(title=tr("Distribution of {measure}", measure=_mid(_label(metric))),
                       png=png,
                       caption=caption, kind="distribution", columns=(metric,))


def _correlations(df, T, measures) -> Optional[ReportChart]:
    from app.engines.story_engine import is_obvious_pair
    cols = measures[:8]
    if len(cols) < 3:
        return None
    # Only pairs larger than chance, on the p adjusted for every pair tested
    # (the helper the findings use). The caption named the strongest pairs
    # as moving together with no test: on 25 rows, r=0.35 is chance. And not
    # those that are arithmetic (revenue against the quantity it is computed
    # from): a grid made only of them is an exhibit with no finding.
    from app.engines.domains.base import correlations
    tested = correlations(df, min_r=0.0, of=cols)
    pairs = [e for e in tested if e["significant"] and abs(e["r"]) >= 0.3
             and not is_obvious_pair(e["col_a"], e["col_b"])]
    if not pairs:
        return None            # a grid of zeros, or of chance, tells the reader nothing
    n = len(cols)
    grid = np.eye(n)
    for e in tested:
        i, j = cols.index(e["col_a"]), cols.index(e["col_b"])
        grid[i, j] = grid[j, i] = e["r"]
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("t", [T["negative"], "#FFFFFF", T["accent"]])
    with _drawing(T):
        fig, ax = plt.subplots(figsize=(min(7.6, 1.0 * n + 2.4), min(6.0, 0.8 * n + 1.4)))
        ax.imshow(grid, cmap=cmap, vmin=-1, vmax=1)
        for i in range(n):
            for j in range(n):
                v = grid[i, j]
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
    lines = []
    for e in pairs[:3]:
        said = dict(a=_label(e["col_a"]), b=_mid(_label(e["col_b"])), r="{:.2f}".format(e["r"]))
        lines.append(tr("{a} and {b} (move together, r={r})", **said) if e["r"] > 0 else
                     tr("{a} and {b} (move in opposite directions, r={r})", **said))
    if pairs[0]["step"]:
        caption = tr("Strongest relationships: {pairs}. Spearman rank correlation of how the "
                     "measures change from one {step} to the next: two lines that both rise over "
                     "time look alike whatever they are about. Each is larger than chance once "
                     "p-values are adjusted for the number of pairs. It shows that two measures "
                     "move together, not that one causes the other.",
                     pairs="; ".join(lines), step=tr(pairs[0]["step"]))
    else:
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
    label = _mid(_label(item))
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
    m_lbl = _mid(_label(metric))
    png = _bars(T, labels, top.values, once(tr("Total {measure}", measure=m_lbl)))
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


# ── a bank statement ──────────────────────────────────────

def _money_by_month(T, months: pd.DataFrame) -> Optional[ReportChart]:
    """What came in beside what went out, month by month."""
    from app.engines.domains.cash import CAME, WENT
    if len(months) < 2:
        return None
    names, x = [month_year(m.start_time) for m in months.index], np.arange(len(months))
    with _drawing(T):
        fig, ax = plt.subplots(figsize=(7.6, 2.7))
        for name, off, color in ((CAME, -0.2, T["accent"]), (WENT, 0.2, T["text_muted"])):
            ax.bar(x + off, months[name].to_numpy(), 0.38, color=color, label=_label(name))
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, fontsize=8.5, ncol=2,
                  borderaxespad=0.2)
        every = max(1, int(np.ceil(len(months) / 12)))
        ax.set_xticks(x[::every])
        ax.set_xticklabels(names[::every], rotation=0 if len(x[::every]) <= 8 else 35,
                           ha="center" if len(x[::every]) <= 8 else "right")
        ax.set_ylabel(tr("Amount"))
        _value_axis(ax, T, horizontal=False)
        png = _png(fig)
    gap = months[WENT] - months[CAME]
    k, n = int((gap > 0).sum()), len(months)
    caption = (tr("More came in than went out in each of the {n} months.", n=n) if not k else
               tr("In {k} of {n} months more went out than came in, most in {month} (by {gap}).", k=k, n=n,
                  month=names[int(gap.to_numpy().argmax())], gap=fmt(float(gap.max()))))
    return ReportChart(title=tr("Money in and money out by month"), png=png, caption=caption, kind="cash",
                       columns=(CAME, WENT))


def _money_went_to(T, table: Optional[pd.DataFrame], spent: float) -> Optional[ReportChart]:
    """Who was paid most."""
    if table is None or not spent:
        return None
    top = table.head(10)
    share = top["paid"] / spent * 100
    png = _bars(T, list(top.index), top["paid"].to_numpy(), tr("Money out"))
    caption = tr("'{name}' took the most: {amount}, {share} of all that went out.", name=top.index[0],
                 amount=fmt(float(top["paid"].iloc[0])), share="{:.0f}%".format(share.iloc[0]))
    if len(top) > 1:
        caption += " " + tr("The {n} names shown took {share} together.", n=len(top),
                            share="{:.0f}%".format(share.sum()))
    return ReportChart(title=tr("Where the money went"), png=png, caption=caption, kind="paid to")


def _balance_by_day(df, st, T) -> Optional[ReportChart]:
    """The balance at the end of each day, its lowest point marked."""
    if st.balance is None:
        return None
    d = df[[st.date, st.balance]].dropna()
    if len(d) < 5 or d[st.date].nunique() < 5:
        return None
    if d[st.date].iloc[0] > d[st.date].iloc[-1]:          # the newest line first
        d = d.iloc[::-1]
    day = d.groupby(d[st.date].dt.normalize())[st.balance].last().astype(float)
    low_at, high_at = day.idxmin(), day.idxmax()

    def on(t):
        return "{} {}".format(t.day, month_year(t))
    with _drawing(T):
        fig, ax = plt.subplots(figsize=(7.6, 2.7))
        ax.step(day.index, day.to_numpy(), where="post", color=T["accent"], linewidth=1.6)
        ax.plot([low_at], [day[low_at]], marker="o", markersize=5, color=T["negative"])
        ax.axhline(0, color=T["text_muted"], linewidth=0.9)
        ax.set_ylabel(_label(st.balance))
        _value_axis(ax, T, horizontal=False)
        import matplotlib.dates as mdates
        from matplotlib.ticker import FuncFormatter
        long = (day.index[-1] - day.index[0]).days > 120
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=8))
        ax.xaxis.set_major_formatter(FuncFormatter(
            lambda v, _: month_year(mdates.num2date(v)) if long else on(mdates.num2date(v))))
        png = _png(fig)
    low, high, last = (fmt(float(v)) for v in (day[low_at], day[high_at], day.iloc[-1]))
    return ReportChart(
        title=tr("Balance at the end of each day"), png=png, kind="balance", columns=(st.balance,),
        caption=tr("The balance was lowest on {day} ({low}) and highest on {other} ({high}).", day=on(low_at),
                   low=low, other=on(high_at), high=high) + " " + tr("It ended at {last}.", last=last))


def build_report_charts(df: pd.DataFrame, theme_name: str = "", domain: str = "general",
                        max_charts: int = 5) -> List[ReportChart]:
    """The charts worth printing for this dataset, most useful first.

    Groups are compared where they differ: the outcome across the column it
    differs most by, and the largest gap between groups of any measure. They
    used to be compared across whichever column was named most like a
    grouping, so a staff file with one strong driver opened on two charts of
    pure chance. Such a chart is printed only where there is little else."""
    from app.engines import report_theme
    from app.engines.domains.plans import readable
    from app.engines.domains import cash
    T = report_theme.get(theme_name, domain)
    given, statement = df, None
    try:
        statement = cash.statement_of(df)
    except Exception:
        logger.warning("reading the statement failed", exc_info=True)
    df, found, _left_out = readable(df, otherwise=-1 if domain == "finance" else 0)
    measures = _measures(df)
    # A plan is not a result: "Monthly total budget" and its distribution
    # were the exhibits of a file about what was spent.
    measures = [m for m in measures if not named(m, *PLANS)] or measures
    # The key messages are about revenue when there is a revenue column:
    # ranked by spread alone, profit led every exhibit of a sales file whose
    # first message was "Revenue fell 7.8%".
    rev = money_column(df)[0]
    sides = []
    try:
        from app.engines.domains.totals import changes, earlier
        sides, past = changes(df), earlier(df)
        measures = [m for m in measures if m not in past] or measures
    except Exception:
        logger.warning("looking for two periods failed", exc_info=True)
    if rev in measures:
        measures = [rev] + [m for m in measures if m != rev]
    outcome = _outcome(df)
    df = labels_as_text(df)
    date_col = _event_date(df)
    summary = summary_of(df)
    # The months of a sheet are its time, not groups to compare.
    when = _periods_from(df)[1] if summary is not None else []
    groupings = _groupings(df, exclude=[*when, *(outcome[:1] if outcome else ())])
    group = groupings[0] if groupings else None
    primary = measures[0] if measures else None
    factor, gaps, moved, apart = None, [], [], None
    try:
        if summary is not None:
            from app.engines.domains.over_time import lines_apart, measures_over_time
            lines = measures_over_time(df, summary)
            moved = [w.name for w in lines if w.move and w.name != primary][:2]
            apart = lines_apart(df, summary, lines)
            steady = all(w.name != primary or w.move is None for w in lines)
        if outcome:
            factor = _telling_factor(df, outcome, groupings + measures)
        if groupings and measures:
            from app.engines.bi_engine import _strongest_comparisons
            gaps = [(g.metric_col, g.cohort_col)
                    for g in _strongest_comparisons(df, measures, groupings) if g.matters]
    except Exception:
        logger.warning("choosing the exhibits failed", exc_info=True)

    plan, planned = [], None
    if statement is not None:
        plan = [lambda: _money_by_month(T, cash.by_month(given, statement)),
                lambda: _money_went_to(T, cash.payees(given, statement), float(statement.went.sum())),
                lambda: _balance_by_day(given, statement, T)]
    if found is not None:
        planned = found if found.result == primary else None
        plan.append(lambda: _against_plan(found, T))
    for x in sorted(sides, key=lambda x: x.after != rev)[:2]:
        plan.append(lambda x=x: _what_changed(df, T, x))
    if domain == "marketing":
        plan += [lambda: _marketing(df, T, returns=False), lambda: _marketing(df, T, returns=True)]
    if outcome and (factor or group):
        plan.append(lambda: _rate_by_group(df, T, outcome, factor or group))
    item = _item_column(df)
    if primary and (date_col or summary):
        # What came in, what went out and what was left are one picture.
        beside = [x.before for x in sides if x.after == primary] or [
            c for c in dict.fromkeys((cost_column(df), profit_column(df)))
            if c and c != primary and is_additive(c)] if domain == "finance" or sides and rev == primary else []
        moved = [m for m in moved if m not in beside]
        across_time = [lambda: _trend(df, T, primary, date_col, planned, summary, beside)]
        across_time += [lambda m=m: _trend(df, T, m, date_col, None, summary) for m in moved]
        # What moved before what did not.
        if moved and steady and not beside and planned is None:
            across_time = across_time[1:] + across_time[:1]
        if apart is not None:
            across_time.insert(0, lambda: _lines_apart(T, apart))
        plan += across_time
    if primary and group:
        # A total is worth seeing by the main grouping whatever the gaps are.
        across = group if adds_up(df, primary) else \
            next((g for m, g in gaps if m == primary), group)
        plan.append(lambda: _by_group(df, T, primary, across, summary))
    for metric, g in gaps[:2]:
        plan.append(lambda metric=metric, g=g: _by_group(df, T, metric, g, summary))
    if primary and item and adds_up(df, primary):
        plan.append(lambda: _top_items(df, T, primary, item))
    if primary and summary is None:
        plan.append(lambda: _distribution(df, T, primary))
    if len(measures) >= 3:
        plan.append(lambda: _correlations(df, T, measures))
    if len(measures) >= 2 and group:
        plan.append(lambda: _by_group(df, T, measures[1], group, summary))

    charts, spare, drawn = [], [], set()
    for make in plan:
        if len(charts) >= max_charts:
            break
        try:
            c = make()
        except Exception:
            logger.warning("report chart failed", exc_info=True)
            continue
        if c is None or (c.kind, c.columns) in drawn:
            continue
        drawn.add((c.kind, c.columns))
        c.title, c.caption = once(c.title), once(c.caption)
        (charts if c.shows else spare).append(c)
    return (charts + spare[:max(3 - len(charts), 0)])[:max_charts]


def generate_all_charts(df: pd.DataFrame, theme_name: str = "Corporate Light",
                        max_charts: int = 5, domain: str = "general") -> List[Tuple[str, bytes]]:
    """(title, png) pairs, for callers that print no caption."""
    return [(c.title, c.png) for c in build_report_charts(df, theme_name, domain, max_charts)]
