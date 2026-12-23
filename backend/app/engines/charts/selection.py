"""
engines/charts/selection.py — which charts a report should contain.

The judgement half. Not every column pair makes a chart worth a page:
an identifier plotted against anything is noise, a metric with no spread
across a dimension says nothing, and a breakdown by a protected
characteristic is a legal problem rather than an insight. This module
decides what is worth drawing; plots.py draws it.
"""
from __future__ import annotations

import logging
from typing import List, NamedTuple, Optional, Tuple

import pandas as pd

from app.engines.domains.base import is_clock, is_id_column as _is_id
from app.engines.charts.style import (
    _SCORE_KEYWORDS, _agg_for_metric, _is_grouping_column, _pretty, _words_in,
)
from app.engines.charts.plots import (
    make_bar_chart, make_correlation_heatmap, make_histogram,
    make_line_chart, make_ranked_bar_chart,
)

logger = logging.getLogger(__name__)

# Whole words. Looked for inside the name, "id" also threw out "Paid
# Amount", "Bid Price" and "Video Views".
_ID_METRIC_KW = {"id", "ids", "index", "number", "no", "code", "zip", "phone",
                 "guid", "uuid"}


def is_id_column(col, series=None) -> bool:
    """A number there is no sense in charting: one that names a record, or
    says when it was."""
    return is_clock(col) or _is_id(col, series)


def _names_a_record(col) -> bool:
    return bool(_ID_METRIC_KW.intersection(_words_in(col)))


# Generated missingness companions (see data_cleaner). They belong to
# modelling, not to a client-facing chart: "Monthly Income Was Missing by
# Department" is not a finding.
def _is_generated_indicator(col) -> bool:
    return str(col).endswith("__was_missing")


def _rank_measures(df: pd.DataFrame, cols: List[str]) -> List[str]:
    """Order numeric columns by how much they look like a business measure.

    Charting the first numeric column in the frame is how a finance report
    ended up with "invoice_id by category", a distribution of invoice_id,
    and a pie chart of summed invoice IDs — three of five charts plotting
    an identifier. Identifiers are dropped outright; the rest are ranked so
    recognised measures (revenue, profit, cost, amount…) lead, then any
    column that actually varies.
    """
    MEASURE_WORDS = (
        "revenue", "sales", "profit", "margin", "cost", "expense", "amount",
        "total", "price", "value", "spend", "budget", "income", "salary",
        "score", "rating", "quantity", "qty", "units", "count", "rate",
        "satisfaction", "tenure", "age", "duration", "balance", "opex",
    )
    scored = []
    for c in cols:
        if is_id_column(c, df[c]) or _is_generated_indicator(c):
            continue
        s = pd.to_numeric(df[c], errors="coerce").dropna()
        if s.empty or s.nunique() <= 1:
            continue          # constant column charts as a flat line — useless
        name = str(c).lower()
        score = 0
        if any(w in name for w in MEASURE_WORDS):
            score += 10
        # A column with real spread carries more information than a near-
        # constant one; use CV so it is scale-independent.
        mean = float(s.mean())
        if mean != 0:
            cv = abs(float(s.std()) / mean)
            score += min(cv, 2.0)
        scored.append((score, c))
    scored.sort(key=lambda t: -t[0])
    return [c for _, c in scored]


def _pick_best_metric(num_cols, df=None, cat_cols=None):
    """
    Headline metric = a numeric column with REAL variation, not an ID and not
    a flat Likert score. The old version always returned the first
    'satisfaction/level' column, which on many datasets is a near-constant
    1-5 scale — producing charts where every bar looks identical.
    """
    if not num_cols:
        return None
    if df is None:
        for c in num_cols:
            if any(kw in c.lower() for kw in _SCORE_KEYWORDS):
                return c
        return num_cols[0]

    best, best_score = None, -1.0
    for c in num_cols:
        cl = c.lower()
        if _names_a_record(c) or _is_generated_indicator(c):
            continue
        # Value-aware check as well as the name check: a monotonic 1-step
        # integer sequence is an identifier whatever it is called.
        if df is not None and c in df.columns and is_id_column(c, df[c]):
            continue
        s = pd.to_numeric(df[c], errors="coerce").dropna()
        if len(s) < 10 or s.nunique() < 3:
            continue
        m = float(s.mean())
        cv = float(s.std()) / abs(m) if m else 0.0
        score = min(cv, 2.0)                       # variation is the main signal
        if any(k in cl for k in _SCORE_KEYWORDS):  # mild tiebreak toward KPIs
            score += 0.15
        if score > best_score:
            best, best_score = c, score
    # No `or num_cols[0]` fallback: when every numeric column is an
    # identifier, the honest answer is "nothing to chart". The dataforge
    # original fell back to the first column, which put "Record Id by
    # Label" into a client report.
    return best


# Sensitive / demographic dimensions. Charting an arbitrary metric BY these
# ('Stock Option Level by Marital Status') manufactures a spurious — and
# sometimes discriminatory — comparison. Only chart by them when the metric
# is clearly related (e.g. a pay-equity review), never as the auto-headline.
_SENSITIVE_DIMS = {"marital", "gender", "sex", "race", "ethnic", "ethnicity",
                   "religion", "nationality", "disability", "disabled", "age",
                   "orientation"}


def _is_sensitive(col) -> bool:
    """By the words of the name. "age" is also the middle of "Manager" and
    the end of "Deal Stage", neither of which was ever charted."""
    return bool(_SENSITIVE_DIMS.intersection(_words_in(col)))


# Dates that belong to a person or a contract rather than to the figure
# beside them. Salaries lined up by hiring date are not salaries over time.
_NOT_WHEN = {"hire", "hired", "hiring", "join", "joined", "joining", "birth",
             "born", "dob", "expiry", "expires", "expiration", "termination",
             "exit", "renewal"}


def _when(df: pd.DataFrame) -> Optional[str]:
    """The column that says when each record happened."""
    for c in df.select_dtypes(include=["datetime", "datetimetz"]).columns:
        if not _NOT_WHEN.intersection(_words_in(c)):
            return c
    return None


def _best_metric_by_category(df, num_cols, cat_cols, exclude_pairs=None,
                             allow_sensitive=False):
    """
    Pick the (categorical, numeric) pair where the metric's group means vary
    the MOST (relative spread) — the chart that actually shows a finding.
    Skips sensitive/demographic dimensions so we never auto-generate a
    spurious 'metric by marital status' chart. Returns (cat, metric, spread).
    """
    exclude_pairs = exclude_pairs or set()
    best = None
    for cat in cat_cols:
        if not allow_sensitive and _is_sensitive(cat):
            continue
        nun = df[cat].nunique(dropna=True)
        if not (2 <= nun <= 25) or not _is_grouping_column(df, cat):
            continue
        for metric in num_cols:
            if (cat, metric) in exclude_pairs or \
                    _names_a_record(metric) or \
                    _is_generated_indicator(metric) or \
                    is_id_column(metric, df[metric]):
                continue
            try:
                # Rank pairs by the SAME aggregation the chart will render
                # (mean for scores, sum for additive metrics) so the category
                # a chart highlights matches what the narrative reports.
                agg_func, _ = _agg_for_metric(metric, df[metric])
                g = df.groupby(cat, observed=True)[metric].agg(
                    agg_func).dropna()
                if len(g) < 2:
                    continue
                lo, hi = float(g.min()), float(g.max())
                spread = (hi - lo) / abs(hi) if hi else 0.0
                if best is None or spread > best[2]:
                    best = (cat, metric, spread)
            except Exception:
                logger.debug("pair spread failed %s x %s", cat, metric, exc_info=True)
    return best


class ChartSpec(NamedTuple):
    """What a chart was actually drawn from.

    The narrator used to recover this by parsing the chart's title back
    into column names. Titles are prettified — ``JobRole`` becomes "Job
    Role" — so the lookup missed, fell through to the first categorical
    column, and captioned a chart of seven job roles with a confident
    paragraph about three departments. Carrying the columns forward makes
    that impossible rather than unlikely.
    """
    kind: str                       # bar | hist | trend | correlation
    metric: Optional[str]           # the measured column, if any
    dimension: Optional[str]        # what it is broken down by, if any


def generate_all_charts(
    df: pd.DataFrame,
    theme_name: str = "Corporate Light",
    max_charts: int = 5,
) -> List[Tuple[str, bytes, "ChartSpec"]]:
    """The charts worth printing for this data, most telling first.

    A chart that could not be drawn is left out here. It used to be passed
    on without a picture, and took a numbered page of the report to say so.
    """
    num_cols = df.select_dtypes(include="number").columns.tolist()
    cat_cols = df.select_dtypes(include=["object", "string",
                                         "category"]).columns.tolist()
    charts: List[Tuple[str, bytes, ChartSpec]] = []

    best_metric = _pick_best_metric(num_cols, df=df, cat_cols=cat_cols)
    if best_metric is None:
        # Every numeric column is an identifier. Returning nothing beats
        # filling a client report with charts of row numbers.
        logger.info("no non-identifier numeric column to chart among %d",
                    len(num_cols))
        return []

    def add(title, draw, spec) -> bool:
        if any(spec == made for _t, _p, made in charts):
            return False
        try:
            picture = draw()
        except Exception:
            logger.warning("chart failed: %s", title, exc_info=True)
            return False
        if not picture:
            return False
        charts.append((title, picture, spec))
        return True

    def bars(cat, metric) -> bool:
        title = "{} by {}".format(_pretty(metric), _pretty(cat))
        return add(title, lambda: make_bar_chart(df, cat, metric, title,
                                                 theme_name),
                   ChartSpec("bar", metric, cat))

    def spread_of(metric) -> bool:
        title = "Distribution: {}".format(_pretty(metric))
        return add(title, lambda: make_histogram(df, metric, title,
                                                 theme_name),
                   ChartSpec("hist", metric, None))

    # 1. The (category, metric) pair that VARIES most: the chart that shows
    #    a finding, instead of flat bars on a near-constant score.
    first = _best_metric_by_category(df, num_cols, cat_cols)
    if first:
        bars(first[0], first[1])
        best_cat = first[0]
    else:
        grouping = [c for c in cat_cols if _is_grouping_column(df, c)]
        # Never forced onto a column that does not group. One with as many
        # values as there are rows makes a chart with a bar for every row.
        best_cat = next((c for c in grouping if not _is_sensitive(c)),
                        grouping[0] if grouping else None)
        if best_cat:
            bars(best_cat, best_metric)

    # 2. How the leading measure moved, or the next most telling breakdown.
    when = _when(df)
    leading = (_rank_measures(df, num_cols) or [best_metric])[0]
    moved = bool(when) and add(
        "{} Over Time".format(_pretty(leading)),
        lambda: make_line_chart(df, when, leading, "", theme_name),
        ChartSpec("trend", leading, when))
    if not moved:
        second = _best_metric_by_category(
            df, num_cols, cat_cols,
            exclude_pairs={(first[0], first[1])} if first else set())
        if second and second[2] > 0.03:
            bars(second[0], second[1])
        else:
            other = next((c for c in _rank_measures(df, num_cols)
                          if c != best_metric), None)
            if other:
                spread_of(other)

    # 3. How the leading measure is spread. A yes-or-no column has nothing
    #    to spread: its two bars are the rate already printed.
    for metric in [best_metric] + _rank_measures(df, num_cols):
        if df[metric].nunique(dropna=True) > 2 and spread_of(metric):
            break

    # 4. What moves with what.
    if len(num_cols) >= 3:
        add("Correlation Matrix",
            lambda: make_correlation_heatmap(df, "Correlation Matrix",
                                             theme_name),
            ChartSpec("correlation", None, None))

    # 5. A DIFFERENT measure than the ones above, by the category where it
    #    varies most. The same variable a fourth time is what makes a
    #    report feel padded.
    used = {spec.metric for _t, _p, spec in charts if spec.kind == "bar"}
    other = _pick_second_metric(df, num_cols, exclude=used)
    if other and best_cat:
        rank_cat = _pick_high_spread_dimension(df, other) or best_cat
        title = "{} Ranking by {}".format(_pretty(other), _pretty(rank_cat))
        add(title, lambda: make_ranked_bar_chart(df, rank_cat, other, title,
                                                 theme_name),
            ChartSpec("bar", other, rank_cat))

    return charts[:max_charts]


def _pick_second_metric(df, num_cols, exclude=None):
    """Numeric column (not in exclude, not an ID) with the highest coefficient
    of variation — the metric that varies most, hence most worth a second chart."""
    exclude = exclude or set()
    best, best_cv = None, 0.0
    for c in num_cols:
        if c in exclude or _names_a_record(c) or _is_generated_indicator(c) \
                or is_id_column(c, df[c]):
            continue
        try:
            s = df[c].dropna()
            if len(s) < 20 or s.nunique() < 5:
                continue
            m = float(s.mean())
            cv = float(s.std()) / abs(m) if m else 0.0
            if cv > best_cv:
                best, best_cv = c, cv
        except Exception:
            logger.debug("cv check failed for %s", c, exc_info=True)
    return best


def _pick_high_spread_dimension(df, metric, exclude=None):
    """Categorical column (2-15 groups) whose groups differ the MOST on
    `metric`, added up or averaged the way the chart will show it."""
    exclude = exclude or set()
    best, best_spread = None, 0.0
    how, _ = _agg_for_metric(metric, df[metric])
    for c in df.select_dtypes(include=["object", "string",
                                       "category"]).columns:
        if c in exclude or not _is_grouping_column(df, c, max_unique=15) \
                or _is_sensitive(c):
            continue
        try:
            g = df.groupby(c, observed=True)[metric].agg(how).dropna()
            if len(g) < 2:
                continue
            lo, hi = float(g.min()), float(g.max())
            spread = (hi - lo) / abs(hi) if hi else 0.0
            if spread > best_spread:
                best, best_spread = c, spread
        except Exception:
            logger.debug("spread check failed for %s", c, exc_info=True)
    return best if best_spread > 0.05 else None
