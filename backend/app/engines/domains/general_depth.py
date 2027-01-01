"""
domains/general_depth.py — the analyses that apply whatever the data is
about.

Most files a freelancer receives are not recognisably HR, finance, sales
or e-commerce. They land in the general engine, which could describe
distributions, surface correlations and compare two segments — a
description of the data rather than an account of the business in it.

The three analyses here need no domain vocabulary and answer questions a
client actually asks:

  - Is the main measure trending, and is the trend distinguishable from
    noise? A slope with no significance test is a line drawn through
    scatter.
  - Are the extreme values concentrated somewhere, or spread? Ten
    outliers in one segment is a process problem; ten spread across
    forty is the tail of a distribution.
  - Which segments are too small to conclude anything about? A 90%
    figure on nine records is the finding a client's own analyst will
    challenge first, and it is better challenged here.

Every result is significance-tested and effect-floored before it is
reported, on the same basis as the domain engines.
"""
from __future__ import annotations

import logging
from typing import List, Optional

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from app.engines.domains.base import (
    build_insight, group_columns, is_id_column, measure_columns)
from app.services.columns import covered, summary_of
from app.services.dtypes import text_columns
from app.services.stat_guards import HEADLINE_P, MIN_N, TREND_P, fit_trend

logger = logging.getLogger(__name__)

from app.services.stat_guards import p_eq  # noqa: E402

# Unusual months. Each month is compared with the six before it, scaled by
# the series' own month-to-month noise (robust: MAD of the changes). The
# cut-off is Bonferroni over the months tested, never below 4, with a 30%
# floor on the change. Simulated on pure noise, trend and ±40% seasonality
# this flags at most 4% of series with no real event; a six-month MAD as
# the scale flagged 88%. Monthly totals of fewer than 30 records are mostly
# noise and are not tested.
UNUSUAL_WINDOW = 6
UNUSUAL_MIN_Z = 4.0
UNUSUAL_MIN_CHANGE = 0.30
UNUSUAL_MIN_STEP = 2.5
UNUSUAL_MIN_ROWS = 30
# Below this a segment's rate is an anecdote; a client's analyst will say
# so before anyone acts on it.
MIN_SEGMENT_N = 30


def _signed(x: float) -> str:
    from app.engines.chart_exporter import fmt
    return ("+" if x > 0 else "-") + fmt(abs(x))


def _measures(df: pd.DataFrame) -> List[str]:
    return measure_columns(df)


def _time_column(df: pd.DataFrame):
    """The date records happened on. A hire, birth or start date is not
    one: a measure "trending" over hire date is tenure and seniority showing
    through, which the report printed as a key finding about salary."""
    from app.engines.chart_exporter import _event_date
    return _event_date(df)


# ══════════════════════════════════════════════════════════
#  TREND
# ══════════════════════════════════════════════════════════

def trend_over_time(df: pd.DataFrame, insights: List, findings: List,
                    risks: List, opps: List, told=()) -> None:
    """Is the average of the main measure moving, and is the movement real?
    See `stat_guards.fit_trend`. `told`: ("", measure) where a card says it.

    Every sentence says that it is about the average: "'Sales' shows no trend"
    stood below "Revenue rose 20%", which is about their total."""
    from app.engines.chart_exporter import _measures as _ranked_measures
    time_col = _time_column(df)
    measures = _ranked_measures(df)
    if not time_col or not measures or summary_of(df) is not None:
        return                        # a sheet of totals: over_time tells every measure
    try:
        target = measures[0]
        if ("", target) in told:
            return
        from app.engines.benchmarking import metric_direction
        from app.engines.chart_exporter import fmt_pair
        t = fit_trend(df[time_col], df[target])
        if t is None:
            return
        if not t.moved:
            if t.p < TREND_P and t.pct is not None:
                findings.append(
                    "Average '{}' is steady over the period: it changed by {:+.1f}% between "
                    "the first and the last {} {}s.".format(target, t.pct, t.ends, t.unit))
            elif t.p < 0.05:
                findings.append(
                    "Average '{}' leans {} over the period, but not clearly enough to call it a trend "
                    "(R²={:.2f}, p{}, n={} {}s).".format(
                        target, "up" if t.last > t.first else "down", t.r2, p_eq(t.p),
                        t.periods, t.unit))
            else:
                findings.append(
                    "Average '{}' shows no trend over the period beyond ordinary variation "
                    "(R²={:.2f}, p{}, n={} {}s).".format(
                        target, t.r2, p_eq(t.p), t.periods, t.unit))
            return

        up = t.last > t.first
        direction = "rising" if up else "falling"
        lo, hi = fmt_pair(t.first, t.last)
        findings.append(
            "Average '{}' is {}: {} in the first {} {u}s and {} in the last {} {u}s "
            "(R²={:.2f}, p{}, n={} {u}s).".format(target, direction, lo, t.ends, hi, t.ends,
                                                  t.r2, p_eq(t.p), t.periods, u=t.unit))
        # Whether more of it is good news depends on what it is: costs and
        # complaints that rise are no opportunity.
        # With no way to tell, a fall is raised and a rise is only stated.
        better = metric_direction(target, df[target])
        bad = (better > 0) != up if better else not up
        far = t.pct is None or abs(t.pct) >= 20
        change = "{:.0f}% across the period".format(abs(t.pct)) if t.pct is not None \
            else "from {} to {} across the period".format(lo, hi)
        insights.append(build_insight(
            title="Average '{}' {} {}".format(target, direction, change),
            problem="'{}' averaged {} in the first {} {u}s and {} in the last {} {u}s.".format(
                target, lo, t.ends, hi, t.ends, u=t.unit),
            cause="What is driving the movement is not identifiable from "
                  "this data — a trend line establishes that the level "
                  "changed, not why. Splitting the same series by segment "
                  "is the next step." + (
                      "" if t.unit == "month" and t.periods >= 24 else
                      " The dates cover less than two years, so it may be a season rather "
                      "than a trend."),
            evidence="A straight line through the averages of {} {}s explains {:.0f}% of how "
                     "they differ (R²={:.2f}, p{}).".format(
                         t.periods, t.unit, t.r2 * 100, t.r2, p_eq(t.p)),
            action="1. Split '{}' by your main segment column and refit  "
                   "2. Check whether the change is a step or a drift  "
                   "3. Compare against the same period last year if you "
                   "have it".format(target),
            impact="The same change once more would move average '{}' by about {} — a straight-line "
                   "projection, not a forecast.".format(target, _signed(t.last - t.first)),
            severity=("high" if far and better else "warning") if bad
                     else "positive" if better else "info",
            category="trend",
        ))
        if better > 0 and up and t.pct is not None:
            opps.append(
                "Average '{}' has risen {:.0f}% over the period; identifying what "
                "changed is worth more than the figure itself.".format(target, t.pct))
        elif bad:
            risks.append("Average '{}' is {} {}.".format(target, direction, change))
    except Exception:
        logger.warning("trend analysis failed", exc_info=True)


# ══════════════════════════════════════════════════════════
#  WHERE THE EXTREMES SIT
# ══════════════════════════════════════════════════════════

def outlier_concentration(df: pd.DataFrame, insights: List, findings: List,
                          risks: List, opps: List) -> None:
    """Are the extreme values concentrated in one segment?

    An outlier count on its own is a data-quality note. Where the
    outliers sit is a business finding: ten in one branch is a process
    problem, ten spread across forty is the tail of a distribution and
    means nothing.
    """
    measures = _measures(df)
    segments = group_columns(df)
    if not measures or not segments:
        return
    try:
        target, seg_col = measures[0], segments[0]
        work = df[[seg_col, target]].dropna()
        if len(work) < MIN_N:
            return

        from app.engines import outliers as _outliers
        from app.engines.chart_exporter import fmt
        bounds = _outliers.fences(work[target], k=3.0)
        if bounds is None:
            return
        lo, hi = bounds
        work = work.assign(_outlier=_outliers.mask(work[target], bounds=bounds))
        n_out = int(work["_outlier"].sum())
        if n_out < 5:
            return

        by_seg = work.groupby(seg_col)["_outlier"].agg(["size", "sum"])
        by_seg = by_seg[by_seg["size"] >= 20]
        if len(by_seg) < 2:
            return
        by_seg["rate"] = by_seg["sum"] / by_seg["size"]
        overall = n_out / len(work)

        worst = by_seg["rate"].idxmax()
        worst_rate = float(by_seg.loc[worst, "rate"])
        worst_n = int(by_seg.loc[worst, "size"])
        if worst_rate <= overall * 1.5 or by_seg.loc[worst, "sum"] < 3:
            findings.append(
                "The {:,} extreme values in '{}' are spread across '{}' rather "
                "than concentrated in any one group — consistent with the tail "
                "of a distribution rather than a process fault.".format(
                    n_out, target, seg_col))
            return

        # A rate this much above the pool is worth testing rather than
        # asserting: with small groups it happens by chance regularly.
        table = np.array([
            [int(by_seg.loc[worst, "sum"]),
             worst_n - int(by_seg.loc[worst, "sum"])],
            [n_out - int(by_seg.loc[worst, "sum"]),
             len(work) - worst_n - (n_out - int(by_seg.loc[worst, "sum"]))],
        ])
        try:
            _odds, p = scipy_stats.fisher_exact(table)
        except ValueError:
            return
        # The highest of several groups was picked before it was tested.
        if p * len(by_seg) >= HEADLINE_P:
            return

        findings.append(
            "Extreme values in '{}' concentrate in '{}': {:.1f}% of its {:,} "
            "records against {:.1f}% overall (Fisher exact p{}).".format(
                target, str(worst), worst_rate * 100, worst_n, overall * 100, p_eq(p)))
        insights.append(build_insight(
            title="{:.0f}% of '{}' records are extreme values, against "
                  "{:.0f}% overall".format(worst_rate * 100, str(worst),
                                           overall * 100),
            problem="'{}' holds {:,} of the {:,} extreme values in '{}' from "
                    "{:,} records.".format(str(worst),
                                           int(by_seg.loc[worst, "sum"]),
                                           n_out, target, worst_n),
            cause="A concentration like this is usually a different process, "
                  "a different unit of measure, or a data-entry route that "
                  "differs for that group. Which of the three applies is not "
                  "in this data.",
            evidence="Extreme values: outside {} to {}, Tukey's 3×IQR fences with "
                     "the long-tail side widened for skew. Fisher exact test of "
                     "'{}' against the rest: p{}.".format(fmt(lo), fmt(hi), str(worst), p_eq(p)),
            action="1. Pull ten of the extreme '{}' records and read them  "
                   "2. Confirm the unit and the collection route match the "
                   "other groups  3. Exclude and re-run to see what the "
                   "figures become".format(str(worst)),
            impact="Every average that includes this group is pulled by these "
                   "records; excluding them changes the headline figure.",
            severity="warning", category="quality",
        ))
    except Exception:
        logger.warning("outlier concentration failed", exc_info=True)


# ══════════════════════════════════════════════════════════
#  SEGMENTS TOO SMALL TO CONCLUDE FROM
# ══════════════════════════════════════════════════════════

def thin_segments(df: pd.DataFrame, insights: List, findings: List,
                  risks: List, opps: List) -> None:
    """Name the groups whose figures cannot carry a conclusion.

    A 90% rate on nine records will be quoted back at the client, and it
    is better dealt with in the report than in the meeting. This does not
    remove the segment — it says which numbers are indicative.
    """
    segments = [c for c in text_columns(df)
                if 2 <= df[c].nunique(dropna=True) <= 50
                and not is_id_column(c, df[c])]
    if not segments or len(df) < MIN_N:
        return
    try:
        col = segments[0]
        counts = df[col].value_counts()
        thin = counts[counts < MIN_SEGMENT_N]
        if thin.empty or len(thin) == len(counts):
            return

        covered = int(thin.sum())
        findings.append(
            "{} of the {} '{}' groups hold fewer than {} records each ({:,} "
            "rows in total, {:.1f}% of the data). Figures for those groups "
            "are indicative: a rate computed on {} records moves several "
            "points if one record changes.".format(
                len(thin), len(counts), col, MIN_SEGMENT_N, covered,
                covered / len(df) * 100, int(thin.min())))
        if len(thin) >= 3:
            opps.append(
                "Grouping the {} smallest '{}' values into an 'Other' "
                "category would let the remaining segments be compared "
                "without the noise those groups contribute.".format(
                    len(thin), col))
    except Exception:
        logger.warning("thin segment check failed", exc_info=True)


def _complete_months(df: pd.DataFrame, metric: str, time_col: str, adds: Optional[bool] = None):
    """Monthly totals (or averages, for a measure that does not add up)
    and record counts over the months the data fully covers, as the trend
    chart draws them."""
    from app.engines.chart_exporter import MONTH_END, adds_up
    adds = adds_up(df, metric) if adds is None else adds
    data = df[[time_col, metric]].dropna().set_index(time_col).sort_index()
    if data.empty:
        return pd.Series(dtype=float), pd.Series(dtype=int)
    monthly = data[metric].resample(MONTH_END).agg("sum" if adds else "mean")
    rows = data[metric].resample(MONTH_END).count()
    first, last = covered(data.index)
    month = monthly.index.to_period("M")
    keep = (month >= first) & (month <= last)
    return monthly[keep].astype(float), rows[keep]


def _unusual(values: np.ndarray, seasonal: bool):
    """([(index, log deviation, z) for each month out of line], months
    tested, cut-off). In seasonal
    mode the series is the year-on-year change, so December is compared
    with how Decembers usually move, not with the autumn before it."""
    from scipy.stats import norm
    x = np.log(values)
    s, off = (x[12:] - x[:-12], 12) if seasonal else (x, 0)
    if len(s) <= UNUSUAL_WINDOW + 2:
        return [], 0, 0.0
    d = np.diff(s)
    sig = 1.4826 * float(np.median(np.abs(d - np.median(d)))) / np.sqrt(2)
    if sig <= 0:
        return [], 0, 0.0
    # Small counts vary by chance alone: one leaver after a usual four is no
    # event, however steady the months before it were.
    if (values == np.round(values)).all():
        sig = max(sig, 1 / np.sqrt(float(np.median(values))))
    tested = len(s) - UNUSUAL_WINDOW
    cut = max(UNUSUAL_MIN_Z, float(norm.isf(0.05 / (2 * tested))))
    # The trailing median is itself estimated from six months.
    scale = sig * np.sqrt(1 + 1.57 / UNUSUAL_WINDOW)
    out = []
    for k in range(UNUSUAL_WINDOW, len(s)):
        dev = float(s[k] - np.median(s[k - UNUSUAL_WINDOW:k]))
        z = dev / scale
        # A season drifts away from the months before it; a break comes in one
        # step. Of 12-month sheets with a summer, 42 in 100 had an "odd month".
        step = float(s[k] - s[k - 1] - np.median(d)) * np.sign(dev)
        if abs(z) >= cut and abs(np.expm1(dev)) >= UNUSUAL_MIN_CHANGE \
                and step >= UNUSUAL_MIN_STEP * np.sqrt(2) * sig:
            out.append((k + off, dev, z))
    return out, tested, cut


def unusual_months(df: pd.DataFrame, insights: List, findings: List,
                   risks: List, opps: List) -> None:
    """Months that break from the ones before them.

    A trend line answers "is it moving"; it says nothing about a single
    month that doubled or collapsed, which is usually either the most
    important event in the period or a data-load error (a duplicated or
    missing extract).
    """
    from app.engines.chart_exporter import _measures as _ranked_measures
    from app.engines.chart_exporter import fmt
    from app.i18n import month_year
    time_col = _time_column(df)
    measures = _ranked_measures(df)
    if not time_col or not measures:
        return
    try:
        metric = measures[0]
        monthly, rows = _complete_months(df, metric, time_col)
        # A row of a sheet of totals is a month already, not a sample of it.
        few = summary_of(df) is None and float(rows.median()) < UNUSUAL_MIN_ROWS
        if len(monthly) < UNUSUAL_WINDOW + 3 or (monthly <= 0).any() or few:
            return
        seasonal = len(monthly) >= 24
        flagged, tested, cut = _unusual(monthly.to_numpy(), seasonal)
        if not flagged:
            return
        flagged.sort(key=lambda t: -abs(t[2]))
        vals = monthly.to_numpy()
        shown = []
        for i, dev, z in flagged[:3]:
            expected = vals[i] / np.exp(dev)
            shown.append((monthly.index[i], vals[i], expected, np.expm1(dev) * 100, z))
        if seasonal:
            items = " · ".join("{}: {} against about {} expected from the year before "
                               "({:+.0f}%)".format(month_year(m), fmt(v), fmt(e), pct)
                               for m, v, e, pct, _z in shown)
            findings.append("Months where '{}' broke from its usual year-on-year "
                            "change: {}.".format(metric, items))
        else:
            items = " · ".join("{}: {} against a median of {} ({:+.0f}%)".format(
                month_year(m), fmt(v), fmt(e), pct) for m, v, e, pct, _z in shown)
            findings.append("Months where '{}' broke from the six before it: {}.".format(
                metric, items))
        m, v, e, pct, z = shown[0]
        if seasonal:
            problem = ("'{}' was {} in {}, {:+.0f}% against about {} expected from the "
                       "same month a year earlier and the recent year-on-year change."
                       .format(metric, fmt(v), month_year(m), pct, fmt(e)))
            how = "year-on-year changes of the six months before it"
        else:
            problem = ("'{}' was {} in {}, {:+.0f}% against the median of the six "
                       "months before it ({}).".format(metric, fmt(v), month_year(m), pct, fmt(e)))
            how = "six months before it"
        cause = ("A single month this far out is either a real event (a promotion, an "
                 "outage, a large one-off order) or a data problem such as a duplicated "
                 "or missing extract; the data alone cannot tell which.")
        if not seasonal:
            cause += (" With under two years of data a seasonal peak cannot be ruled "
                      "out either.")
        insights.append(build_insight(
            title="'{}' in {} broke from its recent pattern".format(metric, month_year(m)),
            problem=problem, cause=cause,
            evidence=("{:.1f} times the usual month-to-month variation away from the {}; "
                      "the cut-off, {:.1f}, allows for the {} months tested. {} of {} "
                      "flagged.".format(abs(z), how, cut, tested, len(flagged), tested)),
            action="1. Check the month's records for duplicates or a missing load  "
                   "2. If the data is right, find the event behind it before using the "
                   "month in a trend or forecast",
            impact="",
            severity="warning" if seasonal else "info", category="trend",
        ))
    except Exception:
        logger.warning("unusual month check failed", exc_info=True)


def run_general_depth(df: pd.DataFrame, insights: List, findings: List,
                      risks: List, opps: List, told=()) -> None:
    trend_over_time(df, insights, findings, risks, opps, told)
    unusual_months(df, insights, findings, risks, opps)
    outlier_concentration(df, insights, findings, risks, opps)
    thin_segments(df, insights, findings, risks, opps)
