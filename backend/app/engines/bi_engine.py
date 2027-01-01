"""
bi_engine.py — Business Intelligence engine.
Benchmarking, root cause analysis, cohort analysis, Pareto.
Senior analyst level — not just averages.
"""
import logging
import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
import warnings
warnings.filterwarnings("ignore")
from scipy import stats as scipy_stats

from app.engines.benchmarking import metric_direction
from app.services.columns import summary_of
from app.services.dtypes import is_categorical_like
from app.services.stat_guards import (
    FDR_Q, HEADLINE_P, MIN_STRENGTH, SMALL_GAP_PCT, bh_adjust, chi2_association, gap_pct, p_eq,
    significant_findings, value_gap)

logger = logging.getLogger(__name__)

# Fewer values than this do not describe a group.
MIN_GROUP = 5


# ══════════════════════════════════════════════════════════
#  DATA CLASSES
# ══════════════════════════════════════════════════════════



@dataclass
class BenchmarkResult:
    column:          str
    mean:            float
    median:          float
    p25:             float
    p75:             float
    p90:             float
    top_10_pct:      float    # value threshold for top 10%
    bottom_10_pct:   float    # value threshold for bottom 10%
    above_avg_pct:   float    # % of rows above average
    cv:              float    # coefficient of variation
    benchmark_label: str      # "High variance", "Consistent", etc.
    interpretation:  str


@dataclass
class ScenarioResult:
    driver_col:      str
    target_col:      str
    change_pct:      float          # hypothetical % change applied to driver
    current_driver_mean:  float
    current_target_mean:  float
    projected_target_mean: float
    projected_change_pct: float     # resulting % change in target
    r_squared:       float          # how much of target's variance driver explains
    slope:           float          # linear regression slope (target per unit driver)
    p_value:         float
    reliable:        bool           # r_squared/p_value clear the reliability bar
    interpretation:  str
    caveat:          str


@dataclass
class RootCauseResult:
    target_col:      str
    low_performer_threshold: float
    n_low_performers: int
    low_pct:         float
    drivers:         List[Dict]   # [{factor, impact, direction, detail}]
    top_driver:      str
    interpretation:  str
    recommendations: List[str]
    # Who the flagged quarter is, in words that match the metric: "low
    # performers" only when higher is known to be better.
    group_label:     str = "low performers"


@dataclass
class CohortResult:
    cohort_col:      str
    metric_col:      str
    cohorts:         List[Dict]   # [{name, n, mean, median, std, rank, vs_avg_pct}]
    best_cohort:     str          # the highest average, and the lowest
    worst_cohort:    str
    gap:             float        # highest - lowest average
    gap_pct:         Optional[float]   # of the lowest; None where it would mislead
    is_significant:  bool
    p_value:         float
    test_used:       str
    interpretation:  str
    recommendations: List[str]
    # Larger than chance, large enough to act on, and the work neither of a
    # few extreme values nor of how the groups are spread across another
    # column: what a summary may repeat.
    matters:         bool = False


@dataclass
class ParetoResult:
    group_col:       str
    value_col:       str
    agg_fn:          str         # "sum" or "mean"
    groups:          List[Dict]  # [{name, value, cumulative_pct, in_top_20}]
    top_20_pct_groups: int       # how many groups make up 80% of value
    top_groups_share:  float     # % of total value from top 20% groups
    pareto_holds:    bool        # True if top 20% drives >= 60% of value
    interpretation:  str


@dataclass
class SegmentHealth:
    segment_name:    str
    segment_col:     str
    n:               int
    metrics:         Dict[str, Dict]  # {metric: {mean, vs_avg, better_vs_avg, differs, rank, n_total}}
    health_score:    float    # 0-100
    strengths:       List[str]
    weaknesses:      List[str]
    opportunity:     str


@dataclass
class BIReport:
    benchmarks:      List[BenchmarkResult]   = field(default_factory=list)
    root_causes:     List[RootCauseResult]   = field(default_factory=list)
    cohorts:         List[CohortResult]      = field(default_factory=list)
    pareto:          List[ParetoResult]      = field(default_factory=list)
    segments:        List[SegmentHealth]     = field(default_factory=list)
    key_insights:    List[str]               = field(default_factory=list)
    # What each key insight comes from ("pareto", "root_cause", "cohort",
    # "segment"), so a page that already lists the cohorts does not repeat
    # them as observations.
    key_insight_kinds: List[str]             = field(default_factory=list)
    executive_brief: str                     = ""


# ══════════════════════════════════════════════════════════
#  BENCHMARKING
# ══════════════════════════════════════════════════════════

def analyze_benchmark(df: pd.DataFrame, col: str) -> BenchmarkResult:
    """Full benchmark analysis for one numeric column."""
    s = df[col].dropna()

    mean   = float(s.mean())
    std    = float(s.std())
    cv     = std / abs(mean) if mean != 0 else 0
    p10, p25, median, p75, p90 = (float(v) for v in s.quantile([0.1, 0.25, 0.5, 0.75, 0.9]))

    above_avg_pct = float((s > mean).mean() * 100)

    if cv < 0.1:
        label = "Very consistent"
    elif cv < 0.3:
        label = "Fairly consistent"
    elif cv < 0.6:
        label = "Varies a lot"
    else:
        label = "Varies widely"

    # Written as an analyst would put it, with the figures formatted. It
    # was "Consistent — moderate variation | 50.4% of records are above
    # average. Top 10% threshold: 79515.20 …", and called a mean 14% above
    # its median "close — symmetric distribution".
    from app.engines.chart_exporter import fmt
    diff_pct = abs(mean - median) / abs(median) * 100 if median != 0 else 0
    interp = ("A typical record is around {} (the median). Half of them lie between {} "
              "and {}; the top 10% are above {} and the bottom 10% below {}.".format(
                  fmt(median), fmt(p25), fmt(p75), fmt(p90), fmt(p10)))
    if diff_pct > 10:
        interp += (" The average, {}, is pulled {} by a few {} values, so the median is "
                   "the better figure to quote.".format(
                       fmt(mean), "up" if mean > median else "down",
                       "large" if mean > median else "small"))

    return BenchmarkResult(
        column=col, mean=mean, median=median,
        p25=p25, p75=p75, p90=p90, top_10_pct=p90, bottom_10_pct=p10,
        above_avg_pct=round(above_avg_pct, 2),
        cv=round(cv, 4), benchmark_label=label,
        interpretation=interp,
    )


# ══════════════════════════════════════════════════════════
#  ROOT CAUSE ANALYSIS
# ══════════════════════════════════════════════════════════

def _compare_values(values: pd.Series, here, rest, col: str) -> list:
    """[(p, driver or None)]: a measure on the flagged rows against the rest."""
    v = values.to_numpy(dtype=float, na_value=np.nan)
    found = value_gap(v[here], v[rest])
    if found is None:
        return []
    p, gap = found
    return [(p, gap and {
        "factor": col, "dtype": "numeric", "impact": gap["strength"],
        "direction": "positive" if gap["here"] > gap["rest"] else "negative",
        "low_mean": gap["here"], "high_mean": gap["rest"], "diff_pct": gap["pct"],
        "p_value": p})]


def _compare_shares(values: pd.Series, here, rest, col: str) -> list:
    """[(p, driver or None)]: how a column's categories are shared out on the
    flagged rows against the rest. The driver names the category that gains
    the most there. The most frequent one was named, which can be rarer there
    than elsewhere: "'Attrition' = 'No' makes up 70% of the least satisfied"
    where the finding was that 'Yes' makes up 30% of them, not 11%."""
    counts = pd.concat([values[here].value_counts(), values[rest].value_counts()],
                       axis=1, keys=["here", "rest"]).fillna(0)
    counts = counts[counts.sum(axis=1) > 0]
    if not 2 <= len(counts) <= 20:
        return []
    # Chi-square with its assumptions checked: None when a cell is too small
    # for the p-value to mean anything.
    found = chi2_association(counts)
    if found is None:
        return []
    if found["cramers_v"] < MIN_STRENGTH:
        return [(found["p"], None)]
    share = counts / counts.sum() * 100
    key = (share["here"] - share["rest"]).idxmax()
    return [(found["p"], {
        "factor": col, "dtype": "categorical", "impact": found["cramers_v"],
        "direction": "categorical", "key_category": str(key),
        "low_pct": round(float(share.loc[key, "here"]), 1),
        "high_pct": round(float(share.loc[key, "rest"]), 1),
        "p_value": found["p"], "cramers_v": found["cramers_v"],
        "effect_label": found["effect_label"], "n": found["n"]})]


def _describe_driver(d: Dict, short: str) -> str:
    from app.engines.chart_exporter import fmt_pair
    if d["dtype"] == "numeric":
        there, elsewhere = fmt_pair(d["low_mean"], d["high_mean"])
        if d["diff_pct"] is None:
            return "'{}' averages {} there against {} for the rest (adjusted p{})".format(
                d["factor"], there, elsewhere, p_eq(d["q_value"]))
        return "'{}' averages {} there against {} for the rest, {:.0f}% {} (adjusted p{})".format(
            d["factor"], there, elsewhere, d["diff_pct"],
            "higher" if d["low_mean"] > d["high_mean"] else "lower", p_eq(d["q_value"]))
    return ("In {}, '{}' = '{}' in {:.0f}% of cases vs {:.0f}% in the rest (adjusted p{}, "
            "Cramér's V={:.2f} — {} association, n={:,})").format(
                short, d["factor"], d["key_category"], d["low_pct"], d["high_pct"],
                p_eq(d["q_value"]), d["cramers_v"], d["effect_label"], d["n"])


def analyze_root_cause(
    df: pd.DataFrame,
    target_col: str,
    threshold_pct: float = 25.0,   # bottom X% = low performers
) -> RootCauseResult:
    """
    Find what drives low performance on target_col.
    Compares low performers vs high performers on all other columns.
    """
    # Which quarter is the problem depends on the metric. For cost, churn
    # or absences the worst rows are the HIGH ones; for salary or age no
    # quarter is "worse", so it is described, not judged.
    from app.engines.domains.base import is_id_column
    from app.engines.story_engine import is_obvious_pair
    direction = metric_direction(target_col, df[target_col])
    target = df[target_col].to_numpy(dtype=float, na_value=np.nan)
    known = ~np.isnan(target)
    q = threshold_pct / 100
    threshold = float(np.quantile(target[known], 1 - q if direction < 0 else q))
    # Many records can share the value on the line: with them or without,
    # whichever comes nearer to the share asked for. On a 1-to-5 score "the
    # lowest 25%" was often 40% of the records.
    sides = ((target >= threshold, target > threshold) if direction < 0
             else (target <= threshold, target < threshold))
    here = min((side for side in sides if 0 < side.sum() < known.sum()),
               key=lambda side: abs(side.sum() / known.sum() - q), default=sides[0])
    # Rows without a value for the target are on neither side. They counted
    # as "the rest" when a column's categories were compared.
    rest  = known & ~here
    threshold = float(target[here].min() if direction < 0 else target[here].max())
    n_low = int(here.sum())
    share = n_low / max(int(known.sum()), 1) * 100
    group = "the {} {:.0f}% of '{}'".format(
        "highest" if direction < 0 else "lowest", share, target_col)
    short = "that group"

    # One entry for every column tested, whatever came of it.
    tested = []
    for col in df.columns:
        # A column the target is computed from is not a cause of it: "low
        # revenue lines have a lower quantity" is the definition of revenue,
        # and "low sales lines have less profit" is the definition of profit.
        if (col == target_col or is_id_column(col, df[col])
                or is_obvious_pair(col, target_col)):
            continue
        try:
            if is_categorical_like(df[col]):
                tested += _compare_shares(df[col], here, rest, col)
            elif pd.api.types.is_numeric_dtype(df[col]):
                tested += _compare_values(df[col], here, rest, col)
        except Exception:
            logger.warning("analyze_root_cause: suppressed exception", exc_info=True)
    drivers = sorted(significant_findings(tested, HEADLINE_P), key=lambda d: d["impact"],
                     reverse=True)
    for d in drivers:
        d["detail"] = _describe_driver(d, short)
    top_driver = drivers[0]["factor"] if drivers else "No significant driver found"

    # Interpretation
    if not drivers:
        interp = (
            "None of the other columns is clearly different for {}: the gaps found "
            "are small or within what chance produces.".format(group)
        )
        recs = ["Whatever sets this group apart is not recorded in this file; reasons, "
                "notes or contact history would be the next thing to look at."]
    else:
        top = drivers[0]
        interp = (
            "Of the other columns, '{}' differs most for {} ({:,} records): {}.".format(
                top["factor"], group, n_low, top["detail"])
        )
        # Differences, not causes: these columns move with the flagged
        # quarter in this data, which is where to look, not proof of why.
        from app.engines.chart_exporter import fmt_pair
        recs = []
        for d in drivers[:3]:
            if d["dtype"] == "numeric":
                there, elsewhere = fmt_pair(d["low_mean"], d["high_mean"])
                recs.append(
                    "Look at '{}' ({} in {} against {} for the rest) and check "
                    "whether it changes '{}' or only moves with it before acting on "
                    "it.".format(d["factor"], there, short, elsewhere, target_col)
                )
            else:
                recs.append(
                    "Look at '{}' = '{}': {:.0f}% of {} against {:.0f}% of the rest.".format(
                        d["factor"], d.get("key_category", ""),
                        d.get("low_pct", 0), short, d.get("high_pct", 0))
                )

    return RootCauseResult(
        target_col=target_col,
        low_performer_threshold=round(threshold, 4),
        n_low_performers=n_low,
        low_pct=round(share, 1),
        drivers=drivers[:10],
        top_driver=top_driver,
        interpretation=interp,
        recommendations=recs,
        group_label=group,
    )


# ══════════════════════════════════════════════════════════
#  COHORT ANALYSIS
def analyze_scenario(
    df: pd.DataFrame,
    driver_col: str,
    target_col: str,
    change_pct: float = 10.0,
) -> Optional[ScenarioResult]:
    """
    'What if driver_col improved by change_pct%?' — projects the effect on
    target_col using the historical linear relationship between the two
    (ordinary least squares on the observed data, via scipy.stats.linregress).

    This is a PROJECTION from an association, not a causal guarantee — the
    interpretation/caveat text is deliberately explicit about that, and the
    `reliable` flag (r_squared >= 0.1 and p_value < 0.05) tells the caller
    whether the relationship is strong enough to make the projection worth
    showing at all. A weak or non-significant relationship still returns a
    result (so the caller can show 'not reliable enough' rather than nothing),
    but reliable=False should gate whether a report presents the number
    as actionable.

    Returns None if either column isn't usable (non-numeric, all-null, or
    fewer than 10 overlapping non-null rows — too little data to fit a
    trend line that means anything).
    """
    if driver_col not in df.columns or target_col not in df.columns:
        return None
    if driver_col == target_col:
        return None
    if not pd.api.types.is_numeric_dtype(df[driver_col]) or \
       not pd.api.types.is_numeric_dtype(df[target_col]):
        return None

    levels = df[[driver_col, target_col]].dropna()
    # One row a month: two measures that both grew "explain" each other, so
    # the line is fitted to how they change from one month to the next.
    from app.services.time_steps import steps_of
    steps = steps_of(df)
    paired, worth = levels, 1.0
    if steps is not None:
        changes = steps.changes(df, [driver_col, target_col])
        paired, worth = changes.dropna(), steps.worth(changes)[0, 1]
    if len(paired) < 10:
        return None
    if paired[driver_col].nunique() < 2 or paired[target_col].nunique() < 2:
        return None

    try:
        reg = scipy_stats.linregress(paired[driver_col], paired[target_col])
    except Exception:
        logger.warning("analyze_scenario: linregress failed for %s -> %s",
                       driver_col, target_col, exc_info=True)
        return None

    slope, intercept, r_value, p_value, _std_err = reg
    r_squared = float(r_value ** 2)
    if steps is not None:
        from app.engines.domains.base import _p_of_r
        p_value = float(_p_of_r(r_value, len(paired) / worth))

    driver_mean  = float(levels[driver_col].mean())
    target_mean  = float(levels[target_col].mean())
    driver_delta = driver_mean * (change_pct / 100.0)
    projected_target = target_mean + slope * driver_delta
    projected_change_pct = (
        (projected_target - target_mean) / abs(target_mean) * 100
        if target_mean != 0 else 0.0
    )

    reliable = bool(r_squared >= 0.1 and p_value < 0.05)

    direction = "increases" if change_pct > 0 else "decreases"
    interpretation = (
        "If {} {} by {:.0f}% (from an average of {:.2f} to {:.2f}), the "
        "historical relationship in this dataset projects {} would move "
        "from {:.2f} to {:.2f} ({:+.1f}%). This relationship explains "
        "{:.0f}% of the variance in {}{} (R\u00b2={:.2f}, p{}).".format(
            driver_col, direction, abs(change_pct), driver_mean,
            driver_mean + driver_delta, target_col, target_mean,
            projected_target, projected_change_pct,
            r_squared * 100, target_col,
            " from one {} to the next".format(steps.unit) if steps is not None else "",
            r_squared, p_eq(p_value))
    )
    if not reliable:
        interpretation += (
            " This relationship is too weak or not statistically significant "
            "to treat this projection as reliable — treat it as a rough "
            "directional signal at most."
        )

    caveat = (
        "This is a projection from a historical association, not a causal "
        "guarantee — changing {} may not actually cause {} to move this way "
        "in practice. Valid only within (or near) the range of {} actually "
        "observed in this dataset; do not extrapolate far beyond it."
    ).format(driver_col, target_col, driver_col)

    return ScenarioResult(
        driver_col=driver_col,
        target_col=target_col,
        change_pct=round(float(change_pct), 2),
        current_driver_mean=round(driver_mean, 4),
        current_target_mean=round(target_mean, 4),
        projected_target_mean=round(float(projected_target), 4),
        projected_change_pct=round(float(projected_change_pct), 2),
        r_squared=round(r_squared, 4),
        slope=round(float(slope), 6),
        p_value=round(float(p_value), 4),
        reliable=reliable,
        interpretation=interpretation,
        caveat=caveat,
    )


# ══════════════════════════════════════════════════════════

def analyze_cohort(
    df: pd.DataFrame,
    cohort_col: str,
    metric_col: str,
    compared=None,
) -> CohortResult:
    """
    A measure across the groups of a column: each group's figures, and
    whether the groups differ by more than chance.

    `compared` is the comparison when it was one of several, with its p-value
    adjusted for all of them (compare_groups).
    """
    # Groups by the values they have: one without any was called the lowest,
    # "a nan% gap".
    by = df[[cohort_col, metric_col]].dropna().groupby(cohort_col, observed=True)[metric_col]
    table = by.agg(["size", "mean", "median", "std"]).astype(float)
    table = table[table["size"] >= MIN_GROUP].sort_values("mean", ascending=False)
    if len(table) < 2:
        return CohortResult(
            cohort_col=cohort_col, metric_col=metric_col,
            cohorts=[], best_cohort="N/A", worst_cohort="N/A",
            gap=0, gap_pct=0, is_significant=False,
            p_value=1.0, test_used="N/A",
            interpretation="Need at least 2 cohorts with 5+ records each.",
            recommendations=[],
        )
    adjusted = compared is not None
    if not adjusted:
        from app.engines.eda_engine import compare_groups
        compared = next(iter(compare_groups(df, [metric_col], [cohort_col])[0]), None)

    average = float((table["size"] * table["mean"]).sum() / table["size"].sum())
    cohorts = [{
        "name": str(name), "n": int(r["size"]), "mean": r["mean"], "median": r["median"],
        "std": r["std"], "rank": i + 1,
        "vs_avg_pct": round((r["mean"] - average) / abs(average) * 100, 2) if average else None,
    } for i, (name, r) in enumerate(table.iterrows())]
    hi, lo = cohorts[0], cohorts[-1]
    result = CohortResult(
        cohort_col=cohort_col, metric_col=metric_col, cohorts=cohorts,
        best_cohort=hi["name"], worst_cohort=lo["name"],
        gap=hi["mean"] - lo["mean"], gap_pct=gap_pct(hi["mean"], lo["mean"]),
        is_significant=bool(compared and compared.is_significant),
        p_value=compared.p_value if compared else 1.0,
        test_used=compared.test_used if compared else "N/A",
        interpretation="", recommendations=[],
    )
    _describe_cohort(result, adjusted)
    return result


def _describe_cohort(r: CohortResult, adjusted: bool = False) -> None:
    """The cohort's sentence and advice, from its significance and the size
    of the gap.

    Highest and lowest, not best and worst: for cost or absence the highest
    group is the worse one, and with no real difference neither is either."""
    from app.engines.chart_exporter import fmt_pair
    hi, lo = r.cohorts[0], r.cohorts[-1]
    high, low = fmt_pair(hi["mean"], lo["mean"])
    p_txt = ("adjusted p" if adjusted else "p") + p_eq(r.p_value)
    n, pct = len(r.cohorts), r.gap_pct
    if not r.is_significant:
        r.interpretation = (
            "Average '{}' ranges from {} in '{}' to {} in '{}' across {} groups, {} that "
            "chance alone could produce ({}).".format(
                r.metric_col, low, lo["name"], high, hi["name"], n,
                "a gap" if pct is None else "a {:.0f}% gap".format(pct), p_txt))
        r.recommendations = [
            "This data cannot tell the '{}' groups apart on '{}' — not the same as "
            "showing they are alike, but no ranking of them should be relied "
            "on.".format(r.cohort_col, r.metric_col)]
        return
    if pct is not None and pct < SMALL_GAP_PCT:
        # On enough rows a gap nobody would act on is larger than chance.
        r.interpretation = (
            "Average '{}' is nearly the same in all {} groups, from {} in '{}' to {} in "
            "'{}': the gap is larger than chance ({}) but too small to act on.".format(
                r.metric_col, n, low, lo["name"], high, hi["name"], p_txt))
        return
    if hi["median"] < lo["median"]:
        typical_hi, typical_lo = fmt_pair(hi["median"], lo["median"])
        r.interpretation = (
            "Average '{}' is highest in '{}' ({}) and lowest in '{}' ({}), but only because "
            "of a few extreme values: the typical record is {} in '{}' and {} in "
            "'{}'.".format(r.metric_col, hi["name"], high, lo["name"], low,
                           typical_hi, hi["name"], typical_lo, lo["name"]))
        r.recommendations = ["Compare these groups on the typical record, not the average."]
        return
    r.matters = True
    # Past double, a gap reads as a multiple: "15.8 times as high", not
    # "a 1484% gap".
    if pct is None:
        gap = ", a gap larger than chance across {} groups ({}).".format(n, p_txt)
    elif pct >= 100:
        gap = " — {:.1f} times as high, across {} groups; larger than chance ({}).".format(
            hi["mean"] / lo["mean"], n, p_txt)
    else:
        gap = " — a {:.0f}% gap across {} groups that is larger than chance ({}).".format(
            pct, n, p_txt)
    r.interpretation = "Average '{}' is highest in '{}' ({}) and lowest in '{}' ({}){}".format(
        r.metric_col, hi["name"], high, lo["name"], low, gap)
    r.recommendations = [
        "Compare '{}' with '{}' on what else differs between them before deciding "
        "which end is the one to copy.".format(hi["name"], lo["name"])]


def _strongest_comparisons(df: pd.DataFrame, measures: List[str],
                           groupings: List[str]) -> List[CohortResult]:
    """The measures that differ most between groups, of every measure against
    every grouping; the largest two gaps when none is more than chance.

    The first two measures and groupings of the file were compared, whatever
    they were: a sales file opened with unit price by order status and never
    said that one region sold half as much again per order."""
    from app.engines.domains.general import _is_obvious_segment_pair, _reverses_within
    from app.engines.eda_engine import compare_groups
    found = [c for c in compare_groups(df, measures, groupings)[0]
             if not _is_obvious_segment_pair(str(c.group_col), str(c.numeric_col))]
    chosen = [c for c in found if c.is_significant][:4] or found[:2]
    cohorts = [analyze_cohort(df, c.group_col, c.numeric_col, c) for c in chosen]
    for r in cohorts:
        # A gap that turns round inside every group of another column comes
        # from the mix, not from the groups compared.
        other = r.matters and _reverses_within(df, {
            "cat": r.cohort_col, "num": r.metric_col,
            "hi_key": r.best_cohort, "lo_key": r.worst_cohort})
        if other:
            r.matters = False
            r.interpretation += (
                " Within every '{0}' group it is the other way round: the overall gap comes "
                "from how the two are spread across '{0}' (Simpson's paradox).".format(other))
            r.recommendations = ["Compare '{}' and '{}' within each '{}' group, never on the "
                                 "pooled figure.".format(r.best_cohort, r.worst_cohort, other)]
    return cohorts


# ══════════════════════════════════════════════════════════
#  PARETO ANALYSIS
# ══════════════════════════════════════════════════════════

# Things that are counted, so a total of them means something too.
_COUNTED = {"complaint", "defect", "error", "return", "refund", "ticket", "call", "visit",
            "click", "impression", "conversion", "session", "view", "download", "lead",
            "deal", "absence", "incident", "accident", "cancellation", "signup", "count"}


def _adds_up(df: pd.DataFrame, col: str) -> bool:
    """Whether a total of this measure means something: revenue and
    complaints do, a price, an age and an average do not."""
    from app.engines.chart_exporter import _words, adds_up, is_rate
    return adds_up(df, col) or (not is_rate(col)
                                and any(w.rstrip("s") in _COUNTED for w in _words(col)))


def analyze_pareto(
    df: pd.DataFrame,
    group_col: str,
    value_col: str,
    agg_fn: str = "sum",
) -> ParetoResult:
    """80/20 Pareto analysis."""
    fn  = np.sum if agg_fn == "sum" else np.mean
    agg = (df.groupby(group_col, observed=True)[value_col]
             .agg(fn)
             .sort_values(ascending=False))

    total     = agg.sum()
    cum_pct   = (agg.cumsum() / total * 100).round(2)
    n         = len(agg)
    top_20_n  = max(1, int(np.ceil(n * 0.20)))

    groups_list = []
    for i, (name, val) in enumerate(agg.items()):
        groups_list.append({
            "rank":           i + 1,
            "name":           str(name)[:30],
            "value":          round(float(val), 4),
            "pct_of_total":   round(float(val / total * 100), 2),
            "cumulative_pct": round(float(cum_pct.iloc[i]), 2),
            "in_top_20":      i < top_20_n,
        })

    top_share = round(float(agg.iloc[:top_20_n].sum() / total * 100), 2)
    pareto_holds = top_share >= 60

    # The top group count is rounded up, so with 7 groups "the top 20%" is
    # 2 of them — 29%. State the real fraction.
    lead = ("The largest of {} '{}' groups".format(n, group_col) if top_20_n == 1
            else "The largest {} of {} '{}' groups ({:.0f}% of groups)".format(
                top_20_n, n, group_col, top_20_n / n * 100))
    interp = (
        "{} account{} for {:.1f}% of total '{}'. {}".format(
            lead, "s" if top_20_n == 1 else "", top_share, value_col,
            "A concentrated, 80/20-like pattern." if pareto_holds
            else "Value is spread more widely than an 80/20 pattern.")
    )

    return ParetoResult(
        group_col=group_col, value_col=value_col, agg_fn=agg_fn,
        groups=groups_list, top_20_pct_groups=top_20_n,
        top_groups_share=top_share, pareto_holds=pareto_holds,
        interpretation=interp,
    )


# ══════════════════════════════════════════════════════════
#  SEGMENT HEALTH SCORING
# ══════════════════════════════════════════════════════════

def _each_against_rest(values: np.ndarray, group: np.ndarray, n_groups: int) -> np.ndarray:
    """The p-value of each group's values against all the others' by the
    rank-sum (Mann-Whitney) test, every group at once. `group` numbers the
    groups from 0; -1 is in none of them."""
    rank, inside = scipy_stats.rankdata(values), group >= 0
    n, size = len(values), np.bincount(group[inside], minlength=n_groups)
    total = np.bincount(group[inside], rank[inside], n_groups)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (total - size * (n + 1) / 2) / np.sqrt(size * (n - size) / n * rank.var(ddof=1))
    return np.nan_to_num(2 * scipy_stats.norm.sf(np.abs(z)), nan=1.0)


def analyze_segment_health(
    df: pd.DataFrame,
    segment_col: str,
    metric_cols: List[str],
) -> List[SegmentHealth]:
    """
    Score each segment on the measures with a good direction. 50 is the
    average, and a difference counts only when it is larger than chance:
    in small segments chance alone set segments 40 points apart, and one of
    them was said to "need most attention". Empty when no segment stands out.
    """
    # "Healthy" needs a direction: above-average absences or costs used to
    # raise a segment's health score.
    directions = {col: metric_direction(col, df[col]) for col in metric_cols
                  if col in df.columns and pd.api.types.is_numeric_dtype(df[col])}
    directions = {col: d for col, d in directions.items() if d}
    # Every segment, not only the first ten to appear in the file.
    counts = df[segment_col].value_counts()
    counts = counts[counts >= MIN_GROUP]
    if len(counts) < 2 or not directions:
        return []

    group_of = counts.index.get_indexer(df[segment_col])
    p_values, found = [], []
    for col, direction in directions.items():
        values = df[col].to_numpy(dtype=float, na_value=np.nan)
        has = ~np.isnan(values)
        values, group = values[has], group_of[has]
        if not len(values):
            continue
        average = float(values.mean())
        inside = group >= 0
        size = np.bincount(group[inside], minlength=len(counts))
        mean = np.bincount(group[inside], values[inside], len(counts)) / np.maximum(size, 1)
        p = _each_against_rest(values, group, len(counts))
        measured = np.flatnonzero(size >= MIN_GROUP)
        ranks = scipy_stats.rankdata(-direction * mean[measured], method="ordinal")
        for i, rank in zip(measured, ranks):
            vs_avg = (mean[i] - average) / abs(average) * 100 if average else 0.0
            p_values.append(p[i])
            found.append((i, col, average, {
                "mean": float(mean[i]), "vs_avg": round(float(vs_avg), 2),
                "better_vs_avg": round(float(vs_avg * direction), 2),
                "rank": int(rank), "n_total": len(measured)}))

    metrics: Dict[int, Dict] = {}
    averages = {}
    for (i, col, average, m), q in zip(found, bh_adjust(p_values)):
        m["differs"] = bool(q < FDR_Q)
        metrics.setdefault(i, {})[col] = m
        averages[col] = average

    results = []
    for i, of in metrics.items():
        better = {col: m["better_vs_avg"] if m["differs"] else 0.0 for col, m in of.items()}
        strengths = [col for col, b in better.items() if b > 10]
        weaknesses = [col for col, b in better.items() if b < -10]
        results.append(SegmentHealth(
            segment_name=str(counts.index[i]),
            segment_col=segment_col,
            n=int(counts.iloc[i]),
            metrics=of,
            # above 50 when better than average, below when worse
            health_score=round(float(np.mean([max(0, min(100, 50 + b * 0.5))
                                              for b in better.values()])), 1),
            strengths=strengths,
            weaknesses=weaknesses,
            opportunity=_segment_opportunity(of, averages, better, strengths, weaknesses),
        ))
    if len(results) < 2 or not any(r.strengths or r.weaknesses for r in results):
        return []
    return sorted(results, key=lambda x: x.health_score, reverse=True)


def _segment_opportunity(of: Dict, averages: Dict, better: Dict,
                         strengths: List[str], weaknesses: List[str]) -> str:
    from app.engines.chart_exporter import fmt_pair
    if weaknesses:
        col = min(weaknesses, key=better.get)
        here, overall = fmt_pair(of[col]["mean"], averages[col])
        pct = gap_pct(of[col]["mean"], averages[col])
        return "'{}' averages {} here against {} overall{}.".format(
            col, here, overall, "" if pct is None else ", {:.0f}% worse".format(pct))
    if strengths:
        return ("Already leading in '{}' — see whether what works there carries to the "
                "others.".format(max(strengths, key=better.get)))
    return "Not clearly different from the overall average on any measure."


# ══════════════════════════════════════════════════════════
#  KEY INSIGHTS GENERATOR
# ══════════════════════════════════════════════════════════

def _top_groups_phrase(p) -> str:
    """'Central, the largest of 5 region groups,' or 'the largest 2 of 7'."""
    if p.top_20_pct_groups == 1 and getattr(p, "groups", None):
        first = p.groups[0]
        name = first.get("name", first.get(p.group_col, "")) if isinstance(first, dict) else first
        if name not in (None, ""):
            return "'{}', the largest of {} groups,".format(name, len(p.groups))
        return "the largest of {} groups".format(len(p.groups))
    return "the largest {} of {} groups".format(p.top_20_pct_groups, len(p.groups))


def _generate_key_insights(report: BIReport) -> Tuple[List[str], str]:
    """What to say first: what sets the weak records apart, where value is
    concentrated, which segments stand out, which groups differ. That value
    is spread out ("the largest 2 of 8 groups hold 26%") is no finding."""
    from app.engines.chart_exporter import fmt_pair
    from app.engines.domains.general import _is_product_mix
    found: List[Tuple[str, str]] = []

    # Both figures and the direction. "(272% from the rest)" gave neither
    # which side was higher nor of what, and a categorical driver's gap is
    # in points, not per cent.
    for rc in report.root_causes:
        if not rc.drivers:
            continue
        top = rc.drivers[0]
        if top["dtype"] == "numeric":
            low, rest, pct = top["low_mean"], top["high_mean"], top["diff_pct"]
            if pct is None:
                rel = ""
            elif low > rest and pct >= 100:
                rel = " ({:.1f} times as high)".format(low / rest)
            else:
                rel = " ({:.0f}% {})".format(pct, "higher" if low > rest else "lower")
            found.append(("root_cause",
                "For {}, '{}' differs most: it averages {} there against {} for the "
                "rest{}.".format(rc.group_label, top["factor"], *fmt_pair(low, rest), rel)))
        else:
            found.append(("root_cause",
                "For {}, '{}' differs most: '{}' makes up {:.0f}% of that group against "
                "{:.0f}% of the rest.".format(rc.group_label, top["factor"],
                                              top["key_category"], top["low_pct"],
                                              top["high_pct"])))

    for p in report.pareto:
        if p.pareto_holds:
            found.append(("pareto",
                "'{}' is concentrated: {} hold{} {:.0f}% of the total.".format(
                    p.value_col, _top_groups_phrase(p),
                    "s" if p.top_20_pct_groups == 1 else "", p.top_groups_share)))

    # Only name a best and worst segment when they are meaningfully apart,
    # and only for what makes them so: a score of 50 is the average.
    segs = report.segments
    if segs and segs[0].health_score - segs[-1].health_score >= 10:
        said = []
        if segs[0].strengths:
            said.append("Healthiest segment: '{}' (score={:.0f}/100).".format(
                segs[0].segment_name, segs[0].health_score))
        if segs[-1].weaknesses:
            said.append("Needs most attention: '{}' (score={:.0f}/100).".format(
                segs[-1].segment_name, segs[-1].health_score))
        if said:
            found.append(("segment", " ".join(said)))

    for c in [c for c in report.cohorts if c.matters][:2]:
        # Highest and lowest, not best and worst: for cost or delay the
        # highest group is the weaker one. Between product groups the gap
        # is mostly what is sold.
        high, low = fmt_pair(c.cohorts[0]["mean"], c.cohorts[-1]["mean"])
        tpl = ("Average '{}' is highest in '{}' ({}) and lowest in '{}' ({}) across '{}'; "
               "between product groups this mostly reflects what is sold."
               if _is_product_mix(c.cohort_col, c.metric_col) else
               "Average '{}' is highest in '{}' ({}) and lowest in '{}' ({}) across '{}', a "
               "gap larger than chance.")
        found.append(("cohort", tpl.format(
            c.metric_col, c.best_cohort, high, c.worst_cohort, low, c.cohort_col)))

    report.key_insight_kinds = [kind for kind, _ in found]
    insights = [text for _, text in found]
    return insights, insights[0] if insights else ""


# ══════════════════════════════════════════════════════════
#  MAIN ENTRY POINT
# ══════════════════════════════════════════════════════════

def run_bi(df: pd.DataFrame) -> BIReport:
    """
    Full BI pipeline, on every row.
    Auto-selects best columns for each analysis.

    It looked at 50,000 rows picked at random from a longer table and gave
    the number of records in each group, and their totals, as the table's.
    """
    from app.engines.chart_exporter import _group_column, _measures
    from app.engines.domains.base import group_columns, labels_as_text
    from app.engines.domains.kinds import apart
    df = labels_as_text(apart(df)[0])
    # The measures a reader asks about first, as the charts rank them: money,
    # then those with a good or a bad direction. The first columns of the
    # file were taken, and an HR file was described by age and daily rate.
    measures = _measures(df)
    groupings = group_columns(df)
    n_groups = {c: df[c].nunique() for c in groupings}

    def best_grouping(at_least: int) -> Optional[str]:
        fit = [c for c in groupings if n_groups[c] >= at_least]
        return _group_column(df, exclude=set(df.columns) - set(fit)) or next(iter(fit), None)

    report = BIReport()

    # 1. Benchmarks
    for col in measures[:6]:
        try:
            report.benchmarks.append(analyze_benchmark(df, col))
        except Exception:
            logger.warning("run_bi: suppressed exception", exc_info=True)

    # 2. Root cause: "what separates low satisfaction" is a question; "the
    #    bottom quarter of age" rarely is, so a measure without a known good
    #    direction is asked about only when there is no other.
    #    Nor is it a question of a sheet of totals: its lowest months are
    #    the first ones of a line that rises, and so are every other measure's.
    targets = [c for c in measures if metric_direction(c, df[c])] or measures
    for col in targets[:2] if summary_of(df) is None else []:
        try:
            report.root_causes.append(analyze_root_cause(df, col, threshold_pct=25))
        except Exception:
            logger.warning("run_bi: suppressed exception", exc_info=True)

    # 3. Measures across groups
    try:
        report.cohorts = _strongest_comparisons(df, measures, groupings)
    except Exception:
        logger.warning("run_bi: suppressed exception", exc_info=True)

    # 4. Pareto. Shares of a total exist only for what can be added up and is
    #    never negative, and need enough groups for "the top 20%" to be one
    #    or more of them.
    group = best_grouping(at_least=5)
    addable = [c for c in measures if _adds_up(df, c) and not (df[c] < 0).any()]
    for col in addable[:2] if group else []:
        try:
            report.pareto.append(analyze_pareto(df, group, col, "sum"))
        except Exception:
            logger.warning("run_bi: suppressed exception", exc_info=True)

    # 5. Segment health. Of a sheet of totals a small line is not an ailing
    #    one: a shop "needs most attention" for selling less than the largest.
    group = best_grouping(at_least=2)
    if group and summary_of(df) is None:
        try:
            report.segments = analyze_segment_health(df, group, measures)
        except Exception:
            logger.warning("run_bi: suppressed exception", exc_info=True)

    # 6. Key insights + brief
    report.key_insights, report.executive_brief = _generate_key_insights(report)

    return report

