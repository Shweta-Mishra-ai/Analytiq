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
from app.services.stat_guards import apply_fdr, chi2_association

logger = logging.getLogger(__name__)


from app.services.stat_guards import p_eq  # noqa: E402

# ══════════════════════════════════════════════════════════
#  DATA CLASSES
# ══════════════════════════════════════════════════════════

from app.services.dtypes import text_columns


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
    cohorts:         List[Dict]   # [{name, n, mean, median, rank, vs_avg_pct}]
    best_cohort:     str
    worst_cohort:    str
    gap:             float        # best - worst mean
    gap_pct:         float        # gap as % of worst
    is_significant:  bool
    p_value:         float
    test_used:       str
    interpretation:  str
    recommendations: List[str]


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
    metrics:         Dict[str, Dict]  # {metric: {mean, vs_avg, rank, status}}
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
    median = float(s.median())
    std    = float(s.std())
    cv     = std / abs(mean) if mean != 0 else 0

    p25  = float(s.quantile(0.25))
    p75  = float(s.quantile(0.75))
    p90  = float(s.quantile(0.90))
    p10  = float(s.quantile(0.10))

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
        column=col, mean=round(mean, 4), median=round(median, 4),
        p25=round(p25, 4), p75=round(p75, 4), p90=round(p90, 4),
        top_10_pct=round(p90, 4), bottom_10_pct=round(p10, 4),
        above_avg_pct=round(above_avg_pct, 2),
        cv=round(cv, 4), benchmark_label=label,
        interpretation=interp,
    )


# ══════════════════════════════════════════════════════════
#  ROOT CAUSE ANALYSIS
# ══════════════════════════════════════════════════════════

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
    from app.engines.benchmarking import metric_direction
    direction = metric_direction(target_col, df[target_col])
    s         = df[target_col].dropna()
    if direction < 0:
        threshold = float(s.quantile(1 - threshold_pct / 100))
        low_mask  = df[target_col] >= threshold
        high_mask = df[target_col] < threshold
        group = "the highest {:.0f}% of '{}'".format(threshold_pct, target_col)
        short = "that group"
    else:
        threshold = float(s.quantile(threshold_pct / 100))
        low_mask  = df[target_col] <= threshold
        high_mask = df[target_col] > threshold
        group = "the lowest {:.0f}% of '{}'".format(threshold_pct, target_col)
        short = "that group"

    n_low     = int(low_mask.sum())
    low_pct   = round(n_low / max(len(df), 1) * 100, 1)

    low_df    = df[low_mask]
    high_df   = df[high_mask]

    drivers = []

    # Numeric features — compare means
    from app.engines.domains.base import is_id_column
    from app.engines.story_engine import _is_accounting_pair, _is_tautological_pair
    # A column the target is computed from is not a cause of it: "low
    # revenue lines have a lower quantity" is the definition of revenue,
    # and "low sales lines have less profit" is the definition of profit.
    num_cols = [c for c in df.select_dtypes(include="number").columns
                if c != target_col and not is_id_column(c, df[c])
                and not _is_tautological_pair(str(c), str(target_col))
                and not _is_accounting_pair(str(c), str(target_col))]
    for col in num_cols[:15]:
        try:
            low_vals  = low_df[col].dropna()
            high_vals = high_df[col].dropna()
            if len(low_vals) < 5 or len(high_vals) < 5:
                continue

            low_mean  = float(low_vals.mean())
            high_mean = float(high_vals.mean())
            diff      = high_mean - low_mean
            # Measured against the rest, the reference group: "low performers
            # have X% more absences than everyone else".
            diff_pct  = abs(diff) / abs(high_mean) * 100 if high_mean != 0 else 0

            # Statistical significance
            try:
                _, p = scipy_stats.mannwhitneyu(
                    low_vals, high_vals, alternative="two-sided")
            except Exception:
                p = 1.0

            if p < 0.05 and diff_pct > 5:
                direction = "higher" if diff > 0 else "lower"
                impact    = min(diff_pct / 100, 1.0)   # normalize to 0-1

                # The old conditional printed "lower" whenever low performers
                # had MORE of something: "56.3% lower absences (17.30 vs 7.56)".
                low_vs_rest = "higher" if low_mean > high_mean else "lower"
                from app.engines.chart_exporter import fmt as _fmt
                detail = (
                    "'{}' averages {} there against {} for the rest, {:.0f}% {} "
                    "(p{})".format(col, _fmt(low_mean), _fmt(high_mean), diff_pct,
                                    low_vs_rest, p_eq(p))
                )
                drivers.append({
                    "factor":    col,
                    "impact":    round(impact, 4),
                    "direction": "negative" if diff > 0 else "positive",
                    "low_mean":  round(low_mean, 4),
                    "high_mean": round(high_mean, 4),
                    "diff_pct":  round(diff_pct, 1),
                    "p_value":   round(p, 4),
                    "detail":    detail,
                    "dtype":     "numeric",
                })
        except Exception:
            logger.warning("analyze_root_cause: suppressed exception", exc_info=True)
            continue

    # Categorical features — compare distributions
    cat_cols = [c for c in text_columns(df)
                if 2 <= df[c].nunique() <= 20]
    for col in cat_cols[:8]:
        try:
            # Chi-square with its assumptions verified. The raw
            # chi2_contingency p-value used to be taken at face value, so a
            # sparse crosstab (an expected cell count below 5) could yield a
            # confident "significant driver" that no reviewer would accept.
            # chi2_association returns None when the table can't support the
            # test, and also gives Cramér's V so strength is judged, not just
            # significance.
            ct = pd.crosstab(df[col], low_mask)
            if ct.shape[1] < 2:
                continue
            assoc = chi2_association(ct)
            if assoc is None:
                continue
            p = assoc["p"]
            if p >= 0.05 or assoc["cramers_v"] < 0.1:
                continue

            # Find which category is most common in low performers
            low_vc  = low_df[col].value_counts(normalize=True)
            high_vc = high_df[col].value_counts(normalize=True)

            if len(low_vc) == 0:
                continue

            worst_cat = low_vc.index[0]
            low_pct_cat  = round(low_vc.iloc[0] * 100, 1)
            high_pct_cat = round(high_vc.get(worst_cat, 0) * 100, 1)
            diff_pct = abs(low_pct_cat - high_pct_cat)

            detail = (
                "In " + short + ", '{}' = '{}' in {:.0f}% of cases "
                "vs {:.0f}% in the rest "
                "(chi-square p{}, Cramér's V={:.2f} — {} association, "
                "n={:,})".format(
                    col, worst_cat, low_pct_cat, high_pct_cat, p_eq(p),
                    assoc["cramers_v"], assoc["effect_label"], assoc["n"])
            )
            drivers.append({
                "factor":      col,
                "impact":      round(min(diff_pct / 100, 1.0), 4),
                "direction":   "categorical",
                "key_category": str(worst_cat),
                "low_pct":     low_pct_cat,
                "high_pct":    high_pct_cat,
                "p_value":     round(p, 4),
                "cramers_v":   assoc["cramers_v"],
                "effect_label": assoc["effect_label"],
                "n":           assoc["n"],
                "detail":      detail,
                "dtype":       "categorical",
            })
        except Exception:
            logger.warning("analyze_root_cause: suppressed exception", exc_info=True)
            continue

    # Multiple-comparison correction across the whole driver scan.
    # This function tests up to 15 numeric plus 8 categorical columns, each
    # at α=0.05. Across ~20 independent columns roughly one "significant
    # driver" is expected from chance alone — and it would have been
    # reported as the headline root cause. Benjamini-Hochberg controls the
    # false-discovery rate over the family; drivers are kept only if they
    # survive it.
    if drivers:
        drivers = apply_fdr(drivers, p_key="p_value", q_key="q_value")
        survivors = [d for d in drivers if d["q_value"] < 0.05]
        if survivors:
            drivers = survivors
        else:
            # Nothing survived correction: report none rather than present a
            # finding that is indistinguishable from noise.
            logger.info("root cause: %d candidate driver(s) failed FDR "
                        "correction — reporting none", len(drivers))
            drivers = []

    # Sort by impact
    drivers.sort(key=lambda x: x["impact"], reverse=True)
    top_driver = drivers[0]["factor"] if drivers else "No significant driver found"

    # Interpretation
    if not drivers:
        interp = (
            "None of the other columns is clearly different for {} — every gap "
            "found is within what chance produces.".format(group)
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
        recs = []
        for d in drivers[:3]:
            if d["dtype"] == "numeric":
                from app.engines.chart_exporter import fmt as _fmt
                recs.append(
                    "Look at '{}' ({} in {} against {} for the rest) and check "
                    "whether it changes '{}' or only moves with it before acting on "
                    "it.".format(d["factor"], _fmt(d["low_mean"]), short,
                                 _fmt(d["high_mean"]), target_col)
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
        low_pct=low_pct,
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

    paired = df[[driver_col, target_col]].dropna()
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

    driver_mean  = float(paired[driver_col].mean())
    target_mean  = float(paired[target_col].mean())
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
        "{:.0f}% of the variance in {} (R\u00b2={:.2f}, p{}).".format(
            driver_col, direction, abs(change_pct), driver_mean,
            driver_mean + driver_delta, target_col, target_mean,
            projected_target, projected_change_pct,
            r_squared * 100, target_col, r_squared, p_eq(p_value))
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
) -> CohortResult:
    """
    Compare metric across cohorts (segments).
    Statistical test + ranking + gap analysis.
    """
    # Filter to useful groups
    vc      = df[cohort_col].value_counts()
    valid   = vc[vc >= 5].index.tolist()
    df_filt = df[df[cohort_col].isin(valid)]

    if len(valid) < 2:
        return CohortResult(
            cohort_col=cohort_col, metric_col=metric_col,
            cohorts=[], best_cohort="N/A", worst_cohort="N/A",
            gap=0, gap_pct=0, is_significant=False,
            p_value=1.0, test_used="N/A",
            interpretation="Need at least 2 cohorts with 5+ records each.",
            recommendations=[],
        )

    # Group stats
    grp   = df_filt.groupby(cohort_col)[metric_col]
    means = grp.mean()
    medians = grp.median()
    stds  = grp.std()
    ns    = grp.count()
    overall_mean = float(df_filt[metric_col].mean())

    cohorts = []
    for i, name in enumerate(means.sort_values(ascending=False).index):
        m   = float(means[name])
        vs  = ((m - overall_mean) / abs(overall_mean) * 100
               if overall_mean != 0 else 0)
        cohorts.append({
            "name":       str(name),
            "n":          int(ns[name]),
            "mean":       round(m, 4),
            "median":     round(float(medians[name]), 4),
            "std":        round(float(stds.get(name, 0)), 4),
            "rank":       i + 1,
            "vs_avg_pct": round(vs, 2),
            "status":     "above" if vs > 5 else "below" if vs < -5 else "avg",
        })

    best_cohort  = cohorts[0]["name"]
    worst_cohort = cohorts[-1]["name"]
    gap          = cohorts[0]["mean"] - cohorts[-1]["mean"]
    gap_pct      = (gap / abs(cohorts[-1]["mean"]) * 100
                    if cohorts[-1]["mean"] != 0 else 0)

    # Statistical test
    groups    = [df_filt[df_filt[cohort_col] == g][metric_col].dropna().values
                 for g in valid]
    try:
        # Normality check on largest group
        largest = max(groups, key=len)
        _, p_norm = scipy_stats.shapiro(
            largest[:min(len(largest), 5000)])
        is_normal = p_norm > 0.05

        if is_normal and len(groups) == 2:
            # Welch's: the groups' variances are not assumed equal, as the
            # report's method appendix states.
            stat, p_val  = scipy_stats.ttest_ind(*groups, equal_var=False)
            test_used    = "Welch's t-test"
        elif is_normal:
            stat, p_val  = scipy_stats.f_oneway(*groups)
            test_used    = "One-Way ANOVA"
        else:
            stat, p_val  = scipy_stats.kruskal(*groups)
            test_used    = "Kruskal-Wallis"
    except Exception:
        p_val, test_used = 1.0, "N/A"

    is_sig = p_val < 0.05
    result = CohortResult(
        cohort_col=cohort_col, metric_col=metric_col,
        cohorts=cohorts[:15],
        best_cohort=best_cohort, worst_cohort=worst_cohort,
        gap=round(gap, 4), gap_pct=round(gap_pct, 2),
        is_significant=is_sig, p_value=round(float(p_val), 6),
        test_used=test_used, interpretation="",
        recommendations=[],
    )
    _describe_cohort(result, len(valid))
    return result


def _describe_cohort(r: CohortResult, n_groups: int, adjusted: bool = False) -> None:
    """Write the cohort's sentence and advice from its (possibly adjusted)
    significance, so the words and the p they quote always agree.

    Highest and lowest, not best and worst: for cost or absence the highest
    group is the worse one, and with no real difference neither is either."""
    from app.engines.chart_exporter import fmt
    if not r.cohorts:
        return
    hi, lo = r.cohorts[0], r.cohorts[-1]
    p_txt = p_eq(r.p_value)
    # Past double, a gap reads as a multiple: "15.8 times as high", not
    # "a 1484% gap".
    times = (hi["mean"] / lo["mean"]
             if r.gap_pct >= 100 and lo["mean"] > 0 and hi["mean"] > 0 else None)
    if r.is_significant and times is not None:
        tpl = ("Average '{}' is highest in '{}' ({}) and lowest in '{}' ({}) — {:.1f} "
               "times as high, across {} groups; larger than chance (adjusted p{})."
               if adjusted else
               "Average '{}' is highest in '{}' ({}) and lowest in '{}' ({}) — {:.1f} "
               "times as high, across {} groups; larger than chance (p{}).")
        r.interpretation = tpl.format(
            r.metric_col, r.best_cohort, fmt(hi["mean"]), r.worst_cohort,
            fmt(lo["mean"]), times, n_groups, p_txt)
        r.recommendations = [
            "Compare '{}' with '{}' on what else differs between them before deciding "
            "which end is the one to copy.".format(r.best_cohort, r.worst_cohort)]
    elif r.is_significant:
        tpl = ("Average '{}' is highest in '{}' ({}) and lowest in '{}' ({}) — a {:.0f}% "
               "gap across {} groups that is larger than chance (adjusted p{})."
               if adjusted else
               "Average '{}' is highest in '{}' ({}) and lowest in '{}' ({}) — a {:.0f}% "
               "gap across {} groups that is larger than chance (p{}).")
        r.interpretation = tpl.format(
            r.metric_col, r.best_cohort, fmt(hi["mean"]), r.worst_cohort,
            fmt(lo["mean"]), r.gap_pct, n_groups, p_txt)
        r.recommendations = [
            "Compare '{}' with '{}' on what else differs between them before deciding "
            "which end is the one to copy.".format(r.best_cohort, r.worst_cohort)]
    else:
        tpl = ("Average '{}' ranges from {} in '{}' to {} in '{}' across {} groups, a "
               "{:.0f}% gap that chance alone could produce (adjusted p{})."
               if adjusted else
               "Average '{}' ranges from {} in '{}' to {} in '{}' across {} groups, a "
               "{:.0f}% gap that chance alone could produce (p{}).")
        r.interpretation = tpl.format(
            r.metric_col, fmt(lo["mean"]), r.worst_cohort,
            fmt(hi["mean"]), r.best_cohort, n_groups, r.gap_pct, p_txt)
        r.recommendations = [
            "This data cannot tell the '{}' groups apart on '{}' — not the same as "
            "showing they are alike, but no ranking of them should be relied "
            "on.".format(r.cohort_col, r.metric_col)]


# ══════════════════════════════════════════════════════════
#  PARETO ANALYSIS
# ══════════════════════════════════════════════════════════

def analyze_pareto(
    df: pd.DataFrame,
    group_col: str,
    value_col: str,
    agg_fn: str = "sum",
) -> ParetoResult:
    """80/20 Pareto analysis."""
    fn  = np.sum if agg_fn == "sum" else np.mean
    agg = (df.groupby(group_col)[value_col]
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
            "cumulative_pct": round(float(cum_pct[name]), 2),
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

def analyze_segment_health(
    df: pd.DataFrame,
    segment_col: str,
    metric_cols: List[str],
) -> List[SegmentHealth]:
    """
    Score each segment across multiple metrics.
    Identifies strengths, weaknesses, opportunities.
    """
    segments = df[segment_col].dropna().unique()
    valid    = [s for s in segments if (df[segment_col] == s).sum() >= 5]

    if len(valid) < 2 or not metric_cols:
        return []

    # Overall means for comparison
    overall = {col: float(df[col].mean()) for col in metric_cols
               if col in df.columns and pd.api.types.is_numeric_dtype(df[col])}
    if not overall:
        return []

    results = []
    for seg in valid[:10]:
        seg_df  = df[df[segment_col] == seg]
        metrics = {}
        scores  = []

        for col in metric_cols:
            if col not in df.columns:
                continue
            if not pd.api.types.is_numeric_dtype(df[col]):
                continue
            # "Healthy" needs a direction: above-average absences or costs
            # used to raise a segment's health score.
            direction = metric_direction(col, df[col])
            if direction == 0:
                continue
            seg_mean = float(seg_df[col].mean())
            avg      = overall.get(col, seg_mean)
            vs_avg   = ((seg_mean - avg) / abs(avg) * 100
                        if avg != 0 else 0)

            # Rank among all segments
            seg_means = df.groupby(segment_col)[col].mean().sort_values(ascending=False)
            rank = int((seg_means.index.tolist().index(seg) + 1)
                       if seg in seg_means.index else len(seg_means))
            n_seg = len(seg_means)

            status = ("top" if rank <= max(1, n_seg // 3)
                      else "bottom" if rank > n_seg - max(1, n_seg // 3)
                      else "mid")

            better = vs_avg * direction      # >0: better than average
            score_val = 50 + better * 0.5
            score_val = max(0, min(100, score_val))
            scores.append(score_val)

            if direction < 0:      # rank 1 = best = lowest
                rank = n_seg + 1 - rank
                status = ("top" if rank <= max(1, n_seg // 3)
                          else "bottom" if rank > n_seg - max(1, n_seg // 3)
                          else "mid")
            metrics[col] = {
                "mean":    round(seg_mean, 4),
                "vs_avg":  round(vs_avg, 2),
                "better_vs_avg": round(better, 2),
                "rank":    rank,
                "n_total": n_seg,
                "status":  status,
            }

        if not scores:
            continue
        health_score = round(float(np.mean(scores)), 1)
        strengths    = [col for col, m in metrics.items()
                        if m["better_vs_avg"] > 10]
        weaknesses   = [col for col, m in metrics.items()
                        if m["better_vs_avg"] < -10]

        # Opportunity
        if weaknesses:
            worst_col = min(metrics.items(),
                            key=lambda x: x[1]["better_vs_avg"])[0]
            opp = ("'{}' is {:.2f} here against a dataset average of {:.2f} "
                   "({:.1f}% worse).".format(
                       worst_col,
                       metrics[worst_col]["mean"],
                       overall.get(worst_col, 0),
                       abs(metrics[worst_col]["vs_avg"])))
        elif strengths:
            best_col = max(metrics.items(),
                           key=lambda x: x[1]["better_vs_avg"])[0]
            opp = ("Already leading in '{}' — "
                   "see whether what works there carries to the others.".format(best_col))
        else:
            opp = "Close to the overall average on every measure."

        results.append(SegmentHealth(
            segment_name=str(seg),
            segment_col=segment_col,
            n=int(len(seg_df)),
            metrics=metrics,
            health_score=health_score,
            strengths=strengths,
            weaknesses=weaknesses,
            opportunity=opp,
        ))

    if len(results) < 2:
        return []
    return sorted(results, key=lambda x: x.health_score, reverse=True)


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


def _generate_key_insights(
    report: BIReport, df: pd.DataFrame
) -> Tuple[List[str], str]:
    insights = []
    kinds: List[str] = []

    # Pareto insights
    for p in report.pareto:
        if p.pareto_holds:
            insights.append(
                "'{}' is concentrated: {} hold{} {:.0f}% of the total.".format(
                    p.value_col, _top_groups_phrase(p),
                    "s" if p.top_20_pct_groups == 1 else "", p.top_groups_share)
            )
        else:
            insights.append(
                "'{}' is spread across '{}' groups: {} hold{} {:.0f}% of it.".format(
                    p.value_col, p.group_col, _top_groups_phrase(p),
                    "s" if p.top_20_pct_groups == 1 else "", p.top_groups_share)
            )
        kinds.append("pareto")

    # Root cause insights: both figures and the direction. "(272% from
    # the rest)" gave neither which side was higher nor of what, and a
    # categorical driver's gap is in points, not per cent.
    from app.engines.chart_exporter import fmt_pair
    for rc in report.root_causes:
        if not rc.drivers:
            continue
        top = rc.drivers[0]
        if top.get("dtype") == "numeric":
            low, rest = top["low_mean"], top["high_mean"]
            if low > 0 and rest > 0 and low / rest >= 2:
                rel = "{:.1f} times as high".format(low / rest)
            else:
                rel = "{:.0f}% {}".format(top["diff_pct"], "higher" if low > rest else "lower")
            shown_low, shown_rest = fmt_pair(low, rest)
            insights.append(
                "For {}, '{}' differs most: it averages {} there against {} for the rest "
                "({}).".format(rc.group_label, top["factor"], shown_low, shown_rest, rel))
        else:
            insights.append(
                "For {}, '{}' differs most: '{}' makes up {:.0f}% of that group against "
                "{:.0f}% of the rest.".format(rc.group_label, top["factor"],
                                              top.get("key_category", ""),
                                              top.get("low_pct", 0), top.get("high_pct", 0)))
        kinds.append("root_cause")

    # Cohort insights
    sig_cohorts = [c for c in report.cohorts if c.is_significant]
    from app.engines.domains.general import _is_product_mix
    for c in sig_cohorts[:2]:
        # Highest and lowest, not best and worst: for cost or delay the
        # highest group is the weaker one. Between product groups the gap
        # is mostly price mix.
        lo_m = c.cohorts[-1]["mean"] if c.cohorts else 0
        hi_m = c.cohorts[0]["mean"] if c.cohorts else 0
        apart = ("{:.1f} times as high".format(hi_m / lo_m)
                 if c.gap_pct >= 100 and lo_m > 0 and hi_m > 0
                 else "{:.0f}% apart".format(c.gap_pct))
        if _is_product_mix(c.cohort_col):
            insights.append(
                "Average '{}' is highest in '{}' and lowest in '{}' ({}) "
                "across '{}'; between product groups this mostly reflects what each "
                "sells for.".format(c.metric_col, c.best_cohort, c.worst_cohort,
                                    apart, c.cohort_col))
        else:
            insights.append(
                "Average '{}' is highest in '{}' and lowest in '{}' ({}) "
                "across '{}', a gap larger than chance.".format(
                    c.metric_col, c.best_cohort, c.worst_cohort, apart, c.cohort_col))
        kinds.append("cohort")

    # Segment health insights
    # Only name a best and worst segment when they are meaningfully apart:
    # a 4-point spread on a 0-100 score is noise, not "needs attention".
    if report.segments and (report.segments[0].health_score
                            - report.segments[-1].health_score) >= 10:
        best = report.segments[0]
        worst = report.segments[-1]
        insights.append(
            "Healthiest segment: '{}' (score={:.0f}/100). "
            "Needs most attention: '{}' (score={:.0f}/100).".format(
                best.segment_name, best.health_score,
                worst.segment_name, worst.health_score)
        )
        kinds.append("segment")

    report.key_insight_kinds = kinds
    # Executive brief
    brief = ""
    if insights:
        brief += insights[0] + " "
    # Counts of analyses run ("Root cause analysis run on 2 metric(s)") are
    # a log line, not something a reader learns from.

    return insights, brief


# ══════════════════════════════════════════════════════════
#  MAIN ENTRY POINT
# ══════════════════════════════════════════════════════════

def run_bi(df: pd.DataFrame, max_rows: int = 50_000) -> BIReport:
    """
    Full BI pipeline.
    Auto-selects best columns for each analysis.
    """
    if len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=42).reset_index(drop=True)

    # Measures only. employee_id was the first numeric column of an HR
    # file, so the page led with "Root cause of low 'employee_id'".
    from app.engines.domains.base import is_id_column
    num_cols = [c for c in df.select_dtypes(include="number").columns
                if not pd.api.types.is_bool_dtype(df[c]) and not is_id_column(c, df[c])]
    cat_cols = [c for c in text_columns(df)
                if 2 <= df[c].nunique() <= 25 and not is_id_column(c, df[c])]

    report = BIReport()

    # 1. Benchmarks — top 4 numeric cols
    for col in num_cols[:4]:
        try:
            report.benchmarks.append(analyze_benchmark(df, col))
        except Exception:
            logger.warning("run_bi: suppressed exception", exc_info=True)
            continue

    # 2. Root cause — metrics with a known good direction first: "what
    #    separates low satisfaction" is a question; "the bottom quarter of
    #    age" rarely is.
    targets = sorted(num_cols, key=lambda c: metric_direction(c, df[c]) == 0)
    for col in targets[:2]:
        try:
            report.root_causes.append(
                analyze_root_cause(df, col, threshold_pct=25))
        except Exception:
            logger.warning("run_bi: suppressed exception", exc_info=True)
            continue

    # 3. Cohort analysis — top cat × top numeric
    for cat in cat_cols[:2]:
        for num in num_cols[:2]:
            try:
                report.cohorts.append(analyze_cohort(df, cat, num))
            except Exception:
                logger.warning("run_bi: suppressed exception", exc_info=True)
                continue
    # Up to four comparisons are a family: each was judged at p<0.05 on its
    # own, so on random data one in five reports had a "larger than chance"
    # gap. Re-decided on Benjamini-Hochberg adjusted p.
    tested = [c for c in report.cohorts if c.test_used != "N/A" and c.cohorts]
    if len(tested) > 1:
        from app.services.stat_guards import bh_adjust
        for c, q in zip(tested, bh_adjust([c.p_value for c in tested])):
            c.p_value = round(float(q), 6)
            c.is_significant = bool(q < 0.05)
            _describe_cohort(c, len(c.cohorts), adjusted=True)

    # 4. Pareto — top cat × top numeric
    # Shares of a total only exist for additive, non-negative measures and
    # need enough groups for "the top 20%" to be more than one or two. A sum
    # of averages (rates, scores) is not a total, so those are skipped
    # rather than reported as "shares".
    for cat in cat_cols[:1]:
        if df[cat].nunique() < 5:
            continue
        for num in num_cols[:2]:
            words = num.lower()
            if any(k in words for k in ("rate", "score", "rating", "pct", "percent", "ratio", "avg", "average")):
                continue
            if (df[num].dropna() < 0).any():
                continue
            try:
                report.pareto.append(analyze_pareto(df, cat, num, "sum"))
            except Exception:
                logger.warning("run_bi: suppressed exception", exc_info=True)
                continue

    # 5. Segment health
    if cat_cols and num_cols:
        try:
            report.segments = analyze_segment_health(
                df, cat_cols[0], num_cols[:4])
        except Exception:
            logger.warning("run_bi: suppressed exception", exc_info=True)

    # 6. Key insights + brief
    report.key_insights, report.executive_brief = _generate_key_insights(report, df)

    return report

