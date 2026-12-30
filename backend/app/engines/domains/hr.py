"""
core/engines/hr.py — HR & People Analytics domain engine.
Single responsibility: given a DataFrame, produce structured HR insights.
All metrics computed from the submitted dataset — no external benchmarks.
"""
from __future__ import annotations
import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from app.engines.domains.base import (Insight, AttritionAnalysis, build_insight,
                               col_stats, correlations, is_id_column, scale_bounds)
from app.services.columns import RATES, named, pick, words
from app.services.dtypes import is_categorical_like
from app.services.stat_guards import (
    MIN_STRENGTH, chi2_association, significant_findings, value_gap)

logger = logging.getLogger(__name__)

from app.services.stat_guards import HEADLINE_P, p_eq  # noqa: E402

_GONE = ("yes", "y", "1", "1.0", "true", "left", "resigned", "terminated", "attrited", "quit",
         "exited", "churned")
_LEFT = {"left", "resigned", "churned", "terminated", "termd", "quit", "leaver", "exited",
         "employee", "has", "is", "company", "the", "flag"}


def attrition_column(df: pd.DataFrame) -> Optional[str]:
    """The yes/no column saying who left. An attrition rate per team is a
    figure, not a record of people."""
    for c in df.columns:
        ws = set(words(c))
        if not (named(c, "attrition") or ws & (_LEFT - {"employee", "has", "is", "company",
                                                        "the", "flag"}) and ws <= _LEFT):
            continue
        values = df[c].dropna().astype(str).str.lower().str.strip()
        if values.nunique() <= 2:
            return c
    return None


def _find_left_mask(df: pd.DataFrame):
    """Boolean 'employee left' mask, or None if no attrition column exists."""
    attr_col = attrition_column(df)
    if attr_col is None:
        return None
    return df[attr_col].astype(str).str.lower().str.strip().isin(_GONE)


def satisfaction_column(df: pd.DataFrame) -> Optional[str]:
    """The satisfaction score: with the job first, where a survey also asks
    about the office and the colleagues."""
    return pick(df, "job satisfaction", "employee satisfaction", "overall satisfaction",
                "satisfaction", "engagement", "happiness", "morale", "sentiment", "wellbeing",
                "esat", "nps", kind="number", but=("customer", "client"))


def department_column(df: pd.DataFrame) -> Optional[str]:
    return pick(df, "department", "division", "business unit", kind="group")


def unit_column(df: pd.DataFrame) -> Optional[str]:
    """Departments, or teams or units where a file has none."""
    return department_column(df) or pick(df, "team", "function", "unit", kind="group")


_NOT_PAY = RATES + ("hike", "increase", "increment", "raise", "hour", "hourly", "daily", "day",
                    "frequency", "payment", "method", "cycle", "grade", "band", "level",
                    "household", "bonus", "stock")


def pay_column(df: pd.DataFrame) -> Optional[str]:
    """What the person earns a year, a month or a week, as a number."""
    return pick(df, "salary", "ctc", "compensation", "annual income", "monthly income",
                "pay", "wage", "income", kind="number", but=_NOT_PAY)


def _times_a_year(pay_col) -> int:
    return 12 if named(pay_col, "monthly", "month") else 52 if named(pay_col, "weekly") else 1


def _segment_attrition_evidence(df: pd.DataFrame, segment_mask, segment_label: str) -> str:
    """
    Compute THIS dataset's attrition rate inside a risk segment vs everyone
    else. Replaces invented multipliers ('2-3x more likely to leave') with a
    measured, defensible number — or honest silence when it can't be measured.
    """
    try:
        left = _find_left_mask(df)
        if left is None:
            return ""
        seg, rest = left[segment_mask], left[~segment_mask]
        if len(seg) < 10 or len(rest) < 10:
            return ""
        r_seg, r_rest = seg.mean() * 100, rest.mean() * 100
        if r_rest > 0 and r_seg > r_rest:
            return ("In this dataset, {} leave at {:.1f}% vs {:.1f}% for everyone else "
                    "({:.1f}× the rate).".format(segment_label, r_seg, r_rest, r_seg / r_rest))
        return ("In this dataset, {} leave at {:.1f}% vs {:.1f}% for everyone else."
                .format(segment_label, r_seg, r_rest))
    except Exception:
        logger.warning("segment attrition evidence failed", exc_info=True)
        return ""


def _segment_exit_rates(df: pd.DataFrame, segment_mask):
    """(segment rate %, everyone-else rate %, chi-square p) or None."""
    try:
        from app.services.stat_guards import chi2_association
        left = _find_left_mask(df)
        if left is None:
            return None
        mask = segment_mask.reindex(left.index, fill_value=False)
        seg, rest = left[mask], left[~mask]
        if len(seg) < 10 or len(rest) < 10:
            return None
        test = chi2_association(pd.crosstab(mask, left))
        return (float(seg.mean() * 100), float(rest.mean() * 100),
                float(test["p"]) if test else float("nan"))
    except Exception:
        logger.warning("segment exit rates failed", exc_info=True)
        return None


def _exit_sentence(label: str, exits) -> str:
    """'Those X leave at a% against b% for everyone else (p=…).'"""
    if not exits:
        return "This data has no record of who left, or too few people in the group."
    a, b, p = exits
    test = "" if p != p else " (p{})".format(p_eq(p))      # NaN: test not valid
    return "{} leave at {:.1f}% against {:.1f}% for everyone else{}.".format(label, a, b, test)


def group_exit_gap(groups: pd.Series, left_mask: pd.Series, min_n: int = 20):
    """Exit rate per group and whether the groups really differ.

    Returns None unless at least two groups have ``min_n`` people and the
    chi-square test can be run on them. Otherwise a dict with ``rates``
    (group -> exit %, highest first), ``sizes``, ``worst``, ``best`` and
    ``p`` and ``strength`` (Cramér's V). A gap between the highest and lowest
    group is a finding only when
    ``p`` is small: with four groups of ~120, ranges of 5–10 points turn up
    by chance alone, and reporting one as "the department with the highest
    attrition" was reporting noise.
    """
    try:
        g = groups.reindex(left_mask.index)
        keep = g.notna()
        g, left = g[keep].astype(str), left_mask[keep].astype(bool)
        sizes = g.value_counts()
        big = sizes[sizes >= min_n].index
        if len(big) < 2:
            return None
        g, left = g[g.isin(big)], left[g.isin(big)]
        test = chi2_association(pd.crosstab(g, left))
        if test is None:
            return None
        rates = (left.groupby(g).mean() * 100).sort_values(ascending=False)
        return {"rates": rates, "sizes": sizes[big], "p": float(test["p"]),
                "strength": test["cramers_v"],
                "worst": str(rates.index[0]), "best": str(rates.index[-1])}
    except Exception:
        logger.warning("group exit gap failed", exc_info=True)
        return None


def average_gap(groups: pd.Series, values: pd.Series, least: float, min_n: int = 20):
    """The average per group, lowest first, and whether one stands out: the
    groups differ by more than chance, and the ends by at least `least`.
    None unless two groups have ``min_n`` values."""
    d = pd.DataFrame({"g": groups, "v": pd.to_numeric(values, errors="coerce")}).dropna()
    parts = {str(k): v for k, v in d.groupby("g", observed=True)["v"] if len(v) >= min_n}
    if len(parts) < 2:
        return None
    try:
        p = float(scipy_stats.kruskal(*parts.values()).pvalue)
    except ValueError:                       # every value is the same
        p = 1.0
    means = pd.Series({k: v.mean() for k, v in parts.items()}).sort_values()
    return {"means": means, "low": (means.index[0], means.iloc[0]),
            "high": (means.index[-1], means.iloc[-1]), "p": p,
            "clear": p < HEADLINE_P and means.iloc[-1] - means.iloc[0] >= least}


def lowest_satisfaction(df: pd.DataFrame, by: Optional[str], sat_col: str,
                        lo: float, hi: float) -> tuple:
    """(" By 'Department', the lowest average is in …", what to do next). The
    card told the reader to break the scores down by department, with the
    departments in the same file, or with none in it."""
    ask = "Find out what lies behind the low scores from survey comments and exit interviews"
    where = average_gap(df[by], df[sat_col], .05 * (hi - lo)) if by else None
    if where is None:
        return "", ask + "."
    if where["clear"]:
        return (" By '{}', the lowest average is in '{}' ({:.2f}), the highest in '{}' ({:.2f}, "
                "p{}).".format(by, *where["low"], *where["high"], p_eq(where["p"])),
                ask + ", starting with '{}'.".format(where["low"][0]))
    return (" By '{}', the averages run from {:.2f} to {:.2f}, no clear difference (p{}).".format(
        by, where["low"][1], where["high"][1], p_eq(where["p"])), ask + ".")


def describe_rates(gap: dict) -> str:
    """'HR 23% (n=120) · Sales 19% (n=131)' — the figures behind a gap."""
    return " · ".join("{} {:.0f}% (n={:,})".format(k, v, int(gap["sizes"][k]))
                      for k, v in gap["rates"].items())


def low_satisfaction(df: pd.DataFrame, sat_col: str):
    """Who scores in the bottom band, the lowest 40% of the scale; the score
    it ends below; and the (lowest, highest) score of the scale."""
    lo, hi = scale_bounds(df[sat_col])
    below = lo + 0.4 * (hi - lo)
    return df[sat_col] < below, below, (lo, hi)


def low_satisfaction_now(df: pd.DataFrame, left_mask=None):
    """(current employees in the bottom band, their share of all current ones
    in %, the satisfaction column); (0, 0.0, None) without such a column.

    The band is the one the satisfaction card describes. This was the count
    below the lowest quarter's cut-off: on a 1 to 4 scale nobody, printed
    beside "664 employees in the bottom band", and on a fine scale about a
    quarter of any staff, whatever they had answered. It was called "flight
    risk" too, which only the exit rates can say."""
    sat_col = satisfaction_column(df)
    if sat_col is None:
        return 0, 0.0, None
    if left_mask is None:
        left_mask = _find_left_mask(df)
    here = ~left_mask if left_mask is not None else pd.Series(True, index=df.index)
    low = int((low_satisfaction(df, sat_col)[0] & here).sum())
    return low, round(low / max(int(here.sum()), 1) * 100, 1), sat_col


def _driver_test(values: pd.Series, left: pd.Series, col: str) -> list:
    """[(p, driver or None)]: whether the people who left differ from those
    who stayed in this column; [] where that cannot be tested."""
    if is_categorical_like(values):
        gap = group_exit_gap(values, left) if values.nunique() <= 20 else None
        if gap is None:
            return []
        if gap["strength"] < MIN_STRENGTH:
            return [(gap["p"], None)]
        high, low = float(gap["rates"].iloc[0]), float(gap["rates"].iloc[-1])
        return [(gap["p"], {
            "factor": col, "type": "categorical", "strength": gap["strength"],
            "worst_cat": gap["worst"], "worst_rate": high,
            "best_cat": gap["best"], "best_rate": low, "p_value": gap["p"],
            "rates": describe_rates(gap),
            "detail": "{:.0f}% of '{}' left against {:.0f}% of '{}'".format(
                high, gap["worst"], low, gap["best"])})]
    if not pd.api.types.is_numeric_dtype(values):
        return []
    from app.engines.chart_exporter import fmt_pair
    v, gone = values.to_numpy(dtype=float, na_value=np.nan), left.to_numpy()
    found = value_gap(v[gone], v[~gone])
    if found is None:
        return []
    p, gap = found
    return [(p, gap and {
        "factor": col, "type": "numeric", "strength": gap["strength"],
        "direction": "higher" if gap["here"] > gap["rest"] else "lower",
        "left_mean": gap["here"], "stay_mean": gap["rest"], "p_value": p,
        "detail": "averages {} for those who left against {} for those who stayed".format(
            *fmt_pair(gap["here"], gap["rest"]))})]


def _run_attrition(df: pd.DataFrame) -> Optional[AttritionAnalysis]:
    attr_col = attrition_column(df)
    if attr_col is None:
        return None

    left_mask = _find_left_mask(df)
    n_left  = int(left_mask.sum())
    n_total = len(df)
    if n_left == 0:
        return None

    rate = round(n_left / max(n_total,1) * 100, 1)
    severity = ("critical" if rate > 25 else "high" if rate > 18
                else "warning" if rate > 12 else "normal")

    # Drivers: every column, strongest first. The first twelve measures and
    # six categories were tested, and overtime, the strongest of all in a
    # common HR export, is its eighth category. Identifiers are not drivers:
    # an employee number differs between leavers and stayers whenever the
    # file is sorted by anything.
    tested = []
    for col in df.columns:
        if col == attr_col or is_id_column(col, df[col]):
            continue
        try:
            tested += _driver_test(df[col], left_mask, col)
        except Exception:
            logger.warning("attrition: '%s' could not be tested", col, exc_info=True)
    top_drivers = sorted(significant_findings(tested), key=lambda d: d["strength"],
                         reverse=True)

    # Segment breakdown
    dept_col = department_column(df)
    sal_col  = pick(df, "salary", "pay grade", "pay band", kind="group")

    dept_attrition = {}
    if dept_col:
        for d in df[dept_col].dropna().unique():
            m = df[dept_col]==d
            dept_attrition[str(d)] = round(left_mask[m].mean()*100,1)

    salary_attrition = {}
    if sal_col:
        for s in df[sal_col].dropna().unique():
            m = df[sal_col]==s
            salary_attrition[str(s)] = round(left_mask[m].mean()*100,1)

    n_low, low_pct, _sat_col = low_satisfaction_now(df, left_mask)
    # Gallup puts the cost of replacing an employee at one-half to two times
    # their annual salary. The figure is general, so the text says so.
    cost_str   = ("Gallup estimates replacing an employee at one-half to two times "
                  "their annual salary; applied to {:,} leavers with your own salary "
                  "figures, that gives the cost for this organisation".format(n_left))
    # With a numeric salary column the range is computed, not left to the
    # reader: the card showed this whole sentence where a figure belonged.
    cost_low = cost_high = None
    pay_col = pay_column(df)
    if pay_col and n_left:
        leaver_pay = pd.to_numeric(df.loc[left_mask, pay_col], errors="coerce").dropna()
        if len(leaver_pay) >= 5 and leaver_pay.median() > 0:
            med = float(leaver_pay.median())
            # A monthly salary was taken for a year's, and the cost came out
            # at a twelfth of what the estimate gives.
            year = med * _times_a_year(pay_col)
            cost_low, cost_high = 0.5 * year * n_left, 2.0 * year * n_left
            from app.engines.chart_exporter import fmt
            cost_str = ("At Gallup's estimate of one-half to two times annual salary, "
                        "replacing the {:,} leavers (median '{}' {}{}) costs about {} to {}"
                        .format(n_left, pay_col, fmt(med),
                                ", {} a year".format(fmt(year)) if year != med else "",
                                fmt(cost_low), fmt(cost_high)))

    dept_gap = group_exit_gap(df[dept_col], left_mask) if dept_col else None

    return AttritionAnalysis(
        rate=rate, n_left=n_left, n_total=n_total,
        severity=severity, top_drivers=top_drivers[:8],
        dept_attrition=dept_attrition,
        salary_attrition=salary_attrition,
        n_low_satisfaction=n_low, low_satisfaction_pct=low_pct,
        cost_estimate=cost_str,
        cost_low=cost_low, cost_high=cost_high,
        dept_p=dept_gap["p"] if dept_gap else None,
        satisfaction_col=_sat_col,
        interpretation="{:.1f}% attrition ({:,} employees).{}".format(
            rate, n_left,
            " The factor most associated with leaving is '{}'.".format(
                top_drivers[0]["factor"]) if top_drivers else
            " No factor in this data clearly separates leavers from stayers."),
    )


# ══════════════════════════════════════════════════════════
#  HR INSIGHTS
# ══════════════════════════════════════════════════════════

# SHRM Benchmarking: Human Capital Report, 2022 (US, all industries).
SHRM_VOLUNTARY = 23.0
SHRM_TOTAL = 30.0


def _lead_insight(lead: Dict):
    """The card for what goes most with leaving."""
    name, p = lead["factor"], "adjusted p" + p_eq(lead["q_value"])
    cause = ("Of every column in this file, '{}' is the one that goes most with leaving. "
             "That is an association; it does not show that it makes people leave.".format(name))
    if lead["type"] == "numeric":
        from app.engines.chart_exporter import fmt_pair
        left, stayed = fmt_pair(lead["left_mean"], lead["stay_mean"])
        return build_insight(
            title="Leavers average {} on '{}', against {} for those who stayed".format(
                left, name, stayed),
            problem="Those who left are {} on '{}' than those who stayed.".format(
                lead["direction"], name),
            cause=cause,
            evidence="Average {} against {}; {}.".format(left, stayed, p),
            action="Compare exit rates across the range of '{}' to see where leaving starts to "
                   "rise, and ask in exit interviews about it.".format(name),
            impact="", severity="warning", category="attrition")
    worst, best, high = lead["worst_cat"], lead["best_cat"], lead["worst_rate"]
    return build_insight(
        title="'{}': {:.0f}% of '{}' left, against {:.0f}% of '{}'".format(
            name, high, worst, lead["best_rate"], best),
        problem="Leaving is most common where '{}' is '{}'.".format(name, worst),
        cause=cause,
        evidence="Exit rate by '{}': {}; {}.".format(name, lead["rates"], p),
        action="Ask in exit interviews what '{}' = '{}' means for the work, and compare these "
               "people with the rest on role, pay and tenure before changing anything.".format(
                   name, worst),
        impact="", severity="critical" if high > 25 else "warning", category="attrition")


def _insights_hr(df: pd.DataFrame, stats: Dict,
                 corrs: List, attrition: Optional[AttritionAnalysis]) -> Dict:
    findings, risks, opps, actions = [], [], [], []
    insights = []

    sat_col = satisfaction_column(df)
    eval_col = pick(df, "performance rating", "performance score", "performance", "evaluation",
                    "appraisal", "review score", "rating", "score", kind="number",
                    where=lambda c: not named(c, "satisfaction", "engagement", "time", "hour",
                                              "credit", "number", "days", "last review"))
    # Hours a month, which is what the card compares with: a column of weekly
    # or yearly hours is not that.
    hrs_col = pick(df, "monthly hours", "hours", kind="number",
                   but=("week", "weekly", "year", "yearly", "annual", "day", "daily", "training",
                        "overtime", "absence", "extra"),
                   where=lambda c: named(c, "monthly", "month")
                   or 120 <= float(df[c].median()) <= 320)
    dept_col = unit_column(df)
    compared = set()                 # (grouping, measure) a card below tells of
    # How many projects a person has, not a project's budget.
    proj_col = pick(df, "project", kind="number", where=lambda c: set(words(c)) <= {
        "project", "projects", "number", "num", "no", "of", "count", "active", "assigned",
        "special", "current", "total"})

    # ── Attrition ──────────────────────────────────────────
    if attrition:
        rate = attrition.rate
        # Compared with SHRM's 2022 all-industry averages (23% voluntary, 30%
        # in all). A "10-15% planning band" was cited before, a range no
        # current SHRM figure supports.
        if rate > SHRM_TOTAL:
            insights.append(build_insight(
                title="Attrition at {:.1f}% — above SHRM's 2022 all-industry average".format(rate),
                problem="{:,} out of {:,} employees left — {:.1f}% rate".format(
                    attrition.n_left, attrition.n_total, rate),
                cause="That is {:.1f} points above the 30% average annual turnover SHRM "
                      "reported across US industries for 2022 (23% voluntary); rates "
                      "differ widely by sector.".format(rate - SHRM_TOTAL),
                evidence=("Leavers differ from stayers most on '{}' ({}).".format(
                              attrition.top_drivers[0]["factor"],
                              attrition.top_drivers[0]["detail"])
                          if attrition.top_drivers else
                          "No measured factor clearly separates leavers from stayers."),
                action="Interview leavers where possible to learn why they left, and "
                       "compare pay with the market for the roles with the most exits.",
                impact=attrition.cost_estimate + ".",
                severity="critical", category="attrition"
            ))
            risks.append("{:.1f}% attrition — {:,} employees left, above SHRM's 2022 "
                         "all-industry average of 30%.".format(rate, attrition.n_left))
        elif rate > SHRM_VOLUNTARY:
            findings.append("Attrition rate {:.1f}% is between SHRM's 2022 all-industry "
                            "averages for voluntary (23%) and total (30%) turnover.".format(rate))
        else:
            findings.append("Attrition rate {:.1f}% is below SHRM's 2022 all-industry average "
                            "voluntary turnover of 23% (US; rates differ widely by "
                            "sector).".format(rate))

        # Department and pay-band gaps. Each is reported only when the
        # chi-square test says the groups really differ: with a few groups
        # of ~100 people, a 5–10 point spread between the highest and lowest
        # turns up by chance, and was printed as "the department with the
        # highest attrition".
        left_mask = _find_left_mask(df)
        dept_c = department_column(df)
        dept_gap = (group_exit_gap(df[dept_c], left_mask)
                    if dept_c is not None and left_mask is not None else None)
        if dept_gap and dept_gap["p"] < HEADLINE_P:
            worst_d, best_d = dept_gap["worst"], dept_gap["best"]
            worst_r = float(dept_gap["rates"].iloc[0])
            best_r = float(dept_gap["rates"].iloc[-1])
            excess = round((worst_r - rate) / 100 * int(dept_gap["sizes"][worst_d]))
            insights.append(build_insight(
                title="'{}' loses {:.0f}% of its staff, against {:.0f}% in '{}'".format(
                    worst_d, worst_r, best_r, best_d),
                problem="Attrition in '{}' is {:.1f}%, against {:.1f}% company-wide.".format(
                    worst_d, worst_r, rate),
                # Naming management quality or workload as the cause
                # asserts something no column in this dataset measures.
                cause="The gap is established; its driver is not, because this "
                      "dataset holds no manager, workload or progression fields "
                      "to test it against.",
                evidence="Exit rate by department: {}. Chi-square p{}.".format(
                    describe_rates(dept_gap), p_eq(dept_gap["p"])),
                action="Compare '{}' with '{}' on tenure mix, pay and role to see what "
                       "differs; where the data cannot explain the gap, exit interviews "
                       "in '{}' are the next source.".format(worst_d, best_d, worst_d),
                impact="At the company rate, '{}' would have lost about {:,} fewer "
                       "people.".format(worst_d, excess) if excess > 0 else "",
                severity="critical" if worst_r > 25 else "warning",
                category="department"
            ))
            risks.append("'{}' attrition {:.0f}%, against {:.0f}% in '{}' (p{}).".format(
                worst_d, worst_r, best_r, best_d, p_eq(dept_gap["p"])))

        pay_c = pay_column(df) or pick(df, "salary", "pay grade", "pay band", "compensation",
                                       kind="group")
        bands = None
        if pay_c is not None and left_mask is not None:
            if pd.api.types.is_numeric_dtype(df[pay_c]) and df[pay_c].nunique() > 8:
                try:
                    bands = pd.qcut(df[pay_c], 4, labels=["Lowest 25%", "Lower-middle",
                                                          "Upper-middle", "Highest 25%"])
                except ValueError:
                    bands = None
            elif df[pay_c].nunique() <= 8:
                bands = df[pay_c]
        pay_gap = group_exit_gap(bands, left_mask) if bands is not None else None
        if pay_gap and pay_gap["p"] < HEADLINE_P:
            worst_b, best_b = pay_gap["worst"], pay_gap["best"]
            worst_r = float(pay_gap["rates"].iloc[0])
            best_r = float(pay_gap["rates"].iloc[-1])
            kept = round((worst_r - best_r) / 100 * int(pay_gap["sizes"][worst_b]))
            insights.append(build_insight(
                title="'{}' pay band: {:.0f}% attrition, against {:.0f}% in '{}'".format(
                    worst_b, worst_r, best_r, best_b),
                problem="Exit rates differ by pay band by more than chance explains.",
                cause="Pay band also tracks role and seniority, which this data may "
                      "not separate, so the link does not show that pay causes the exits.",
                evidence="Exit rate by pay band: {}. Chi-square p{}.".format(
                    describe_rates(pay_gap), p_eq(pay_gap["p"])),
                action="Compare pay in the '{}' band with the market rate for the same "
                       "roles, and check whether leavers from it cite pay.".format(worst_b),
                impact="At the '{}' rate, about {:,} fewer people would have left the "
                       "'{}' band.".format(best_b, kept, worst_b) if kept > 0 else "",
                severity="critical" if worst_r > 25 else "warning",
                category="pay"
            ))

        # The strongest factor of all. It stood in one bullet of the summary
        # and a table, above a section saying that no finding met the
        # threshold. Department, pay and satisfaction have cards of their own.
        lead = attrition.top_drivers[0] if attrition.top_drivers else None
        if lead and lead["factor"] not in (dept_c, pay_c, sat_col):
            insights.append(_lead_insight(lead))

    # ── Satisfaction ───────────────────────────────────────
    if sat_col and sat_col in stats:
        st     = stats[sat_col]
        mean_s = st.get("mean", 0)
        # Infer the THEORETICAL scale bounds, not the observed ones. If everyone
        # scores 4-5 on a 1-5 Likert, the floor is still 1 — using observed min
        # (4) would wrongly report genuine high satisfaction as ~57%.
        low_mask, low_thresh, (min_s, max_s) = low_satisfaction(df, sat_col)
        rng    = max_s - min_s
        # Scale-aware normalisation: express the mean as % of the scale RANGE,
        # so it reads correctly whether the data is a 0-1, 1-5, 1-10 or 0-100
        # scale. (A raw mean/max is wrong for scales that don't start at 0 —
        # e.g. a 1-5 Likert midpoint of 3.0 is 50% of range, not 60%.)
        pct = ((mean_s - min_s) / rng * 100) if rng > 0 else 0
        low_n      = int(low_mask.sum())
        low_pct    = round(low_n / len(df) * 100, 1) if len(df) else 0.0

        exits = _segment_exit_rates(df, low_mask)
        drives_exits = bool(exits and exits[0] > exits[1] and exits[2] < HEADLINE_P)
        if exits is None:
            exit_impact = ("This data has no record of who left, so the effect of low "
                           "satisfaction on exits cannot be measured here.")
        elif drives_exits:
            exit_impact = ("Employees in the bottom band leave at {:.1f}% against {:.1f}% "
                           "for everyone else (p{}) — the measured cost of low "
                           "satisfaction in this data.".format(
                               exits[0], exits[1], p_eq(exits[2])))
        elif exits[2] >= 0.05:
            exit_impact = ("Employees in the bottom band leave at about the same rate as "
                           "everyone else ({:.1f}% vs {:.1f}%), so low satisfaction is not "
                           "what separates leavers here.".format(exits[0], exits[1]))
        elif exits[2] < HEADLINE_P:
            exit_impact = ("Employees in the bottom band leave less often than everyone else "
                           "({:.1f}% vs {:.1f}%), so low satisfaction is not what separates "
                           "leavers here.".format(exits[0], exits[1]))
        else:                                   # 0.01 to 0.05, or too few to test
            exit_impact = ("Employees in the bottom band leave at {:.1f}% against {:.1f}% "
                           "for everyone else, a gap that could still be chance.".format(
                               exits[0], exits[1]))
        by_dept, ask = lowest_satisfaction(df, dept_col, sat_col, min_s, max_s)
        compared.add((dept_col, sat_col))
        if pct < 55:
            insights.append(build_insight(
                # What it costs comes first where the file shows it.
                title=("Of the least satisfied employees {:.0f}% left, against {:.0f}% of the "
                       "rest".format(exits[0], exits[1]) if drives_exits else
                       "Satisfaction averages {:.0f}% of scale — {:,} employees in the bottom "
                       "band".format(pct, low_n)),
                problem="The average score sits at {:.0f}% of the scale, and {:,} employees "
                        "({:.0f}%) are in its bottom band.".format(pct, low_n, low_pct),
                # The dataset records the score, not why it is low. Naming
                # culture, workload, recognition or pay as the cause would be
                # asserting something this data cannot show — the exact kind
                # of unfounded claim that gets a report dismissed.
                cause="This dataset records the score, not its drivers.",
                evidence="'{}': mean {:.2f} on a {:.0f}–{:.0f} scale; the bottom band is "
                         "below {:.2f}.".format(sat_col, mean_s, min_s, max_s,
                                                low_thresh) + by_dept,
                action=ask,
                impact=exit_impact,
                severity="critical" if (pct < 40 or drives_exits) else "warning",
                category="satisfaction"
            ))
            risks.append("{:,} employees ({:.0f}%) score in the bottom band of the "
                         "satisfaction scale.".format(low_n, low_pct))
        elif pct < 70:
            insights.append(build_insight(
                title="Satisfaction averages {:.0f}% of the scale".format(pct),
                problem="The average score sits at {:.0f}% of the scale; {:,} employees "
                        "({:.0f}%) are in its bottom band.".format(pct, low_n, low_pct),
                cause="This dataset records the score, not its drivers.",
                evidence="'{}': mean {:.2f} on a {:.0f}–{:.0f} scale; the bottom band is "
                         "below {:.2f}.".format(sat_col, mean_s, min_s, max_s,
                                                low_thresh) + by_dept,
                action=ask,
                impact=exit_impact,
                severity="warning" if drives_exits else "info", category="satisfaction"
            ))
        else:
            insights.append(build_insight(
                title="Satisfaction averages {:.0f}% of the scale".format(pct),
                problem="The average score sits at {:.0f}% of the scale.".format(pct),
                cause="",
                evidence="'{}': mean {:.2f} on a {:.0f}–{:.0f} scale; {:,} employees ({:.0f}%) "
                         "are in the bottom band.".format(sat_col, mean_s, min_s, max_s, low_n,
                                                          low_pct),
                action="Keep measuring it on the same scale so a fall shows early.",
                impact=exit_impact,
                severity="positive", category="satisfaction"
            ))

    # ── Overwork ───────────────────────────────────────────
    # Long hours are a fact; burnout and its causes are not in the data. The
    # card states the hours and, where the data records exits, whether the
    # long-hours group actually leaves more.
    if hrs_col and hrs_col in stats:
        st       = stats[hrs_col]
        mean_hrs = st.get("mean",0)
        long_mask = df[hrs_col] > 260
        high_n   = int(long_mask.sum())
        if mean_hrs > 220:
            exits = _segment_exit_rates(df, long_mask)
            leaves_more = bool(exits and exits[0] > exits[1] and exits[2] < HEADLINE_P)
            where = average_gap(df[dept_col], df[hrs_col], .05 * mean_hrs) if dept_col else None
            compared.add((dept_col, hrs_col))
            by_dept, look = "", ("Find out which roles work the long hours before deciding "
                                 "whether to rebalance work or hire.")
            if where and where["clear"]:
                by_dept = (" By '{}', the longest average is in '{}' ({:.0f} hours a month), the "
                           "shortest in '{}' ({:.0f}, p{}).".format(
                               dept_col, *where["high"], *where["low"], p_eq(where["p"])))
                look = ("Look at the workload in '{}' first, before deciding whether to "
                        "rebalance work or hire.".format(where["high"][0]))
            elif where:
                by_dept = (" By '{}', the averages run from {:.0f} to {:.0f} hours a month, no "
                           "clear difference (p{}).".format(dept_col, where["low"][1],
                                                            where["high"][1], p_eq(where["p"])))
            insights.append(build_insight(
                title="Employees average {:.0f} hours a month; {:,} work more than 260".format(
                    mean_hrs, high_n),
                problem="Average monthly hours are {:.0f}, against a typical full-time "
                        "160–200.".format(mean_hrs),
                cause="This dataset records the hours, not why they are worked.",
                evidence=(_exit_sentence("Those working more than 260 hours", exits)
                          + by_dept).strip(),
                action=look,
                impact=("The long-hours group's higher exit rate is the measured cost here."
                        if leaves_more else ""),
                severity="critical" if (mean_hrs >= 240 and leaves_more) else "warning",
                category="workload"
            ))
            risks.append("Average {:.0f} hours a month; {:,} employees work more than "
                         "260.".format(mean_hrs, high_n))

    # ── Projects ───────────────────────────────────────────
    if proj_col and proj_col in stats:
        st = stats[proj_col]
        if st.get("mean",0) > 5:
            exits = _segment_exit_rates(df, df[proj_col] >= 6)
            insights.append(build_insight(
                title="Employees carry {:.1f} projects on average".format(st["mean"]),
                problem="The average load is {:.1f} projects, ranging from {:.0f} to "
                        "{:.0f}.".format(st["mean"], st["min"], st["max"]),
                cause="This dataset records the count, not how demanding each project is.",
                evidence=_exit_sentence("Those with 6 or more projects", exits),
                action="Check how projects are assigned in the teams with the highest "
                       "loads.",
                impact="",
                severity="warning", category="workload"
            ))

    # ── Performance-Satisfaction link ──────────────────────
    if eval_col and sat_col:
        for corr in corrs:
            if (eval_col in [corr["col_a"],corr["col_b"]] and
                sat_col in [corr["col_a"],corr["col_b"]] and
                abs(corr["r"]) >= 0.3 and corr.get("significant")):
                _dir = "positively" if corr["r"] > 0 else "negatively"
                findings.append(
                    "Performance and satisfaction are {} associated (r={:.2f}) in "
                    "this dataset. Association is not causation — the direction of "
                    "effect can't be established from these fields alone; treat as a "
                    "relationship to investigate, not a lever proven to work.".format(
                        _dir, corr["r"]))

    # Department performance gap — only when the departments really differ.
    if dept_col and eval_col and eval_col in df.columns:
        # The groups named are the groups tested: the lowest and highest of all
        # departments could be one of three people the test left out.
        where = average_gap(df[dept_col], df[eval_col], 0)
        compared.add((dept_col, eval_col))
        if where and where["p"] < 0.05:
            (low, a), (high, b) = where["low"], where["high"]
            findings.append("'{}' scores {:.2f} on '{}' against {:.2f} in '{}' (Kruskal-Wallis "
                            "p{}).".format(low, a, eval_col, b, high, p_eq(where["p"])))

    # Actions follow from what this dataset holds and what was found in it.
    # The fixed list recommended a promotion profile and a manager breakdown
    # for files with no promotion or manager column, and "quarterly surveys,
    # tracked monthly" to everyone.
    if attrition is not None and attrition.rate > 15:
        actions.append("Interview recent leavers to learn why they left; this data "
                       "records that they left, not why.")
    if any(i.category == "department" for i in insights):
        actions.append("Compare the department with the highest attrition against "
                       "the lowest on tenure mix, pay and role.")
    if any(i.category == "pay" for i in insights):
        actions.append("Check pay in the band with the most exits against the market "
                       "rate for the same roles.")
    if sat_col is not None and attrition is not None:
        actions.append("Track exit rates by satisfaction band at each survey, so a "
                       "change in who leaves shows early.")
    # A column saying who the manager is, not the years spent with them.
    boss = pick(df, "manager", "supervisor", where=lambda c: set(
        words(c)) <= {"manager", "supervisor", "id", "name", "line", "reporting", "direct"})
    if sat_col is not None and boss:
        lo, hi = scale_bounds(df[sat_col])
        where = average_gap(df[boss], df[sat_col], .05 * (hi - lo))
        if where and where["clear"]:
            actions.append("By '{}', satisfaction averages {:.2f} under '{}' and {:.2f} under "
                           "'{}' (p{}): start with the first.".format(
                               boss, where["low"][1], where["low"][0], where["high"][1],
                               where["high"][0], p_eq(where["p"])))

    return {"findings":findings, "risks":risks, "opportunities":opps,
            "actions":actions, "insights":insights, "compared": compared}


# ══════════════════════════════════════════════════════════
#  ECOMMERCE INSIGHTS
# ══════════════════════════════════════════════════════════

