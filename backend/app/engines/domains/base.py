"""
core/engines/base.py
Shared dataclasses, helpers, and stat primitives used by all domain engines.
Single source of truth — import from here, never from story_engine directly.
"""
from __future__ import annotations
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from app.engines.statistics import far_out

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════
#  DATACLASSES
# ══════════════════════════════════════════════════════════

@dataclass
class Insight:
    title:    str
    problem:  str
    cause:    str
    evidence: str
    action:   str
    impact:   str
    severity: str        # critical | high | warning | positive | info
    category: str = "general"
    confidence: str = ""  # High | Medium | Low — how strong the evidence is


# Display ladder: clients read Critical/High/Medium/Low, not the internal
# 'warning'/'info' mix (the reviewer's "everything reads HIGH" complaint).
_SEVERITY_DISPLAY = {
    "critical": "CRITICAL", "high": "HIGH", "warning": "MEDIUM",
    "medium": "MEDIUM", "info": "LOW", "low": "LOW",
    "positive": "STRENGTH",
}
_SEVERITY_RANK = {"critical": 0, "high": 1, "warning": 2, "medium": 2,
                  "info": 3, "low": 3, "positive": 4}


_ID_NAME_TOKENS = ("id", "ids", "uuid", "guid", "index", "idx", "code",
                   "ref", "reference", "key", "number", "no", "sku", "rowid")


def is_id_column(col: str, series=None) -> bool:
    """
    True when a column is an identifier, not a measure. Identifiers must be
    excluded from correlation, benchmarking, Pareto, root-cause and predictive
    features — a 'Pareto of Response ID' is meaningless. Combines a name check
    (whole-word 'id'/'code'/'ref'…) with a value check (all-unique or a
    monotonic 1-step sequence)."""
    import re as _re
    name = _re.sub(r'(?<=[a-z0-9])(?=[A-Z])', ' ', str(col)).lower()
    tokens = set(_re.split(r'[^a-z0-9]+', name))
    if tokens & set(_ID_NAME_TOKENS):
        return True
    # Value-based: only a near-perfect consecutive INTEGER sequence (1,2,3,…)
    # is treated as an identifier. A continuous measure can be all-unique too,
    # so 'all distinct' alone must NOT flag it — that mislabels real metrics.
    if series is not None:
        try:
            import pandas as _pd
            s = series.dropna()
            if len(s) > 20 and _pd.api.types.is_integer_dtype(s) \
                    and s.nunique() >= 0.98 * len(s):
                d = s.sort_values().diff().dropna()
                if len(d) and (d == 1).mean() > 0.95:
                    return True
        except Exception:
            logger.debug("is_id_column value check failed for %r", col)
    return False


# Read off a clock or a calendar. They are numbers, and their average is
# not one of anything: "Average Hour is highest for Office, at 12.1".
_CLOCK = {"hour", "hours_of_day", "minute", "weekday", "dayofweek",
          "day_of_week", "day_of_month", "dayofmonth", "day_of_year",
          "month", "month_num", "month_number", "week", "week_number",
          "weeknum", "weekno", "quarter", "year", "fiscal_year", "yr"}


# Money, but not what was sold for: what is charged each, or taken off.
_NOT_THE_TAKINGS = {"unit", "per", "each", "avg", "average", "mean", "median",
                    "rate", "pct", "percent", "percentage", "margin",
                    "discount", "discounted", "tax", "vat", "gst", "shipping",
                    "refund", "refunded", "id", "count", "qty", "quantity",
                    "units", "items", "target", "quota", "goal", "budget",
                    "forecast", "mrp", "growth", "share", "ratio", "score"}


def takings_col(df, keywords, among=None):
    """The column that says what was taken, looked for word by word.

    Column by column, the first with any of the words won: `unit_price`
    stands before `revenue` in most exports, and customers were ranked by
    the sum of the prices they had seen.
    """
    import re as _re
    counted = False
    names = []
    for c in df.columns:
        flat = _re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", str(c)).lower()
        words = set(_re.split(r"[^a-z0-9]+", flat))
        counted = counted or bool(words & {"qty", "quantity", "units"})
        if (words & _NOT_THE_TAKINGS or not pd.api.types.is_numeric_dtype(df[c])
                or (among is not None and c not in among)):
            continue
        names.append((c, _re.sub(r"[^a-z0-9]+", "", flat)))
    for word in keywords:
        if word == "price" and counted:
            continue        # a price beside a quantity is the price of one
        for c, flat in names:
            if word.replace("_", "") in flat:
                return c
    return None


def is_clock(col) -> bool:
    """Whether a numeric column says when, rather than how much. It may
    group or explain; it is not to be averaged."""
    import re as _re
    name = _re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", str(col)).lower()
    return _re.sub(r"[^a-z0-9]+", "_", name).strip("_") in _CLOCK


# Words that name something you want less of. A metric's direction is not
# guessable from its values — 40% is a good margin and a terrible defect
# rate — so it has to come from the name, and where the name says nothing
# the honest answer is that we do not know.
_LOWER_IS_BETTER_TOKENS = {
    "discount", "cost", "costs", "expense", "expenses", "spend", "loss",
    "losses", "waste", "wastage", "defect", "defects", "error", "errors",
    "fault", "faults", "failure", "failures", "downtime", "outage",
    "delay", "delays", "late", "lateness", "backlog", "wait", "waiting",
    "churn", "attrition", "cancellation", "cancellations", "refund",
    "refunds", "return", "returns", "returned", "complaint", "complaints",
    "escalation", "escalations", "incident", "incidents", "risk", "debt",
    "overdue", "arrears", "absence", "absenteeism", "leakage",
    "readmission", "readmissions", "mortality", "reject", "rejects",
    "rejection", "rejections", "bounce", "unsubscribe", "unsubscribes",
    "fraud", "breach", "breaches", "shrinkage", "downgrade", "downgrades",
    # Past tenses and outcome-flag spellings. A column is far more often
    # named `churned` than `churn`, and the bare stems matched neither —
    # so an HR file's `terminated` and a lender's `defaulted` came back
    # as "direction unknown" and were written up in neutral wording that
    # helped nobody.
    "churned", "cancelled", "canceled", "lapsed", "defaulted",
    "delinquent", "delinquency", "rejected", "denied", "failed",
    "abandoned", "abandonment", "escalated", "readmitted", "bounced",
    "unsubscribed", "downgraded", "terminated", "resigned", "exited",
    "attrited", "stockout", "stockouts", "deceased",
    # `dropped_out` tokenises to {dropped, out}; every compound that
    # uses it — dropped out, dropped calls, dropped packets — is the
    # bad end.
    "dropped", "dropout", "dropouts",
}

_HIGHER_IS_BETTER_TOKENS = {
    # "turnover" is deliberately in neither list: it means revenue in
    # finance and staff attrition in HR, so on its own it says nothing.
    "revenue", "sales", "profit", "margin", "income", "earnings",
    "gmv", "bookings", "conversion",
    "conversions", "retention", "satisfaction", "csat", "nps", "score",
    "rating", "quality", "uptime", "availability", "productivity",
    "throughput", "yield", "engagement", "adoption", "renewal",
    "renewals", "win", "wins", "growth", "units", "volume", "orders",
    "customers", "subscribers", "signups", "attendance",
    # The same inflection problem, and `won` is the one that mattered
    # most: it is the standard name for the outcome column on a sales
    # extract, it matched nothing, and the whole predictive section was
    # written as if a win were a hazard.
    "won", "converted", "renewed", "retained", "upsell", "upsells",
    "upgrade", "upgrades", "activated", "activation", "activations",
    "completed", "completion", "completions", "delivered", "onboarded",
    "subscribed", "accepted", "approved", "qualified", "survived",
    "survival", "success", "successes", "successful", "attained",
    "attainment", "achieved", "achievement", "sold",
}


def higher_is_better(col) -> Optional[bool]:
    """True, False, or None when the column name does not say.

    Returning None matters. A generic "bringing the weakest up to the
    median would be an improvement" was printed for every numeric column,
    which on a sales extract advised raising the discount rate by 107%
    and called it an opportunity.
    """
    import re as _re
    spaced = _re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", str(col)).lower()
    tokens = {t for t in _re.split(r"[^a-z0-9]+", spaced) if t}
    down = bool(tokens & _LOWER_IS_BETTER_TOKENS)
    up = bool(tokens & _HIGHER_IS_BETTER_TOKENS)
    if down and not up:
        return False
    if up and not down:
        return True
    return None          # says nothing, or says both


@dataclass
class AttritionAnalysis:
    rate:             float
    n_left:           int
    n_total:          int
    severity:         str
    top_drivers:      List[Dict]
    dept_attrition:   Dict
    salary_attrition: Dict
    n_flight_risk:    int
    flight_risk_pct:  float
    cost_estimate:    str
    interpretation:   str
    # Head count per department, so a rate is never read
    # without its denominator.
    dept_sizes:       Dict = field(default_factory=dict)


# ══════════════════════════════════════════════════════════
#  STAT HELPERS  (Spearman throughout — non-parametric)
# ══════════════════════════════════════════════════════════

def infer_scale_bounds(obs_min: float, obs_max: float, values=None):
    """Infer a rating/score scale's THEORETICAL bounds from its observed max.

    Satisfaction/rating/engagement scores come on a handful of standard scales
    (0-1, 1-5, 1-7, 1-10, 0-100). Thresholding on observed min/max mis-reads
    data that doesn't span the whole scale (all 4-5 on a 1-5 Likert reads as
    "mediocre"); hard-coding a single scale (e.g. treating every rating as /5)
    mis-reads 1-10 or 0-100 data. Map to the nearest standard scale and only
    widen to observed values if the data spills outside it. Returns (lo, hi).

    With the `values`, a four-point scale is told from a five-point one that
    nobody topped: all four answers in use, and one in twenty at the top.
    """
    if values is not None and obs_max == 4:
        known = pd.to_numeric(pd.Series(values), errors="coerce").dropna()
        if (len(known) >= 50 and set(known.unique()) == {1, 2, 3, 4}
                and (known == 4).mean() >= 0.05):
            return 1.0, 4.0
    if obs_max <= 1.0:
        lo, hi = 0.0, 1.0
    elif obs_max <= 5.0:
        lo, hi = 1.0, 5.0
    elif obs_max <= 7.0:
        lo, hi = 1.0, 7.0
    elif obs_max <= 10.0:
        lo, hi = 1.0, 10.0
    elif obs_max <= 100.0:
        lo, hi = 0.0, 100.0
    else:
        lo, hi = 0.0, obs_max
    return min(lo, obs_min), max(hi, obs_max)


def col_stats(s: pd.Series) -> Dict:
    """
    Per-column statistics. Uses robust (non-parametric) measures throughout.
    Raises on empty series — callers must guard.
    """
    s = s.dropna()
    if len(s) < 3:
        return {}
    # Boolean/object-backed numeric columns fail numpy percentile with
    # "boolean subtract not supported" — same failure family as the
    # data_cleaner.py production crash. Force a clean float64 array first.
    # NOTE: pd.to_numeric does NOT convert bool dtype — must cast explicitly.
    if s.dtype == bool:
        s = s.astype(float)
    elif not pd.api.types.is_numeric_dtype(s):
        try:
            s = pd.to_numeric(s, errors="coerce").dropna()
        except Exception:
            logger.warning("col_stats: numeric coercion failed for non-numeric series", exc_info=True)
            return {}
        if len(s) < 3:
            return {}
    n = len(s)
    q1, med, q3 = float(np.percentile(s, 25)), float(np.percentile(s, 50)), float(np.percentile(s, 75))
    iqr = q3 - q1
    mean_v = float(s.mean())
    std_v  = float(s.std())
    try:
        skew_v = float(scipy_stats.skew(s))
    except Exception:
        skew_v = 0.0
        logger.debug("skew computation failed for column — data nearly constant")
    try:
        kurt_v = float(scipy_stats.kurtosis(s))
    except Exception:
        kurt_v = 0.0
        logger.debug("kurtosis computation failed for column — data nearly constant")
    out_mask = far_out(s)
    out_pct  = float(out_mask.mean() * 100)
    cv       = std_v / abs(mean_v) if mean_v != 0 else 0.0
    return {
        "n": n, "mean": mean_v, "median": med,
        "std": std_v, "cv": cv,
        "q1": q1, "q3": q3, "iqr": iqr,
        "min": float(s.min()), "max": float(s.max()),
        "skew": skew_v, "kurtosis": kurt_v,
        "outlier_pct": out_pct,
        "outliers": int(out_mask.sum()),
        "p10": float(np.percentile(s, 10)),
        "p90": float(np.percentile(s, 90)),
    }


_PAIRS_CHECKED = 12


def correlations(df: pd.DataFrame, min_r: float = 0.25) -> List[Dict]:
    """
    What moves with what, strongest first, filtered to |r| >= min_r.

    The method is the one the two columns' shapes allow and the strength
    is worded by the one function that words it, so that this and the
    statistics table print the same figure and the same word.
    """
    from app.engines.statistics import (
        correlation_strength, correlation_table, near_normal,
    )
    # Identifiers must not be correlated (a 'Response ID vs X' correlation is
    # spurious). Exclude them up front.
    num_cols = [c for c in df.select_dtypes(include="number").columns
                if not is_id_column(c, df[c])]
    if len(num_cols) < 2:
        return []
    results = []
    # All of them at once first, and only what is worth telling one by one:
    # sixty columns are 1,770 pairs, and testing each took six seconds.
    table = correlation_table(df, num_cols).abs()
    plain = {c: near_normal(df[c]) for c in num_cols}
    for i in range(len(num_cols)):
        for j in range(i + 1, len(num_cols)):
            a, b = num_cols[i], num_cols[j]
            if not table.iat[i, j] >= min_r - 1e-6:
                continue
            straight = plain[a] and plain[b]
            common = df[[a, b]].dropna()
            if len(common) < 10:
                continue
            # A constant column has no variance: its correlation is
            # undefined and SciPy warns about it. Skip it at the source.
            if common[a].nunique() < 2 or common[b].nunique() < 2:
                continue
            try:
                r, p = (scipy_stats.pearsonr if straight
                        else scipy_stats.spearmanr)(common[a], common[b])
                r = float(r)
                if np.isnan(r) or abs(r) < min_r:
                    continue
                results.append({
                    "col_a": a, "col_b": b,
                    "r": round(r, 4), "p": round(float(p), 6),
                    "r2": round(r ** 2, 4),
                    "strength": correlation_strength(r),
                    "method": "Pearson" if straight else "Spearman",
                    "direction": "positive" if r > 0 else "negative",
                    "significant": p < 0.05,
                })
            except Exception:
                logger.warning("no correlation for %s/%s", a, b,
                               exc_info=True)
    results.sort(key=lambda x: abs(x["r"]), reverse=True)
    # Units and revenue go together in every file that has both, because
    # one is worked out from the other. Only the pairs strong enough to be
    # told are looked at: the test costs more than the correlation.
    from app.services.stat_guards import holds_by_arithmetic
    for pair in results[:_PAIRS_CHECKED]:
        pair["arithmetic"] = (
            abs(pair["r"]) >= 0.3
            and holds_by_arithmetic(df, pair["col_a"], pair["col_b"],
                                    pair["r"]))
    return results


def build_insight(
    title: str, problem: str, cause: str,
    evidence: str, action: str, impact: str,
    severity: str = "info", category: str = "general",
) -> Insight:
    return Insight(
        title=title, problem=problem, cause=cause,
        evidence=evidence, action=action, impact=impact,
        severity=severity, category=category,
    )
