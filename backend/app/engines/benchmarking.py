"""
core/benchmarking.py
Honest benchmarking / contextualisation for the report.

A consulting report never leaves a number naked — it contextualises it against
a reference. We have no licence to invent industry figures (that was the old
fabricated-citation bug), so we benchmark two ways, both fully data-derived:

  1. Against an explicit TARGET the analyst supplies per metric (white-label /
     client-agreed goals). Only used when given.
  2. Against the dataset's OWN top-quartile ("internal best") — the standard
     move when no external benchmark exists: the average is N, the best quartile
     already achieves M, so M−N is the realistic headroom. This is exactly how
     a McKinsey/Deloitte "close the gap to your top performers" analysis reads.

A benchmark only makes sense when we know which DIRECTION is good. We assert a
direction ONLY for well-known metric families; anything ambiguous (salary/price —
good or bad depends on whose side you're on) is skipped rather than guessed.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import pandas as pd
import logging

logger = logging.getLogger(__name__)

# Metric families where a higher value is unambiguously better. All of these
# are whole words of a name: by their first letters "latest_score" was "late"
# and "returning_customers" were "returns", so lower was called better.
_HIGHER_BETTER = (
    "satisfaction", "engagement", "retention", "nps", "csat", "rating",
    "score", "revenue", "sales", "profit", "profitability", "margin", "conversion",
    "productivity", "quality", "performance", "attendance", "uptime",
    "fulfilment", "fulfillment", "throughput", "win", "renewal",
)
# Metric families where a lower value is unambiguously better.
_LOWER_BETTER = (
    "attrition", "churn", "churned", "cost", "expense", "expenditure", "defect", "defective",
    "error", "complaint", "absence", "absent", "absentee", "absenteeism", "wait", "waiting",
    "delay", "delayed", "downtime", "risk", "late", "lateness", "backlog", "rework",
    "cancellation", "cancelled", "canceled", "refund", "refunded", "return", "returned",
    "escalation", "overtime", "failure", "accident", "injury", "reject", "rejection", "scrap",
    "leaver", "resignation", "bounce", "unsubscribe", "unsubscribed", "lost", "overdue",
    "waste", "wastage", "spoilage", "response time", "response hour", "resolution time",
    "handling time", "lead time", "turnaround",
)
# Good although a word above says otherwise: "return on ad spend".
_GAINS = ("return on", "roi", "roas", "roe", "roa", "saving", "saved")
# Not a result of anything, whatever else the name says: "sales_target".
_NO_RESULT = ("id", "index", "code", "zip", "phone", "date", "target", "quota", "goal", "budget",
              "budgeted", "plan", "planned", "forecast")
_YIELDS = {"daily", "monthly", "annual", "yearly", "portfolio", "fund", "stock", "equity",
           "asset", "market"}


def metric_direction(col_name: str, series=None) -> int:
    """+1 higher-is-better, -1 lower-is-better, 0 unknown (skip).

    Read from the name unless the user confirmed the column's direction;
    pass the column's data so a confirmed role can be seen."""
    from app.services.column_roles import role_of
    confirmed = role_of(col_name, series)
    if confirmed:
        return int(confirmed.get("direction") or 0) if confirmed.get("role") == "measure" else 0
    from app.services.columns import named, words
    if named(col_name, *_NO_RESULT):
        return 0
    if named(col_name, *_GAINS):
        return 1
    if named(col_name, "turnover"):
        return _turnover_direction(set(words(col_name)), series)
    if named(col_name, "return") and set(words(col_name)) & _YIELDS:
        return 0                        # an investment's, or goods sent back
    if named(col_name, *_LOWER_BETTER):
        return -1
    # A higher price is good for one side of the counter only.
    if named(col_name, "price"):
        return 0
    return 1 if named(col_name, *_HIGHER_BETTER) else 0


def _turnover_direction(name: set, series) -> int:
    """"Annual Turnover" is what a business sells; staff turnover is people
    leaving. Both were "lower is better"."""
    if name & {"inventory", "stock", "asset", "receivable", "receivables"}:
        return 1
    people = {"employee", "employees", "staff", "labour", "labor", "voluntary", "involuntary",
              "workforce", "rep", "team", "rate", "risk"}
    yes_no = series is not None and series.nunique() <= 2
    return -1 if name & people or yes_no else 1


@dataclass
class BenchmarkContext:
    metric: str
    value: float               # dataset average
    reference: float           # target if given, else internal top-quartile
    reference_kind: str        # "target" | "internal top-quartile"
    direction: int             # +1 / -1
    gap: float                 # signed: reference - value (in metric units)
    headroom_pct: float        # % improvement available closing to reference
    meets: bool                # already at/above (good side of) the reference
    interpretation: str = ""


def _quartile_best(s: pd.Series, direction: int) -> float:
    """Mean of the 'good' quartile — top 25% if higher-better, else bottom 25%."""
    if direction > 0:
        cut = s.quantile(0.75)
        good = s[s >= cut]
    else:
        cut = s.quantile(0.25)
        good = s[s <= cut]
    return float(good.mean()) if len(good) else float(s.mean())


def benchmark_metric(
    series: pd.Series, name: str, target: Optional[float] = None
) -> Optional[BenchmarkContext]:
    """Benchmark one metric vs target (if given) or its own top quartile."""
    direction = metric_direction(name, series)
    if direction == 0:
        return None
    s = pd.to_numeric(series, errors="coerce").dropna()
    if len(s) < 8 or s.nunique() < 4:
        return None

    value = float(s.mean())

    if target is not None:
        reference, kind = float(target), "target"
    else:
        reference, kind = _quartile_best(s, direction), "internal top-quartile"

    # "meets" = value already on the good side of the reference.
    meets = (value >= reference) if direction > 0 else (value <= reference)

    gap = reference - value
    denom = abs(value) if value != 0 else (abs(reference) or 1.0)
    headroom_pct = abs(gap) / denom * 100

    dir_word = "higher" if direction > 0 else "lower"
    if kind == "target":
        if meets:
            interp = ("Average {:.2f} already meets the target ({:.2f}); {} is better "
                      "here — hold and protect this level.".format(value, reference, dir_word))
        else:
            interp = ("Average {:.2f} vs target {:.2f} — closing the gap is a {:.0f}% "
                      "improvement ({} is better).".format(
                          value, reference, headroom_pct, dir_word))
    else:
        # The reference is the mean of this column's own best quarter, which
        # the overall average can never reach. It used to be called a
        # "benchmark" whose gap was "a 25% improvement" — a target that is
        # impossible by construction. It is a spread within the data.
        interp = ("The best quarter of records average {:.2f}, against {:.2f} overall: a "
                  "{:.0f}% spread within this data ({} is better). This compares records "
                  "with each other, not with an outside target.".format(
                      reference, value, headroom_pct, dir_word))

    return BenchmarkContext(
        metric=name, value=round(value, 4), reference=round(reference, 4),
        reference_kind=kind, direction=direction, gap=round(gap, 4),
        headroom_pct=round(headroom_pct, 1), meets=meets, interpretation=interp,
    )


def compute_benchmarks(
    df: pd.DataFrame,
    num_cols: Optional[List[str]] = None,
    targets: Optional[Dict[str, float]] = None,
    max_metrics: int = 5,
) -> List[BenchmarkContext]:
    """Benchmark the directional numeric metrics in the frame.

    Metrics with an explicit target are always included; the rest fill up to
    ``max_metrics``, most-headroom first (biggest opportunities lead).
    """
    targets = {k.lower(): v for k, v in (targets or {}).items()}
    if num_cols is None:
        num_cols = df.select_dtypes(include="number").columns.tolist()

    out: List[BenchmarkContext] = []
    for col in num_cols:
        try:
            tgt = targets.get(col.lower())
            ctx = benchmark_metric(df[col], col, tgt)
            if ctx is not None:
                out.append(ctx)
        except Exception:
            logger.warning("benchmark_metric failed for column '%s'", col, exc_info=True)
            continue

    # Targets first, then largest headroom (the biggest opportunities).
    out.sort(key=lambda c: (c.reference_kind != "target", -c.headroom_pct))
    return out[:max_metrics]
