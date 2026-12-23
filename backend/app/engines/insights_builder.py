"""
engines/insights_builder.py — the report's top findings, from whatever
the story engine managed to produce.

It takes story_engine's output when that has insights, and otherwise says
what can be read off the columns alone. Either way the PDF gets the same
shape.
"""
from __future__ import annotations

import logging

import pandas as pd

# One Insight, defined in domains/base. There used to be a second copy
# here carrying seven of the nine fields, and the shortfall was not
# cosmetic: the branch below passes category=, which the local copy
# never declared, so every story whose top_insights arrived as dicts
# raised TypeError inside the report build.
from app.engines.domains.base import Insight

logger = logging.getLogger(__name__)


def build_top_insights(
    df: pd.DataFrame,
    domain: str = "general",
    story_obj=None,
) -> list:
    """The findings of the story, as Insight objects.

    Without a story only the shape of the columns is reported. This used
    to make up the rest: "above the benchmark" on any rate over zero,
    savings in dollars from a salary nobody had given.
    """
    insights = []

    # ── 1. Try story_obj.top_insights first ──────────────────────────────────
    raw = getattr(story_obj, "top_insights", None)
    if raw and isinstance(raw, list) and len(raw) > 0:
        for item in raw:
            if hasattr(item, "severity"):
                insights.append(item)
            elif isinstance(item, dict):
                insights.append(Insight(
                    severity = item.get("severity", "info"),
                    title    = item.get("title", ""),
                    problem  = item.get("problem", ""),
                    cause    = item.get("cause", ""),
                    evidence = item.get("evidence", ""),
                    action   = item.get("action", ""),
                    impact   = item.get("impact", ""),
                    # Without this the report blueprint cannot tell an
                    # attrition finding from a margin one, and every
                    # finding lands under whichever heading comes first.
                    category = item.get("category", "general"),
                ))
        if insights:
            return insights[:6]

    # ── 2. Build from scratch using df + existing objects ────────────────────

    num_cols = df.select_dtypes(include="number").columns.tolist()

    # ── Skew insight ─────────────────────────────────────────────────────────
    for col in num_cols[:6]:
        try:
            sk = float(df[col].skew())
            if abs(sk) > 1.5:
                s = df[col].dropna()
                diff = abs(s.mean() - s.median()) / max(abs(s.median()), 1e-9) * 100
                insights.append(Insight(
                    severity = "info",
                    title    = f"{col.replace('_',' ').title()} Is Heavily Skewed — Use Median",
                    problem  = f"Mean ({s.mean():.3f}) misrepresents the typical value "
                               f"due to {diff:.0f}% gap vs median ({s.median():.3f}).",
                    cause    = "A small group of extreme values pulls the mean "
                               "away from the typical record.",
                    evidence = f"Mean={s.mean():.3f} vs Median={s.median():.3f} "
                               f"— {diff:.0f}% difference. Skewness={sk:.2f}.",
                    action   = f"Report median ({s.median():.3f}) in all dashboards "
                               f"and summaries for {col}. "
                               "Apply log-transform before any regression modeling.",
                    impact   = "Prevents misleading stakeholder reports. "
                               "Improves model accuracy if used as a predictive feature.",
                    category = "quality",
                ))
                if len(insights) >= 5:
                    break
        except Exception:
            logger.debug("build_top_insights: suppressed exception", exc_info=True)
            continue

    # ── Sort: critical → high → warning → info ───────────────────────────────
    order = {"critical": 0, "high": 1, "warning": 2, "info": 3}
    insights.sort(key=lambda x: order.get(x.severity.lower(), 9))
    return insights[:6]

