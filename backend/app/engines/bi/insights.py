"""
engines/bi/insights.py — turning the analyses into sentences.
"""
from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)

from app.engines.present import join_and, label as _L, num as _N, value as _V

from typing import List, Tuple

from app.engines.bi.results import BIReport


#  KEY INSIGHTS GENERATOR
# ══════════════════════════════════════════════════════════

def _generate_key_insights(
    report: BIReport, df: pd.DataFrame
) -> Tuple[List[str], str]:
    insights = []

    # Pareto insights
    for p in report.pareto:
        if p.pareto_holds:
            insights.append(
                "{} is concentrated: the largest fifth of the {} groups "
                "holds {:.0f}% of it.".format(
                    _L(p.value_col), _L(p.group_col), p.top_groups_share)
            )
        # No concentration is the absence of a finding, not a finding.
        # Listing "Age is evenly distributed across Department" as a key
        # insight fills the section with things that are not news.

    # Root cause insights
    #
    # A driver relationship is symmetric, so running root cause on both
    # revenue and quantity yields the same fact twice, once each way
    # round: the records low on Revenue differ in Quantity, and those low
    # on Quantity differ in Revenue. Two lines, one finding — and the
    # second reads as a separate discovery. The pair is emitted once.
    seen_pairs = set()
    for rc in report.root_causes:
        if not rc.drivers:
            continue
        pair = frozenset((rc.target_col, rc.top_driver))
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        lead = rc.drivers[0]
        # "77% apart" left out of what, and named no figure anybody could
        # look up.
        if lead.get("dtype") == "numeric":
            how = "{} on average, against {}".format(
                _N(lead["low_mean"]), _N(lead["high_mean"]))
        else:
            how = "{:.0f}% are {}, against {:.0f}% of the others".format(
                lead.get("low_pct", 0), _V(lead.get("key_category", "")),
                lead.get("high_pct", 0))
        insights.append(
            "The {:.0f}% of records with the lowest {} differ most from the "
            "rest in {}: {}.".format(
                rc.low_pct, _L(rc.target_col), _L(rc.top_driver), how))

    # Cohort insights
    # Significant and 1.9% apart is not a segmentation worth naming. On
    # 1,470 rows almost any split clears p<0.05.
    #
    # And a cohort built out of the metric is excluded outright, however
    # large the gap: "Revenue Band splits Revenue — 700+ averages 594.6%
    # more than 0-200" is the definition of the bands, and a gap that
    # large would top this list every time such a column appeared.
    sig_cohorts = [c for c in report.cohorts
                   if c.is_significant and c.gap_pct >= 10
                   and not c.is_definitional]
    for c in sig_cohorts[:2]:
        insights.append(
            "{} splits {}: {} averages {:.1f}% more than {}.".format(
                _L(c.cohort_col), _L(c.metric_col), _V(c.best_cohort),
                c.gap_pct, _V(c.worst_cohort))
        )

    # Segment health insights
    #
    # Only where health was actually scored. When no metric had a
    # direction its name settles, every segment holds the placeholder
    # 50 — and the branch below for segments that are level then
    # reported that as a finding: "none stands out as needing attention
    # before the others". Nothing was compared, so nothing is known.
    level = False
    scored_segments = [s for s in report.segments if getattr(s, "scored", True)]
    if len(scored_segments) >= 2:
        best = scored_segments[0]
        worst = scored_segments[-1]
        spread = best.health_score - worst.health_score
        # A "healthiest" segment scoring 50 and a "needs most attention"
        # scoring 48 is a two-point gap dressed as a finding. Ranking
        # always produces a first and a last; only a real spread between
        # them is news.
        if spread >= 10:
            insights.append(
                "{} is the healthiest segment at {:.0f} of 100; {} is the "
                "weakest at {:.0f}, a {:.0f}-point spread.".format(
                    _V(best.segment_name), best.health_score,
                    _V(worst.segment_name), worst.health_score, spread))
        else:
            # No spread is the absence of a finding. In the list it was
            # one of the "three things" said to stand out.
            level = True

    return insights, _brief(report, insights, level)


def _brief(report: BIReport, insights: List[str], level: bool = False) -> str:
    """What was compared, and whether anything came of it.

    It opened "Business Intelligence analysis completed" and closed "Root
    cause analysis run on 2 metric(s)": what the software did, to a reader
    who wants to know what it found.
    """
    measures = [_L(b.column) for b in report.benchmarks]
    if not measures:
        return ""
    # Not by a band cut from one of them: revenue differs between revenue
    # bands because that is what they are.
    bands = {c.cohort_col for c in report.cohorts if c.is_definitional}
    groupings = [_L(name) for name in dict.fromkeys(
        [c.cohort_col for c in report.cohorts]
        + [s.segment_col for s in report.segments[:1]])
        if name not in bands]
    text = "{} {} compared{}. ".format(
        join_and(measures, limit=4), "was" if len(measures) == 1 else "were",
        " across " + join_and(groupings) if groupings else "")
    if level and groupings:
        # Scored on all of them at once, the groups came out level. It read
        # "the 4 segments are level on health, at 50 of 100".
        text += "Taken together, no {} does clearly better than another. ".format(
            _L(report.segments[0].segment_col))
    if not insights:
        return text if level else text + "No group stands out from the others."
    return text + ("One thing stands out." if len(insights) == 1 else
                   "{} things stand out.".format(
                       {2: "Two", 3: "Three", 4: "Four", 5: "Five"}.get(
                           len(insights), len(insights))))

