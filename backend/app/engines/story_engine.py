"""
story_engine.py — Senior analyst insights, domain-aware.
Format: Problem → Cause → Evidence → Action → Impact

Domain detection and report assembly live here; the heavy per-domain
insight logic lives in app/engines/domains/{hr,ecommerce,sales,finance,
general}.py (ported from dataforge-ai, which carries materially deeper
rules per domain plus a finance engine this app previously lacked).

The StoryReport shape is deliberately Analytiq's own — `headline`,
`top_insights`, `critical_issues`, `positive_findings` are read
directly by the frontend (InsightsPage.tsx) and the PDF builder, so
the richer domain engines are adapted into that shape rather than
replacing it.
"""
import re
import logging
import pandas as pd
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple

from app.engines.domains.base import (
    Insight, AttritionAnalysis, col_stats, correlations,
)
from app.engines.domains.general   import _insights_general
from app.engines.domains.registry import (
    detect_domain as registry_detect_domain,
    run_insights,
    spec_for,
)
from app.engines.insight_guard import guard_insights
from app.engines.present import label as _L, plural, signed, words_in

logger = logging.getLogger(__name__)

# Re-exported so existing importers of these names keep working.
__all__ = ["detect_domain", "generate_story", "StoryReport",
           "Insight", "AttritionAnalysis"]

# ══════════════════════════════════════════════════════════
#  DOMAIN DETECTION
# ══════════════════════════════════════════════════════════

# Detection and per-domain dispatch now live in
# app/engines/domains/registry.py. They used to live here as a keyword
# table plus an if/elif chain, which is how `marketing` came to be
# detectable without being analysable: the chain's `else` quietly routed
# it to the general engine while the report kept the "marketing" label.
#
# detect_domain is re-exported so existing importers keep working.


def detect_domain(df: pd.DataFrame) -> Tuple[str, float]:
    """(domain, confidence). See registry.detect_domain for the scoring."""
    return registry_detect_domain(df)


# ══════════════════════════════════════════════════════════
#  REPORT SHAPE
# ══════════════════════════════════════════════════════════

@dataclass
class StoryReport:
    domain:              str
    domain_confidence:   float
    headline:            str
    executive_summary:   str
    top_insights:        List[Insight]
    critical_issues:     List[Insight]
    positive_findings:   List[Insight]
    attrition:           Optional[AttritionAnalysis]
    key_findings:        List[str]
    business_risks:      List[str]
    opportunities:       List[str]
    recommended_actions: List[str]
    data_quality_verdict: str
    analysis_confidence:  str
    anomalies:           List[str] = field(default_factory=list)
    column_insights:     List = field(default_factory=list)


# ══════════════════════════════════════════════════════════
#  ANOMALY DETECTION
# ══════════════════════════════════════════════════════════

MIN_PLAN_LENGTH = 4


def _first_step(action: str) -> str:
    """The first step of a numbered action, as one sentence.

    Insight actions are written as a short procedure — "1. Pull the 606
    records in segment 'Young Driver' and read a sample against 'Family'
    2. Name the difference in process  3. ...". A plan reads better as
    one imperative per line, with the rest of the procedure staying on
    the finding it belongs to.
    """
    from app.engines.present import first_step
    return " ".join(first_step(action).split()).strip(" .;")


def _plan_from(engine_actions: List[str], insights: List) -> List[str]:
    """The recommended actions, topped up from the findings.

    An engine's own action list is written for the domain in general.
    The insights' actions are written for THIS file — they name the
    segment, the size of it and what to compare it against — so they
    make the better plan when the engine offered few or none.
    """
    plan = [a for a in (engine_actions or []) if str(a).strip()]
    if len(plan) >= MIN_PLAN_LENGTH:
        return plan

    seen = {" ".join(str(a).lower().split()) for a in plan}
    for insight in insights or []:
        step = _first_step(getattr(insight, "action", ""))
        if not step or len(step) < 12:
            continue
        # Attribute the step to the finding that produced it, so the
        # plan reads as consequences of the analysis rather than a
        # second, unexplained list.
        title = str(getattr(insight, "title", "")).strip()
        line = "{} — addresses: {}".format(step, title) if title else step
        key = " ".join(line.lower().split())
        if key in seen:
            continue
        seen.add(key)
        plan.append(line)
        if len(plan) >= 6:
            break
    return plan


def _detect_anomalies(df: pd.DataFrame, stats: Dict) -> List[str]:
    anomalies = []
    for col, st in stats.items():
        if not st: continue
        if st.get("outlier_pct",0) > 10:
            anomalies.append(
                "'{}' has {:.1f}% outliers — normal range {:.2f} to {:.2f}. Validate.".format(
                    col, st["outlier_pct"],
                    st["q1"]-1.5*st["iqr"], st["q3"]+1.5*st["iqr"]))
        if abs(st.get("skew",0)) > 2:
            anomalies.append(
                "'{}' heavily skewed ({:.2f}). Median {:.2f} more reliable than mean {:.2f}.".format(
                    col, st["skew"], st["median"], st["mean"]))
        if st.get("missing_pct",0) > 20:
            anomalies.append(
                "'{}' is {:.1f}% missing — imputed values may affect results.".format(
                    col, st["missing_pct"]))
    return anomalies


# ══════════════════════════════════════════════════════════
#  EXECUTIVE NARRATIVE
# ══════════════════════════════════════════════════════════
# Ported from dataforge-ai. Synthesises one headline claim and
# supporting sentences that connect back to it, instead of the
# template sentence this module used to emit
# ("This N-row X dataset analysis identified N critical issue(s)…"),
# which read as filler in a client-facing report.

def _is_tautological_pair(a: str, b: str) -> bool:
    """
    True when a correlation is mechanically obvious and therefore worthless as
    a headline: senior people earn more (level~pay), tenure metrics track each
    other (years~years), prices move together (price~mrp). Leading a report
    with 'JobLevel and MonthlyIncome correlate' reads as AI padding.
    """
    tenure = ("year", "tenure", "month", "duration", "since", "age", "experience")
    level  = ("level", "grade", "band", "seniority", "rank")
    pay    = ("income", "salary", "pay", "wage", "compensation", "rate", "ctc")
    price  = ("price", "mrp", "cost", "amount", "value", "revenue")
    # Long enough to be nothing else inside a longer word: "unitprice".
    inside = {"tenure", "duration", "experience", "seniority", "income",
              "salary", "compensation", "price", "amount", "revenue"}

    def has(name, kws):
        # Whole words: "age" is in "percentage" and "month" in "monthly
        # income", and a real relationship was dropped as an obvious one.
        words = words_in(name)
        return any(k in words or k + "s" in words
                   or (k in inside and k in name.lower()) for k in kws)

    # Both tenure/duration-like
    if has(a, tenure) and has(b, tenure):
        return True
    # One is a level, the other is pay (or vice versa)
    if (has(a, level) and has(b, pay)) or (has(a, pay) and has(b, level)):
        return True
    # Both money/price-like
    if has(a, price) and has(b, price):
        return True
    # Both are counts of the same thing
    a, b = a.lower(), b.lower()
    if ("count" in a and "count" in b) or ("total" in a and "total" in b):
        return True
    return False


def _first_meaningful_corr(corrs: List[Dict]) -> Optional[Dict]:
    """Strongest correlation that is NOT a tautology.

    A near-perfect |r| (>= 0.99) is excluded regardless of column names: it
    means the two columns are the same measurement stored twice (a
    duplicated export column, an "actual" copied from "revenue", a unit
    conversion). Reporting that as a discovered relationship is worse than
    saying nothing — it tells a paying client something they already know
    and signals the analysis is mechanical.
    """
    for c in corrs:
        r = c.get("r")
        if r is not None and abs(float(r)) >= 0.99:
            logger.debug("skipping near-perfect correlation %s~%s (r=%.4f) — "
                         "almost certainly a duplicated column",
                         c.get("col_a"), c.get("col_b"), float(r))
            continue
        if r is not None and abs(float(r)) >= 0.7 and \
                not c.get("arithmetic") and \
                not _is_tautological_pair(c["col_a"], c["col_b"]):
            return c
    return None


# The domain engines use a longer ladder than critical, warning, info and
# positive. One missing from here sorts last: a "high" finding would go
# below an "info" one and off the end of the list.
_URGENCY = {"critical": 0, "high": 1, "warning": 2, "medium": 2,
            "info": 3, "low": 3, "positive": 4}
_ABOUT_THE_FILE = ("correlation", "data_quality", "quality")


def by_urgency(insights: List) -> List:
    return sorted(insights, key=lambda i: _URGENCY.get(
        str(getattr(i, "severity", "")).lower(), 99))


def urgent_ones(insights: List) -> List:
    """What cannot wait. The cover counted "high" findings with the critical
    ones and the page behind it did not, under two different names."""
    return [i for i in insights or []
            if str(getattr(i, "severity", "")).lower() in ("critical", "high")]


def lead_finding(insights: List):
    """The finding to open with, or None: what cannot wait, whatever it is
    about, and after that the business before the file it is kept in.

    The cover asked for the first on the list and the summary behind it
    looked for its own, so one said that revenue had risen by 30% and the
    other that revenue and budget move together.
    """
    ranked = by_urgency(list(insights or []))
    urgent = urgent_ones(ranked)
    business = [i for i in ranked
                if getattr(i, "category", "") not in _ABOUT_THE_FILE]
    return next(iter(urgent or business or ranked), None)


def _build_narrative_summary(
    df: pd.DataFrame, domain: str, confidence: float,
    deduped: List[Insight], corrs: List[Dict],
    attrition: Optional[AttritionAnalysis], raw: Dict,
) -> str:
    """
    Synthesises a single headline narrative claim instead of listing facts.
    Priority order for the headline: attrition signal > critical insight >
    strongest correlation > data quality. Supporting sentences follow,
    each connecting back to the headline rather than standing alone.
    """
    n_crit = sum(1 for i in deduped if i.severity == "critical")
    n_warn = sum(1 for i in deduped if i.severity == "warning")
    miss   = round(df.isna().mean().mean() * 100, 1)
    n_rows = len(df)

    # ── HEADLINE: pick the single most important claim ─────────────────────
    headline = None

    if attrition is not None and attrition.severity in ("critical", "high"):
        cohort_note = ""
        if attrition.top_drivers:
            d = attrition.top_drivers[0]
            if d.get("label"):
                cohort_note = f", concentrated among {d['label']}"
        headline = (
            f"The {attrition.rate:.1f}% attrition rate ({attrition.n_left:,} of "
            f"{attrition.n_total:,} employees){cohort_note} is the dominant signal "
            f"in this dataset and warrants immediate retention review."
        )
    elif n_crit > 0:
        top_critical = next((i for i in deduped if i.severity == "critical"), None)
        if top_critical:
            headline = (
                f"{_stop(top_critical.problem)} This is the most urgent "
                f"finding in the dataset — {n_crit} critical "
                f"issue{'s' if n_crit > 1 else ''} total."
            )

    # A real business finding leads over a correlation, a rise in revenue as
    # much as a fall in it.
    if headline is None:
        lead = lead_finding(deduped)
        if lead is not None and lead.category in _ABOUT_THE_FILE:
            lead = None
        if attrition is not None and attrition.rate > 0:
            headline = (
                f"Attrition stands at {attrition.rate:.1f}% ({attrition.n_left:,} of "
                f"{attrition.n_total:,}), the headline signal in this dataset; "
                f"the sections below break it down by segment and driver."
            )
        elif lead is not None and lead.severity in ("high", "warning"):
            n_warn -= lead.severity == "warning"
            headline = (
                f"{_stop(lead.problem)} This is the most material "
                f"finding in the dataset and is detailed, with evidence, in "
                f"the sections below."
            )
        elif lead is not None:
            headline = _stop(lead.problem)

    # Only fall back to a correlation if it is NOT a mechanical tautology.
    link_told = False
    if headline is None:
        mc = _first_meaningful_corr(corrs)
        if mc is not None:
            # This is the first line of the report, and for many readers
            # the only one. "Explaining 91% of shared variance — the
            # clearest non-trivial structural pattern" says nothing to
            # someone who does not already know what it means, and the
            # people who do know can read r for themselves. Plain
            # sentence first, the statistic in brackets after it.
            move = ("move up and down together" if mc["direction"] == "positive"
                    else "move in opposite directions")
            link_told = True
            headline = (
                f"{_L(mc['col_a'])} and {_L(mc['col_b'])} {move} "
                f"closely: knowing "
                f"one tells you most of what you would know about the other "
                f"({mc['r']**2*100:.0f}% of their variation is shared, "
                f"{mc.get('method', 'Spearman')} r = {signed(mc['r'], 2)}). It is the "
                f"strongest relationship "
                f"in this data that is not simply one column restating "
                f"another. It does not show that either one causes the other."
            )

    if headline is None and miss > 15:
        headline = (
            f"Data completeness is the primary concern: {miss:.1f}% of values "
            f"are missing across {n_rows:,} records, which will materially affect "
            f"any downstream analysis or modelling."
        )
    if headline is None:
        # What kind of data it was taken for is on the cover; here it
        # printed "in the REALESTATE domain".
        looked = (f"{n_rows:,} {plural(n_rows, 'record')} and "
                  f"{len(df.columns)} {plural(len(df.columns), 'column')}")
        headline = (
            f"No single risk dominates these {looked}: the findings below "
            f"are of similar weight." if deduped else
            f"Nothing in these {looked} was strong enough to act on."
        )

    # ── SUPPORTING sentences — connect to headline, don't repeat it ────────
    support = []

    # Don't repeat attrition if the headline already covers it.
    if attrition is not None and headline and "attrition" not in headline.lower()[:80]:
        support.append(
            f"Separately, attrition stands at {attrition.rate:.1f}% "
            f"({attrition.severity} severity)."
        )

    if n_warn > 0:
        support.append(
            f"{'One' if n_warn == 1 else n_warn} other "
            f"{plural(n_warn, 'finding needs', 'findings need')} "
            f"review but {plural(n_warn, 'is', 'are')} not urgent."
        )

    if miss > 0 and miss <= 15:
        support.append(f"Data completeness is acceptable ({100-miss:.1f}% complete).")
    elif miss == 0:
        support.append("Data is fully complete with no missing values.")

    if not link_told:
        # First correlation that is real (not NaN from a constant column) and
        # not a mechanical tautology — otherwise the summary prints
        # "'Age' vs 'EmployeeCount' (r=+nan)" which looks broken.
        import math
        # Same exclusions as _first_meaningful_corr: skip NaN, tautological
        # pairs, and near-perfect |r| (a duplicated column stored twice).
        # This branch previously applied only the tautology check, so an
        # exact-duplicate column still reached the summary as
        # "Notable relationship: 'revenue' vs 'actual' (r=+1.00)".
        top = next(
            (c for c in corrs
             if c.get("r") is not None and not math.isnan(c["r"])
             and abs(float(c["r"])) < 0.99
             # "Notable" and "could be chance" cannot both be said of it.
             and c.get("significant", True)
             and not c.get("arithmetic")
             and not _is_tautological_pair(c["col_a"], c["col_b"])),
            None,
        )
        if top is not None and abs(top["r"]) >= 0.3:
            support.append(
                f"{_L(top['col_a'])} and {_L(top['col_b'])} "
                f"{'move together' if top['r'] > 0 else 'move in opposite directions'} "
                f"(r = {signed(top['r'], 2)}, {top['strength']})."
            )

    # How many recommendations follow is not said here: these are the
    # engine's, before the ones that repeat each other or rest on a
    # finding held back are taken out, and the count did not match the plan.
    return headline + (" " + " ".join(support) if support else "")


# ══════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════

def _stop(text) -> str:
    """End a sentence that is about to have another joined onto it.

    An insight's `problem` is written as a clause and stored without
    terminal punctuation, so interpolating it in front of the next
    sentence produced "...44.6% in sales_rep 'Rep 08' This is the most
    urgent finding" on the first two pages of every report that had a
    critical finding.
    """
    out = str(text or "").rstrip()
    if out and out[-1] not in ".!?":
        out += "."
    return out


def generate_story(df: pd.DataFrame) -> StoryReport:
    domain, confidence = detect_domain(df)

    num_cols  = df.select_dtypes(include="number").columns.tolist()
    all_stats = {col: col_stats(df[col]) for col in num_cols}
    all_stats = {k:v for k,v in all_stats.items() if v}

    corrs     = correlations(df)
    # Attrition is HR's alone. It used to run for anything detected as
    # HR, so a SaaS dataset misrouted to HR came back with an "employee
    # attrition rate" computed from its subscription churn column.
    spec      = spec_for(domain)
    attrition = spec.run_attrition(df)

    raw = run_insights(domain, df, all_stats, corrs, attrition)

    # Top up from the general engine only where the domain engine came back
    # thin. Previously this merged unconditionally, which meant the general
    # findings were appended even to a rich HR/sales report (and duplicated
    # outright when the domain WAS general).
    if domain != "general":
        try:
            gen = _insights_general(df, all_stats, corrs)
            if len(raw.get("findings", [])) < 2:
                raw.setdefault("findings", []).extend(gen["findings"])
            if len(raw.get("risks", [])) < 2:
                raw.setdefault("risks", []).extend(gen["risks"])
            if len(raw.get("opportunities", [])) < 2:
                raw.setdefault("opportunities", []).extend(gen["opportunities"])
            if len(raw.get("insights", [])) < 4:
                raw.setdefault("insights", []).extend(gen.get("insights", []))
        except Exception:
            logger.warning("general insight merge failed", exc_info=True)

    # De-duplicate the flat string lists.
    #
    # Exact string equality is not enough, and the top-up above is why.
    # When a domain engine comes back thin the general engine's lists
    # are appended, and the general engine runs the same outcome pass
    # over the same column under its own name for it. On a sales file
    # the Executive Summary carried
    #
    #   ! Win rate in sales_rep 'Rep 01' is 9.5% against 25.3% overall...
    #   ! Won in sales_rep 'Rep 01' is 9.5% against 25.3% overall...
    #
    # — one finding, twice, identical but for the noun, so the exact
    # check passed both. Two risks where there is one changes what the
    # reader counts.
    from app.engines.domains.registry import _fingerprint
    for key in ("findings", "risks", "opportunities"):
        seen_k, seen_marks, uniq = set(), set(), []
        for item in raw.get(key, []):
            mark = _fingerprint(item)
            if item in seen_k or (mark and mark in seen_marks):
                continue
            seen_k.add(item)
            if mark:
                seen_marks.add(mark)
            uniq.append(item)
        raw[key] = uniq

    insights = by_urgency(raw.get("insights", []))

    # Deduplicate
    seen, deduped = set(), []
    for ins in insights:
        # "Highest returns: …" and "Highest returned: …", with the same
        # figures, are one finding under two names for one column.
        mark = re.sub(r"(?<=[a-z]{4})(?:ed|s)\b", "", str(ins.title).lower())
        if mark not in seen:
            seen.add(mark)
            deduped.append(ins)

    # "critical" for headline/critical_issues purposes includes the
    # domain engines' "high" band — both mean "act on this now".
    critical  = [i for i in deduped if i.severity in ("critical", "high")]
    positive  = [i for i in deduped if i.severity=="positive"]

    # Flat lists for PDF.
    # key_findings previously came straight off raw["findings"], which the
    # domain-specific insight builders often leave empty even when they
    # produced rich `insights` — the report then rendered a blank "Key
    # Findings" section while the rest of the page was full, with no error
    # anywhere. Fall back to the insight titles, then to a dataset-shape
    # summary, so this section is never silently empty.
    findings_flat = raw["findings"][:6]
    if not findings_flat and deduped:
        findings_flat = ["{}: {}".format(ins.severity.upper(), ins.title)
                          for ins in deduped[:6]]
    if not findings_flat:
        n_cat = len(df.select_dtypes(include=["object", "string"]).columns)
        miss_pct = round(df.isna().mean().mean() * 100, 1)
        findings_flat = [
            "{:,} records × {} columns ({} numeric, {} categorical)".format(
                len(df), len(df.columns), len(num_cols), n_cat),
            "Missing data: {:.1f}%{}".format(
                miss_pct, " — fully complete" if miss_pct == 0
                else " — imputation applied"),
        ]

    risks_flat    = raw["risks"][:6]
    opps_flat     = raw["opportunities"][:4]

    # Every insight carries an action; the engines' separate `actions`
    # list does not always. On an insurance file the analysis produced
    # six findings each with a concrete next step and an EMPTY action
    # list, so the report's Recommendations & Action Plan — the page a
    # client turns to first — rendered blank while the six actions sat
    # one section above it. The plan is topped up from the findings it
    # is supposed to be a plan for.
    action_lines = _plan_from(raw.get("actions") or [], deduped)
    actions_flat  = ["[{}] {}".format(
        "CRITICAL" if i<2 else "SHORT TERM" if i<4 else "LONG TERM", a)
        for i, a in enumerate(action_lines[:8])]

    # Executive summary — a synthesised narrative that leads with the single
    # most important claim, not a count of how many issues were found. The
    # old template ("This N-row X dataset analysis identified N critical
    # issue(s) and N risk(s)…") said nothing a reader couldn't see from the
    # section headings, and reads as filler at the top of a paid report.
    try:
        exec_s = _build_narrative_summary(
            df=df, domain=domain, confidence=confidence,
            # Not one the report itself is going to hold back.
            deduped=guard_insights(deduped).kept, corrs=corrs,
            attrition=attrition, raw=raw)
    except Exception:
        logger.warning("narrative summary failed — falling back to a factual "
                       "summary line", exc_info=True)
        exec_s = ""
    if not exec_s:
        parts = ["{:,} rows × {} columns analysed.".format(len(df), len(df.columns))]
        if deduped:
            parts.append("Most material finding: {}.".format(deduped[0].title))
        if attrition:
            parts.append("Attrition: {:.1f}%.".format(attrition.rate))
        exec_s = " ".join(parts)

    # "Analysis complete" is a status, not a headline: it sits in the
    # slot a reader looks at first and tells them nothing about their
    # data. When no single finding rises above the rest, say that — and
    # say what the data does support — rather than announcing that the
    # program finished running.
    if critical:
        headline = "CRITICAL: " + critical[0].title
    elif deduped:
        headline = deduped[0].title
    elif exec_s:
        headline = "No single finding dominates — the summary below is " \
                   "what this data supports."
    else:
        headline = "{:,} rows × {} columns analysed; nothing in this data " \
                   "met the threshold to report as a finding.".format(
                       len(df), len(df.columns))

    # Quality
    avg_miss = sum(st.get("missing_pct",0) for st in all_stats.values()) / max(len(all_stats),1)
    quality  = ("GOOD — data suitable for reliable analysis." if avg_miss<5
                else "FAIR — {:.1f}% avg missing. Imputation applied.".format(avg_miss)
                if avg_miss<20
                else "NEEDS ATTENTION — {:.1f}% missing. Treat findings with caution.".format(avg_miss))

    conf = ("HIGH — sufficient data for reliable conclusions." if len(df)>=1000 and len(num_cols)>=3
            else "MEDIUM — directional, more data improves reliability." if len(df)>=100
            else "LOW — small dataset, treat as directional only.")

    return StoryReport(
        domain=domain, domain_confidence=confidence,
        headline=headline, executive_summary=exec_s,
        top_insights=deduped[:6],
        critical_issues=critical,
        positive_findings=positive,
        attrition=attrition,
        key_findings=findings_flat,
        business_risks=risks_flat,
        opportunities=opps_flat,
        recommended_actions=actions_flat,
        data_quality_verdict=quality,
        analysis_confidence=conf,
        anomalies=_detect_anomalies(df, all_stats),
    )
