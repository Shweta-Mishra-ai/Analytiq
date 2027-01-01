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
import logging
import re

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from scipy import stats as scipy_stats

from app.engines.domains.base import (
    Insight, AttritionAnalysis, build_insight, col_stats, correlations, from_one_to_the_next,
)
from app.engines.domains.hr        import _insights_hr, _run_attrition
from app.engines.domains.ecommerce import _insights_ecommerce
from app.engines.domains.sales     import _insights_sales
from app.engines.domains.finance   import _detect_finance_cols, _insights_finance
from app.engines.domains.marketing import _insights_marketing
from app.engines.domains.general   import _insights_general
from app.engines.domains.cash      import CAME, cash_insights
from app.engines.domains.over_time import over_time_insights
from app.engines.domains.plans     import one_thing, plan_insights, readable
from app.engines.domains.totals    import held_totals, same_figure, totals_insights
from app.services.blanks import missing_pct
from app.services.columns import PERSONAL, PLANS, cost_column, money_column, named, order_column, words
from app.services.wording import count

logger = logging.getLogger(__name__)

# Re-exported so existing importers of these names keep working.
__all__ = ["detect_domain", "generate_story", "StoryReport",
           "Insight", "AttritionAnalysis"]

# ══════════════════════════════════════════════════════════
#  DOMAIN DETECTION
# ══════════════════════════════════════════════════════════

# What a file is about, by the words in its column names. One word of the
# first list says it; the words of the second only add to it, because files
# of every kind have them. A share of 11 to 16 loose keywords decided this
# before: "SalePrice" made a list of houses e-commerce, a "region" made an
# insurance file sales, a "department" made a hospital a workforce, and each
# was then judged by the wrong business's rules.
_SAYS = {
    "hr": ("employee", "staff", "salary", "payroll", "attrition", "hire", "hired",
           "joining date", "date of joining", "headcount", "workforce", "designation",
           "overtime", "over time", "appraisal", "ctc", "job role", "job title", "job level",
           "job satisfaction"),
    "marketing": ("campaign", "click", "impression", "ctr", "cpc", "cpa", "cpm", "roas",
                  "ad group", "adgroup", "adset", "ad spend", "utm"),
    "sales": ("deal", "pipeline", "quota", "opportunity", "territory", "salesperson",
              "sales person", "sales rep"),
    "ecommerce": ("product", "sku", "asin", "cart", "basket", "item", "seller", "marketplace",
                  "inventory", "stock"),
    "finance": ("expense", "expenditure", "opex", "operating cost", "capex", "ebitda", "budget",
                "ledger", "asset", "liability", "cash flow", "cashflow", "cost center",
                "cost centre", "variance"),
}
_ADDS = {
    "hr": ("department", "satisfaction", "tenure", "performance", "job", "left", "manager",
           "promotion", "grade", "bonus"),
    "marketing": ("channel", "spend", "conversion", "lead", "traffic", "roi", "source"),
    "sales": ("region", "segment", "profit", "margin", "target", "forecast", "store", "branch",
              "customer id", "customer name", "order"),
    "ecommerce": ("price", "quantity", "discount", "rating", "review", "category", "brand",
                  "order", "shipping"),
    "finance": ("profit", "margin", "loss", "tax", "invoice", "account", "vendor", "supplier"),
}
# People who are not staff: their file is not a workforce one, whatever it
# says about salaries, tenure or attrition.
_OTHERS = ("customer", "client", "subscriber", "patient", "student", "applicant", "borrower",
           "loan", "passenger")
_STAFF = ("employee", "staff", "payroll", "headcount", "workforce")
_COMPANY_SIZE = {"employees", "number", "num", "no", "of", "count", "total", "company", "size"}


def detect_domain(df: pd.DataFrame) -> Tuple[str, float]:
    """(what the file is about, how much says so): one of the kinds of
    business the report has rules for, or "general"."""
    from app.engines.domains.kinds import apart
    df = apart(df)[0]
    # "Employees" in a list of companies is their size.
    names = [c for c in df.columns if not (
        "employees" in words(c) and set(words(c)) <= _COMPANY_SIZE)]

    def has(phrase, but=()):
        return any(named(c, phrase) and not named(c, *but) for c in names)

    def count(phrases, but=()):
        return sum(has(p, but) for p in phrases)

    money, what = money_column(df)
    says = {k: count(v, PERSONAL if k == "finance" else ()) for k, v in _SAYS.items()}
    score = {k: 2 * says[k] + count(_ADDS[k]) for k in _SAYS}

    if not says["hr"] or count(_OTHERS) and not count(_STAFF):
        score["hr"] = 0
    if not says["marketing"] or score["marketing"] < 3:
        score["marketing"] = 0

    # Revenue by name is as good as a word; "Total" beside a product is less.
    earned = (0 if what != "Revenue" else
              2 if named(money, "revenue", "turnover", "gmv", "sales", "billing") else 1)
    if earned and order_column(df) is not None:
        score["sales"] += 1
    score["sales"] = score["sales"] + earned if says["sales"] or earned == 2 or (
        earned and score["sales"] >= 2) else 0
    if not says["ecommerce"] or score["ecommerce"] < 3:
        score["ecommerce"] = 0

    cost = cost_column(df)
    if what == "Spend":
        # A list of what was bought is about costs, not about selling.
        says["finance"] += 1
        score.update(finance=score["finance"] + 2, sales=0, ecommerce=0)
    elif what == "Revenue" and cost and not count(("price", "quantity")):
        says["finance"] += 1
        score["finance"] += 3
    if not says["finance"]:
        score["finance"] = 0

    best = max(score, key=score.get)
    return (best, round(min(score[best] / 8, 1.0), 2)) if score[best] else ("general", 0.0)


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

def _detect_anomalies(df: pd.DataFrame, stats: Dict) -> List[str]:
    anomalies = []
    for col, st in stats.items():
        if not st: continue
        from app.engines.chart_exporter import fmt
        from app.engines.outliers import is_discrete
        if st.get("outlier_pct", 0) > 10 and st.get("fence_lo") is not None:
            anomalies.append(
                "'{}' has {:.1f}% outliers — normal range {} to {}. Validate.".format(
                    col, st["outlier_pct"], fmt(st["fence_lo"]), fmt(st["fence_hi"])))
        # A scale or a set of levels is left out: its median sits on one
        # level (a discount column's median is 0) and describes nothing.
        if abs(st.get("skew", 0)) > 2 and col in df.columns and not is_discrete(df[col]):
            anomalies.append(
                "'{}' heavily skewed ({:.2f}). Median {} more reliable than mean {}.".format(
                    col, st["skew"], fmt(st["median"]), fmt(st["mean"])))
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
    # By whole words: "age" stood in "percentage" and "package", "pay" in
    # "repayment", and the links of such columns were never reported.
    tenure = ("year", "tenure", "month", "duration", "since", "age", "experience")
    level  = ("level", "grade", "band", "seniority", "rank")
    pay    = ("income", "salary", "pay", "wage", "compensation", "hourly rate", "daily rate",
              "monthly rate", "ctc")
    price  = ("price", "mrp", "cost", "amount", "value", "revenue", "turnover", "cogs",
              "charge", "bill", "fare")

    def has(s, kws):
        return named(s, *kws)

    # Both tenure/duration-like
    if has(a, tenure) and has(b, tenure):
        return True
    # One is a level, the other is pay (or vice versa)
    if (has(a, level) and has(b, pay)) or (has(a, pay) and has(b, level)):
        return True
    # Both money/price-like
    if has(a, price) and has(b, price):
        return True
    # Units against price or money on an order line: revenue is units times
    # price, and cheap items sell in larger quantities. Arithmetic and
    # catalogue shape, not a finding about the business.
    qty = ("quantity", "qty", "units", "volume")
    if (has(a, qty) and has(b, price + ("sales", "total"))) or \
            (has(b, qty) and has(a, price + ("sales", "total"))):
        return True
    # A plan beside what became of it.
    results = price + ("actual", "sales", "spend", "spent", "achieved", "expense", "expenditure")
    for plan, other in ((a, b), (b, a)):
        if has(plan, PLANS) and has(other, results) and not (
                has(plan, ("budget",)) and has(other, _REVENUE_WORDS)):
            return True                      # a film's budget and its takings
    if one_thing(a, b) or same_figure(a, b):
        return True
    # Both are counts of the same thing
    return (has(a, ("count",)) and has(b, ("count",))
            or has(a, ("total",)) and has(b, ("total",)))


_REVENUE_WORDS = ("revenue", "sales", "turnover", "gmv")
_DERIVED_WORDS = ("profit", "margin", "cogs", "earnings", "gross income", "net income")


def _is_accounting_pair(a: str, b: str) -> bool:
    """Profit (or margin) beside the revenue it is computed from. "The
    lowest-revenue orders have 90% less profit" restates profit = revenue
    minus costs; as a driver of either it says nothing."""
    return ((named(a, *_REVENUE_WORDS) and named(b, *_DERIVED_WORDS))
            or (named(b, *_REVENUE_WORDS) and named(a, *_DERIVED_WORDS)))


def is_obvious_pair(a, b) -> bool:
    """Two columns whose link follows from what they are."""
    return _is_tautological_pair(str(a), str(b)) or _is_accounting_pair(str(a), str(b))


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
        # Not chance: a "strong" r on a dozen rows can be noise.
        if (c.get("strength") == "strong" and c.get("significant")
                and not is_obvious_pair(c["col_a"], c["col_b"])):
            return c
    return None


def _build_narrative_summary(
    df: pd.DataFrame, domain: str, confidence: float,
    deduped: List[Insight], corrs: List[Dict],
    attrition: Optional[AttritionAnalysis], raw: Dict, totals: Optional[Dict] = None,
) -> str:
    """
    Synthesises a single headline narrative claim instead of listing facts.
    Priority order for the headline: attrition signal > critical insight >
    strongest correlation > data quality. Supporting sentences follow,
    each connecting back to the headline rather than standing alone.
    """
    n_crit = sum(1 for i in deduped if i.severity == "critical")
    n_warn = sum(1 for i in deduped if i.severity == "warning")
    miss   = round(missing_pct(df), 1)
    n_rows = len(df)

    # ── HEADLINE: pick the single most important claim ─────────────────────
    headline = None

    if attrition is not None and attrition.rate > 0:
        headline = (
            f"{attrition.n_left:,} of {attrition.n_total:,} employees left — an "
            f"attrition rate of {attrition.rate:.1f}%."
        )
        # Who they are. It said "concentrated among a specific cohort"
        # whenever any factor differed, and never which; at a lower rate it
        # said only that "the findings break it down by group".
        lead = attrition.top_drivers[0] if attrition.top_drivers else None
        gap = next((i for i in deduped if i.category in ("department", "pay")), None)
        if lead and lead["type"] == "categorical":
            headline += (f" It is highest where '{lead['factor']}' is '{lead['worst_cat']}': "
                         f"{lead['worst_rate']:.0f}%, against {lead['best_rate']:.0f}% where "
                         f"it is '{lead['best_cat']}'.")
        elif lead:
            headline += (f" Leavers and stayers differ most on '{lead['factor']}': it "
                         f"{lead['detail']}.")
        elif gap:
            headline += f" {gap.problem}"
        else:
            headline += " No factor in this data clearly separates leavers from stayers."
    elif n_crit > 0:
        top_critical = next((i for i in deduped if i.severity == "critical"), None)
        if top_critical:
            headline = f"{top_critical.problem}"

    # A real business finding (even 'warning' severity) leads over a correlation.
    if headline is None:
        top_business = next(
            (i for i in deduped
             if i.severity in ("high", "warning")
             and i.category not in ("correlation", "data_quality")),
            None,
        ) or next((i for i in deduped if i.category == "segmentation"), None)
        if top_business is not None:
            headline = f"{top_business.problem}."
            headline = headline.replace("..", ".")

    # Of a statement the first thing to know is what was left over.
    if headline is None and CAME in df.columns:
        headline = next((i.problem for i in deduped if i.category == "cash flow"), None)

    # Only fall back to a correlation if it is NOT a mechanical tautology.
    if headline is None:
        mc = _first_meaningful_corr(corrs)
        if mc is not None:
            headline = (
                f"'{mc['col_a']}' and '{mc['col_b']}' show a strong "
                f"{mc['direction']} relationship (Spearman r={mc['r']:+.2f}), "
                f"sharing {mc['r']**2*100:.0f}% of their variation."
            )

    if headline is None and miss > 15:
        headline = (
            f"Data completeness is the primary concern: {miss:.1f}% of values "
            f"are missing across {n_rows:,} records, which will materially affect "
            f"any downstream analysis or modelling."
        )
    if headline is None:
        # Only claim a domain when detection is confident. Printing
        # "HR domain (detection confidence: 7%)" in a client PDF both
        # mislabels the data and advertises the uncertainty.
        _kind = {"hr": "HR", "ecommerce": "e-commerce"}.get(domain, domain)
        domain_phrase = (
            f" of {_kind} data" if confidence >= 0.4 and domain != "general" else ""
        )
        covered = held_totals(df) or count(n_rows, "record")
        headline = (
            f"This review covers {covered} and {len(df.columns)} columns"
            f"{domain_phrase}."
        )

    # ── SUPPORTING sentences — connect to headline, don't repeat it ────────
    support = []

    # Don't repeat attrition if the headline already covers it.
    if attrition is not None and headline and "attrition" not in headline.lower()[:80]:
        support.append(f"Attrition is {attrition.rate:.1f}%.")

    # Whether any matter: "No values are missing." stood between the finding
    # and what follows from it, a page before the section on data quality.
    if 5 < miss <= 15:
        support.append(f"{100-miss:.1f}% of cells are filled.")

    if "Spearman r=" not in (headline or ""):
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
             # Larger than chance once every pair tested is allowed for:
             # unchecked, a small file's chance pattern was summarised as
             # "'X' and 'Y' rise together".
             and c.get("significant")
             and not _is_tautological_pair(c["col_a"], c["col_b"])),
            None,
        )
        if top is not None and abs(top["r"]) >= 0.25:
            how = "rise together" if top["r"] > 0 else "move in opposite directions"
            support.append(
                f"'{top['col_a']}' and '{top['col_b']}' {how}{from_one_to_the_next(top)} "
                f"(r={top['r']:+.2f}, {top['strength']})."
            )

    if totals and totals["whole"]:
        # "Sales of 'Agra' fell 31%" is half of it where the total rose 18%.
        whole = " ".join(totals["whole"])
        said = headline.startswith("This review covers ") or any(
            headline.startswith(i.problem) for i in totals["insights"])
        headline = whole if said else whole + " " + headline
    return headline + (" " + " ".join(support) if support else "")


# ══════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════

def generate_story(df: pd.DataFrame) -> StoryReport:
    domain, confidence = detect_domain(df)
    cash = cash_insights(df)
    # More than planned is spending in a finance file unless a name says otherwise.
    df, plan, left_out = readable(df, otherwise=-1 if domain == "finance" else 0)

    num_cols  = df.select_dtypes(include="number").columns.tolist()
    all_stats = {col: col_stats(df[col]) for col in num_cols}
    all_stats = {k:v for k,v in all_stats.items() if v}

    corrs     = correlations(df)
    attrition = _run_attrition(df) if domain == "hr" else None

    # What was planned beside what came of it, whatever the file is about.
    planned = plan_insights(plan, *(("finance_budget", _detect_finance_cols(df)["cat"])
                                    if domain == "finance" else ()))

    if domain == "hr":
        raw = _insights_hr(df, all_stats, corrs, attrition)
    elif domain == "ecommerce":
        raw = _insights_ecommerce(df, all_stats, corrs)
    elif domain == "sales":
        raw = _insights_sales(df, all_stats, corrs)
    elif domain == "finance":
        raw = _insights_finance(df, all_stats, corrs)
    elif domain == "marketing":
        raw = _insights_marketing(df, all_stats, corrs)
    else:
        raw = _insights_general(df, all_stats, corrs, planned.get("compared", ()))
    totals = totals_insights(df)
    for key in ("insights", "findings", "risks", "actions"):
        raw[key] = cash[key] + planned.get(key, []) + totals.get(key, []) + list(raw.get(key, []))
    raw["opportunities"] = totals["opportunities"] + list(raw.get("opportunities", []))
    raw["compared"] = set(raw.get("compared", ())) | planned.get("compared", set()) | totals["compared"]
    # A sheet with a row a month is about where its figures went.
    moved = over_time_insights(df, raw["compared"])
    for key in ("insights", "findings", "risks", "opportunities"):
        raw[key] = list(raw.get(key, [])) + moved[key]
    raw["compared"] |= moved["compared"]
    raw["findings"] += left_out

    # Customers leaving, in any file that is not a workforce one: a churn
    # column used to be read only by the HR engine, in words about staff.
    if domain != "hr":
        from app.engines.domains.customer_analytics import customer_churn
        for key in ("findings", "risks", "opportunities", "insights"):
            raw.setdefault(key, [])
        customer_churn(df, raw["insights"], raw["findings"], raw["risks"],
                       raw["opportunities"])

    # A month that breaks from the ones before it matters whatever the data
    # is about; the general engine runs this check itself.
    if domain != "general":
        from app.engines.domains.general_depth import unusual_months
        for key in ("findings", "risks", "opportunities", "insights"):
            raw.setdefault(key, [])
        unusual_months(df, raw["insights"], raw["findings"], raw["risks"],
                       raw["opportunities"])

    # Top up from the general engine only where the domain engine came back
    # thin. Previously this merged unconditionally, which meant the general
    # findings were appended even to a rich HR/sales report (and duplicated
    # outright when the domain WAS general).
    if domain != "general":
        try:
            gen = _insights_general(df, all_stats, corrs, raw.get("compared", ()))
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

    # De-duplicate the flat string lists (identical findings never repeat)
    for key in ("findings", "risks", "opportunities"):
        seen_k, uniq = set(), []
        for item in raw.get(key, []):
            if item not in seen_k:
                seen_k.add(item)
                uniq.append(item)
        raw[key] = uniq

    insights = raw.get("insights",[])
    # The domain engines emit a richer severity ladder than this module
    # originally knew about ("high"/"medium"/"low"). Any severity missing
    # from this map sorts to 99 — i.e. HIGH-severity insights would have
    # been pushed below "info" ones and dropped off the top-6 list.
    sev_order = {"critical":0,"high":1,"warning":2,"medium":2,
                 "info":3,"low":3,"positive":4}
    insights  = sorted(insights, key=lambda x: sev_order.get(x.severity,99))

    # Deduplicate
    seen, deduped = set(), []
    for ins in insights:
        if ins.title not in seen:
            seen.add(ins.title)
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
    risks_flat    = raw["risks"][:6]
    opps_flat     = raw["opportunities"][:4]
    # No urgency label: it was assigned by list position — the first two
    # actions were "CRITICAL" whatever they were — and an action carries no
    # severity of its own to derive one from.
    actions_flat  = list(raw["actions"][:8])

    # Executive summary — a synthesised narrative that leads with the single
    # most important claim, not a count of how many issues were found. The
    # old template ("This N-row X dataset analysis identified N critical
    # issue(s) and N risk(s)…") said nothing a reader couldn't see from the
    # section headings, and reads as filler at the top of a paid report.
    n_crit = len(critical)
    try:
        exec_s = _build_narrative_summary(
            df=df, domain=domain, confidence=confidence,
            deduped=deduped, corrs=corrs, attrition=attrition, raw=raw, totals=totals)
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

    findings_flat = raw["findings"][:6]
    if not findings_flat and deduped:
        # The measured statement, not "CRITICAL: <card title>" — the label
        # is the card's job, and the title is printed again on the card.
        # A finding whose figures are all in the summary already ("98 of 500
        # employees left") was printed twice, one line apart.
        def _nums(t):
            return set(re.findall(r"\d[\d,.]*\d|\d", t))
        said = _nums(exec_s)
        findings_flat = [f for f in (str(ins.problem or ins.title).strip()
                                     for ins in deduped[:6])
                         if not (_nums(f) and _nums(f) <= said)]
    if not findings_flat:
        n_cat = len(df.select_dtypes(include=["object", "string"]).columns)
        miss_pct = round(missing_pct(df), 1)
        findings_flat = [
            "{:,} records × {} columns ({} numeric, {} categorical)".format(
                len(df), len(df.columns), len(num_cols), n_cat),
            "No values are missing." if miss_pct == 0 else
            "{:.1f}% of values are missing.".format(miss_pct),
        ]

    headline = critical[0].title if critical else (
        deduped[0].title if deduped else "No finding stands out")

    # Quality
    avg_miss = sum(st.get("missing_pct",0) for st in all_stats.values()) / max(len(all_stats),1)
    # Plain sentences: "GOOD — data suitable for reliable analysis." and
    # "MEDIUM — directional" read as a form being filled in, and called
    # 500 rows "directional".
    quality  = ("Almost nothing is missing ({:.1f}% of values blank).".format(avg_miss)
                if avg_miss < 5
                else "{:.1f}% of values are blank on average; each figure uses the rows "
                     "that have a value.".format(avg_miss)
                if avg_miss < 20
                else "{:.1f}% of values are blank — read the figures with care.".format(avg_miss))

    held = held_totals(df)
    conf = ("{} of totals: they show where the figures went, not why.".format(held) if held else
            "{:,} rows — enough for firm comparisons between groups.".format(len(df))
            if len(df) >= 300
            else "{:,} rows — enough for broad comparisons; small groups within it are "
                 "less certain.".format(len(df)) if len(df) >= 100
            else "Only {:,} rows — read the figures as indicative.".format(len(df)))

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
