"""
engines/health_engine.py — data-health scoring and niche insight cards
behind the client-facing Health Report.

Ported from dataforge-ai, where this logic lived inside the Streamlit
page (pages/11_Health_Report.py) rather than in a reusable module. It is
pure pandas/numpy — no UI framework — so it moves across unchanged apart
from the data_profiler import path.

compute_health() deliberately takes its headline score from
data_profiler.profile_dataset() rather than computing a second, independent
formula. Two different quality scores for the same file is a directly
client-visible contradiction when both PDFs are delivered together.

build_insights() returns plain dicts shaped
{tag, title, body, action, severity, border, bg, tag_color} — the contract
health_pdf_builder renders.
"""
from __future__ import annotations

import logging
from typing import Dict, List

import pandas as pd
from app.services.duplicates import repeated_rows
from app.services.wording import agree, count, once

logger = logging.getLogger(__name__)


from app.services import blanks  # noqa: E402
from app.services.stat_guards import HEADLINE_P, p_eq  # noqa: E402

def compute_health(df: pd.DataFrame) -> dict:
    rows, cols   = len(df), len(df.columns)
    missing_pct  = blanks.missing_pct(df)
    dup_pct      = repeated_rows(df).copies / max(rows, 1) * 100
    num_cols     = df.select_dtypes(include="number").columns.tolist()
    # The report's one outlier rule (app.engines.outliers), so this count
    # agrees with the profile and the cleaning log of the same file.
    from app.engines import outliers as _outliers
    outlier_cols = 0
    for c in num_cols:
        s = df[c].dropna()
        if len(s) > 10 and _outliers.mask(s).mean() > 0.05:
            outlier_cols += 1
    outlier_pct = outlier_cols / max(len(num_cols), 1) * 100

    # Headline score: SAME computation the Main Report uses
    # (core.data_profiler.profile_dataset), not a second independent
    # formula. Two different scores for the identical dataset (this used
    # to compute its own subtractive score here — 53/100 on one real
    # dataset — while the Main Report's completeness/dedup/column-health
    # formula gave 86/100 for the SAME file) is a direct, client-visible
    # contradiction between the two PDFs a client receives together.
    from app.engines.data_profiler import profile_dataset, quality_grade, quality_label
    try:
        score = float(profile_dataset(df).overall_quality_score)
    except Exception:
        logger.warning("profile_dataset() failed in compute_health — falling back "
                       "to a completeness-only estimate", exc_info=True)
        score = max(0.0, 100.0 - missing_pct)
    # One decimal, as the main report prints the same score. Rounded to a
    # whole number, 99.7 was printed "100/100" — a perfect score for a file
    # with gaps — while the main report said 99.7.
    score = round(max(score, 0.0), 1)

    # The main report's grade scale; the report's status colours
    # (report_theme), not a separate bright set.
    grade = quality_grade(score)
    label = quality_label(grade)
    color = {"A": "#067647", "B": "#475467", "C": "#B54708",
             "D": "#B54708", "F": "#B42318"}[grade]

    return {
        "score":       score,
        "grade":       grade,
        "label":       label,
        "color":       color,
        "missing_pct": round(missing_pct, 1),
        "dup_pct":     round(dup_pct, 1),
        "outlier_pct": round(outlier_pct, 1),
        "rows":        rows,
        "cols":        cols,
        "num_cols":    len(num_cols),
    }


def build_insights(df: pd.DataFrame, niche: str) -> list:
    insights = []

    def _ins(tag, title, body, action, severity):
        border, bg = _CARD_COLORS.get(severity, _CARD_COLORS["info"])
        return {"tag": tag, "title": title, "body": body, "action": action,
                "severity": severity, "border": border, "bg": bg, "tag_color": border}

    # Every card here states a measured figure. A gap between groups is
    # reported only when a significance test says it is larger than chance,
    # and no card names a cause or cites a source this dataset cannot back.
    # The cards this replaced quoted "Mercer 2024" and "McKinsey 2024" figures
    # nobody could trace, called a 6-point department gap with p=0.78 "the
    # highest attrition", and prescribed mentoring programmes and VIP tiers.
    from app.engines.chart_exporter import _measures, fmt
    from app.engines.domains.hr import (_exit_sentence, _find_left_mask,
                                        _segment_exit_rates, describe_rates,
                                        group_exit_gap, satisfaction_column)
    from app.services.columns import (cost_column, customer_column, named, order_column, pick,
                                      revenue_column)

    # ── Universal: skew ────────────────────────────────────
    from app.engines.outliers import is_discrete
    for c in _measures(df):              # all of them: "no measure is skewed" is said below
        if len(insights) == 3:
            break
        s = df[c].dropna()
        if len(s) < 10 or is_discrete(s):
            continue
        skew = float(s.skew())
        if abs(skew) > 2:
            insights.append(_ins(
                "DATA SKEW",
                "'{}' is heavily skewed: mean {}, median {}".format(c, fmt(s.mean()), fmt(s.median())),
                "A few {} values pull the average {} the typical value "
                "(skewness {:.1f}).".format("large" if skew > 0 else "small",
                                           "above" if skew > 0 else "below", skew),
                "Quote the median for '{}' when describing a typical record.".format(c),
                "info"
            ))
            insights[-1]["column"] = str(c)

    # ── HR-specific ────────────────────────────────────────
    if niche == "hr":
        left = _find_left_mask(df)
        sat_col = satisfaction_column(df)

        if left is not None and len(left):
            rate = float(left.mean() * 100)
            # Against SHRM's 2022 all-industry averages, not an unsourced band.
            if rate > 30:
                title = "Attrition is {:.1f}%, above SHRM's 2022 all-industry average".format(rate)
                body = ("{:,} of {:,} employees left: {:.1f} points above the 30% average "
                        "annual turnover SHRM reported across US industries for 2022 (23% "
                        "voluntary). Rates differ widely by sector.").format(
                            int(left.sum()), len(left), rate - 30)
            elif rate > 23:
                title = "Attrition is {:.1f}%, between SHRM's 2022 averages".format(rate)
                body = ("{:,} of {:,} employees left. SHRM's 2022 all-industry averages "
                        "were 23% voluntary and 30% total turnover (US); rates differ "
                        "widely by sector.").format(int(left.sum()), len(left))
            else:
                title = "Attrition is {:.1f}%, below SHRM's 2022 all-industry averages".format(rate)
                body = ("{:,} of {:,} employees left. SHRM's 2022 all-industry averages "
                        "were 23% voluntary and 30% total turnover (US); rates differ "
                        "widely by sector.").format(int(left.sum()), len(left))
            insights.append(_ins(
                "ATTRITION", title, body,
                "Interview recent leavers to learn why they left." if rate > 23 else
                "Keep tracking the rate by department so a rise shows early.",
                "warning" if rate > 30 else "info" if rate > 23 else "positive"
            ))

        if sat_col:
            from app.engines.domains.base import scale_bounds
            from app.engines.domains.hr import lowest_satisfaction, unit_column
            s = df[sat_col].dropna()
            lo, hi = scale_bounds(s)
            pct = (float(s.mean()) - lo) / (hi - lo) * 100 if hi > lo else 0.0
            by_dept, ask = lowest_satisfaction(df, unit_column(df), sat_col, lo, hi)
            insights.append(_ins(
                "EMPLOYEE SATISFACTION",
                "Satisfaction averages {:.0f}% of the scale".format(pct),
                "Mean {:.2f} on a {:.0f}–{:.0f} scale.".format(float(s.mean()), lo, hi) + by_dept,
                ask,
                "warning" if pct < 55 else "info"
            ))

        # Tenure cohorts: only when cohorts really leave at different rates.
        tenure_col = pick(df, "tenure", "years at company", "years with company",
                          "time spend company", "years of service", "length of service",
                          "seniority", kind="number", but=("level", "band", "grade"))
        years = None
        if tenure_col and left is not None:
            years = df[tenure_col] / (12 if named(tenure_col, "month") else
                                      365.25 if named(tenure_col, "day") else 1)
            if years.max() > 60:                 # months under a name that does not say so
                years = None
        if years is not None:
            cohorts = pd.cut(years, bins=[-0.01, 2, 5, float("inf")],
                             labels=["0–2 years", "3–5 years", "6+ years"])
            gap = group_exit_gap(cohorts, left)
            if gap and gap["p"] < HEADLINE_P:
                insights.append(_ins(
                    "TENURE",
                    "'{}' tenure leaves at {:.0f}%, against {:.0f}% for '{}'".format(
                        gap["worst"], gap["rates"].iloc[0], gap["rates"].iloc[-1], gap["best"]),
                    "Exit rate by tenure: {}. Chi-square p{}. The data shows when "
                    "people leave, not why.".format(describe_rates(gap), p_eq(gap["p"])),
                    "Ask leavers from the '{}' group what made them go.".format(gap["worst"]),
                    "warning"
                ))

        # Promotion: measured exit rates, not a cited multiplier. A yes/no
        # column only: 0 in "YearsSinceLastPromotion" is someone promoted this
        # year, and this card called them "without a recent promotion".
        promo_col = pick(df, "promotion", "promoted", but=("since", "date"),
                         where=lambda c: df[c].nunique() == 2)
        if promo_col and left is not None:
            p = df[promo_col]
            p = (pd.to_numeric(p, errors="coerce") if pd.api.types.is_numeric_dtype(p)
                 else p.astype(str).str.lower().isin(["yes", "true", "1"]).astype(float))
            exits = _segment_exit_rates(df, p == 0)
            if exits and exits[2] < HEADLINE_P and exits[0] > exits[1]:
                insights.append(_ins(
                    "PROMOTION",
                    "Employees without a recent promotion leave at {:.0f}%, against "
                    "{:.0f}%".format(exits[0], exits[1]),
                    "{:.1f}% of employees were promoted. {}".format(
                        float((p == 1).mean() * 100),
                        _exit_sentence("Those not promoted", exits)),
                    "Check whether the gap holds within each department and pay band "
                    "before treating promotion as a retention lever.",
                    "warning"
                ))

        # Low satisfaction is a risk of leaving only where that group is
        # measured to leave more.
        if sat_col and left is not None:
            from app.engines.domains.hr import low_satisfaction, low_satisfaction_now
            n_low, low_pct, _ = low_satisfaction_now(df, left)
            exits = _segment_exit_rates(df, low_satisfaction(df, sat_col)[0])
            if n_low and exits and exits[2] < HEADLINE_P and exits[0] > exits[1]:
                insights.append(_ins(
                    "FLIGHT RISK",
                    "{:,} current employees sit in the satisfaction group that leaves most".format(
                        n_low),
                    "{} {:,} current employees ({:.0f}%) score in that band.".format(
                        _exit_sentence("Employees in the bottom band of satisfaction", exits),
                        n_low, low_pct),
                    "Start retention conversations with this group.",
                    "warning"
                ))

    # ── SALES-specific ────────────────────────────────────
    elif niche == "sales":
        # The amounts of open and lost deals are not revenue.
        from app.engines.domains.pipeline import _status, detect_columns
        pipeline   = detect_columns(df)
        rev_col    = None if pipeline.usable else revenue_column(df)
        status_col = pipeline.stage

        if rev_col:
            s     = df[rev_col].dropna()
            total = float(s.sum())
            k     = max(1, int(len(s) * 0.1))
            conc  = float(s.nlargest(k).sum()) / total * 100 if total > 0 else 0
            insights.append(_ins(
                "CONCENTRATION",
                "The largest 10% of records bring in {:.0f}% of {}".format(conc, rev_col),
                "The largest {:,} of {:,} records total {} of {}.".format(
                    k, len(s), fmt(float(s.nlargest(k).sum())), fmt(total)),
                "Check whether these records come from a few customers; if they do, "
                "that dependence is the risk to manage.",
                "warning" if conc > 60 else "info"
            ))

        if status_col:
            s    = _status(df[status_col])
            won  = int((s == "won").sum())
            lost = int((s == "lost").sum())
            total = won + lost
            if total >= 20:
                win_rate = won / total * 100
                insights.append(_ins(
                    "WIN RATE",
                    "{:.0f}% of closed deals were won".format(win_rate),
                    "{:,} won and {:,} lost.".format(won, lost),
                    "Compare won and lost deals by region, product and rep to see "
                    "where the rate drops.",
                    "info"
                ))

    # ── E-COMMERCE-specific ──────────────────────────────
    elif niche == "ecommerce":
        # Not "price": in a product catalogue that is a list price, and the
        # card called it "average order". An order's lines are added up; the
        # average line was given as the average order.
        order_val_col = revenue_column(df)
        customer_col  = customer_column(df, at_least=20)
        order_col     = order_column(df)

        if order_val_col and (order_col or named(order_val_col, "order", "cart", "basket")):
            s = (df.groupby(order_col)[order_val_col].sum() if order_col
                 else df[order_val_col].dropna())
            insights.append(_ins(
                "ORDER VALUE",
                "Average order {}; median {}".format(fmt(s.mean()), fmt(s.median())),
                "The top 20% of orders average {}.".format(
                    fmt(s.nlargest(max(1, int(len(s) * 0.2))).mean())),
                "Use the median when quoting a typical order; the average is pulled "
                "up by the largest ones." if s.mean() > 1.2 * s.median() else
                "The average is a fair summary of a typical order here.",
                "info"
            ))

        if customer_col and order_val_col and customer_col != order_val_col:
            try:
                spend = df.groupby(customer_col)[order_val_col].sum()
                if len(spend) >= 20 and spend.sum() > 0:
                    k = max(1, int(len(spend) * 0.2))
                    top = float(spend.nlargest(k).sum() / spend.sum() * 100)
                    insights.append(_ins(
                        "CUSTOMER CONCENTRATION",
                        "The top 20% of customers bring in {:.0f}% of revenue".format(top),
                        "{:,} of {:,} customers account for {} of {}.".format(
                            k, len(spend), fmt(float(spend.nlargest(k).sum())),
                            fmt(float(spend.sum()))),
                        "Look at what these customers buy and how often they return; "
                        "losing a few of them would show directly in revenue.",
                        "warning" if top > 80 else "info"
                    ))
            except Exception:
                logger.warning("Health Report section failure", exc_info=True)

    # ── FINANCE-specific ─────────────────────────────────
    elif niche == "finance":
        rev_col, cost_col = revenue_column(df), cost_column(df)

        if rev_col and cost_col:
            rev    = float(df[rev_col].dropna().sum())
            cost   = float(df[cost_col].dropna().sum())
            if rev > 0:
                margin = (rev - cost) / rev * 100
                insights.append(_ins(
                    "MARGIN",
                    "'{}' less '{}' leaves {:.1f}% of revenue".format(rev_col, cost_col, margin),
                    once("Total {} {}, total {} {}.".format(rev_col, fmt(rev), cost_col, fmt(cost))),
                    "Break '{}' down by category to see which lines drive it.".format(cost_col),
                    "critical" if margin < 0 else "warning" if margin < 15 else "info"
                ))

    # ── Universal: Missing data risk ──────────────────────
    miss = blanks.missing(df).sum()
    bad_cols = miss[miss / len(df) > 0.3].sort_values(ascending=False)
    if len(bad_cols) > 0:
        col_list = ", ".join(
            ["'{}' ({:.0f}%)".format(c, miss[c]/len(df)*100) for c in bad_cols.index[:3]])
        worst_pct = float(bad_cols.iloc[0] / len(df))
        sev = "critical" if worst_pct > 0.5 else "warning"
        insights.append(_ins(
            "DATA QUALITY RISK",
            "{} {} >30% missing data".format(count(len(bad_cols), "column"),
                                             agree(len(bad_cols), "has", "have")),
            "Columns with the most gaps: {}. Their figures describe only the records that "
            "have a value.".format(col_list),
            "Find out why these values are missing before relying on the columns.",
            sev
        ))

    if not insights:
        insights.append(_ins(
            "DATA HEALTH",
            "Dataset is clean and analysis-ready",
            "No column is more than 30% empty and no measure is heavily skewed.",
            "No data-quality action is needed before analysis.",
            "positive"
        ))

    return insights


# ══════════════════════════════════════════════════════════
#  FULL INSIGHT SET  (domain engines + data-quality cards)
# ══════════════════════════════════════════════════════════

# The domain engines emit a richer severity ladder than the report's card
# renderer understands. Anything unmapped would fall back to "info" and be
# rendered as a neutral blue card, quietly demoting a critical finding.
# Card labels for categories whose code name reads badly once title-cased:
# the PDF printed "Ecommerce Rfm", "Finance Integrity" and "Marketing Cpa".
# A category not listed reads well as it is ("segmentation", "pay").
_TAG_LABELS = {
    "marketing_cpa": "Cost per Conversion", "marketing_roas": "Return on Ad Spend",
    "ecommerce_rfm": "Customer Value (RFM)", "ecommerce_retention": "Retention",
    "ecommerce_concentration": "Customer Concentration",
    "finance_budget": "Budget", "finance_trend": "Trend",
    "finance_structure": "Cost Structure", "finance_segment_loss": "Loss-making Segments",
    "finance_margin_stability": "Margin Stability", "finance_margin": "Margin",
    "finance_integrity": "Data Integrity", "finance_concentration": "Concentration",
    "sales_rep_performance": "Rep Performance", "rep_performance": "Rep Performance",
    "sales_cycle_outcome": "Sales Cycle", "sales_cycle": "Sales Cycle",
    "pipeline_risk": "Pipeline Risk", "pipeline_attainment": "Pipeline Attainment",
    "repeat_purchase": "Repeat Purchase", "customer_churn": "Churn",
    "category_performance": "Category Performance", "data_quality": "Data Quality",
    "quality": "Data Quality", "regional": "Regions", "department": "Departments",
    "rating": "Ratings", "target": "Targets", "mix": "Revenue Mix",
}

_SEVERITY_TO_CARD = {
    "critical": "critical",
    "high":     "critical",
    "warning":  "warning",
    "medium":   "warning",
    "info":     "info",
    "low":      "info",
    "positive": "positive",
}

_CARD_COLORS = {
    "critical": ("#B42318", "#FEF3F2"),
    "warning":  ("#B54708", "#FFFAEB"),
    "positive": ("#067647", "#ECFDF3"),
    "info":     ("#475467", "#F2F4F7"),
}


def _insight_to_card(ins) -> Dict:
    """Adapt a domains/*.Insight dataclass into the flat card dict the
    Health Report renders.

    The engines already write in Problem → Cause → Evidence → Action →
    Impact form, which maps cleanly onto the report's
    What → Why it matters → What to do layout.
    """
    severity = _SEVERITY_TO_CARD.get(str(ins.severity).lower(), "info")
    border, bg = _CARD_COLORS[severity]

    # Each part is its own sentence; joined bare, "…in the bottom band" ran
    # into "Not identifiable from…" with no full stop between them.
    def _sentence(p) -> str:
        p = str(p).strip()
        return p if p[-1:] in ".!?" else p + "."
    body = " ".join(_sentence(p) for p in (ins.problem, ins.cause, ins.evidence)
                    if p and str(p).strip())
    if ins.impact and str(ins.impact).strip():
        body = f"{body} {_sentence(ins.impact)}"

    cat = str(getattr(ins, "category", "") or severity)
    label = _TAG_LABELS.get(cat) or cat.replace("_", " ").title()
    return {"tag": label.upper(), "label": label,
            "topic": str(getattr(ins, "category", "") or ""),
            "title": str(ins.title), "body": body,
            "action": str(ins.action), "severity": severity,
            "border": border, "bg": bg, "tag_color": border,
            "confidence": str(getattr(ins, "confidence", "") or "")}


def build_report_payload(df: pd.DataFrame, niche: str,
                          max_cards: int = 12) -> Dict:
    """Everything the Health Report renders, in one call.

    The domain engines produce four distinct kinds of output — insight
    cards, key findings, risks and opportunities — and several analyses
    contribute only to the latter three. Finance, for example, emits 6
    findings, 2 risks and 2 opportunities alongside just 3 cards; the
    cost-concentration and budget-variance analyses produce no card at
    all. Rendering cards alone therefore threw most of the analysis away.

    Returning all four (plus the executive summary and recommended
    actions) is also what makes the output read like a consulting
    deliverable rather than a list of alerts.
    """
    payload: Dict = {
        "executive_summary": "",
        "insights": [],
        "key_findings": [],
        "risks": [],
        "opportunities": [],
        "actions": [],
    }

    story = None
    try:
        from app.engines.story_engine import generate_story
        story = generate_story(df)
        payload["executive_summary"] = story.executive_summary or ""
        payload["key_findings"] = list(story.key_findings or [])
        payload["risks"] = list(story.business_risks or [])
        payload["opportunities"] = list(story.opportunities or [])
        payload["actions"] = list(story.recommended_actions or [])
    except Exception:
        logger.warning("story engine failed while building the health report "
                       "payload — narrative sections will be empty",
                       exc_info=True)

    payload["insights"] = build_full_insights(df, niche, max_cards=max_cards, story=story)
    return payload


def build_full_insights(df: pd.DataFrame, niche: str, max_cards: int = 12,
                        story=None) -> List[Dict]:
    """Every insight the Health Report should carry, best-first.

    Sources, in priority order:
      1. the per-domain engines in app/engines/domains/ — the deep business
         analysis (regional gaps, loss-making segments, quota attainment,
         rep spread, cohort/retention effects, …)
      2. this module's own niche cards — data-quality angles the domain
         engines don't cover (skew warnings, "use median not mean", …)

    Previously the report used source 2 alone, which produced a single
    insight card for a sales/ecommerce/finance dataset even when the domain
    engine found several critical findings in the same file. A one-card
    report is not a deliverable a client will pay for.
    """
    cards: List[Dict] = []

    try:
        if story is None:       # the caller's story, so it is not built twice
            from app.engines.story_engine import generate_story
            story = generate_story(df)
        for ins in story.top_insights:
            cards.append(_insight_to_card(ins))
    except Exception:
        logger.warning("domain insight engines failed for the health report — "
                       "falling back to data-quality cards only", exc_info=True)

    # The niche cards restate the headline figures the domain engines
    # already cover — "Attrition at 19.6%" and "Attrition rate is 19.6%",
    # and satisfaction as 51% of the scale in one card and 61% in another,
    # measured two ways. Keep the domain engine's card for those topics.
    covered = {c.get("topic") for c in cards}
    topic_of = {"ATTRITION": "attrition", "EMPLOYEE SATISFACTION": "satisfaction",
                "CONCENTRATION": "revenue",
                "CUSTOMER CONCENTRATION": "ecommerce_concentration",
                "MARGIN": "finance_margin"}
    # A skew card for a measure a domain card already describes says the
    # same thing twice ("median 160, mean 183" on both).
    domain_text = " ".join("{} {}".format(c["title"], c["body"]) for c in cards)
    try:
        cards.extend(c for c in build_insights(df, niche)
                     if topic_of.get(c.get("tag")) not in covered
                     and not (c.get("tag") == "DATA SKEW"
                              and "'{}'".format(c.get("column")) in domain_text))
    except Exception:
        logger.warning("niche data-quality cards failed", exc_info=True)

    # De-duplicate on title; keep the first (domain engines rank higher).
    seen, unique = set(), []
    for c in cards:
        key = c["title"].strip().lower()
        if key not in seen:
            seen.add(key)
            unique.append(c)

    order = {"critical": 0, "warning": 1, "info": 2, "positive": 3}
    unique.sort(key=lambda c: order.get(c["severity"], 9))
    return unique[:max_cards]
