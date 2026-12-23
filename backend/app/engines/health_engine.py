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
import re
from typing import Dict, List

import pandas as pd

from app.engines.statistics import far_out

logger = logging.getLogger(__name__)


# Above this share of exact duplicate rows the file describes far fewer
# records than it appears to, and no figure computed from it is about
# the population it claims to cover.
RUINOUS_DUPLICATE_PCT = 50.0


def _blocking_defect(df, dup_pct: float) -> str:
    """A single fault bad enough that no grade above the floor is honest.

    Returns the reason in plain words, or "" when there is none.

    Order matters. A file whose columns never vary also has ~100% duplicate
    rows, so the duplicate test would fire first and report the symptom
    ("98% of the rows are exact duplicates") instead of the cause ("no
    column varies"). The narrower diagnosis is checked first so the reader
    is told the thing that is actually wrong.
    """
    if len(df) == 0 or len(df.columns) == 0:
        return ("This file has no data to assess — {:,} rows across {:,} "
                "columns.".format(len(df), len(df.columns)))

    varying = [c for c in df.columns if df[c].dropna().nunique() > 1]
    if not varying:
        return ("No column in this file varies — every row holds the same "
                "values, or the columns are empty. There is nothing here "
                "to compare, rank or model.")

    if dup_pct > RUINOUS_DUPLICATE_PCT:
        distinct = len(df) - int(df.duplicated().sum())
        # `distinct` is always at least 2 here: one distinct row means every
        # column is constant, and the no-variation check above has already
        # returned by then. So the plural never needs a singular form.
        return ("{:.0f}% of the rows are exact duplicates — this file "
                "describes {:,} distinct records, not {:,}. Averages, "
                "counts and correlations computed from it repeat those "
                "records rather than measuring a population.".format(
                    dup_pct, distinct, len(df)))

    return ""


def compute_health(df: pd.DataFrame) -> dict:
    rows, cols   = len(df), len(df.columns)
    missing_pct  = (df.isna().sum().sum() / max(df.size, 1)) * 100
    dup_pct      = df.duplicated().sum() / max(rows, 1) * 100
    num_cols     = df.select_dtypes(include="number").columns.tolist()
    # Use 1.5x IQR — the SAME threshold the analysis report and data_profiler
    # use. The old 3x IQR found almost nothing, so every dataset scored a
    # non-credible 100/100 while the same report elsewhere listed outlier
    # warnings. A skewed column also dents column health.
    outlier_cols = 0
    skewed_cols  = 0
    for c in num_cols:
        s = df[c].dropna()
        if len(s) > 10:
            if far_out(s).mean() > 0.05:
                outlier_cols += 1
            try:
                if abs(float(s.skew())) > 1.5:
                    skewed_cols += 1
            except Exception:
                logger.warning("skew calc failed for column '%s'", c, exc_info=True)
    outlier_pct = outlier_cols / max(len(num_cols), 1) * 100

    # Headline score: SAME computation the Main Report uses
    # (core.data_profiler.profile_dataset), not a second independent
    # formula. Two different scores for the identical dataset (this used
    # to compute its own subtractive score here — 53/100 on one real
    # dataset — while the Main Report's completeness/dedup/column-health
    # formula gave 86/100 for the SAME file) is a direct, client-visible
    # contradiction between the two PDFs a client receives together.
    from app.engines.data_profiler import profile_dataset
    try:
        score = float(profile_dataset(df).overall_quality_score)
    except Exception:
        logger.warning("profile_dataset() failed in compute_health — falling back "
                       "to a completeness-only estimate", exc_info=True)
        score = max(0.0, 100.0 - missing_pct)
    # One decimal, matching what the analysis PDF prints. Rounding to a
    # whole number here made the health card read "100 / 100" beside a
    # report that said "99.7 / 100" for the same file — one number, two
    # spellings, delivered together.
    score = max(round(float(score), 1), 0.0)

    grade_map = [(90,"A+","Excellent","#22d3a5"),
                 (80,"A", "Very Good","#42b983"),
                 (70,"B+","Good",     "#60a5fa"),
                 (60,"B", "Fair",     "#fbbf24"),
                 (50,"C", "Needs Work","#f97316"),
                 (0, "D", "Poor",    "#ef4444")]
    grade, label, color = next(
        (g, ln, c) for thresh, g, ln, c in grade_map if score >= thresh)

    # The score weights completeness at 60%, so a file that is almost
    # entirely duplicate rows still scored 71 and was graded "B+ Good" on
    # a client-facing report. It was not good: 1,950 of its 2,000 rows
    # were exact copies, and every average, count and correlation drawn
    # from it described the same fifty records over and over.
    #
    # The score itself is left alone — it is the same number the main
    # report prints, and a second, different score for one dataset is the
    # contradiction this function exists to avoid. What changes is the
    # grade, which is a judgement, and judgements have floors. A single
    # ruinous dimension caps the grade whatever the weighted average says,
    # and the reason is returned so the two can be reconciled in words.
    blocking = _blocking_defect(df, dup_pct)
    if blocking:
        grade, label, color = "D", "Poor", "#ef4444"

    return {
        "blocking_defect": blocking,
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


def build_insights(df: pd.DataFrame, niche: str = "general") -> list:
    """What can be said of the data as data: skew, and columns with gaps.

    There were cards here for people, sales, shops and accounts as well.
    They repeated what the domain engines find, less carefully: dollars on
    files that never said dollars, an average order value taken from the
    unit price, "3x more likely to leave" out of nowhere.
    """
    insights = []
    def _ins(tag, title, body, action, severity):
        # FIX: use rgba with low alpha so cards are visible on both light and dark Streamlit themes.
        # Hardcoded light hex (#fef2f2, #eff6ff etc.) vanish on dark backgrounds.
        COLOR = {
            "critical": ("#ef4444", "rgba(239,68,68,0.08)"),
            "warning":  ("#f97316", "rgba(249,115,22,0.08)"),
            "positive": ("#22d3a5", "rgba(34,211,165,0.08)"),
            "info":     ("#3b82f6", "rgba(59,130,246,0.08)"),
        }
        border, bg = COLOR.get(severity, ("#3b82f6", "rgba(59,130,246,0.08)"))
        return {"tag": tag, "title": title, "body": body, "action": action,
                "severity": severity, "border": border, "bg": bg, "tag_color": border}

    # ── Universal: skew check ──────────────────────────────
    num_cols = df.select_dtypes(include="number").columns.tolist()
    for c in num_cols[:3]:
        s = df[c].dropna()
        if len(s) < 10:
            continue
        skew = float(s.skew()) if len(s) > 3 else 0
        if abs(skew) > 2:
            direction = "right" if skew > 0 else "left"
            diff_pct = abs(s.mean() - s.median()) / max(s.std(), 0.001) * 100
            insights.append(_ins(
                "DATA SKEW",
                "'{}' is heavily skewed (skew={:.2f})".format(c, skew),
                "The distribution of **{}** is {}-skewed. Mean ({:.2f}) differs from Median ({:.2f}) by {:.0f}%. Averages in reports based on this column may be misleading.".format(c, direction, s.mean(), s.median(), diff_pct),
                "Use median for '{}' in client reports, not mean.".format(c),
                "warning"
            ))

    # ── Universal: Missing data risk ──────────────────────
    miss = df.isna().sum()
    bad_cols = miss[miss / len(df) > 0.3].sort_values(ascending=False)
    if len(bad_cols) > 0:
        col_list = ", ".join(
            ["'{}' ({:.0f}%)".format(c, miss[c]/len(df)*100) for c in bad_cols.index[:3]])
        worst_pct = float(bad_cols.iloc[0] / len(df))
        sev = "critical" if worst_pct > 0.5 else "warning"
        insights.append(_ins(
            "DATA QUALITY RISK",
            "{} column(s) have >30% missing data".format(len(bad_cols)),
            "Columns with high missing rates: **{}**. Any analysis or model trained on these columns will be statistically unreliable.".format(col_list),
            "Either impute with domain-appropriate values, or exclude from client-facing insights.",
            sev
        ))

    return insights


# ══════════════════════════════════════════════════════════
#  FULL INSIGHT SET  (domain engines + data-quality cards)
# ══════════════════════════════════════════════════════════

# The domain engines emit a richer severity ladder than the report's card
# renderer understands. Anything unmapped would fall back to "info" and be
# rendered as a neutral blue card, quietly demoting a critical finding.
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
    "critical": ("#ef4444", "rgba(239,68,68,0.08)"),
    "warning":  ("#f97316", "rgba(249,115,22,0.08)"),
    "positive": ("#22d3a5", "rgba(34,211,165,0.08)"),
    "info":     ("#3b82f6", "rgba(59,130,246,0.08)"),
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

    body_parts = [p for p in (ins.problem, ins.cause, ins.evidence) if p]
    body = " ".join(str(p).strip() for p in body_parts)
    if ins.impact:
        body = f"{body} Impact: {str(ins.impact).strip()}"

    tag = str(getattr(ins, "category", "") or severity).upper().replace("_", " ")
    return {"tag": tag, "title": str(ins.title), "body": body,
            "action": str(ins.action), "severity": severity,
            "border": border, "bg": bg, "tag_color": border,
            "confidence": str(getattr(ins, "confidence", "") or ""),
            # The same, part by part, for the page that sets it out.
            "parts": {k: str(getattr(ins, k, "") or "")
                      for k in ("problem", "cause", "evidence", "impact")}}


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

    payload["insights"] = build_full_insights(df, niche, max_cards=max_cards,
                                              story=story)
    return payload


def build_full_insights(df: pd.DataFrame, niche: str, max_cards: int = 12,
                        story=None) -> List[Dict]:
    """Every insight the Health Report should carry, best-first.

    Sources, in priority order:
      1. the per-domain engines in app/engines/domains/ — the deep business
         analysis (regional gaps, loss-making segments, quota attainment,
         rep spread, cohort/retention effects, …)
      2. this module's own cards — data-quality angles the domain
         engines don't cover (skew warnings, "use median not mean", …)

    Previously the report used source 2 alone, which produced a single
    insight card for a sales/ecommerce/finance dataset even when the domain
    engine found several critical findings in the same file. A one-card
    report is not a deliverable a client will pay for.
    """
    cards: List[Dict] = []

    try:
        if story is None:
            from app.engines.story_engine import generate_story
            story = generate_story(df)
        for ins in story.top_insights:
            cards.append(_insight_to_card(ins))
    except Exception:
        logger.warning("domain insight engines failed for the health report — "
                       "falling back to data-quality cards only", exc_info=True)

    try:
        cards.extend(build_insights(df, niche))
    except Exception:
        logger.warning("niche data-quality cards failed", exc_info=True)

    if not cards:
        border, bg = _CARD_COLORS["positive"]
        cards.append({
            "tag": "DATA HEALTH", "title": "Nothing in this file needs action",
            "body": "No measure separates the groups in this file by more "
                    "than chance would, and no column has gaps or a shape "
                    "that would mislead a reader.",
            "action": "Add a column that could explain the measures, or a "
                      "longer period, and run the report again.",
            "severity": "positive", "border": border, "bg": bg,
            "tag_color": border})

    unique = _drop_restated(cards)
    order = {"critical": 0, "warning": 1, "info": 2, "positive": 3}
    unique.sort(key=lambda c: order.get(c["severity"], 9))
    return unique[:max_cards]


# Words that appear in almost every finding and so identify none of them.
_NOISE = {
    "the", "and", "for", "with", "vs", "versus", "against", "at", "in",
    "of", "is", "are", "has", "have", "than", "from", "over", "under",
    "best", "worst", "highest", "lowest", "most", "least", "top", "bottom",
    "rate", "rates", "average", "averages", "mean", "median", "total",
    "per", "out", "sits", "sit", "runs", "run", "band", "records", "data",
    "this", "that", "one", "two", "concentration", "risk",
}


def _subject_words(title: str) -> set:
    """The words in a finding that say what it is about."""
    lowered = re.sub(r"[^a-z0-9\s]", " ", str(title).lower())
    return {w for w in lowered.split() if len(w) >= 3 and w not in _NOISE
            and not w.isdigit()}


def _headline_number(title: str):
    """The largest percentage in a finding, to the nearest point.

    Two engines reporting the same gap disagree on the rounding — 28%
    from one and 27.6% from the other — so the comparison has to be as
    coarse as a reader's memory of the number.
    """
    values = [float(m) for m in re.findall(r"(\d+(?:\.\d+)?)\s*%", str(title))]
    return round(max(values)) if values else None


def _drop_restated(cards: List[Dict]) -> List[Dict]:
    """Keep one card per finding, not one per phrasing.

    An HR report carried the same fact three times:

        'Support' Department: 28% Attrition vs 12% Best
        Highest attrition: Department 'Support' at 27.6% against 11.9%
        'Support' has the highest attrition: 27.6%

    — the domain engine, the shared outcome pass and this module's own
    niche cards, each having found it independently. Matching on the
    exact title, as this did, treats three spellings of one number as
    three findings, and a reader does not read that as corroboration.

    Two cards are the same finding when they agree on the headline
    percentage AND share at least two subject words. Either alone is too
    weak: a file can hold two unrelated 28% figures, and "attrition"
    appears in every card of an HR report.
    """
    kept: List[Dict] = []
    seen_exact = set()
    for card in cards:
        title = str(card.get("title", "")).strip()
        exact = title.lower()
        if exact in seen_exact:
            continue
        number = _headline_number(title)
        words = _subject_words(title)
        restated = False
        for other in kept:
            if number is None or _headline_number(other["title"]) != number:
                continue
            if len(words & _subject_words(other["title"])) >= 2:
                restated = True
                break
        if restated:
            continue
        seen_exact.add(exact)
        kept.append(card)
    return kept
