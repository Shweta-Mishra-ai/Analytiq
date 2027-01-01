"""
domains/marketing.py — campaign and channel performance.

A marketing export (one row per campaign, ad, day or channel) carries
spend, impressions, clicks, conversions and often revenue. The questions a
marketing lead asks of it are fixed: what did we spend and get, which
channels and campaigns earn their money and which lose it, where in the
funnel each one leaks, and where the next pound should go.

Method (the same rules a careful analyst applies):

  * Every rate is a ratio of totals. CTR is total clicks over total
    impressions, never the average of each row's CTR: averaging rates
    weights a campaign with 40 impressions like one with 4 million.
  * A ratio column the file already carries ("CTR", "ROAS") is not trusted
    over its components; it is recomputed from them.
  * A channel or campaign is ranked only with enough volume behind it, and
    differences in return, cost per conversion and conversion rate are told
    only when they are more than chance gives. Rows are what is counted: the
    clicks of one day and ad convert alike, so four million of them are not
    four million experiments (stat_guards.same_ratio).
  * The funnel is diagnosed stage by stage: a low click-through rate is a
    targeting or creative problem, a low conversion rate after the click
    is a landing-page or offer problem. They need different fixes.
  * Reallocation advice names its own limit: returns fall as spend rises,
    so a channel's past return is an upper bound for the next pound.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from app.engines.domains.base import build_insight
from app.services.columns import RATES, covered, event_date, pick, words
from app.services.stat_guards import HEADLINE_P, p_eq, same_ratio

logger = logging.getLogger(__name__)

MIN_SPEND_SHARE = 0.02    # a channel under 2% of spend is not ranked
# In a file with one row a campaign, the least its conversions vary by chance:
# twice as much as if each were independent of the others.
CLUSTERED = 2.0


@dataclass
class MarketingColumns:
    spend: Optional[str] = None
    impressions: Optional[str] = None
    clicks: Optional[str] = None
    conversions: Optional[str] = None
    revenue: Optional[str] = None
    channel: Optional[str] = None
    campaign: Optional[str] = None
    date: Optional[str] = None

    @property
    def usable(self) -> bool:
        # Something spent and something that came back.
        return bool(self.spend and (self.clicks or self.conversions or self.revenue))


def detect_columns(df: pd.DataFrame) -> MarketingColumns:
    rate = RATES + ("ctr", "cpc", "cpm", "cpa", "cpl", "roas", "roi", "unit")
    money = ("value", "revenue", "amount", "cost", "spend", "price")

    def number(*phrases, but=()):
        return pick(df, *phrases, kind="number", but=rate + but)

    cols = MarketingColumns(
        spend=number("spend", "spent", "cost", "budget", but=("revenue", "value")),
        impressions=number("impression", "impr", "view", "reach", but=money),
        clicks=number("click", but=money),
        conversions=number("conversion", "converted", "conv", "lead", "signup", "sign up",
                           "purchase", "acquisition", "install", "order", but=money),
        revenue=number("revenue", "conversion value", "purchase value", "order value",
                       "sales value", "sales amount", but=("spend", "cost"))
        or pick(df, "value", kind="number", where=lambda c: words(c) == ("value",)),
        channel=pick(df, "channel", "source", "medium", "platform", "network", kind="group"),
        campaign=pick(df, "campaign name", "campaign", "ad group", "adgroup", "adset", "ad set",
                      "ad name", "ad", kind="text", where=lambda c: 2 <= df[c].nunique() <= 500),
        date=event_date(df),
    )
    # "Sales" beside clicks is a number of sales when it stays below the
    # clicks, and money otherwise.
    sales = number("sales", "sale", but=money)
    if sales and not (cols.conversions and cols.revenue):
        few = cols.clicks and float(df[sales].sum()) <= float(df[cols.clicks].sum()) \
            and (df[sales].dropna() % 1 == 0).all()
        if few and not cols.conversions:
            cols.conversions = sales
        elif not few and not cols.revenue:
            cols.revenue = sales
    return cols


@dataclass
class GroupRow:
    name: str
    spend: float
    impressions: float = float("nan")
    clicks: float = float("nan")
    conversions: float = float("nan")
    revenue: float = float("nan")

    @property
    def ctr(self):
        return _ratio(self.clicks, self.impressions)

    @property
    def cvr(self):
        return _ratio(self.conversions, self.clicks)

    @property
    def cpc(self):
        return _ratio(self.spend, self.clicks)

    @property
    def cpm(self):
        r = _ratio(self.spend, self.impressions)
        return r * 1000 if np.isfinite(r) else r

    @property
    def cpa(self):
        return _ratio(self.spend, self.conversions)

    @property
    def roas(self):
        return _ratio(self.revenue, self.spend)


def _ratio(a, b) -> float:
    try:
        a, b = float(a), float(b)
    except (TypeError, ValueError):
        return float("nan")
    return a / b if np.isfinite(a) and np.isfinite(b) and b > 0 else float("nan")


@dataclass
class MarketingReport:
    columns: MarketingColumns
    total: GroupRow
    by_channel: List[GroupRow] = field(default_factory=list)
    by_campaign: List[GroupRow] = field(default_factory=list)
    period: str = ""


def _numbers(part: pd.DataFrame, col: str) -> pd.Series:
    return pd.to_numeric(part[col], errors="coerce").clip(lower=0)


def _sum(part: pd.DataFrame, col: Optional[str]) -> float:
    return float(_numbers(part, col).sum()) if col else float("nan")


def _row(name: str, part: pd.DataFrame, c: MarketingColumns) -> GroupRow:
    return GroupRow(name=str(name), spend=_sum(part, c.spend),
                    impressions=_sum(part, c.impressions), clicks=_sum(part, c.clicks),
                    conversions=_sum(part, c.conversions), revenue=_sum(part, c.revenue))


def _rows(df: pd.DataFrame, by: str, c: MarketingColumns) -> List[GroupRow]:
    """One row for each group, the one that spent most first."""
    of = {f: getattr(c, f) for f in ("spend", "impressions", "clicks", "conversions", "revenue")}
    sums = pd.DataFrame({f: _numbers(df, col) for f, col in of.items() if col}).groupby(
        df[by], observed=True).sum()
    none = dict.fromkeys(of, float("nan"))
    return sorted((GroupRow(name=str(k), **{**none, **row})
                   for k, row in sums.to_dict("index").items()), key=lambda r: -r.spend)


def analyse(df: pd.DataFrame, cols: Optional[MarketingColumns] = None) -> Optional[MarketingReport]:
    c = cols or detect_columns(df)
    if not c.usable:
        return None
    rep = MarketingReport(columns=c, total=_row("All", df, c))
    if c.channel:
        rep.by_channel = _rows(df, c.channel, c)
    if c.campaign and c.campaign != c.channel:
        rep.by_campaign = _rows(df, c.campaign, c)
    return rep


def _money(x: float) -> str:
    from app.engines.chart_exporter import fmt
    return fmt(x)


def _pct(x: float, digits=1) -> str:
    return ("{:.%df}%%" % digits).format(x * 100) if np.isfinite(x) else "n/a"


# ── insights ─────────────────────────────────────────────

def _summary_finding(rep: MarketingReport) -> str:
    t, c = rep.total, rep.columns
    parts = ["Spend {}".format(_money(t.spend))]
    if c.impressions and c.clicks:
        parts.append("{} impressions, {} clicks (CTR {})".format(
            _money(t.impressions), _money(t.clicks), _pct(t.ctr, 2)))
    if c.conversions:
        parts.append("{} conversions".format(_money(t.conversions)))
        if c.clicks:
            parts.append("conversion rate {}".format(_pct(t.cvr, 2)))
        parts.append("cost per conversion {}".format(_money(t.cpa)))
    if c.revenue:
        parts.append("revenue {} (ROAS {:.2f})".format(_money(t.revenue), t.roas))
    return "Marketing totals: " + " · ".join(parts) + "."


def _eligible(rows: List[GroupRow], total_spend: float) -> List[GroupRow]:
    return [r for r in rows if total_spend > 0 and r.spend / total_spend >= MIN_SPEND_SHARE]


def chances(df: pd.DataFrame, by: str, rows: List[GroupRow], c: MarketingColumns) -> Dict:
    """How easily chance alone gives differences like those between the ranked
    groups: p for "roas", "cpa" and "cvr", None where the file cannot say."""
    part = df[df[by].astype(str).isin([r.name for r in rows])]
    spend, names = _numbers(part, c.spend), part[by].astype(str)
    out = {"roas": None, "cpa": None, "cvr": None}
    conversions = _sum(part, c.conversions)
    if c.conversions:
        got = _numbers(part, c.conversions)
        out["cpa"] = same_ratio(got, spend, names, CLUSTERED)
        if c.clicks:
            out["cvr"] = same_ratio(got, _numbers(part, c.clicks), names, CLUSTERED)
    if c.revenue:
        # Orders differ in size as well: about twice the scatter of their number.
        each = _sum(part, c.revenue) / conversions if conversions > 0 else None
        out["roas"] = same_ratio(_numbers(part, c.revenue), spend, names,
                                 2 * CLUSTERED * each if each else None)
    return out


def _is_chance(p: Optional[float]) -> bool:
    return p is not None and p >= HEADLINE_P


def _chance_words(p: float) -> str:
    return ("no more than chance explains (p{})" if p >= 0.05 else
            "which chance may explain (p{})").format(p_eq(p))


def channel_insights(rep: MarketingReport, label: str, by: str, df: pd.DataFrame,
                     insights: List, findings: List, risks: List, opps: List) -> None:
    c, t = rep.columns, rep.total
    rows = rep.by_channel if by == c.channel else rep.by_campaign
    elig = _eligible(rows, t.spend)
    if len(elig) < 2:
        return
    p = chances(df, by, elig, c)

    # Return on spend: who earns it, who loses it.
    if c.revenue and np.isfinite(t.roas):
        ranked = sorted([r for r in elig if np.isfinite(r.roas)], key=lambda r: -r.roas)
        if len(ranked) >= 2:
            best, worst = ranked[0], ranked[-1]
            # Ten campaigns drawn from the same mix always range from a best
            # to a worst: neither is one to cut or to fund.
            alike = _is_chance(p["roas"])
            losing = [r for r in ranked if r.roas < 1 and not alike]
            lost_spend = sum(r.spend for r in losing)
            detail = " · ".join("{}: {:.2f} on {}".format(r.name, r.roas, _money(r.spend))
                                for r in ranked[:8])
            if losing:
                risks.append(
                    "{} returning less than they cost (ROAS below 1): {} — {} of spend, "
                    "{:.0f}% of the total.".format(
                        label.capitalize() + "s", ", ".join(r.name for r in losing[:5]),
                        _money(lost_spend), lost_spend / t.spend * 100))
            # Under-funded winners: a bigger share of revenue than of spend.
            if np.isfinite(t.revenue) and t.revenue > 0 and not alike:
                under = [r for r in ranked if r.roas >= 1.5 * t.roas
                         and r.spend / t.spend < r.revenue / t.revenue]
                for r in under[:2]:
                    opps.append(
                        "'{}' brings {:.0f}% of revenue on {:.0f}% of spend (ROAS {:.2f} "
                        "against {:.2f} overall): the first place to test more budget, "
                        "in steps, watching whether its return holds.".format(
                            r.name, r.revenue / t.revenue * 100, r.spend / t.spend * 100,
                            r.roas, t.roas))
            if alike:
                findings.append(
                    "Return on ad spend runs from {:.2f} to {:.2f} across {}s, {}.".format(
                        worst.roas, best.roas, label, _chance_words(p["roas"])))
            else:
                insights.append(build_insight(
                    title="Return on ad spend ranges from {:.2f} ({}) to {:.2f} ({})".format(
                        best.roas, best.name, worst.roas, worst.name),
                    problem="Across {}s with at least {:.0f}% of spend, every unit spent on "
                            "'{}' returned {:.2f} in revenue against {:.2f} on '{}'.".format(
                                label, MIN_SPEND_SHARE * 100, best.name, best.roas,
                                worst.roas, worst.name),
                    cause=("{} of spend went to {}s returning less than they cost."
                           .format(_money(lost_spend), label) if losing else
                           "Every ranked {} returned more than it cost.".format(label)),
                    evidence="ROAS (revenue ÷ spend, from totals) by {}: {}.".format(label, detail),
                    action="1. Move budget in steps from the lowest-ROAS {} to the highest and "
                           "re-measure after each step  2. Check that revenue is attributed the "
                           "same way for every {} before comparing  3. Keep a floor on "
                           "awareness channels judged on reach, not revenue".format(label, label),
                    impact="Returns fall as spend rises, so {:.2f} is the most the next unit "
                           "spent on '{}' can earn, not a promise.".format(best.roas, best.name),
                    severity="high" if losing and lost_spend / t.spend >= 0.2 else "warning"
                    if losing else "info",
                    category="marketing_roas"))

    # Cost per conversion and whether conversion rates truly differ.
    if c.conversions:
        ranked = sorted([r for r in elig if np.isfinite(r.cpa)], key=lambda r: r.cpa)
        if len(ranked) >= 2 and _is_chance(p["cpa"]):
            findings.append("Cost per conversion runs from {} to {} across {}s, {}.".format(
                _money(ranked[0].cpa), _money(ranked[-1].cpa), label, _chance_words(p["cpa"])))
        elif len(ranked) >= 2:
            best, worst = ranked[0], ranked[-1]
            shown = ranked if len(ranked) <= 6 else ranked[:3] + ranked[-3:]
            line = " · ".join("{}: {} per conversion".format(r.name, _money(r.cpa))
                              for r in shown)
            if len(ranked) > 6:
                line += ". The lowest and highest three of {} are shown".format(len(ranked))
            sig = ""
            if p["cvr"] is not None:
                sig = (" The conversion rates do not clearly differ (p{}); the cost gap comes "
                       "from cost per click." if _is_chance(p["cvr"]) else
                       " Conversion rates differ by more than chance (p{}).").format(p_eq(p["cvr"]))
            findings.append("Cost per conversion by {}: {}.{}".format(label, line, sig))
            if worst.cpa >= 2 * best.cpa:
                insights.append(build_insight(
                    title="'{}' pays {:.1f}x as much per conversion as '{}'".format(
                        worst.name, worst.cpa / best.cpa, best.name),
                    problem="A conversion cost {} through '{}' and {} through '{}'.".format(
                        _money(worst.cpa), worst.name, _money(best.cpa), best.name),
                    cause=_funnel_cause(worst, best, c, _is_chance(p["cvr"])),
                    evidence="Spend ÷ conversions from totals.{}".format(sig),
                    action="1. Cap '{}' bids or budget at the cost per conversion the "
                           "business can afford  2. Fix the funnel stage named above before "
                           "adding spend  3. Re-test after two weeks".format(worst.name),
                    impact="At the overall cost per conversion ({}), its {} of spend would "
                           "have bought about {} conversions instead of {}.".format(
                               _money(t.cpa), _money(worst.spend),
                               _money(worst.spend / t.cpa), _money(worst.conversions)),
                    severity="warning", category="marketing_cpa"))

    # Spend with nothing to show.
    if c.conversions:
        # Where five would have been due: none out of one expected is chance.
        dead = [r for r in rows if r.conversions == 0 and np.isfinite(t.cpa)
                and r.spend >= 5 * t.cpa]
        dead_spend = sum(r.spend for r in dead)
        if dead and dead_spend / t.spend >= 0.03:
            risks.append("{} with spend and no conversions: {} — {} ({:.0f}% of spend).".format(
                label.capitalize() + "s",
                ", ".join(r.name for r in sorted(dead, key=lambda r: -r.spend)[:5]),
                _money(dead_spend), dead_spend / t.spend * 100))


def _funnel_cause(worst: GroupRow, best: GroupRow, c: MarketingColumns,
                  convert_alike: bool = False) -> str:
    """Which funnel stage makes the expensive group expensive."""
    reasons = []
    if c.impressions and c.clicks and np.isfinite(worst.ctr) and np.isfinite(best.ctr) \
            and worst.ctr < 0.7 * best.ctr:
        reasons.append("its click-through rate is {} against {} (targeting or creative)"
                       .format(_pct(worst.ctr, 2), _pct(best.ctr, 2)))
    if c.clicks and not convert_alike and np.isfinite(worst.cvr) and np.isfinite(best.cvr) \
            and worst.cvr < 0.7 * best.cvr:
        reasons.append("fewer of its clicks convert, {} against {} (landing page or "
                       "offer)".format(_pct(worst.cvr, 2), _pct(best.cvr, 2)))
    if c.clicks and np.isfinite(worst.cpc) and np.isfinite(best.cpc) and worst.cpc > 1.3 * best.cpc:
        reasons.append("each click costs more, {} against {} (bidding or auction "
                       "competition)".format(_money(worst.cpc), _money(best.cpc)))
    if not reasons:
        return "No single funnel stage explains the gap; the costs compound across stages."
    return "Of the funnel stages: " + " · ".join(reasons) + "."


def _loses_overall(rep: MarketingReport, insights: List, risks: List) -> None:
    """All of the spend together brings back less than it cost, and no channel
    or campaign stands out as the one to blame."""
    t = rep.total
    if not (np.isfinite(t.roas) and t.roas < 1) or any(
            i.category == "marketing_roas" for i in insights):
        return
    title = "Ad spend brings back {:.2f} for every unit spent".format(t.roas)
    risks.append(title + ".")
    insights.append(build_insight(
        title=title,
        problem="{} of spend brought in {} of revenue, {} less than it cost.".format(
            _money(t.spend), _money(t.revenue), _money(t.spend - t.revenue)),
        cause=("No channel or campaign clearly does better than the others, so look at what "
               "they share: the offer, the price, the landing page and how revenue is counted."
               if any(len(_eligible(rows, t.spend)) >= 2
                      for rows in (rep.by_channel, rep.by_campaign)) else
               "The file does not compare channels or campaigns, so it cannot show which part "
               "loses."),
        evidence="ROAS (revenue ÷ spend, from totals): {:.2f}.".format(t.roas),
        action="1. Check that repeat purchases and sales outside the tracking are counted  "
               "2. Test the offer and the landing page on a small budget  3. Raise spend only "
               "once a test returns more than it costs",
        impact="Unless these customers bring in more later, every unit spent loses {:.2f}.".format(
            1 - t.roas),
        severity="high" if t.roas < 0.8 else "warning", category="marketing_roas"))


def trend_insight(df: pd.DataFrame, rep: MarketingReport, insights: List,
                  findings: List, risks: List) -> None:
    """Latest complete month against the one before, for cost per
    conversion and ROAS. Months only partly covered are left out."""
    c = rep.columns
    if not c.date or not (c.conversions or c.revenue):
        return
    d = pd.to_datetime(df[c.date], errors="coerce")
    if d.notna().sum() < 20:
        return
    month = d.dt.to_period("M")
    first, last = covered(d)
    months = [m for m in sorted(month.dropna().unique()) if first <= m <= last]
    if len(months) < 2:
        return
    cur, prev = months[-1], months[-2]
    rc, rp = _row(str(cur), df[month == cur], c), _row(str(prev), df[month == prev], c)
    lines = []
    if c.conversions and np.isfinite(rc.cpa) and np.isfinite(rp.cpa):
        ch = (rc.cpa - rp.cpa) / rp.cpa * 100
        lines.append("cost per conversion {} ({:+.0f}% on {})".format(
            _money(rc.cpa), ch, prev.strftime("%b %Y")))
        # A 20% rise was a risk however much this account's cost per
        # conversion usually moves. With a channel mix that shifts month to
        # month, swings of 100%+ were ordinary and every one was printed as
        # a risk. Against at least six earlier month-on-month changes, a
        # rise is a risk only beyond nine in ten of them.
        history = []
        for a, b in zip(months[:-2], months[1:-1]):
            ra, rb = _row(str(a), df[month == a], c), _row(str(b), df[month == b], c)
            if np.isfinite(ra.cpa) and np.isfinite(rb.cpa) and ra.cpa > 0:
                history.append(abs(rb.cpa - ra.cpa) / ra.cpa * 100)
        usual = float(np.percentile(history, 90)) if len(history) >= 6 else None
        if ch >= 20 and (usual is None or ch > usual):
            risks.append("Cost per conversion rose {:.0f}% in {} against {}{}.".format(
                ch, cur.strftime("%b %Y"), prev.strftime("%b %Y"),
                " — more than nine in ten of its earlier monthly moves (up to {:.0f}%)"
                .format(usual) if usual is not None else
                " (only {} earlier months to judge whether that is unusual)".format(
                    len(history) + 1)))
        elif ch >= 20:
            lines[-1] += ", within its usual month-to-month swing (up to {:.0f}%)".format(usual)
    if c.revenue and np.isfinite(rc.roas) and np.isfinite(rp.roas):
        lines.append("ROAS {:.2f} (from {:.2f})".format(rc.roas, rp.roas))
    if lines:
        findings.append("In {}, the latest complete month: {}.".format(
            cur.strftime("%b %Y"), " · ".join(lines)))


def run_marketing(df: pd.DataFrame, insights: List, findings: List, risks: List,
                  opps: List) -> Optional[MarketingReport]:
    try:
        rep = analyse(df)
    except Exception:
        logger.warning("marketing analysis failed", exc_info=True)
        return None
    if rep is None:
        return None
    findings.append(_summary_finding(rep))
    c = rep.columns
    if rep.by_channel:
        channel_insights(rep, "channel", c.channel, df, insights, findings, risks, opps)
    if rep.by_campaign:
        channel_insights(rep, "campaign", c.campaign, df, insights, findings, risks, opps)
    _loses_overall(rep, insights, risks)
    try:
        trend_insight(df, rep, insights, findings, risks)
    except Exception:
        logger.warning("marketing trend failed", exc_info=True)
    return rep


def _insights_marketing(df: pd.DataFrame, stats: Dict, corrs: List) -> Dict:
    insights, findings, risks, opps = [], [], [], []
    rep = run_marketing(df, insights, findings, risks, opps)
    # Channels are compared above by what each unit spent brings; clicks per
    # row only say on which the most was spent.
    c = rep.columns if rep else None
    return {"insights": insights, "findings": findings, "risks": risks,
            "opportunities": opps, "actions": [],
            "compared": {(g, m) for g in (c.channel, c.campaign) if g
                         for m in (c.spend, c.impressions, c.clicks, c.conversions, c.revenue)
                         if m} if c else set()}
