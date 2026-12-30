"""
core/engines/sales.py — Sales Performance domain engine.
Single responsibility: revenue, quota, margin, and rep performance insights.
"""
from __future__ import annotations
import logging
from typing import Dict, List

import pandas as pd

from app.engines.domains.base import build_insight
from app.engines.domains.pipeline import deal_dates, detect_columns, run_pipeline
from app.engines.domains.sales_performance import find_rep_col, run_sales_performance
from app.engines.domains.separates import describe, factors, where_to_look
from app.engines.industry_benchmarks import lookup_benchmark
from app.services.columns import (RATES, cost_column, customer_column, named,
                                  order_column, pick, profit_column, revenue_column, words)
from app.services.stat_guards import gap_pct as pct_gap

logger = logging.getLogger(__name__)


from app.services.stat_guards import HEADLINE_P, p_eq  # noqa: E402

def _sales_cycle_insights(df: pd.DataFrame, insights: List, findings: List,
                          risks: List, opps: List) -> None:
    """Sales Cycle Length — days from opportunity open to close. Not a
    column that exists in most datasets; derived from two date columns.
    This is the single most commonly-requested sales KPI that wasn't
    computed anywhere in the app before.
    """
    start_col, end_col = deal_dates(df)
    if not start_col or not end_col:
        return

    try:
        cycle_days = (df[end_col] - df[start_col]).dt.days
        # Only positive, plausible cycles — negative means data-entry error
        # (closed before opened), and >2 years is almost always a bad join
        # or a placeholder date rather than a real sales cycle.
        cycle_days = cycle_days[(cycle_days > 0) & (cycle_days <= 730)]
        if len(cycle_days) < 10:
            return

        mean_cycle = float(cycle_days.mean())
        med_cycle  = float(cycle_days.median())
        p90_cycle  = float(cycle_days.quantile(0.9))

        findings.append(
            "Sales cycle: median {:.0f} days ({} to {}), 90th percentile {:.0f} days.".format(
                med_cycle, start_col, end_col, p90_cycle))

        bm = lookup_benchmark("sales", "sales_cycle_days")
        bm_text = ""
        if bm:
            if med_cycle < bm.low:
                bm_text = (" This is faster than the {:.0f}-{:.0f} day general guidance range "
                          "— worth confirming deals aren't being rushed or "
                          "under-qualified.").format(bm.low, bm.high)
            elif med_cycle > bm.high:
                bm_text = (" This is longer than the {:.0f}-{:.0f} day general guidance range "
                          "— worth investigating where deals are stalling.").format(
                              bm.low, bm.high)
            else:
                bm_text = " This falls within the {:.0f}-{:.0f} day general guidance range.".format(
                    bm.low, bm.high)

        insights.append(build_insight(
            title="Sales Cycle: {:.0f} Days Median ({:.0f} at 90th Percentile)".format(
                med_cycle, p90_cycle),
            problem="Median time from {} to {} is {:.0f} days.".format(
                start_col, end_col, med_cycle),
            cause="Cycle length reflects deal complexity, qualification quality, and "
                  "how many approval steps a deal goes through — not measured directly here.",
            evidence="n={:,} deals with a valid cycle. Mean={:.1f}, median={:.0f}, "
                     "90th percentile={:.0f} days.{}".format(
                         len(cycle_days), mean_cycle, med_cycle, p90_cycle, bm_text),
            action="1. Segment cycle length by deal size and rep — find where it's "
                   "concentrated  2. Map the stages where deals sit longest  "
                   "3. Compare cycle length for won vs lost deals if outcome data exists",
            impact="Shortening the median cycle by even a few days compounds across every "
                   "deal in the pipeline — worth tracking as a trend, not just a snapshot.",
            severity="info", category="sales_cycle"
        ))

        if bm and med_cycle > bm.high * 1.5:
            risks.append(
                "Sales cycle (median {:.0f} days) is well above the {:.0f}-{:.0f} day general "
                "guidance range — deals may be stalling somewhere in the process.".format(
                    med_cycle, bm.low, bm.high))
    except Exception:
        logger.warning("sales cycle length analysis failed", exc_info=True)


def _fmt_money(x: float) -> str:
    from app.engines.chart_exporter import fmt
    return fmt(float(x))


def _shares(totals: pd.Series, most: int = 5) -> str:
    """'South' 41%, 'North' 20%, … — the largest first."""
    top = (totals.sort_values(ascending=False) / totals.sum() * 100).iloc[:most]
    return ", ".join("'{}' {:.0f}%".format(k, v) for k, v in top.items())


_REGION = {"region", "territory", "zone", "area", "state", "country", "sales", "customer", "ship",
           "shipping", "billing", "store", "name", "province", "district", "order", "code"}


def _sizes(df: pd.DataFrame, rev_col: str):
    """(what one sale is, what each came to). The lines of an order are one
    transaction. A file with a row per customer is about customers, and a
    row for a shop's day is neither: both were called transactions."""
    amounts = pd.to_numeric(df[rev_col], errors="coerce")
    order, who = order_column(df), customer_column(df)
    if order:
        return "transaction", amounts.groupby(df[order]).sum()
    if who and df[who].nunique() >= 0.98 * df[who].notna().sum():
        return "customer", amounts.dropna()
    return "record", amounts.dropna()


def _insights_sales(df: pd.DataFrame, stats: Dict, corrs: List) -> Dict:
    findings, risks, opps, actions = [], [], [], []
    insights = []
    compared = set()                 # (grouping, measure) a card below tells of
    revenue_concentrated = False

    rev_col    = revenue_column(df)
    profit_col = profit_column(df) or pick(df, "margin", kind="number")
    target_col = pick(df, "target", "quota", "goal", kind="number", but=RATES)
    # "StateHoliday" is no region: every word of the name has to be about one.
    region_col = pick(df, "region", "territory", "zone", "area", "state", "country",
                      kind="group", where=lambda c: set(words(c)) <= _REGION)
    # "Forecast Category" and "Stage" describe the deal's status, and a
    # customer segment who bought: neither is what was sold.
    product_col = pick(df, "product category", "category", "product line", "item type",
                       "product", "brand", "segment", kind="group",
                       but=("forecast", "stage", "status", "customer"))
    rep_col    = find_rep_col(df)
    # Rows are what is counted below. An order of five lines is one
    # transaction: "771 of 3,000 transactions" was said of 1,400 orders.
    order = order_column(df)
    line = ("record" if not order else
            "transaction" if df[order].dropna().is_unique else "order line")

    # An opportunity export's amounts include open and lost deals, so they
    # are not revenue; the pipeline engine reports won value instead.
    pipeline = detect_columns(df)
    is_pipeline = pipeline.usable

    # ── Revenue Analysis ───────────────────────────────────
    if rev_col and rev_col in stats and not is_pipeline:
        unit, sizes = _sizes(df, rev_col)
        skew, mean, med = float(sizes.skew()), float(sizes.mean()), float(sizes.median())

        # Concentration is measured, not read off the skew: a skewed column
        # can still have revenue spread over many transactions. This said
        # "few large deals ... (Pareto effect)" at skew 1.3 for data whose
        # top fifth of transactions held well under half the revenue.
        pos = sizes[sizes > 0].sort_values(ascending=False)
        top_n = max(1, int(round(len(pos) * 0.2)))
        top_share = float(pos.iloc[:top_n].sum() / pos.sum() * 100) if pos.sum() > 0 else 0.0
        concentrated = top_share >= 60
        revenue_concentrated = concentrated

        insights.append(build_insight(
            title="Revenue per {}: median {}, mean {}".format(
                unit, _fmt_money(med), _fmt_money(mean)),
            problem=("Half of all {}s are below {}; the mean, {}, is pulled "
                     "up by the largest. ".format(unit, _fmt_money(med), _fmt_money(mean))
                     if skew > 1 else
                     "Mean and median are close, so {} sizes are fairly even. ".format(unit))
                    + ("Revenue is concentrated in the largest {}s.".format(unit)
                       if concentrated else
                       "Revenue is not concentrated in a few of them."),
            cause="The top 20% of {}s bring {:.0f}% of revenue{}.".format(
                unit, top_share, ", most of it" if concentrated else ""),
            evidence="Skewness {:.1f}; a quarter of {}s are above {}.".format(
                skew, unit, _fmt_money(float(sizes.quantile(0.75)))),
            action=("Report the median ({}) beside the mean.".format(_fmt_money(med))
                    if not concentrated else {
                "transaction": "Find which customers or products the largest transactions "
                               "belong to, and how exposed revenue is if they stop.",
                "customer": "Look at what the largest customers buy, and how exposed revenue "
                            "is if they leave.",
                "record": "Look at what the largest records have in common."}[unit]),
            impact=("Losing a handful of large {}s would move total revenue "
                    "materially.".format(unit) if concentrated and unit != "record" else ""),
            severity="warning" if concentrated else "info",
            category="revenue"
        ))

        if concentrated:
            findings.append(
                "Revenue is concentrated: the top 20% of {}s bring {:.0f}% of "
                "it (median {} vs mean {}).".format(unit, top_share, _fmt_money(med),
                                                    _fmt_money(mean)))

    # ── Target/Quota Analysis ──────────────────────────────
    # An opportunity export (a stage column) is handled by the pipeline
    # engine, which counts each rep's quota once and only won deals against
    # it. Here a quota repeated on every deal row was summed per row and
    # set against open and lost deals too: "13% achievement" for a team
    # that had met quota.
    if is_pipeline:
        target_col = None
    if target_col and rev_col and target_col in stats and rev_col in stats:
        # Attainment is total revenue over total target. The mean-over-mean
        # this used to be is the same number only when every row carries an
        # equal target; per-rep rows with different targets made it wrong.
        r_all = pd.to_numeric(df[rev_col], errors="coerce")
        t_all = pd.to_numeric(df[target_col], errors="coerce")
        both = r_all.notna() & t_all.notna()
        target_mean = float(t_all[both].mean()) if both.any() else 0.0
        rev_mean = float(r_all[both].mean()) if both.any() else 0.0
        t_sum = float(t_all[both].sum())
        achievement = (float(r_all[both].sum()) / t_sum * 100) if t_sum > 0 else 0

        if achievement < 80:
            insights.append(build_insight(
                title="Target Gap: {:.0f}% Achievement — {:.0f}pp Below Target".format(
                    achievement, 100-achievement),
                problem="Total revenue is {:.0f}% of the total target.".format(achievement),
                cause="Possible drivers to investigate (not yet confirmed): targets set "
                      "too high, pipeline quality, or sales-process gaps.",
                evidence="Total revenue over total target across {:,} rows: {:.0f}% "
                         "(average row: revenue {:.0f}, target {:.0f}).".format(
                             int(both.sum()), achievement, rev_mean, target_mean),
                action="1. Check whether targets are realistic against your own historical "
                       "attainment  2. Pipeline quality audit — qualification issues  "
                       "3. Sales-process coaching for bottom-quartile reps",
                impact="{:.0f}% achievement gap = {:.0f}% revenue shortfall from plan".format(
                    100-achievement, 100-achievement),
                severity="critical" if achievement<70 else "warning",
                category="target"
            ))
            risks.append("{:.0f}% target achievement — revenue significantly below plan".format(achievement))
        elif achievement >= 100:
            insights.append(build_insight(
                title="Targets Exceeded: {:.0f}% Achievement".format(achievement),
                problem="Total revenue is {:.0f}% of the total target.".format(achievement),
                cause="The data does not show why: strong selling and low targets look the "
                      "same here.",
                evidence="Total revenue over total target across {:,} rows: {:.0f}% "
                         "(average row: revenue {:.0f}, target {:.0f}).".format(
                             int(both.sum()), achievement, rev_mean, target_mean),
                action="Compare the targets with earlier years before raising them.",
                impact="",
                severity="positive", category="target"
            ))
            opps.append("{:.0f}% target achievement — review upside potential for next period".format(achievement))

    # ── Regional Analysis (significance-tested, quantified) ──────────
    if region_col and rev_col and rev_col in df.columns:
        reg_perf = df.groupby(region_col)[rev_col].agg(["mean", "median", "sum", "count"])
        reg_perf = reg_perf[reg_perf["count"] >= 3].sort_values("median", ascending=False)
        if len(reg_perf) >= 2:
            top_r    = reg_perf.index[0]
            bottom_r = reg_perf.index[-1]
            top_med   = reg_perf.loc[top_r, "median"]
            bot_med   = reg_perf.loc[bottom_r, "median"]
            gap_pct   = pct_gap(top_med, bot_med)
            overall_med = float(df[rev_col].median())

            # Is the regional difference real, or sampling noise? Kruskal-Wallis
            # across regions (non-parametric — revenue is skewed).
            # Untested is not significant: when the test could not run, the gap
            # used to be reported as "statistically significant" regardless.
            sig_txt, significant = "difference not statistically tested", False
            try:
                from scipy import stats as _sc
                groups = [g[rev_col].dropna().values
                          for _, g in df.groupby(region_col) if len(g) >= 5]
                if len(groups) >= 2:
                    h, p = _sc.kruskal(*groups)
                    significant = bool(p < HEADLINE_P)
                    sig_txt = "Kruskal-Wallis H={:.1f}, p{}".format(h, p_eq(p))
            except Exception:
                logger.warning("regional significance test failed", exc_info=True)

            # Quantified opportunity: lift the weakest region's records to the
            # overall median — a measured upper bound, not a vague "significant".
            bot_n = int(reg_perf.loc[bottom_r, "count"])
            opp_value = max(0.0, (overall_med - bot_med)) * bot_n

            # A gap that turns round within each product line comes from what
            # each region sells: the general engine says so.
            from app.engines.domains.general import _reverses_within
            if significant and bot_med > 0 and gap_pct is not None and gap_pct >= 10 and \
                    not _reverses_within(df, {"cat": region_col, "num": rev_col,
                                              "hi_key": str(top_r), "lo_key": str(bottom_r)}):
                compared.add((region_col, rev_col))
                # "'East' trails 'South' by 117%": nothing trails by more than
                # all of it. That is how far South is above East.
                more = ("{:.1f} times as much".format(top_med / bot_med) if gap_pct >= 100 else
                        "{:.0f}% more".format(gap_pct))
                insights.append(build_insight(
                    title="'{}' sells {} per record as '{}': a median of {} against {}".format(
                        top_r, more, bottom_r, _fmt_money(top_med), _fmt_money(bot_med))
                          if gap_pct >= 100 else
                          "'{}' sells {} per record than '{}': a median of {} against {}".format(
                        top_r, more, bottom_r, _fmt_money(top_med), _fmt_money(bot_med)),
                    problem="The typical record in '{}' is {:.0f}% smaller than in '{}'.".format(
                        bottom_r, (1 - bot_med / top_med) * 100, top_r),
                    cause="A gap this size is statistically unlikely to be chance ({}). "
                          "Likely drivers to confirm: market maturity, team capability, "
                          "competition, or resource allocation — not yet proven.".format(sig_txt),
                    evidence="Share of revenue by '{}': {}.".format(region_col, _shares(reg_perf["sum"])),
                    action="1. Find out what '{}' sells that '{}' does not: products, order "
                           "sizes, customers  2. Check whether the gap holds within each "
                           "product  3. Try in '{}' what turns out to work elsewhere".format(
                               top_r, bottom_r, bottom_r),
                    impact="If its typical record were as large as the typical record overall, "
                           "the {:,} records of '{}' would bring in about {} more.".format(
                               bot_n, bottom_r, _fmt_money(opp_value)) if opp_value > 0 else "",
                    severity="warning",
                    category="regional"
                ))
                if opp_value > 0:
                    opps.append("Records in '{}' as large as the typical one overall would bring "
                                "in about {} more ({:,} records).".format(
                                    bottom_r, _fmt_money(opp_value), bot_n))
            # By what each sold, not by which has the largest typical record:
            # one region with 80% of revenue in small orders went unseen, over
            # "revenue reasonably distributed".
            by_total = reg_perf["sum"].sort_values(ascending=False)
            if by_total.sum() > 0:
                top_share = float(by_total.iloc[0] / by_total.sum() * 100)
                # One of two regions always holds half or more.
                if top_share > max(50, 150 / len(by_total)):
                    findings.append("'{}' brings in {:.0f}% of revenue, the most of {} regions: "
                                    "how it does decides the total.".format(
                                        by_total.index[0], top_share, len(by_total)))
                else:
                    findings.append("Revenue by '{}': {}.".format(region_col, _shares(by_total)))

    # ── Product/Category Performance ──────────────────────
    if product_col and rev_col and rev_col in df.columns:
        prod_perf = df.groupby(product_col)[rev_col].agg(["sum","count"])
        prod_perf = prod_perf[prod_perf["count"]>=3].sort_values("sum", ascending=False)
        if len(prod_perf)>=2:
            total_rev = prod_perf["sum"].sum()
            top_prod  = prod_perf.index[0]
            top_share = prod_perf.loc[top_prod,"sum"]/total_rev*100

            # One of two categories always holds half, one of three a third.
            if top_share > max(40, 150 / len(prod_perf)):
                risks.append(
                    "'{}' product/category accounts for {:.0f}% of total revenue — "
                    "losing it would remove that share; diversification reduces the "
                    "exposure.".format(top_prod, top_share))
            # 'Bottom N' is only a meaningful insight if it's a genuine
            # minority subset — with 3 or fewer categories total, 'bottom 3'
            # trivially equals 100% of everything, which reads as a
            # nonsensical opportunity ('bottom 3 contribute only 100% of
            # revenue' when there IS no other 97%). Require at least 5
            # categories so the bottom slice excludes real top performers.
            if len(prod_perf) >= 5:
                bottom_n = 3
                bottom_share = prod_perf.iloc[-bottom_n:]["sum"].sum() / total_rev * 100
                # Of five equal categories the last three bring 60%, which
                # was printed as "only 60%".
                if bottom_share <= min(10, 50 * bottom_n / len(prod_perf)):
                    opps.append(
                        "Bottom {} products/categories contribute only {:.0f}% of revenue — "
                        "review whether they justify their resource/shelf allocation".format(
                            bottom_n, bottom_share))

    # ── Profit Margin ──────────────────────────────────────
    if profit_col and profit_col in stats:
        gains      = pd.to_numeric(df[profit_col], errors="coerce").dropna()
        neg_n      = int((gains < 0).sum())
        neg_pct    = round(neg_n / max(len(gains), 1) * 100, 1)

        if neg_n > 0:
            in_money = profit_column(df) == profit_col
            lost = -float(gains[gains < 0].sum())
            earned = float(gains[gains > 0].sum())
            # Four rows in ten can lose a tenth of a percent between them.
            serious = lost >= 0.1 * earned if in_money else neg_pct > 10
            cost_col = cost_column(df)
            shared = factors(df, pd.to_numeric(df[profit_col], errors="coerce") < 0,
                             {profit_col, cost_col, rev_col}
                             | {c for c in df.columns if named(c, "margin", "profit")})
            insights.append(build_insight(
                title="{:,} loss-making {}s ({:.0f}%)".format(neg_n, line, neg_pct),
                problem="{:,} of {:,} {}s ({:.0f}%) have a negative '{}'.".format(
                    neg_n, len(gains), line, neg_pct, profit_col),
                # "Not identifiable from this data", with a next step to look
                # for what the lines share: in a file where each had a 30%
                # discount.
                cause=("They differ from the others in the columns below by more than chance. "
                       "That is an association: it shows where to look, not what causes the "
                       "loss." if shared else
                       "No column of this file separates them from the others by more than "
                       "chance: what causes the loss is not in the data."),
                evidence=" ".join([
                    "Together they lose {}; the others earn {}.".format(
                        _fmt_money(lost), _fmt_money(earned)) if in_money else
                    "The lowest is {}, the median {}.".format(
                        _fmt_money(gains.min()), _fmt_money(gains.median()))]
                    + [describe(d) for d in shared[:3]]),
                action=("1. {}  2. Check their prices, discounts, returns and costs".format(
                            where_to_look(shared[0])) if shared else
                        "Check prices, returns and costs on a sample of these {}s.".format(line)),
                impact=("They cost {:.0f}% of what the others earn.".format(lost / earned * 100)
                        if in_money and earned > 0 else ""),
                severity="critical" if serious else "warning",
                category="profitability"
            ))
            risks.append(("{:,} loss-making {}s ({:.0f}%) lose {} between them.".format(
                              neg_n, line, neg_pct, _fmt_money(lost)) if in_money else
                          "{:,} of {:,} {}s ({:.0f}%) have a negative '{}'.".format(
                              neg_n, len(gains), line, neg_pct, profit_col)))

    # ── Rep / Salesperson Performance (was detected but never analysed) ──
    if rep_col and rev_col and rev_col in df.columns:
        rep_perf = (df.groupby(rep_col)[rev_col]
                    .agg(["sum", "median", "count"]))
        rep_perf = rep_perf[rep_perf["count"] >= 3].sort_values("median", ascending=False)
        # Is the spread real? Four reps drawing deals from the same mix show
        # a top-to-bottom gap of 10-20% by chance alone, and that gap was
        # reported with a "coachable, measured upside" in money. The reps'
        # deal values must differ beyond chance first.
        rep_p = None
        if len(rep_perf) >= 2:
            from scipy.stats import kruskal
            groups = [pd.to_numeric(g, errors="coerce").dropna().values
                      for _, g in df[df[rep_col].isin(rep_perf.index)].groupby(rep_col)[rev_col]]
            try:
                rep_p = float(kruskal(*groups).pvalue)
            except ValueError:
                rep_p = None
        if rep_p is not None:
            compared.add((rep_col, rev_col))
        if (len(rep_perf) >= 4 and rep_p is not None and rep_p < HEADLINE_P
                and rep_perf["median"].min() > 0):
            n_reps    = len(rep_perf)
            top_q     = rep_perf.head(max(1, n_reps // 4))
            bot_q     = rep_perf.tail(max(1, n_reps // 4))
            top_med   = float(top_q["median"].median())
            bot_med   = float(bot_q["median"].median())
            spread    = top_med / bot_med if bot_med > 0 else float("inf")
            # Revenue concentration among reps (Pareto): share from the top 20%.
            sorted_sum = rep_perf["sum"].sort_values(ascending=False)
            top20_n    = max(1, int(round(n_reps * 0.2)))
            top20_share = sorted_sum.head(top20_n).sum() / max(sorted_sum.sum(), 1) * 100
            # Quantified coaching opportunity: move the bottom quartile's records
            # to the team median.
            team_med  = float(df[rev_col].median())
            bot_recs  = int(bot_q["count"].sum())
            coach_val = max(0.0, (team_med - bot_med)) * bot_recs

            few = n_reps < 8      # a "quartile" of four reps is one person
            top_lbl, bot_lbl = (("the highest rep", "the lowest") if few
                                else ("top-quartile reps", "the bottom quartile"))
            insights.append(build_insight(
                title=("Rep Performance Spread: Highest Rep {:.1f}x the Lowest" if few else
                       "Rep Performance Spread: Top Quartile {:.1f}x the Bottom").format(spread),
                problem="{} post a median of {:,.0f} vs {:,.0f} for {} ({:.1f}x; "
                        "Kruskal-Wallis p{}).".format(
                            top_lbl[0].upper() + top_lbl[1:], top_med, bot_med, bot_lbl,
                            spread, p_eq(rep_p)),
                cause="Consistent spreads this wide usually reflect skill, territory "
                      "quality, or account mix differences — confirm which before acting.",
                evidence="{} reps with >=3 records. Top 20% of reps generate {:.0f}% of "
                         "revenue. Team median per record={:,.0f}.".format(
                             n_reps, top20_share, team_med),
                action="1. Shadow top-quartile reps — capture what they do differently  "
                       "2. Targeted coaching for the bottom quartile  "
                       "3. Check territory/account balance before attributing to skill",
                impact="If their typical record were as large as the team's, the {:,} records of "
                       "{} would bring in about {} more.".format(
                           bot_recs, bot_lbl if few else "the bottom quartile", _fmt_money(coach_val))
                       if coach_val > 0 else "",
                severity="warning" if spread >= 2 else "info",
                category="rep_performance"
            ))
            if top20_share > 60:
                risks.append("Revenue concentrated in a few reps: top 20% drive {:.0f}% of "
                             "sales — key-person risk if any leave.".format(top20_share))
            if coach_val > 0:
                opps.append("Records of the weakest reps as large as the team's typical one would "
                            "bring in about {} more ({:,} records).".format(
                                _fmt_money(coach_val), bot_recs))

    # ── Sales Cycle Length (derived from date columns) ──────
    _sales_cycle_insights(df, insights, findings, risks, opps)

    # ── Outcome-level analysis: rep win rates, cycle by outcome ─
    run_sales_performance(df, insights, findings, risks, opps)
    run_pipeline(df, insights, findings, risks, opps)

    # Only actions this data can support: these were a fixed list, so a
    # transactions file with no pipeline, rep or target columns was told to
    # "identify top 3 deals at risk in pipeline" — at the top, as CRITICAL.
    per = [c for c in (rep_col, region_col) if c]
    if target_col:
        actions.append("Review revenue against '{}' every week{}".format(
            target_col, " — per " + " and per ".join("'{}'".format(c) for c in per) if per else ""))
    if is_pipeline and pipeline.stage:
        actions.append("Identify the open deals in '{}' most at risk and agree an "
                       "intervention for each".format(pipeline.stage))
    if any(getattr(i, "category", "") == "rep_performance" for i in insights):
        actions.append("Replicate the top performers' approach — find out what they do "
                       "differently before coaching others")
    if revenue_concentrated:
        actions.append("Revenue concentration audit — reduce dependency on the largest "
                       "customers or products")
    # "Quarterly pricing review — check 'Profit' per 'Category'": both are in
    # the file. A group that loses money is named; without one it is no action.
    if product_col and profit_col and profit_column(df) == profit_col:
        by_group = (pd.to_numeric(df[profit_col], errors="coerce").groupby(df[product_col])
                    .agg(["sum", "count"]))
        losing = by_group[(by_group["count"] >= 10) & (by_group["sum"] < 0)]["sum"].sort_values()
        if len(losing):
            actions.append("Review the prices and discounts of '{}' first: it loses {} in all.".format(
                losing.index[0], _fmt_money(-losing.iloc[0])))
    if not actions and (region_col or product_col):
        actions.append("Track revenue per '{}' monthly and look into any group that moves "
                       "out of its usual range".format(region_col or product_col))

    return {"findings":findings, "risks":risks, "opportunities":opps,
            "actions":actions, "insights":insights, "compared": compared}


# ══════════════════════════════════════════════════════════
#  GENERAL INSIGHTS
# ══════════════════════════════════════════════════════════

