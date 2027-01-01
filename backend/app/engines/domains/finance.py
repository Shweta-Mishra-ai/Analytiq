"""
core/engines/finance.py — Finance & Accounting domain engine.
Single responsibility: P&L, margin, budget variance, and cost driver insights.
"""
from __future__ import annotations
import logging
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from scipy import stats as scipy_stats

from app.engines.domains.base import build_insight, is_calendar_number
from app.services.columns import (RATES, cost_column, money_column, named, order_column,
                                  period_name, period_word, periods, pick, profit_column,
                                  row_word, summary_of)
from app.services.stat_guards import MIN_N, Move, series_move
from app.services.wording import count

logger = logging.getLogger(__name__)



from app.services.stat_guards import HEADLINE_P, p_eq  # noqa: E402

def _detect_finance_cols(df: pd.DataFrame) -> dict:
    """Which column holds the revenue, the cost, the budget... and, under
    "period", the period each row belongs to (a Series), in order of time."""
    money, what = money_column(df)
    return {
        "rev":    money if what == "Revenue" else None,
        # In a list of payments the amount is the cost.
        "cost":   cost_column(df) or (money if what == "Spend" else None),
        "profit": profit_column(df),
        "actual": pick(df, "actual", kind="number", but=RATES + ("price", "budget")),
        "opex":   pick(df, "opex", "operating expense", "operating cost", kind="number",
                       but=RATES),
        "period": periods(df),
        "cat":    pick(df, "category", "department", "account", "cost center", "cost centre",
                       "segment", kind="group"),
    }


def _is_cogs(cost_col) -> bool:
    """Whether revenue less this cost is a gross margin; less "cost" or
    "expense" it is a margin after costs nobody has named."""
    return named(cost_col, "cogs", "cost of goods", "cost of sales")


def _finance_margin_insights(df, cols, stats, insights, findings, risks, opps) -> None:
    """Gross margin and profitability analysis."""
    rev_col, cost_col, profit_col = cols["rev"], cols["cost"], cols["profit"]

    if rev_col and cost_col:
        total_rev  = float(df[rev_col].sum())
        total_cost = float(df[cost_col].sum())
        if total_rev > 0:
            margin = (total_rev - total_cost) / total_rev * 100
            cogs = _is_cogs(cost_col)
            findings.append(
                (f"Gross margin: {margin:.1f}% (Revenue: {total_rev:,.0f}, "
                 f"COGS: {total_cost:,.0f})") if cogs else
                f"Margin: {margin:.1f}% (Revenue: {total_rev:,.0f}, Cost: {total_cost:,.0f})")

            # Cost increase (as % of current cost) that would wipe out the
            # profit: costs rise until they equal revenue. M% = profit/rev, so
            # the buffer as a % of cost is profit/cost = M/(100-M)*100.
            room = margin / (100 - margin) * 100 if 0 < margin < 100 else 0
            evidence = (f"Revenue={total_rev:,.0f} | Cost={total_cost:,.0f} | "
                        f"Margin={margin:.1f}%")
            if margin <= 0:
                short = total_cost - total_rev
                risks.append(f"Costs exceed revenue by {short:,.0f}: the margin is "
                             f"{margin:.1f}%.")
                insights.append(build_insight(
                    title=f"Costs exceed revenue by {short:,.0f}",
                    problem=f"Costs of {total_cost:,.0f} against revenue of {total_rev:,.0f} "
                            f"leave a margin of {margin:.1f}%.",
                    cause="The data shows the shortfall, not its cause: prices, volumes and "
                          "costs would each need to be looked at.",
                    evidence=evidence,
                    action="1. Check that both columns cover the same business and period  "
                           "2. Identify the top cost drivers  "
                           "3. Compare against your own historical periods  4. Review pricing",
                    impact=f"Costs would have to fall {short / total_cost * 100:.0f}% to break "
                           "even at this revenue.",
                    severity="critical", category="finance_margin"
                ))
            elif margin < 10:
                risks.append(
                    (f"Thin gross margin ({margin:.1f}%) — leaves little buffer "
                     "for operating expenses and downturns (internal review threshold: 10%).")
                    if cogs else
                    f"Thin margin ({margin:.1f}%) — leaves little buffer for costs not in this "
                    "file and for downturns (internal review threshold: 10%).")
                insights.append(build_insight(
                    title=(f"Gross Margin Low: {margin:.1f}% (Below 10% Review Threshold)"
                           if cogs else
                           f"Margin Low: {margin:.1f}% (Below 10% Review Threshold)"),
                    problem=(f"Gross margin of {margin:.1f}% leaves a narrow buffer." if cogs
                             else f"A margin of {margin:.1f}% leaves a narrow buffer."),
                    cause="Costs are consuming most of revenue — worth checking whether "
                          "they are rising faster than revenue in this data.",
                    evidence=evidence,
                    action="1. Audit the cost line items  2. Identify the top cost drivers  "
                           "3. Compare against your own historical periods  4. Review pricing",
                    impact=f"A cost increase of about {room:.0f}% would erase "
                           "the profit entirely — that is the buffer at this margin.",
                    severity="critical", category="finance_margin"
                ))
            elif margin < 25 and series_move(_margins(df, cols).to_numpy()) is None:
                # Of a margin that went from 32% to 1%, the average is no margin at all.
                risks.append((f"Gross margin is {margin:.1f}%: costs could rise about "
                              f"{room:.0f}% before gross profit is gone.") if cogs else
                             f"The margin is {margin:.1f}%: costs could rise about "
                             f"{room:.0f}% before it is gone.")

    if profit_col:
        try:
            each = row_word(df)
            total_profit = float(df[profit_col].sum())
            loss_rows    = int((df[profit_col] < 0).sum())
            loss_pct     = loss_rows / len(df) * 100
            # Named as the file names it: "gross income" was reported as
            # "Net profit".
            findings.append(
                f"'{profit_col}' totals {total_profit:,.0f}; "
                + (f"{loss_rows:,} of {count(len(df), each)} ({loss_pct:.1f}%) made a loss."
                   if loss_rows else f"no {each} made a loss."))
            if loss_rows > 0:
                risks.append(
                    f"{loss_rows:,} of {count(len(df), each)} made a loss ({loss_pct:.1f}%): "
                    "find out which periods or categories do so again and again."
                )
        except Exception:
            logger.warning("Net profit analysis failed", exc_info=True)


@dataclass
class _Line:
    """A column's totals, period by period."""
    unit: str                    # "month", "quarter"…
    n: int
    p: float                     # of a straight line through them
    r2: float
    up: bool
    move: Optional[Move]         # how far they went; None without a direction
    begins: str                  # what the first and the last period are called
    ends: str

    @property
    def rising(self) -> bool:
        return self.move.last > self.move.first

    @property
    def pct(self) -> Optional[float]:
        """How far they went in per cent, down as a minus; 0 without a direction."""
        if self.move is None:
            return 0.0
        return self.move.pct if self.rising or self.move.pct is None else -self.move.pct

    @property
    def over(self) -> str:
        return count(self.n, self.unit)

    def said(self) -> str:
        """"101K on average over the first 3 months, 137K over the last 3"."""
        from app.engines.chart_exporter import fmt_pair
        first, last = fmt_pair(self.move.first, self.move.last)
        k = self.move.ends
        return ("{} in {}, {} in {}".format(first, self.begins, last, self.ends) if k == 1 else
                "{} on average over the first {}, {} over the last {}".format(
                    first, count(k, self.unit), last, k))

    def told(self, what: str) -> str:
        return "{} per {} is {}: {} ({}R²={:.2f}, p{}, n={}).".format(
            what, self.unit, "rising" if self.rising else "falling", self.said(),
            "" if self.pct is None else "{:+.0f}%, ".format(self.pct), self.r2, p_eq(self.p), self.n)


def _line(df, col, period) -> Optional[_Line]:
    """How a column's totals went, or None with too few periods. The straight
    line only says whether there is a direction; how far they went is told by
    the first and the last quarter of the periods, as on the exhibits."""
    totals = pd.to_numeric(df[col].groupby(period).sum().sort_index(), errors="coerce").dropna()
    y = totals.to_numpy(dtype=float)
    if len(y) < 6 or float(np.std(y)) == 0:
        return None
    fit = scipy_stats.linregress(np.arange(len(y)), y)
    return _Line(period_word(period), len(y), float(fit.pvalue), float(fit.rvalue ** 2),
                 fit.slope > 0, series_move(y), period_name(totals.index[0]),
                 period_name(totals.index[-1]))


def _finance_revenue_trend(df, cols, stats, insights, findings, risks, opps) -> None:
    """Where revenue went over the file's periods, and the costs beside it."""
    rev_col, cost_col, period = cols["rev"], cols["cost"], cols["period"]
    if period is None:
        return
    try:
        # A first-half against second-half comparison with no test called a
        # 0.7% wobble "revenue declining". The trend is fitted across every
        # period and reported only when it is distinguishable from noise.
        revenue = _line(df, rev_col, period) if rev_col else None
        if revenue is not None:
            if revenue.move is not None:
                findings.append(revenue.told("Revenue"))
                if revenue.pct is not None:
                    _trend_card(revenue, insights, risks)
            elif revenue.p >= 0.05 or revenue.r2 < 0.10:
                findings.append(f"Revenue per {revenue.unit} shows no trend beyond ordinary "
                                f"variation (p{p_eq(revenue.p)}, n={revenue.n}).")
            elif revenue.p >= HEADLINE_P:
                findings.append(f"Revenue per {revenue.unit} leans {'up' if revenue.up else 'down'}, "
                                "but not clearly enough to call it a trend "
                                f"(p{p_eq(revenue.p)}, n={revenue.n}).")
        # Comparing the first period with the last read a -46% "cost growth"
        # off two noisy weeks; the fitted trend uses every period.
        costs = _line(df, cost_col, period) if cost_col else None
        cols["told"] = {("", c) for c, line in ((rev_col, revenue), (cost_col, costs)) if line}
        if costs is not None and costs.move is not None:
            findings.append(costs.told("Cost"))
            _cost_card(df, cols, costs, revenue, insights, risks)
    except Exception:
        logger.warning("Revenue trend analysis failed", exc_info=True)


# A margin that moves by no more than this share of itself can be planned on.
STEADY_CV = 0.15

_EACH = {"month": "monthly", "quarter": "quarterly", "year": "yearly", "week": "weekly",
         "day": "daily", "period": "period"}


def _trend_card(revenue: _Line, insights, risks) -> None:
    up, unit = revenue.rising, revenue.unit
    title = "Revenue per {} {} {:.0f}% over {}".format(
        unit, "rose" if up else "fell", abs(revenue.pct), revenue.over)
    if not up:
        risks.append(title + ".")
    season = unit in ("week", "day") or unit == "month" and revenue.n < 24
    insights.append(build_insight(
        title=title,
        problem="It was {}.".format(revenue.said()),
        cause=("The data shows the rise, not its cause; splitting revenue by category or product "
               "shows where it comes from." if up else
               "The data shows the fall, not its cause; splitting revenue by category or product "
               "shows where it comes from.") + (
            " Under two years of data cannot tell a trend from a season." if season else ""),
        evidence="A straight line through the {} {} totals explains {:.0f}% of how they differ "
                 "(R²={:.2f}, p{}).".format(revenue.n, _EACH[unit], revenue.r2 * 100, revenue.r2,
                                            p_eq(revenue.p)),
        action="Break revenue down by category or product period by period to find which lines "
               "account for the {}.".format("rise" if up else "fall"),
        impact="", severity="positive" if up else "critical" if revenue.pct < -20 else "warning",
        category="finance_trend"))


def _margins(df, cols) -> pd.Series:
    """The margin of each period, in per cent; empty without periods."""
    rev_col, cost_col, period = cols["rev"], cols["cost"], cols["period"]
    if not (rev_col and cost_col) or period is None:
        return pd.Series(dtype=float)
    g = df[[rev_col, cost_col]].groupby(period).sum()
    g = g[g[rev_col] > 0]
    margin = (g[rev_col] - g[cost_col]) / g[rev_col] * 100
    return margin.replace([np.inf, -np.inf], np.nan).dropna()


def _room(now: float, last: str) -> str:
    """What the latest margin leaves for costs to rise."""
    if now <= 0:
        return "Costs exceed revenue in {}: the margin there is {:.1f}%.".format(last, now)
    return "The margin of {} is {:.1f}%: costs could rise about {:.0f}% before it is gone.".format(
        last, now, now / (100 - now) * 100)


def _margin_ends(df, cols, k: int):
    """The margin of the first k periods together, and of the last k."""
    g = df[[cols["rev"], cols["cost"]]].groupby(cols["period"]).sum()
    return tuple((1 - part[cols["cost"]] / part[cols["rev"]]) * 100 if part[cols["rev"]] > 0
                 else np.nan for part in (g.iloc[:k].sum(), g.iloc[-k:].sum()))


def _margin_card(df, cols, margin, insights, risks, opps) -> bool:
    """A margin that went somewhere, which is neither "stable" nor "swings":
    one that fell from 31% to 15% was called fit to plan on."""
    move = series_move(margin.to_numpy())
    if move is None:
        return False
    if cols.get("margin told"):
        return True
    unit, k = period_word(cols["period"]), move.ends
    before, now = _margin_ends(df, cols, k)
    if not np.isfinite([before, now]).all() or (now > before) != (move.last > move.first):
        return False
    first, last = ((period_name(margin.index[0]), period_name(margin.index[-1])) if k == 1 else
                   ("the first " + count(k, unit), "the last {}".format(k)))
    up = now > before
    title = "Margin {} from {:.1f}% to {:.1f}% over {}".format(
        "rose" if up else "fell", before, now, count(len(margin), unit))
    (opps if up else risks).append(title + ".")
    if now < 25:
        risks.append(_room(now, _whole_name(last, unit)))
    insights.append(build_insight(
        title=title,
        problem="The margin went from {:.1f}% in {} to {:.1f}% in {}.".format(
            before, first, now, last),
        cause="A margin moves when revenue and cost do not go the same way: prices, discounts, "
              "the mix of what is sold, or the cost of it. This data does not say which.",
        evidence="A straight line through the {} {} figures explains {:.0f}% of how they differ "
                 "(R²={:.2f}, p{}).".format(len(margin), _EACH[unit], move.r2 * 100, move.r2,
                                            p_eq(move.p)),
        action="1. Set the cost lines of {} beside those of {}  2. Check what changed in prices "
               "and discounts  3. Plan on the latest margin, not on the average".format(first, last),
        impact="", severity="positive" if up else "critical" if now < 5 else
        "high" if before - now >= 10 else "warning",
        category="finance_margin_stability"))
    return True


def _whole_name(last: str, unit: str) -> str:
    """"the last 4" by itself: "the last 4 months"."""
    return last + " " + unit + "s" if last.startswith("the last ") else last


def _cost_card(df, cols, costs: _Line, revenue: Optional[_Line], insights, risks) -> None:
    """Costs that outgrow revenue. The report told the reader to "check
    whether revenue rose with it", which is in the same file."""
    if not costs.rising or costs.pct is None or costs.pct < 15:
        return
    if revenue is None:
        risks.append("Cost per {} rose {:.0f}% over {}.".format(costs.unit, costs.pct, costs.over))
        return
    if revenue.pct is None or costs.pct < revenue.pct + 5:
        return
    k = costs.move.ends
    before, now = _margin_ends(df, cols, k)
    if not now < before:
        return
    cols["margin told"] = True
    title = "Costs outgrow revenue: {:+.0f}% over {}, {}".format(
        costs.pct, costs.over,
        "no clear trend in revenue" if revenue.move is None else
        "revenue {} {:.0f}%".format("rose" if revenue.pct > 0 else "fell", abs(revenue.pct)))
    risks.append(title + ".")
    first, last = ((costs.begins, costs.ends) if k == 1 else
                   ("the first {}".format(count(k, costs.unit)), "the last {}".format(k)))
    if now < 25:
        risks.append(_room(now, _whole_name(last, costs.unit)))
    insights.append(build_insight(
        title=title,
        problem="The margin went from {:.1f}% in {} to {:.1f}% in {}.".format(
            before, first, now, last),
        cause="The data shows that costs grew faster than revenue, not which of them: that "
              "takes the cost lines.",
        evidence=costs.told("Cost"),
        action="1. Set the cost lines of {} beside those of {}  2. Find which of them grew "
               "faster than revenue  3. Decide for each whether it is price, volume or "
               "waste".format(first, last),
        impact="", severity="critical" if now < 5 else "high" if before - now >= 10 else "warning",
        category="finance_margin_stability"))


def _finance_cost_concentration(df, cols, stats, insights, findings, risks, opps) -> None:
    """Cost category concentration and operating expense ratio."""
    cost_col, cat_col, rev_col = cols["cost"], cols["cat"], cols["rev"]
    opex_col = cols["opex"]

    # Cost by category
    if cost_col and cat_col:
        try:
            cat_cost = df.groupby(cat_col)[cost_col].sum().sort_values(ascending=False)
            if len(cat_cost) > 1:
                top_cat     = str(cat_cost.index[0])
                top_cat_pct = float(cat_cost.iloc[0] / cat_cost.sum() * 100)
                # Not a "supplier dependency": a category is not a supplier.
                findings.append(
                    f"Top cost category: '{top_cat}' = {top_cat_pct:.1f}% of total cost, so a "
                    f"10% rise there adds {top_cat_pct / 10:.1f}% to the total."
                )
                # Two of four categories holding half the cost is arithmetic,
                # not a finding; it was printed as a "Pareto opportunity".
                top2 = float(cat_cost.iloc[:2].sum() / cat_cost.sum() * 100)
                if len(cat_cost) >= 5 and top2 >= 60:
                    opps.append(
                        f"'{cat_cost.index[0]}' and '{cat_cost.index[1]}' carry {top2:.0f}% "
                        f"of cost across {len(cat_cost)} categories, so a review of those "
                        "two covers most of it.")
        except Exception:
            logger.warning("Cost concentration analysis failed", exc_info=True)

    # Operating expense ratio
    if opex_col and rev_col:
        try:
            total_opex = float(df[opex_col].sum())
            total_rev  = float(df[rev_col].sum())
            if total_rev > 0:
                oer = total_opex / total_rev * 100
                findings.append(f"Operating expense ratio (OER): {oer:.1f}%")
                if oer > 80:
                    risks.append(
                        f"OER of {oer:.1f}% is very high — only {100-oer:.1f}% of revenue "
                        "remains after operating expenses."
                    )
        except Exception:
            logger.warning("OER analysis failed", exc_info=True)


def _finance_revenue_concentration(df, cols, stats, insights, findings, risks, opps) -> None:
    """Revenue concentration by category."""
    rev_col, cat_col = cols["rev"], cols["cat"]
    if rev_col and cat_col:
        try:
            cat_rev = df.groupby(cat_col)[rev_col].sum().sort_values(ascending=False)
            if len(cat_rev) > 1:
                top_pct = float(cat_rev.iloc[0] / cat_rev.sum() * 100)
                # One of two groups always holds half or more.
                if top_pct > max(50, 150 / len(cat_rev)):
                    risks.append(
                        f"Revenue concentration: '{cat_rev.index[0]}' = {top_pct:.1f}% of total. "
                        f"Losing this segment would remove {top_pct:.1f}% of revenue — "
                        "diversification reduces the exposure."
                    )
                    insights.append(build_insight(
                        title=f"Revenue Concentration Risk: {top_pct:.1f}% in One Category",
                        problem=f"'{cat_rev.index[0]}' accounts for {top_pct:.1f}% of total revenue.",
                        cause="Most revenue comes from one category, so a change there moves "
                              "the total.",
                        evidence=f"Top category: {float(cat_rev.iloc[0]):,.0f} of "
                                 f"total {float(cat_rev.sum()):,.0f}",
                        action=f"Break '{cat_rev.index[0]}' revenue down further to see whether "
                               "it rests on a few customers or products.",
                        impact=f"A 20% decline in this segment = "
                               f"{float(cat_rev.iloc[0])*0.2/cat_rev.sum()*100:.1f}% revenue loss.",
                        severity="warning", category="finance_concentration"
                    ))
        except Exception:
            logger.warning("Revenue concentration analysis failed", exc_info=True)


# ══════════════════════════════════════════════════════════
#  COST STRUCTURE AND BREAK-EVEN
# ══════════════════════════════════════════════════════════

def _finance_cost_structure(df, cols, stats, insights, findings, risks, opps) -> None:
    """Split cost into its fixed and variable parts, and derive break-even.

    Regressing total cost on revenue is the standard way to recover a cost
    structure from a P&L extract: the intercept estimates cost that does
    not move with trading, the slope estimates cost per unit of revenue.
    Break-even revenue follows as fixed / (1 - variable rate).

    The estimate is only reported when the line actually describes the
    data. A high-intercept fit through a scattered cloud produces a
    confident-looking break-even figure that is pure arithmetic on noise,
    which is exactly the sort of number that discredits a report when the
    client tests it against their own management accounts.
    """
    rev_col, cost_col = cols["rev"], cols["cost"]
    if not (rev_col and cost_col) or rev_col == cost_col:
        return
    # The lines of an order have no fixed cost of their own: cost there is
    # price times quantity, and "break-even per record" means nothing.
    order = order_column(df)
    if (order and df[order].nunique() < 0.98 * df[order].notna().sum()
            or pick(df, "quantity", "units sold", kind="number") and pick(df, "price", kind="number")):
        return
    try:
        from app.services.time_steps import steps_of
        summary = summary_of(df)
        steps = steps_of(df) if summary is None else None
        pair, each, changes = df[[rev_col, cost_col]].astype(float), "record", None
        if summary is not None:
            # What a month costs whatever it sells is a question about the
            # month, not about each region's line of it.
            each = summary.unit
            pair = pair.groupby(summary.at).sum(min_count=1).sort_index()
            changes = pair.diff()[np.diff(pair.index.to_numpy(dtype=float), prepend=np.nan) == 1]
        elif steps is not None:
            changes = steps.changes(df, [rev_col, cost_col])
        pair = pair.dropna()
        pair = pair[(pair[rev_col] > 0) & (pair[cost_col] >= 0)]
        n = len(pair)
        if n < MIN_N:
            return

        x = pair[rev_col].astype(float).to_numpy()
        y = pair[cost_col].astype(float).to_numpy()
        if x.std() == 0 or y.std() == 0:
            return

        if changes is None:
            fit, over = scipy_stats.linregress(x, y), ""
            intercept, doubt = float(fit.intercept), float(fit.intercept_stderr)
        else:
            # Revenue and costs that both merely grow lie on a line as well:
            # of rows that follow each other in time, does the cost change
            # when the revenue does?
            changes = changes.dropna()
            if len(changes) < MIN_N - 1 or not (changes.std() > 0).all():
                return
            fit = scipy_stats.linregress(changes[rev_col], changes[cost_col])
            over = (f", both as they change from one {steps.unit if steps else each} "
                    "to the next")
            intercept = float(y.mean() - fit.slope * x.mean())
            doubt = float(fit.stderr * x.mean())
        r2 = float(fit.rvalue ** 2)
        slope = float(fit.slope)

        # A cost structure needs a line that fits, a variable rate between
        # 0 and 1 (cost rising with revenue but not faster than it), and a
        # non-negative fixed component. Outside that, the model does not
        # describe a cost structure and no break-even is derivable.
        # An intercept that could be zero is no fixed cost either.
        if (r2 < 0.50 or fit.pvalue >= 0.05 or not (0 < slope < 1)
                or intercept <= 2.6 * doubt):
            return

        contribution_margin = 1.0 - slope
        breakeven = intercept / contribution_margin
        # Per-period fixed cost, so the figure is comparable to the revenue
        # a period actually produces rather than to the whole extract.
        mean_rev = float(x.mean())
        headroom = (mean_rev - breakeven) / breakeven * 100 if breakeven > 0 else 0.0

        findings.append(
            f"Cost structure: {slope * 100:.0f}% of every unit of revenue is "
            f"consumed by variable cost, leaving a {contribution_margin * 100:.0f}% "
            f"contribution margin against {intercept:,.0f} of fixed cost per "
            f"{each} (R²={r2:.2f}, n={n})"
        )
        findings.append(
            f"Break-even revenue: {breakeven:,.0f} per {each} — current mean is "
            f"{mean_rev:,.0f} ({headroom:+.0f}% against break-even)"
        )

        if headroom < 15:
            sev = "critical" if headroom < 0 else "high"
            risks.append(
                f"Mean revenue per {each} sits {headroom:+.0f}% against an estimated "
                f"break-even of {breakeven:,.0f}. At a {contribution_margin * 100:.0f}% "
                f"contribution margin, a {abs(headroom) + 5:.0f}% revenue fall would "
                f"take the average {each} below cost."
            )
            insights.append(build_insight(
                title=f"Break-even at {breakeven:,.0f} vs {mean_rev:,.0f} mean revenue",
                problem=f"Average revenue per {each} is {headroom:+.0f}% against the "
                        f"break-even implied by the fitted cost structure.",
                cause=f"{slope * 100:.0f}% of revenue is absorbed by variable cost and "
                      f"{intercept:,.0f} of cost per {each} does not move with trading. "
                      "Which specific costs are genuinely fixed is not identifiable from "
                      "this data — the split is inferred from how cost moves with revenue, "
                      "not from a cost classification.",
                evidence=f"OLS of {cost_col} on {rev_col}{over}: slope={slope:.3f}, "
                         f"intercept={intercept:,.0f}, R²={r2:.2f}, p{p_eq(fit.pvalue)}, n={n}",
                action=f"1. Reconcile the {intercept:,.0f} fixed estimate against the actual "
                       f"fixed-cost line items  2. Test the {contribution_margin * 100:.0f}% "
                       "contribution margin on a known period  3. Set a revenue floor alert "
                       f"at {breakeven * 1.15:,.0f}",
                impact=f"Every unit of revenue above break-even contributes "
                       f"{contribution_margin * 100:.0f}% to profit; every unit below it "
                       "costs the same rate.",
                severity=sev, category="finance_structure",
            ))
        else:
            opps.append(
                f"Operating leverage: with a {contribution_margin * 100:.0f}% contribution "
                f"margin and break-even at {breakeven:,.0f}, each additional 10% of revenue "
                f"above break-even adds roughly {mean_rev * 0.10 * contribution_margin:,.0f} "
                f"per {each} to profit — provided fixed cost holds."
            )
    except Exception:
        logger.warning("Cost structure analysis failed", exc_info=True)


# ══════════════════════════════════════════════════════════
#  MARGIN STABILITY
# ══════════════════════════════════════════════════════════

def _finance_margin_volatility(df, cols, stats, insights, findings, risks, opps) -> None:
    """How much the margin moves between periods.

    A 22% average margin built from periods of 40% and 4% is a different
    business from a steady 22%, and only the second can be planned
    against. The average alone hides that completely.
    """
    rev_col, cost_col, period = cols["rev"], cols["cost"], cols["period"]
    if not (rev_col and cost_col) or period is None:
        return
    try:
        margin = _margins(df, cols)
        if len(margin) < 6:       # fewer periods than this cannot show a pattern
            return

        mean_m = float(margin.mean())
        sd_m = float(margin.std(ddof=1))
        if abs(mean_m) < 1e-9:
            return
        cv = abs(sd_m / mean_m)
        lo, hi = float(margin.min()), float(margin.max())
        worst_period = period_name(margin.idxmin())
        over = count(len(margin), period_word(period))

        findings.append(
            f"The margin was {mean_m:.1f}% throughout the {over}."
            if f"{lo:.1f}" == f"{hi:.1f}" else
            f"Margin averages {mean_m:.1f}% across {over} but ranges "
            f"{lo:.1f}% to {hi:.1f}% (SD {sd_m:.1f}pp, CV {cv:.2f})"
        )

        # A steady loss was given as an opportunity ("Margin is stable at
        # -21.6%, so it can be used as a planning assumption").
        if mean_m < 0:
            lost = int((margin < 0).sum())
            risks.append(
                f"The margin was negative in {lost} of {over}"
                + (", so the loss is not a one-off." if lost > len(margin) / 2 else "."))
            return

        if _margin_card(df, cols, margin, insights, risks, opps):
            return

        # A coefficient of variation above 0.30 means the period-to-period
        # swing is comparable to the margin itself.
        if cv > 0.30:
            risks.append(
                f"Margin varies by {sd_m:.1f} percentage points between {period_word(period)}s "
                f"(CV {cv:.2f}); the {mean_m:.1f}% average is not a number to plan "
                f"against. Weakest period: {worst_period} at {lo:.1f}%."
            )
            insights.append(build_insight(
                title=f"Margin swings {lo:.1f}%–{hi:.1f}% across {over}",
                problem=f"The {mean_m:.1f}% average margin is drawn from periods ranging "
                        f"{lo:.1f}% to {hi:.1f}%.",
                cause="Period-to-period variation of this size usually traces to mix, "
                      "one-off costs or seasonality. Which of these applies is not "
                      "established by this data — it needs the period-level detail behind "
                      f"{worst_period}.",
                evidence=f"n={over}, mean {mean_m:.1f}%, SD {sd_m:.1f}pp, "
                         f"CV {cv:.2f}, range {lo:.1f}%–{hi:.1f}%",
                action=f"1. Open {worst_period} line by line against the strongest period  "
                       "2. Separate one-off from recurring items  3. Plan on the lower "
                       f"quartile ({float(margin.quantile(0.25)):.1f}%), not the mean",
                impact="Planning on an average margin this unstable systematically "
                       "overstates cash in the weak periods.",
                severity="high" if cv > 0.50 else "warning",
                category="finance_margin_stability",
            ))
        elif cv <= STEADY_CV:
            opps.append(
                f"Margin is stable at {mean_m:.1f}% (SD {sd_m:.1f}pp across "
                f"{over}), so it can be used as a planning assumption."
            )
    except Exception:
        logger.warning("Margin volatility analysis failed", exc_info=True)


# ══════════════════════════════════════════════════════════
#  LOSS-MAKING SEGMENTS
# ══════════════════════════════════════════════════════════

def _finance_loss_making_segments(df, cols, stats, insights, findings, risks, opps) -> None:
    """Groups that lose money, sized against what the others earn.

    A profitable total routinely hides segments trading below cost. What
    matters is not that a segment is negative but how much of the group's
    profit it consumes, so the figure reported is the drag, not the rank.
    """
    try:
        if cols["profit"]:
            profit = df[cols["profit"]].astype(float)
        elif cols["rev"] and cols["cost"]:
            profit = df[cols["rev"]].astype(float) - df[cols["cost"]].astype(float)
        else:
            return
        # A line of rent has no revenue and loses nothing.
        earns = df[cols["rev"]] if cols["rev"] and not cols["profit"] else None
        col, seg = _losing_groups(df, profit, cols["cat"], earns)
        if col is None:
            return
        losers, earned = seg[seg < 0].sort_values(), float(seg[seg > 0].sum())
        lost = float(-losers.sum())
        share = lost / earned * 100
        # "'Yes' loses 12,000" names nobody.
        flags = {str(v).strip().lower() for v in seg.index} <= {"yes", "no", "y", "n", "true",
                                                                "false", "0", "1", "0.0", "1.0"}
        called = {k: f"'{col}: {k}'" if flags else f"'{k}'" for k in seg.index}
        rows, each = df[col].value_counts(), row_word(df, col)
        over = {k: count(int(rows.get(k, 0)), each) for k in losers.index}
        worst = losers.index[0]

        ranked = seg.sort_values(ascending=False)
        shown = ranked if len(ranked) <= 5 else pd.concat([ranked.head(2), ranked.tail(3)])
        findings.append("Profit by '{}': {}{}.".format(
            col, ", ".join(f"{called[k]} {v:,.0f}" for k, v in shown.items()),
            "" if len(ranked) <= 5 else " (the two highest and the three lowest of "
            f"{len(ranked)})"))
        risks.append(
            f"{called[worst]} loses {-losers.iloc[0]:,.0f} across {over[worst]}. Group profit is "
            f"{share:.0f}% lower than the profitable segments alone would give."
        )
        insights.append(build_insight(
            title=(f"{called[worst]} loses {lost:,.0f}, {share:.0f}% of what the others earn"
                   if len(losers) == 1 else
                   f"{len(losers)} of {len(seg)} '{col}' groups lose money: {lost:,.0f}, "
                   f"{share:.0f}% of what the others earn"),
            problem=(f"The other '{col}' groups earned {earned:,.0f}." if len(losers) == 1 else
                     f"The largest loss is {-losers.iloc[0]:,.0f}, in {called[worst]}. The groups "
                     f"that make a profit earned {earned:,.0f}."),
            cause="Whether the loss is its own or comes from shared costs booked to it is not in "
                  "the data." if len(losers) == 1 else
                  "Whether the losses are their own or come from shared costs booked to them is "
                  "not in the data.",
            evidence="; ".join(f"{called[k]}: {v:,.0f} over {over[k]}"
                               for k, v in losers.head(4).items()),
            action=f"1. Confirm how shared cost is allocated to {called[worst]}  "
                   f"2. Compare its prices and costs with those of {called[ranked.index[0]]}  "
                   "3. Decide on price, cost or exit, in that order",
            impact=(f"Without the loss the total profit would be {earned:,.0f} instead of "
                    f"{earned - lost:,.0f}." if earned > lost else
                    f"The losses turn a profit of {earned:,.0f} into a loss of "
                    f"{lost - earned:,.0f}."),
            severity="critical" if share > 25 else "high" if share > 10 else "warning",
            category="finance_segment_loss",
        ))
    except Exception:
        logger.warning("Loss-making segment analysis failed", exc_info=True)


def _losing_groups(df, profit: pd.Series, first: Optional[str], earns=None):
    """(column, the profit of each of its groups): the grouping whose
    loss-making groups take the most of what the others earn; (None, None)
    without one that matters. Only the category or department was looked at,
    and a region that lost money for three years went without a finding.

    Of twenty groups of a business that hardly earns anything several lose
    money by chance alone: where the groups have rows enough to tell, their
    profits must differ by more than that."""
    from app.engines.domains.base import group_columns
    from app.services.columns import _periods_from
    found, times = (0.0, None, None), set(_periods_from(df)[1])
    for col in dict.fromkeys(([first] if first else []) + group_columns(df)):
        if col in times or is_calendar_number(col, df[col]):
            continue
        by = profit.groupby(df[col])
        seg = by.sum(min_count=1).dropna()
        if earns is not None and (earns.groupby(df[col]).sum() <= 0).mean() >= 0.5:
            continue
        earned, lost = float(seg[seg > 0].sum()), float(-seg[seg < 0].sum())
        # Below 1% it is a rounding error on the total.
        if len(seg) < 2 or earned <= 0 or lost / earned < 0.01:
            continue
        groups = [g.dropna().to_numpy() for _, g in by if g.notna().sum() >= 3]
        if len(groups) >= 2 and scipy_stats.kruskal(*groups).pvalue >= HEADLINE_P:
            continue
        found = max(found, (lost / earned, col, seg), key=lambda f: f[0])
    return found[1:]


# ══════════════════════════════════════════════════════════
#  BENFORD FIRST-DIGIT TEST
# ══════════════════════════════════════════════════════════

# Expected share of each leading digit under Benford's law.
_BENFORD_P = np.log10(1 + 1 / np.arange(1, 10))


def _digits_by_shape(amounts: np.ndarray) -> np.ndarray:
    """The share of each leading digit that a smooth curve through these
    amounts gives. Payments of around 5,000 seldom start with a 9, and that
    is their size, not an irregularity; a pile just below a limit is what a
    smooth curve cannot follow. The curve ends where the amounts end: what it
    would place beyond the largest or the smallest is folded back, or amounts
    of anything up to 50,000 have too many that start with a 4."""
    from scipy.special import ndtr
    logs = np.log10(amounts)
    low = float(np.floor(logs.min()))
    cells = np.bincount(((logs - low) / 0.005).astype(int))
    at = np.flatnonzero(cells)
    centre, weight = low + (at + 0.5) * 0.005, cells[at] / cells.sum()
    smallest, largest = float(logs.min()), float(logs.max())
    decades = np.arange(low, np.ceil(largest) + 1)
    edges = np.clip(decades[:, None] + np.log10(np.arange(1, 11)), smallest, largest)[:, :, None]
    below = sum(ndtr((edges - c) / 0.1)
                for c in (centre, 2 * largest - centre, 2 * smallest - centre))
    return ((below[:, 1:] - below[:, :-1]) * weight).sum(axis=(0, 2))


def _finance_benford(df, cols, stats, insights, findings, risks, opps) -> None:
    """First-digit conformity on a monetary column.

    Naturally occurring transaction amounts follow Benford's law closely.
    A departure is not evidence of anything on its own — rounded pricing,
    a threshold, or a narrow value range all produce one — so this is
    reported as a place to look, never as a finding of manipulation.

    Nigrini's mean absolute deviation is used rather than the chi-square
    p-value, because chi-square rejects conformity on almost any large
    accounting population and would flag every sizeable dataset.
    """
    col = cols["rev"] or cols["cost"] or cols["actual"]
    if not col:
        return
    try:
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        s = s[s > 0]
        if cols["cat"]:
            # Salaries and rents are set at a level, whose first digit says
            # nothing: such categories are left out.
            kind = df[cols["cat"]].reindex(s.index)
            quarters = s.groupby(kind).quantile([0.25, 0.75]).unstack()
            level = quarters.index[quarters[0.75] < 1.5 * quarters[0.25]]
            s = s[~kind.isin(level)]
        if len(s) < 300:      # below this the digit shares are too noisy
            return
        # A price list has the digits of its few prices, not of transactions.
        if s.nunique() < min(0.3 * len(s), 1000):
            return
        # Benford applies to values spanning orders of magnitude. A column
        # of prices between 90 and 110 will fail the test while being
        # entirely legitimate.
        span = np.log10(float(s.max()) / float(s.min())) if s.min() > 0 else 0
        if span < 2:
            return

        # From the number itself: its text can be "1.2e-05" or "0.0".
        v = s.to_numpy(dtype=float)
        lead = (v / 10.0 ** np.floor(np.log10(v)) + 1e-9).astype(int).clip(1, 9)
        observed = np.bincount(lead, minlength=10)[1:].astype(float)
        n = observed.sum()
        expected_share = _BENFORD_P
        observed_share = observed / n
        mad = float(np.abs(observed_share - expected_share).mean())
        # Twice the deviation that chance gives this many amounts: 300 of
        # them failed a third of the time with nothing wrong.
        chance = 2 * 0.2355 / np.sqrt(n)
        if mad >= 0.015:
            unexplained = float(np.abs(observed_share - _digits_by_shape(v)).mean())
            if mad < chance or unexplained < max(0.012, chance):
                return

        # Nigrini's published thresholds for first-digit MAD.
        if mad < 0.006:
            conformity = "close conformity"
        elif mad < 0.012:
            conformity = "acceptable conformity"
        elif mad < 0.015:
            conformity = "marginal conformity"
        else:
            conformity = "non-conformity"

        worst_i = int(np.argmax(np.abs(observed_share - expected_share)))
        worst_digit = worst_i + 1
        obs_pct = observed_share[worst_i] * 100
        exp_pct = expected_share[worst_i] * 100

        findings.append(
            f"Leading-digit distribution of {col} shows {conformity} with Benford's law "
            f"(MAD {mad:.4f}, n={int(n):,})"
        )

        if mad >= 0.015:
            insights.append(build_insight(
                title=f"{col} leading digits deviate from Benford (MAD {mad:.3f})",
                problem=f"Digit {worst_digit} leads {obs_pct:.1f}% of values against "
                        f"{exp_pct:.1f}% expected — the largest departure across the nine "
                        "digits.",
                cause="Rounded pricing, an approval threshold, a fixed fee schedule and a "
                      "narrow value band all produce this pattern, as does data entered "
                      "rather than transacted. This test cannot distinguish between them "
                      "and is not, on its own, an indication of anything improper.",
                evidence=" · ".join(
                    f"{d}: {observed_share[d - 1] * 100:.1f}% vs {expected_share[d - 1] * 100:.1f}%"
                    for d in range(1, 10)) + f" (n={int(n):,}, MAD {mad:.4f})",
                action=f"1. Check whether values starting {worst_digit} cluster at a "
                       "threshold or a standard price  2. Confirm the population is "
                       "transactional rather than budgeted or rounded  3. Only if neither "
                       "explains it, sample those records for review",
                impact="Where an operational explanation exists, none. Where it does not, "
                       "the population warrants a sample check before the figures are "
                       "relied on.",
                severity="warning", category="finance_integrity",
            ))
    except Exception:
        logger.warning("Benford analysis failed", exc_info=True)


def _insights_finance(df: pd.DataFrame, stats: Dict, corrs: List) -> Dict:
    """
    Finance domain orchestrator.
    Delegates to 5 focused sub-functions — each independently testable.
    """
    insights, findings, risks, opps, actions = [], [], [], [], []

    cols = _detect_finance_cols(df)

    _finance_margin_insights(df, cols, stats, insights, findings, risks, opps)
    _finance_revenue_trend(df, cols, stats, insights, findings, risks, opps)
    _finance_cost_concentration(df, cols, stats, insights, findings, risks, opps)
    _finance_revenue_concentration(df, cols, stats, insights, findings, risks, opps)
    _finance_cost_structure(df, cols, stats, insights, findings, risks, opps)
    _finance_margin_volatility(df, cols, stats, insights, findings, risks, opps)
    _finance_loss_making_segments(df, cols, stats, insights, findings, risks, opps)
    _finance_benford(df, cols, stats, insights, findings, risks, opps)

    # Actions follow from what was found. The list this replaced ("set KPI
    # targets", "define a concentration policy: no category above 40%") was
    # the same for every file.
    cats = {getattr(i, "category", "") for i in insights}
    if "finance_segment_loss" in cats:
        actions.append("Confirm how shared cost is allocated to the loss-making segments "
                       "before deciding on price, cost or exit.")
    if any(i.title.startswith("Margin swings") for i in insights):
        actions.append("Compare the weakest period with the strongest line by line, and "
                       "plan on the lower-quartile margin rather than the average.")
    if any(getattr(i, "category", "") == "finance_trend" and i.severity != "positive"
           for i in insights):
        actions.append("Find which categories or products account for the fall in revenue.")
    if "finance_concentration" in cats:
        actions.append("Check how much of the largest category's revenue rests on a few "
                       "customers.")
    if "finance_structure" in cats:
        actions.append("Reconcile the estimated fixed cost against the actual fixed-cost "
                       "lines.")
    if "finance_integrity" in cats:
        actions.append("Check whether the unusual leading digits cluster at a threshold or "
                       "standard price before sampling records.")

    return {"findings": findings[:8], "risks": risks[:5], "opportunities": opps[:4],
            "actions": actions, "insights": insights,
            "compared": cols.get("told", set())}
