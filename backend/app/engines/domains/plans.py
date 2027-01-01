"""
domains/plans.py — what was planned against what came.

A budget, a target, a quota or an estimate beside the result it was set for:
the first question of any such file is who is furthest from it. Only a finance
file by department was asked. Sales against target by region, hours against
estimate by project or spend against budget by campaign had their medians
compared instead, or "No finding stands out" over a region 30% off its budget.

Three things make such a file say what is not so:

- A plan repeated on every row it covers: a rep's quota on each deal, a
  month's target on each day. Added up, a team that had met its quota stood at
  13% of it. Such a plan is counted once for each cell it covers, where the
  file shows which reading that is, and left alone where it does not.
- A plan for months still to come, or for one the file only partly covers.
- Rows that cannot be added up: the revenue and the costs of a profit and loss
  statement, or the satisfaction and the defects in a list of targets. More
  revenue than planned is good and more cost is not.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from app.engines.domains.base import build_insight, is_id_column, measure_columns
from app.services.columns import (
    NOT_THIS_PERIOD, PLANS, RATES, RUNNING, covered, dated, event_date, named, period_name, periods,
    pick, revenue_column, words)
from app.services.stat_guards import p_eq, same_ratio

logger = logging.getLogger(__name__)

# What comes in. A plan for it is missed by falling short, not by going over.
INCOME = ("revenue", "sales", "income", "turnover", "booking", "receipt")
_PROFIT = ("profit", "ebitda", "ebit", "margin", "surplus")
_OUTGOING = ("cost", "expense", "tax", "loss", "commission", "return", "discount", "refund")
_ESTIMATES = ("estimated", "estimate", "expected", "projected")
_ACHIEVED = ("actual", "achieved", "achievement", "realised", "realized")
_SPENT = ("amount", "spend", "spent", "expense", "expenditure", "cost", "paid", "total", "value")
_EFFORT = ("hour", "day", "minute", "effort", "duration", "time")
# Added up over the months, these count the same thing again and again.
_STANDING = RUNNING + ("temperature", "age", "headcount", "balance", "stock", "inventory")
# Words that say how a figure was come by, not what it is a figure of.
_PLAIN = {"actual", "achieved", "achievement", "realised", "realized", "real", "total", "amount", "value",
          "net", "the", "of", "in", "for", "usd", "inr", "eur", "gbp", "aed", "rs", "k", "mn",
          "lakh", "crore", "worked", "logged", "used", "spent", "booked", "sold", "made",
          "produced"}
_NOUNS = (("budget", ("budget", "budgeted")), ("target", ("target",)), ("quota", ("quota",)),
          ("goal", ("goal",)), ("forecast", ("forecast", "projected")),
          ("estimate", _ESTIMATES[:3]))
# Columns that list different measures, and columns that list who or where: a
# department called "Sales" spends its budget, it is no line of income.
_MEASURES = ("kpi", "metric", "measure", "indicator", "parameter", "objective")
_WHO = ("department", "team", "division", "function", "center", "centre", "unit", "branch",
        "store", "region", "area", "city", "country", "product", "customer", "vendor", "supplier",
        "project", "campaign", "employee", "manager", "owner", "rep", "segment", "month",
        "quarter", "year")
_TEAMS = ("hr", "human resource", "it", "legal", "finance", "admin", "operation", "support",
          "engineering")

MOST_GROUPS = 500
OFF = 10                  # per cent off its plan before a group makes a card
WORTH = 0.01              # and this share of the whole plan


@dataclass
class Plan:
    plan: str
    result: str
    good: int                    # 1 when more than planned is good, -1 bad, 0 untold
    rows: pd.DataFrame           # one row for each plan, with what came of it
    groups: List[str] = field(default_factory=list)
    # Whose plan repeats and for how long it runs; None when each row has its own.
    once: Optional[Tuple[str, str]] = None
    left_out: List[str] = field(default_factory=list)
    # The column of lines that cannot be added up, and what more of each means.
    lines: str = ""
    ways: Dict = field(default_factory=dict)
    date: Optional[str] = None

    @property
    def noun(self) -> str:
        return next((n for n, names in _NOUNS if named(self.plan, *names)), "plan")

    @property
    def reached(self) -> str:
        """The label of how much of the plan the result comes to."""
        return "{} {}".format(self.noun.capitalize(), "used" if self.good < 0 else "reached")

    def reached_means(self) -> str:
        return "{} is the total of '{}' as a share of the total of '{}'.".format(
            self.reached, self.result, self.plan)

    def share(self, start=None, end=None) -> Optional[float]:
        """How much of the plan the result comes to, in all or from `start` to
        before `end`; None where a quarter's or a year's plan is no plan for
        those months."""
        rows = self.rows
        if start is not None:
            if self.date is None or self.once and self.once[1] != "month":
                return None
            rows = rows[(rows[self.date] >= start) & (rows[self.date] < end)]
        planned = float(rows[self.plan].sum())
        return float(rows[self.result].sum()) / planned if planned > 0 else None

    @property
    def apart(self) -> bool:
        """Lines in units of their own: 4 defects and 85% satisfaction."""
        return bool(self.lines) and named(self.lines, *_MEASURES)

    @property
    def planned(self) -> float:
        return float(self.rows[self.plan].sum())

    @property
    def came(self) -> float:
        return float(self.rows[self.result].sum())

    def by(self, group: str) -> pd.DataFrame:
        """What each group planned and got: "over" and "pct" from its plan;
        whether more is "good" for it; and "wrong", how far off it is the wrong
        way (either way where nothing tells which is wrong). The worst first."""
        g = self.rows.groupby(group, observed=True)[[self.plan, self.result]]
        g = (g.mean() if self.apart else g.sum()).astype(float)
        minus = g[self.plan] < 0                    # costs written as minus amounts
        g[minus] = -g[minus]
        g = g[g[self.plan] > 0].copy()
        g["over"] = g[self.result] - g[self.plan]
        g["pct"] = g["over"] / g[self.plan] * 100
        ways = self.ways if group == self.lines else {}
        g["good"] = [-1 if minus[k] else ways.get(k, self.good) for k in g.index]
        worse = np.where(g["good"] == 0, g["pct"].abs(), -g["good"] * g["pct"])
        g["wrong"] = worse if self.apart else worse / 100 * g[self.plan]
        return g.sort_values("wrong", ascending=False)

    def worth_telling(self, amounts: pd.Series) -> pd.Series:
        """Which gaps are more than a trifle beside the whole plan."""
        return amounts.abs() >= (0 if self.apart else
                                 WORTH * float(self.rows[self.plan].abs().sum()))


# ── which columns ─────────────────────────────────────────

def _of(name) -> frozenset:
    """What a plan or a result is of: {"revenue"} of "Planned Revenue" and of
    "Actual Revenue", nothing of "Budget" and "Actual"."""
    ws = {w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words(name)}
    return frozenset(w for w in ws if w not in _PLAIN and not named(w, *PLANS, *_ESTIMATES))


def pair(df: pd.DataFrame) -> Optional[Tuple[str, str]]:
    """The plan and the column that holds what came of it, or None."""
    if not any(named(c, *PLANS, *_ESTIMATES) for c in df.columns):
        return None
    numbers = [c for c in measure_columns(df) if not named(c, *RATES, "price", *NOT_THIS_PERIOD)]
    plans = [c for c in numbers if named(c, *PLANS, *_ESTIMATES)]
    results = [c for c in numbers if c not in plans]
    revenue = revenue_column(df)
    for plan in sorted(plans, key=lambda c: named(c, *_ESTIMATES)):
        about = _of(plan)
        fits = [c for c in results if about and _of(c) == about]
        if not fits:
            fits = [c for c in results if named(c, *_ACHIEVED) and not (about and _of(c))]
            fits = fits if len(fits) == 1 else [c for c in fits if not _of(c)]
        if not fits and not about:
            if not named(plan, "budget", "budgeted"):
                fits = [revenue] if revenue in results else []
            # Whose budget it is has to be said where a file has both: set
            # against the cost, a revenue budget read as 38% under-spent.
            elif not (revenue and pick(df, "cost", "expense", kind="number", but=RATES)):
                fits = [pick(df, *_SPENT, kind="number", but=RATES, where=lambda c: c in results)]
        if fits and fits[0]:
            return plan, fits[0]
    return None


def _good(plan: str, result: str, series: pd.Series, otherwise: int) -> int:
    from app.engines.benchmarking import metric_direction
    if named(result, *INCOME) or named(plan, *INCOME):
        return 1
    way = metric_direction(result, series)
    if way:
        return way
    if named(result, *_EFFORT) or named(plan, *_EFFORT) or named(plan, "budget", "budgeted"):
        return -1
    return 1 if named(plan, "target", "quota", "goal") else otherwise


def _comes_in(line) -> bool:
    """A line of income or profit: "Online sales", "Net profit", "Income from
    services"; not "Sales commission", nor "Cost of sales"."""
    head = re.split(r" from | - |[:(]", str(line).lower())[0]
    ws = words(head)
    return bool(ws) and named(ws[-1], *INCOME, *_PROFIT) and not named(head, *_OUTGOING)


def _lines(d: pd.DataFrame, labels: List[str], plan: str, result: str) -> Tuple[str, Dict]:
    """The column whose labels are different things, with what more of each
    means: 1 good, -1 bad, 0 untold. "" when the rows can be added up."""
    from app.engines.benchmarking import metric_direction
    if _of(plan) or _of(result) or named(result, *INCOME):
        return "", {}                           # one thing on every row
    for c in labels:
        found = list(d[c].dropna().unique())
        if named(c, *_MEASURES):
            return c, {v: metric_direction(str(v)) for v in found}
        income = {v for v in found if _comes_in(v)} if not named(c, *_WHO) else set()
        if any(named(v, *_TEAMS) for v in found):
            income = {v for v in income if words(v) != ("sales",)}
        # "Direct sales, Online sales, Referral" are three ways to sell.
        from app.engines.domains.kinds import _COSTS, _RESULTS
        if income and any(named(v, *_COSTS, *_RESULTS) for v in found if v not in income):
            return c, {v: 1 if v in income else -1 for v in found}
    return "", {}


# ── a plan repeated on the rows it covers ─────────────────

_SPANS = {"month": "M", "quarter": "Q", "year": "Y"}


def _covered(when: pd.Series, span: str) -> pd.Series:
    """The rows in a month, quarter or year that the file covers from start to
    end. A plan without a span runs as long as the file, if that is 1, 3, 6 or
    12 whole months: a year's quota is not missed by the deals of four."""
    start, end = covered(when)
    if span:
        p = when.dt.to_period(_SPANS[span])
        return (p.dt.asfreq("M", "S") >= start) & (p.dt.asfreq("M", "E") <= end)
    months = (end - start).n + 1
    whole = (start <= when.min().to_period("M") and end >= when.max().to_period("M")
             and (months in (1, 3, 6) or months % 12 == 0))
    return pd.Series(whole, index=when.index)


def _read(d: pd.DataFrame, plan: str, result: str, labels: List[str],
          when: Optional[pd.Series]) -> Optional[tuple]:
    """How a plan is meant: (None, all rows, None) when each row has its own;
    ((whose, for how long), its rows, the cells that share one) when it is
    repeated; None when the file leaves that open."""
    everywhere = pd.Series(True, index=d.index)
    spans = [*_SPANS, ""] if when is not None else [""]

    def cells(who, span):
        return ([d[who]] if who else []) + (
            [when.dt.to_period(_SPANS[span])] if span else []) or [everywhere]

    def shared(keys) -> Optional[bool]:
        """Whether a cell's rows have one plan; None where a cell is a row."""
        g = d.groupby(keys, observed=True)
        several = g[plan].size() >= 2
        if not several.any() or several.mean() < 0.1:
            return None
        return bool((g[plan].nunique()[several] <= 1).mean() >= 0.95
                    and (g[result].nunique()[several] > 1).mean() >= 0.5)

    def repeats(who) -> bool:
        seen = (shared(cells(who, span)) for span in spans)
        return bool(next((s for s in seen if s is not None), False))

    own = (None, everywhere, None)
    owners = [c for c in labels if repeats(c)] or [""] * repeats("")
    if not owners:
        return own
    # Of the amounts without their sign: costs may be written as minus ones.
    size = d[[plan, result]].abs()
    ways = {("", 0): (float(size[result].sum() / size[plan].sum()), own)}
    for who in owners:
        for span in spans:
            keys = cells(who, span)
            keep = _covered(when, span) if when is not None else everywhere
            if not keep.any() or not shared(keys):
                continue
            planned = size[keep].groupby([k[keep] for k in keys], observed=True)[plan].first()
            if planned.sum() > 0:
                ways[(who, len(planned))] = (float(size.loc[keep, result].sum() / planned.sum()),
                                             ((who, span), keep, keys))
    # A target of 100 on each day is one for the day or one for the month. It
    # was set near what was expected: the reading that comes closest to that,
    # unless another comes nearly as close.
    near = sorted(((abs(np.log(r)), i, way) for i, (r, way) in enumerate(ways.values()) if r > 0),
                  key=lambda w: w[:2])
    if not near or near[0][0] > np.log(2.5) or (
            len(near) > 1 and near[1][0] - near[0][0] < np.log(1.5)):
        return None
    return near[0][2]


def so_far(df: pd.DataFrame) -> Tuple[pd.DataFrame, str]:
    """The rows up to the last one with a result, and a sentence about the
    others. A sheet of the year's budget lists the months to come with a
    nought: spending "fell to 0", and the forecast went on from there."""
    both = pair(df)
    if both is None:
        return df, ""
    try:
        came = pd.to_numeric(df[both[1]], errors="coerce").fillna(0)
        date = event_date(df, at_least=2)
        when = df[date] if date else periods(df)
        if when is None or not (came != 0).any():
            return df, ""
        order = pd.Series(pd.factorize(when, sort=True)[0], index=df.index)
        done = order[came != 0].max()
        ahead = order > done
        if not ahead.any():
            return df, ""
        last = when[order == done].iloc[0]
        if date and when.dt.day.nunique() == 1:
            last = last.to_period("M")            # "after 01 Jun" of a sheet by month
        return df[~ahead], "{:,} rows have a plan for after {} but no result yet, and are left out.".format(
            int(ahead.sum()), period_name(last))
    except Exception:
        logger.warning("looking for months still to come failed", exc_info=True)
        return df, ""


def plan_of(df: pd.DataFrame, otherwise: int = 0) -> Optional[Plan]:
    """`find`, but for a list of deals, where each has its owner's quota."""
    from app.engines.domains.pipeline import detect_columns
    try:
        if pair(df) is None or detect_columns(df).usable:
            return None
        return find(df, otherwise)
    except Exception:
        logger.warning("looking for a plan failed", exc_info=True)
        return None


def readable(df: pd.DataFrame, otherwise: int = 0) -> Tuple[pd.DataFrame, Optional[Plan], List[str]]:
    """(the file with only what can be added up, its plan if it has one, what
    was left out in a sentence each). Every engine adds up and averages what it
    is given: a year's budget "fell to 0" in the months to come, and revenue
    and costs made one total of which revenue was 55%."""
    from app.engines.domains.kinds import apart
    df, notes = apart(df)
    df, ahead = so_far(dated(df))
    found = plan_of(df, otherwise)
    if found is not None and found.lines:
        df = df.drop(columns=[found.plan, found.result])
    return df, found, notes + ([ahead] if ahead else [])


def one_thing(a: str, b: str) -> bool:
    """Whether one column plans what the other holds: "Estimated Hours" and
    "Actual Hours" move together because the one was made for the other."""
    return any(named(x, *PLANS, *_ESTIMATES) and _of(x) and _of(x) == _of(y)
               for x, y in ((a, b), (b, a)))


def find(df: pd.DataFrame, otherwise: int = 0) -> Optional[Plan]:
    """The plan of a file and what came of it, or None. `otherwise`: whether
    more than planned is good (1) or bad (-1) where no name tells."""
    from app.services.dtypes import is_text_dtype
    both = pair(df)
    if both is None:
        return None
    df, ahead = so_far(df)
    left_out = [ahead] if ahead else []
    plan, result = both
    labels = [c for c in df.columns
              if (is_text_dtype(df[c]) or isinstance(df[c].dtype, pd.CategoricalDtype))
              and 2 <= df[c].nunique() <= MOST_GROUPS and not is_id_column(c, df[c])]
    date = event_date(df, at_least=2)
    if date and df[date].notna().mean() < 0.9:
        date = None
    d = df[labels + ([date] if date else [])].copy()
    for c in both:
        d[c] = pd.to_numeric(df[c], errors="coerce")
    d = d.dropna(subset=list(both) + ([date] if date else []))
    if (d[list(both)] <= 0).all().all():
        d[list(both)] = -d[list(both)]                    # spending as minus amounts
    if named(result, *_STANDING):
        when = d[date] if date else periods(df)
        if when is not None and when.nunique() > 1:
            return None
    lines, ways = _lines(d, labels, plan, result)
    if len(d) < 2 or not lines and d[plan].sum() <= 0:
        return None
    read = _read(d, plan, result, labels, d[date] if date else None)
    if read is None:
        return None
    once, keep, keys = read
    if once:
        if not keep.all():
            left_out.append({"month": "Months", "quarter": "Quarters", "year": "Years"}[once[1]]
                            + " the data only partly covers are left out.")
        g = d[keep].groupby([k[keep] for k in keys], observed=True)
        # Only a column with one value in each cell can share out its plan.
        labels = [c for c in labels if g[c].nunique().max() <= 1]
        d = g.agg({plan: "first", result: "sum", **{c: "first" for c in labels},
                   **({date: "min"} if date else {})}).reset_index(drop=True)
    elif not lines and not 0.05 <= d[result].sum() / d[plan].sum() <= 20:
        return None                               # rupees against lakhs, not a gap
    lines, ways = (lines, ways) if lines in labels else ("", {})
    return Plan(plan, result, _good(plan, result, df[result], otherwise), d,
                [lines] if lines else labels, once, left_out, lines, ways, date)


# ── who is furthest from it ───────────────────────────────

def _explained(found: Plan, group: str) -> Tuple[float, Optional[float]]:
    """(how much of the rows' distance from their plan the group explains, for
    the number of groups it takes; p of the groups being alike)."""
    d = found.rows[[found.plan, found.result, group]].dropna()
    d = d[d[found.plan] > 0]
    x, y, n = d[found.plan], d[found.result], len(d)
    k = d[group].nunique()
    if k < 2 or n <= k:
        return 0.0, None
    away = (y - x * y.sum() / x.sum()) / np.sqrt(x)
    left = ((away - away.groupby(d[group], observed=True).transform("mean")) ** 2).sum() / (n - k)
    total = float(away.var())
    return (1 - float(left) / total if total else 0.0), same_ratio(y, x, d[group])


def grouping(found: Plan, first: Optional[str] = None) -> Tuple[Optional[str], Optional[float]]:
    """The column that shows best who is off plan, and p of its groups being
    alike. `first` is taken where two show it as well."""
    if found.lines:
        return found.lines, None
    best, p, seen = None, None, -1.0
    for c in sorted(found.groups, key=lambda c: c != first):
        if len(found.by(c)) < 2:
            continue
        share, alike = _explained(found, c)
        if share > seen + 0.01:
            best, p, seen = c, alike, share
    return best, p


def _figures(*values, sign: str = "") -> List[str]:
    """The figures with the decimals they need: 0.6 short of a target of 4.8
    was "1 less than planned"."""
    size = max(abs(v) for v in values)
    places = (0 if size >= 100 or all(float(v).is_integer() for v in values) else
              1 if size >= 10 else 2)
    return ["{:{},.{}f}".format(v, sign, places) for v in values]


def _gap(name, row, found: Plan) -> str:
    over = _figures(row["over"], row[found.plan], sign="+")[0]
    return "{} {:+.1f}% ({})".format(name, row["pct"], over)


def _how_read(found: Plan) -> str:
    """What the reader has to know about how the plan was read, or ""."""
    said = []
    if found.once:
        who, span = found.once
        said.append(
            "'{}' repeats on the rows of each '{}' and {}: it is counted once for each.".format(
                found.plan, who, span) if who and span else
            "'{}' repeats on the rows of each '{}': it is counted once for each.".format(
                found.plan, who) if who else
            "'{}' repeats on the rows of each {}: it is counted once for each.".format(
                found.plan, span) if span else
            "'{}' is one figure for the whole file and is counted once.".format(found.plan))
    return "".join(" " + s for s in said + found.left_out)


def _why(found: Plan) -> str:
    return ("The data shows the gap, not whether the budget or the trading moved; that needs the "
            "assumptions behind the budget." if found.noun == "budget" else
            "The data shows the gap, not whether the plan or the result is out of line: that "
            "takes what the plan was based on.")


def _off_plan(found: Plan, g: pd.DataFrame, p) -> list:
    """The groups that get a card: the one furthest off its plan in all, and
    among unlike lines also the one furthest off for its size. A shortfall of
    8% in revenue is a million where 35% too much for marketing is a third."""
    pct = g["wrong"] if found.apart else g["wrong"] / g[found.plan] * 100
    off = (pct >= OFF) & found.worth_telling(g["over"])
    if not found.apart and (p is None or p < 0.05):
        off |= (pct >= OFF / 2) & found.worth_telling(g["over"] / 3)
    if not off.any():
        return []
    first = g.index[off.to_numpy()][0]
    return list(dict.fromkeys([first, pct[off].idxmax()] if found.lines else [first]))


def _group_card(found: Plan, g: pd.DataFrame, k, p, category: str, insights, risks) -> None:
    """An IT department 30% over its budget all year was a bullet in a list,
    under a headline that compared the departments' typical invoice."""
    row, noun = g.loc[k], found.noun
    good, more, pct = row["good"], row["over"] > 0, "{:.0f}".format(abs(row["pct"]))
    came, planned, gap = _figures(row[found.result], row[found.plan], abs(row["over"]))
    if good > 0:
        title = "'{}' is {}% short of its {}: {} less than planned".format(k, pct, noun, gap)
    elif good < 0 and noun == "budget":
        title = "'{}' is {}% over budget: {} more than planned".format(k, pct, gap)
    elif good < 0:
        title = "'{}' is {}% over its {}: {} more than planned".format(k, pct, noun, gap)
    else:
        title = ("'{}' is {}% above its {}: {} more than planned" if more else
                 "'{}' is {}% below its {}: {} less than planned").format(k, pct, noun, gap)
    if good:
        risks.append(title + ".")
    scattered = p is not None and p >= 0.05
    if good < 0 and noun == "budget":
        action = ("1. List the '{}' lines by how far each is over  2. Check them against the "
                  "commitments behind the budget  3. Decide whether to rein the spending in or "
                  "re-forecast").format(k)
    elif good > 0:
        action = ("1. List the '{}' lines by how far each falls short  2. Check whether volume "
                  "or price is behind it  3. Re-forecast if the plan no longer holds").format(k)
    else:
        action = ("1. List the '{}' records by how far each is off  2. Check what the plan was "
                  "based on  3. Change the plan or the work, whichever is out of line").format(k)
    rest = g.drop(index=k)
    insights.append(build_insight(
        title=title,
        problem="'{}' in '{}' comes to {}, {}% {} than the {} in '{}'.".format(
            found.result, k, came, pct, "more" if more else "less", planned, found.plan),
        cause=_why(found) + (
            " The groups differ no more than single records do (p{}), so look at the largest "
            "records first.".format(p_eq(p)) if scattered else ""),
        evidence=" · ".join([_gap("{}:".format(i), r, found) for i, r in g.head(5).iterrows()]
                            + [s for s in (_how_read(found).strip(),) if s]),
        action=action,
        impact=("Without '{}', the total is {:+.1f}% against {}.".format(
            k, rest["over"].sum() / rest[found.plan].sum() * 100, noun)
                if len(rest) and not found.lines else ""),
        severity="info" if not good else
        "high" if abs(row["pct"]) >= 20 and not scattered else "warning", category=category))


def _best_line(found: Plan, g: pd.DataFrame, category: str, insights) -> None:
    """The line that did better than planned; unlike lines have no total to
    say it of."""
    ahead = g[g["good"] * g["pct"] >= OFF]
    ahead = ahead[found.worth_telling(ahead["over"])]
    if not found.lines or ahead.empty:
        return
    k = ahead["wrong"].idxmin()
    row, more = ahead.loc[k], ahead.loc[k, "over"] > 0
    came, planned, gap = _figures(row[found.result], row[found.plan], abs(row["over"]))
    insights.append(build_insight(
        title=("'{}' is {:.0f}% above its {}: {} more than planned" if more else
               "'{}' is {:.0f}% below its {}: {} less than planned").format(
                   k, abs(row["pct"]), found.noun, gap),
        problem="'{}' in '{}' comes to {}, against {} in '{}'.".format(
            found.result, k, came, planned, found.plan),
        cause="The data does not show why: a good result and an easy plan look the same here.",
        evidence=" · ".join(_gap("{}:".format(i), r, found)
                            for i, r in ahead.sort_values("wrong").head(5).iterrows()),
        action="Compare the plan with earlier years before changing it.",
        impact="", severity="positive", category=category))


def since_when(found: Plan, by: str, ways: pd.Series, category: str, insights,
               risks) -> Optional[str]:
    """The group that left its plan in the latest three months, with a card
    about it; or None. A year's total hides what began last quarter. `ways`:
    whether more is good for each group."""
    date = found.date
    if date is None:
        return None
    df, plan, result = found.rows, found.plan, found.result
    when = df[date]
    last = when.max()
    start = (last - pd.DateOffset(months=3)).normalize()
    recent = when > start
    if recent.sum() < 10 or (~recent).sum() < 10:
        return None
    # A group has drifted when its lines' result-to-plan ratios in the latest
    # three months differ from its earlier ones beyond line-to-line noise
    # (Mann-Whitney, Bonferroni over the groups), by 10 points or more.
    # Measured against the whole budget instead, a 30% overrun in marketing
    # was lost beside the salary bill.
    from scipy.stats import mannwhitneyu
    rows = []
    groups = [(k, part) for k, part in df.groupby(by, observed=True) if ways.get(k, 0)]
    for k, part in groups:
        r, e = part[recent.loc[part.index]], part[~recent.loc[part.index]]
        rp, ep = r[plan], e[plan]
        if rp.sum() <= 0 or ep.sum() <= 0 or len(r) < 8 or len(e) < 8:
            continue
        way = -ways[k]
        try:
            p = float(mannwhitneyu((r[result] / rp.where(rp > 0)).dropna(),
                                   (e[result] / ep.where(ep > 0)).dropna(),
                                   alternative="less" if way < 0 else "greater").pvalue)
        except ValueError:
            continue
        over = r[result].sum() - rp.sum()
        now, before = over / rp.sum() * 100, (e[result].sum() - ep.sum()) / ep.sum() * 100
        rows.append((way * (now - before), k, now, before, over, way,
                     min(p * len(groups), 1.0)))
    rows.sort(key=lambda x: -x[0])
    drift = [x for x in rows if x[0] >= 10 and x[6] < 0.01
             and (found.apart or x[5] * x[4] >= 0.001 * abs(found.planned))]
    if not drift:
        return None
    _by, k, now, before, amount, way, _p = drift[0]
    noun, began = found.noun, (start + pd.Timedelta(days=1)).strftime("%b %Y")
    up_to = last.strftime("%d %b %Y")
    if way > 0:
        line = ("'{}' ran {:+.1f}% against {} in the latest three months (to {}), against "
                "{:+.1f}% before: {:+,.0f} over in those months.").format(
                    k, now, noun, up_to, before, amount)
        title = ("'{}' overspending since {}: {:+.1f}% against budget".format(k, began, now)
                 if noun == "budget" else
                 "'{}' above its {} since {}: {:+.1f}%".format(k, noun, began, now))
        action = ("1. List the '{}' lines in the latest three months by size  2. Check them "
                  "against the commitments behind the budget  3. Decide whether to rein the "
                  "spending in or re-forecast").format(k) if noun == "budget" else (
                  "1. List the '{}' records of the latest three months by how far each is off  "
                  "2. Check what the plan was based on  3. Change the plan or the work, "
                  "whichever is out of line").format(k)
        impact = "{:,.0f} over budget in three months; at that rate about {:,.0f} a year.".format(
            amount, amount * 4) if noun == "budget" else ""
    else:
        line = ("'{}' came to {:+.1f}% against {} in the latest three months (to {}), against "
                "{:+.1f}% before: {:,.0f} short in those months.").format(
                    k, now, noun, up_to, before, abs(amount))
        title = "'{}' behind its {} since {}: {:+.1f}%".format(k, noun, began, now)
        action = ("1. List what '{}' sold less of in the latest three months  2. Check whether "
                  "customers, volume or price is behind it  3. Re-forecast if it lasts").format(k)
        impact = "{:,.0f} short in three months; at that rate about {:,.0f} a year.".format(
            abs(amount), abs(amount) * 4)
    risks.append(line)
    insights.append(build_insight(
        title=title, problem=line,
        cause="The data shows when the spending moved away from its budget, not why: "
              "a price rise, more volume, or a budget set too low."
              if way > 0 and noun == "budget" else
              "The data shows when the result left its plan, not why.",
        evidence=" · ".join("{}: {:+.1f}% recent vs {:+.1f}% before".format(x[1], x[2], x[3])
                            for x in rows[:5]),
        action=action, impact=impact,
        severity="high" if abs(now) >= 20 else "warning", category=category))
    return k


def group_insights(found: Plan, category: str, insights, findings, risks,
                   first: Optional[str] = None) -> Optional[str]:
    """Who is furthest from plan, and who left it in the latest quarter. An
    overall variance near zero can hide one category 30% over and another
    under. Returns the column it is told by."""
    by, p = grouping(found, first)
    if by is None:
        return None
    g = found.by(by)
    material = g[(g["pct"].abs() >= 5) & found.worth_telling(g["over"])]
    if not material.empty:
        findings.append(("Budget variance by '{}': {}." if found.noun == "budget" else
                         "Against plan by '{}': {}.").format(
            by, " · ".join(_gap(k, r, found) for k, r in material.head(3).iterrows())))
    told = since_when(found, by, g["good"], category, insights, risks)
    for k in _off_plan(found, g, p):
        if k != told:
            _group_card(found, g, k, p, category, insights, risks)
    _best_line(found, g, category, insights)
    return by


def total_insight(found: Plan, category: str, insights, findings, risks) -> None:
    """The whole of the result against the whole of the plan."""
    if found.lines:
        return
    pct = (found.came / found.planned - 1) * 100
    came, planned, gap = _figures(found.came, found.planned, abs(found.came - found.planned))
    findings.append("'{}' comes to {:.0f}% of '{}' ({} against {}).".format(
        found.result, pct + 100, found.plan, came, planned) + _how_read(found))
    if not found.good:
        return
    wrong = -found.good * pct
    x, y = found.rows[found.result], found.rows[found.plan]
    evidence = "In {:,} of {:,} cases the result is above the plan, in {:,} below it.".format(
        int((x > y).sum()), len(x), int((x < y).sum())) + _how_read(found)
    problem = "'{}' comes to {}, against {} in '{}'.".format(
        found.result, came, planned, found.plan)
    if wrong >= OFF:
        title = ("'{}' is {:.0f}% short of '{}': {} less than planned" if pct < 0 else
                 "'{}' is {:.0f}% over '{}': {} more than planned").format(
                     found.result, abs(pct), found.plan, gap)
        risks.append(title + ".")
        insights.append(build_insight(
            title=title, problem=problem, cause=_why(found), evidence=evidence,
            action="Find the records with the largest gaps and check whether each comes from "
                   "the plan or from the result.",
            impact="", severity="critical" if wrong >= 30 else "high" if wrong >= 20 else "warning",
            category=category))
    elif wrong <= -2:
        insights.append(build_insight(
            title=("'{}' is {:.0f}% above '{}': {} more than planned" if pct > 0 else
                   "'{}' is {:.0f}% under '{}': {} less than planned").format(
                       found.result, abs(pct), found.plan, gap),
            problem=problem,
            cause="The data does not show why: a good result and an easy plan look the same here.",
            evidence=evidence, action="Compare the plan with earlier years before changing it.",
            impact="", severity="positive", category=category))


def plan_insights(found: Optional[Plan], category: str = "target",
                  first: Optional[str] = None) -> dict:
    """What a file's plan and its result say together, as an engine gives it,
    and the comparisons that this makes idle: what matters of a result that was
    planned is how far it is from its plan, not that salaries are twelve times
    travel."""
    insights, findings, risks = [], [], []
    try:
        if found is None:
            return {}
        group_insights(found, category, insights, findings, risks, first)
        total_insight(found, category, insights, findings, risks)
    except Exception:
        logger.warning("comparison with the plan failed", exc_info=True)
    return {"insights": insights, "findings": findings, "risks": risks,
            "actions": ["Explain the largest budget variances line by line."]
            if found.noun == "budget" and insights else [],
            "compared": {(c, found.result) for c in found.groups}}
