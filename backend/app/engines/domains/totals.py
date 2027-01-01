"""
domains/totals.py — sheets with one row for each region, product or branch.

Their rows are totals, not records: "Revenue per record: median 42,548" was
the headline of the sales of four regions. Here it is who brings how much. And
where the sheet sets two periods side by side, "Sales 2023" and "Sales 2024",
it is what changed: a city that lost a third of its sales while the others
grew went unmentioned. (From three periods on the columns are read as rows,
see engines/sheet_layout.py.)
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from app.engines.domains.base import build_insight, is_id_column, measure_columns
from app.engines.domains.plans import _TEAMS, _WHO, OFF, WORTH, Plan, _comes_in, _figures, grouping
from app.services.columns import PLANS, RATES, money_column, named, summary_of, words
from app.services.stat_guards import p_eq
from app.services.wording import count, once

logger = logging.getLogger(__name__)

MOST_ROWS = 2000
# What a row can be the total of. Not a person: one row for each customer or
# employee is a list of them.
_PARTS = ("region", "zone", "area", "territory", "state", "country", "city", "town", "district", "branch",
          "store", "shop", "outlet", "location", "site", "plant", "warehouse", "market", "product", "item",
          "category", "brand", "line", "department", "division", "team", "unit", "center", "centre",
          "segment", "channel", "type", "service", "particulars", "head")
# The mean of it is a figure; its sum over the rows is none.
_NO_SUM = RATES + PLANS + ("price", "age", "temperature", "mark", "grade", "gpa", "height", "weight", "nps")
# It is added up over places, though not over months.
_COUNTED = ("population", "inhabitant", "household", "headcount", "employee", "student", "customer",
            "subscriber", "user", "member", "patient", "stock", "inventory", "balance", "asset", "deposit", "loan")

_THEN = re.compile(r"(?<![a-z])(?:(?:last|previous|prior|prev)[\s_\-.]*(year|month|quarter|period|yr)"
                   r"|previous|prior|ly|py)(?![a-z])", re.I)
_NOW = re.compile(r"(?<![a-z])(?:(?:this|current|curr)[\s_\-.]*(year|month|quarter|period|yr)"
                  r"|current|ty|cy)(?![a-z])", re.I)
_SPANS = {"year": ("last year", "this year"), "month": ("last month", "this month"),
          "quarter": ("last quarter", "this quarter"), "period": ("the period before", "this period")}
_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")


def parts_of(df: pd.DataFrame) -> List[str]:
    """The columns that say what each row is the total of, "Region" and
    "Product" of a row for each pair; [] for a file of records."""
    from app.services.dtypes import is_categorical_like
    if not 3 <= len(df) <= MOST_ROWS or len(df.select_dtypes(include=["datetime", "datetimetz"]).columns):
        return []
    labels = [c for c in df.columns if is_categorical_like(df[c]) and not pd.api.types.is_numeric_dtype(df[c])]
    if not labels or df[labels].isna().any().any() or df[labels].duplicated().any():
        return []
    sizes = df[labels].nunique()
    if len(labels) > 1 and sizes.min() >= 2 and len(df) >= 0.7 * float(sizes.prod()) \
            and any(named(c, *_PARTS) for c in labels):
        return labels                                  # a row for each pair, as no list of sales has
    return labels if any(sizes[c] == len(df) and named(c, *_PARTS) and not is_id_column(c, df[c])
                         for c in labels) else []


# ── two periods side by side ──────────────────────────────

@dataclass
class Change:
    what: str                    # "Sales"; "" for columns called "2023" and "2024"
    before: str                  # the column of the earlier period
    after: str
    was: str                     # "2023", "last year"
    now: str
    good: int = 0                # 1 when more of it is good, -1 bad, 0 untold

    @property
    def label(self) -> str:
        from app.engines.chart_exporter import _label
        return _label(self.what) if self.what else "The total"


def _when(kind: str, when: str) -> Optional[float]:
    """Where a period stands among others of its kind, or None."""
    if kind == "Quarter":
        from app.services.columns import _written_periods
        p = _written_periods(pd.Series([when]))
        return None if p is None or not hasattr(p.iloc[0], "ordinal") else float(p.iloc[0].ordinal)
    numbers = re.findall(r"\d+", when)
    if kind == "Date":
        return float("".join(numbers))
    if kind == "Year":
        return float(numbers[0][-2:]) + 100 * (len(numbers[0]) != 4 or int(numbers[0]) >= 2000)
    month = next((k for k, m in enumerate(_MONTHS, 1) if m in when.lower()), None)
    year = next((n for n in numbers if len(n) == 4), numbers[0] if month and numbers else "0")
    if month is None:
        month = next((int(n) for n in numbers if len(n) <= 2), 0)
    return float(int(year[-2:]) + 100 * (not year.startswith("19"))) * 12 + month


def _bare(text: str) -> str:
    return re.sub(r"[\s_\-.]+", " ", re.sub(r"\(\s*\)", "", text)).strip(" -_:(),")


def _numbers(df: pd.DataFrame) -> list:
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])
            and not pd.api.types.is_bool_dtype(df[c]) and df[c].notna().any()]


def _dated(columns) -> Dict[tuple, Dict[float, tuple]]:
    """The columns that are one figure at different times: {(kind, its words):
    {place in time: (column, period, figure)}}."""
    from app.engines.sheet_layout import period_in
    out: Dict[tuple, Dict[float, tuple]] = {}
    for c in columns:
        period = period_in(c)
        at = _when(period[0], period[1]) if period else None
        if at is not None:
            out.setdefault((period[0], words(period[2])), {})[at] = (c, period[1], period[2])
    return out


def latest(df: pd.DataFrame, col):
    """"Sales 2024" for the "Sales 2023" of a sheet that has both: the first
    of them was the revenue of every such sheet."""
    if col is None or not (re.search(r"\d", str(col)) or any(m in str(col).lower() for m in _MONTHS)):
        return col
    for at in _dated(_numbers(df)).values():
        if len(at) >= 2 and any(c == col for c, _w, _f in at.values()):
            return at[max(at)][0]
    return col


def earlier(df: pd.DataFrame) -> set:
    """The columns of a figure that has one for a later period beside it."""
    out = {x.before for x in changes(df)}
    for at in _dated(_numbers(df)).values():
        out |= {c for k, (c, _w, _f) in at.items() if k != max(at)}
    return out


def changes(df: pd.DataFrame) -> List[Change]:
    """The figures given for two periods in columns of their own, in the order
    of the columns. Of three, the latest two."""
    from app.engines.sheet_layout import written
    numbers = _numbers(df)
    if len(numbers) < 2:
        return []
    found = _dated(numbers)
    known = {c for at in found.values() for c, _w, _f in at.values()}
    then, now, plain = {}, {}, {}
    for c in numbers:
        if c in known:
            continue
        text = written(c)
        old, new = _THEN.search(text), _NOW.search(text)
        if old:
            what = _bare(text[:old.start()] + " " + text[old.end():])
            then[words(what)] = (c, (old.group(1) or "").lower().replace("yr", "year") or (
                "year" if old.group(0).lower() in ("ly", "py") else "period"), what)
        elif new:
            now[words(_bare(text[:new.start()] + " " + text[new.end():]))] = c
        else:
            plain[words(text)] = c
    out = []
    for at in found.values():
        if len(at) >= 2:
            (c0, was, name), (c1, is_now, _n) = (at[k] for k in sorted(at)[-2:])
            out.append(Change(name, c0, c1, was, is_now))
    for what, (c, span, name) in then.items():
        later = now.get(what) or plain.get(what)
        if later is not None and (what or now.get(what)):
            out.append(Change(name, c, later, *_SPANS[span]))
    whole = bool(out) and bool(parts_of(df))
    out = [x for x in out if _adds_up(df, x, whole)]
    for x in out:
        x.good = _good(x, df)
    return sorted(out, key=lambda x: list(df.columns).index(x.after))


def _adds_up(df: pd.DataFrame, x: Change, totals: bool) -> bool:
    """Whether the rows of a figure can be added up: not prices, nor marks,
    nor two columns called only "2023" and "2024" that hold shares."""
    from app.engines.chart_exporter import is_additive
    if x.what:
        return not named(x.what, *_NO_SUM) and (totals or is_additive(x.what) or named(x.what, *_COUNTED))
    both = df[[x.before, x.after]].astype(float)
    return not (both.abs().max().max() <= 100 and (both.dropna() % 1 != 0).any().any())


def _good(x: Change, df: pd.DataFrame) -> int:
    from app.engines.domains.kinds import _COSTS
    from app.engines.domains.over_time import _better
    from app.engines.domains.plans import INCOME
    if not x.what:
        # "FY23" and "FY24" of salaries, rent and travel: spending.
        return -1 if any(np.mean([named(v, *_COSTS) for v in df[c].unique()]) >= 0.6
                         for c in _labels(df) if not named(c, *_WHO)) else 0
    return -1 if named(x.what, *_COSTS) else 1 if named(x.what, *INCOME) else _better(x.what, df[x.after])


def _labels(df: pd.DataFrame) -> List[str]:
    from app.services.dtypes import is_categorical_like
    return [c for c in df.columns if is_categorical_like(df[c]) and not pd.api.types.is_numeric_dtype(df[c])
            and 2 <= df[c].nunique() <= 500 and not is_id_column(c, df[c])]


def statement_lines(df: pd.DataFrame) -> Optional[Tuple[str, Dict]]:
    """The column that lists the lines of a profit and loss statement, with
    what more of each means (1 good, -1 bad, 0 a sum of others); None where
    the rows can be added up. Of revenue, costs and profit there is no total."""
    from app.engines.domains.kinds import _COSTS, _RESULTS
    for c in _labels(df):
        found = list(df[c].dropna().unique())
        if named(c, *_WHO) or len(found) != len(df):
            continue
        income = {v for v in found if _comes_in(v)}
        if any(named(v, *_TEAMS) for v in found):
            income = {v for v in income if words(v) != ("sales",)}         # a department
        if income and any(named(v, *_COSTS, *_RESULTS) for v in found if v not in income):
            return c, {v: 1 if v in income else 0 if named(v, *_RESULTS) else -1 for v in found}
    return None


def held_totals(df: pd.DataFrame) -> str:
    """"12 months", "8 rows": how many totals a sheet of them holds; "" for a
    file of records. Eight regions are all there are, no sample of eight."""
    summary = summary_of(df)
    if summary is not None:
        return count(len(summary.names), summary.unit)
    return count(len(df), "row") if parts_of(df) or statement_lines(df) else ""


def table(df: pd.DataFrame, x: Change, group: str = "") -> pd.DataFrame:
    """What each group, or each row, "was" and is "now", how much "over" that
    is, and "pct", without one where it was nothing or it is or was a loss."""
    d = pd.DataFrame({"was": pd.to_numeric(df[x.before], errors="coerce").astype(float).fillna(0.0),
                      "now": pd.to_numeric(df[x.after], errors="coerce").astype(float).fillna(0.0)})
    if (d <= 0).all().all():
        d = -d                                             # costs written as minus amounts
    g = d.groupby(df[group], observed=True).sum() if group else d
    g["over"] = g["now"] - g["was"]
    g["pct"] = (g["over"] / g["was"].where((g["was"] > 0) & (g["now"] >= 0))) * 100
    return g


def told_by(df: pd.DataFrame, x: Change) -> Tuple[Optional[str], Optional[float]]:
    """The column that shows best who moved, and p of its groups being alike."""
    labels = _labels(df)
    rows = df[labels].copy()
    for c in (x.before, x.after):
        rows[c] = pd.to_numeric(df[c], errors="coerce").astype(float).fillna(0.0)
    return grouping(Plan(x.before, x.after, x.good, rows, labels))


def _moved(was: float, now: float) -> str:
    """"rose 12%", or "" where no percentage says it."""
    if was <= 0 or now < 0:
        return ""
    pct = (now / was - 1) * 100
    return "{} {:.0f}%".format("rose" if pct > 0 else "fell", abs(pct))


def whole_title(x: Change, was: float, now: float) -> str:
    from app.engines.chart_exporter import fmt_pair
    moved = _moved(was, now)
    if not moved:
        a, b = fmt_pair(was, now)
        return "{} went from {} in {} to {} in {}".format(x.label, a, x.was, b, x.now)
    pct = (now / was - 1) * 100
    if abs(pct) < 0.05:
        return "{} did not change from {} to {}".format(x.label, x.was, x.now)
    if abs(pct) < 1:
        return "{} hardly changed from {} to {} ({:+.1f}%)".format(x.label, x.was, x.now, pct)
    return "{} {} from {} to {}".format(x.label, moved, x.was, x.now)


def group_title(x: Change, k, row) -> str:
    moved, who = _moved(row["was"], row["now"]), "{} of '{}'".format(x.label, k) if x.what else "'{}'".format(k)
    if not moved:
        a, b = _figures(row["was"], row["now"])
        return "{} went from {} in {} to {} in {}".format(who, a, x.was, b, x.now)
    return ("{} {} from {} to {}: {} more" if row["over"] > 0 else "{} {} from {} to {}: {} less").format(
        who, moved, x.was, x.now, _figures(abs(row["over"]))[0])


def _step(k, row) -> str:
    over = _figures(row["over"], row["was"], sign="+")[0]
    if row["was"] > 0 and row["now"] >= 0:
        return "{} {:+.1f}% ({})".format(k, row["pct"], over)
    return "{} {} (from {} to {})".format(k, over, *_figures(row["was"], row["now"]))


def _whole_card(x: Change, df: pd.DataFrame, out: Dict) -> None:
    d = table(df, x)
    was, now = float(d["was"].sum()), float(d["now"].sum())
    up, down, n = int((d["over"] > 0).sum()), int((d["over"] < 0).sum()), len(d)
    title = whole_title(x, was, now)
    bad = -x.good * ((now / was - 1) * 100 if was > 0 else 100.0 if now > was else -100.0)
    came, before, gap = _figures(now, was, abs(now - was))
    out["whole"].append(title + ".")
    out["insights"].append(build_insight(
        title=title,
        problem=("'{}' comes to {}, {} more than the {} in '{}'." if now > was else
                 "'{}' comes to {}, {} less than the {} in '{}'.").format(x.after, came, gap, before, x.before),
        cause="Two periods show what changed, not why, and no trend: either of them can have been out of "
              "the ordinary.",
        evidence="All {:,} rows rose.".format(n) if up == n else "All {:,} rows fell.".format(n) if down == n
        else "{:,} of {:,} rows rose, {:,} fell.".format(up, n, down),
        action="1. Look first at the rows that changed most  2. Ask what was different then: prices, "
               "customers, supply  3. Set the change beside what was planned",
        impact="", severity="high" if bad >= 20 else "warning" if bad >= 5 else
        "positive" if bad <= -1 else "info", category="trend"))
    (out["risks"] if bad >= 5 else out["opportunities"] if bad <= -5 else []).append(title + ".")


def _card(x: Change, k, g: pd.DataFrame, good: int, base: float, out: Dict, p=None, lines=False) -> None:
    """One group, or one line of a statement, and how it moved."""
    row, rest = g.loc[k], g.drop(index=k)
    title, bad = group_title(x, k, row), good * row["over"] < 0
    came, before = _figures(row["now"], row["was"])
    large = (not row["pct"] < np.inf or abs(row["pct"]) >= 20) and abs(row["over"]) >= 0.05 * base
    scattered = p is not None and p >= 0.05
    was, over = float(rest["was"].sum()), float(rest["over"].sum())
    out["insights"].append(build_insight(
        title=title,
        problem="'{}' comes to {} in '{}', against {} in '{}'.".format(k, came, x.after, before, x.before),
        cause="The sheet shows what changed, not why." + (
            " The groups differ no more than single records do (p{}), so look at the largest "
            "records first.".format(p_eq(p)) if scattered else ""),
        evidence=" · ".join(_step("{}:".format(i), r) for i, r in
                            g.reindex(g["over"].abs().sort_values(ascending=False).index).head(5).iterrows()),
        action=("1. List what '{}' is made of in both periods  2. Find what changed: the price, the amount or "
                "the business  3. Check whether the earlier period was out of the ordinary" if lines else
                "1. Look at '{}' by itself, row by row  2. Find what changed there and not in the others  "
                "3. Check whether the earlier period was out of the ordinary").format(k),
        impact="Without '{}', the change is {:+.1f}%.".format(k, over / was * 100)
        if was > 0 and len(rest) and not lines else "",
        severity="info" if not good else "positive" if not bad else
        "high" if large and not scattered else "warning", category="trend"))
    if bad:
        out["risks"].append(title + ".")
    elif good:
        out["opportunities"].append(title + ".")


def _furthest(g: pd.DataFrame, wrong: pd.Series, base: float, whole: float):
    """The group that moved furthest the wrong way, and not merely as the
    total did; or None."""
    off = (wrong >= WORTH * base) & ~(g["pct"].abs() < OFF) & ~((g["pct"] - whole).abs() < 5)
    return wrong[off].idxmax() if off.any() else None


def _by_group(df, x: Change, out: Dict) -> None:
    by, p = told_by(df, x)
    if by is None:
        return
    g = table(df, x, by)
    if len(g) < 2:
        return
    order = g["over"].abs().sort_values(ascending=False).index
    steps = " · ".join(_step(k, r) for k, r in g.reindex(order).head(4).iterrows())
    out["findings"].append("{} by '{}' from {} to {}: {}.".format(x.label, by, x.was, x.now, steps) if x.what else
                           "By '{}' from {} to {}: {}.".format(by, x.was, x.now, steps))
    was, now, base = g["was"].sum(), g["now"].sum(), float(g["was"].abs().sum())
    wrong = -x.good * g["over"] if x.good else g["over"].abs()
    k = _furthest(g, wrong, base, (now / was - 1) * 100 if was > 0 else np.nan)
    if k is not None:
        _card(x, k, g, x.good, base, out, p)
        if len(out["whole"]) < 3:
            out["whole"].append(group_title(x, k, g.loc[k]) + ".")


def main_lines(df: pd.DataFrame, lines: str) -> List:
    """The line of income and the last one of profit."""
    found = list(df[lines])
    profit = [v for v in found if _comes_in(v) and named(v, "profit", "ebitda", "ebit", "surplus", "net income")]
    income = [v for v in found if _comes_in(v) and v not in profit]
    return income[:1] + profit[-1:]


def _by_line(df, x: Change, lines: str, ways: Dict, out: Dict) -> None:
    g = table(df, x, lines)
    main = main_lines(df, lines)
    base = float(g["was"].abs().max())
    out["whole"] += [group_title(x, k, g.loc[k]) + "." for k in main]
    for k in main[::-1]:
        _card(x, k, g, 1, base, out, lines=True)
    if len(main) == 2 and (g.loc[main[0], ["was", "now"]] > 0).all():
        share = g.loc[main[1]] / g.loc[main[0]] * 100
        out["findings"].append("'{}' was {:.1f}% of '{}' in {} and {:.1f}% in {}.".format(
            main[1], share["was"], main[0], x.was, share["now"], x.now))
    # Goods cost more when more is sold: what matters is what a cost grew
    # beyond that.
    growth = max(float(g.loc[main[0], "pct"]), 0.0) / 100 if main and g.loc[main[0], "pct"] > 0 else 0.0
    costs = g[[ways.get(k) == -1 for k in g.index]]
    k = _furthest(costs, costs["over"] - growth * costs["was"], base, np.nan) if len(costs) else None
    if k is not None:
        _card(x, k, g, -1, base, out, lines=True)


# ── who brings how much ───────────────────────────────────

def _leader(df: pd.DataFrame, labels: List[str], out: Dict) -> None:
    from app.engines.chart_exporter import _groupings, _label, _mid, is_additive      # its first choice is the money
    measure = money_column(df)[0]
    measure = measure if measure is not None else next(
        (c for c in measure_columns(df) if is_additive(c) and not named(c, *_NO_SUM)), None)
    group = next((c for c in [*_groupings(df), *labels] if c in labels and 3 <= df[c].nunique() <= 60), None)
    if measure is None or group is None:
        return
    g = pd.to_numeric(df[measure], errors="coerce").groupby(df[group]).sum().sort_values(ascending=False)
    if (g < 0).any() or not g.sum():
        return
    share = g / g.sum() * 100
    lead, total = _figures(float(g.iloc[0]), float(g.sum()))
    out["insights"].append(build_insight(
        title=once("'{}' has the largest total {}: {}, {:.0f}% of {}".format(
            g.index[0], _mid(_label(measure)), lead, share.iloc[0], total)),
        problem="'{}' comes to {} in all: {}{}.".format(
            measure, total, ", ".join("'{}' {:.0f}%".format(k, v) for k, v in share.head(5).items()),
            " and {} more".format(len(share) - 5) if len(share) > 5 else ""),
        cause="The sheet gives totals: it shows how much, not why.",
        evidence="{:,} rows, one for each {}.".format(len(df), " and ".join("'{}'".format(c) for c in labels[:3])),
        action="Set each beside its plan or the year before: a large figure is by itself neither good nor bad.",
        impact="", severity="info", category="segmentation"))


def totals_insights(df: pd.DataFrame) -> Dict:
    """What a sheet of totals says, as an engine gives it; nothing for a file
    of records without two periods side by side. "whole": what changed in all
    and where most, in a sentence each, for the summary."""
    out: Dict = {"insights": [], "findings": [], "risks": [], "opportunities": [], "compared": set(), "whole": []}
    try:
        found, money = changes(df), money_column(df)[0]
        found.sort(key=lambda x: x.after != money)
        lines = statement_lines(df) if found else None
        cards = [x for x in found if x is found[0] or named(x.what, "profit")][:2]
        for x in [] if lines else cards:
            _whole_card(x, df, out)
        for x in found[:3]:
            d = table(df, x)
            if lines:
                if x is found[0]:
                    _by_line(df, x, *lines, out)
            elif x in cards:
                _by_group(df, x, out)
            elif d["was"].sum() > 0:
                came, before = _figures(d["now"].sum(), d["was"].sum())
                out["findings"].append("{}: {} against {}.".format(
                    whole_title(x, d["was"].sum(), d["now"].sum()), came, before))
            out["compared"] |= {("", x.after), ("", x.before)}
        labels = parts_of(df) if not out["insights"] and summary_of(df) is None else []
        if labels:
            _leader(df, labels, out)
    except Exception:
        logger.warning("reading a sheet of totals failed", exc_info=True)
    return out


def same_figure(a: str, b: str) -> bool:
    """Whether two columns hold one figure for two periods: of course the
    sales of the one year move with those of the other."""
    if any(len(at) == 2 for at in _dated((a, b)).values()):
        return True
    bare = [words(_bare(_NOW.sub(" ", _THEN.sub(" ", str(x))))) for x in (a, b)]
    return bare[0] == bare[1] and bool(_THEN.search(str(a)) or _THEN.search(str(b)))
