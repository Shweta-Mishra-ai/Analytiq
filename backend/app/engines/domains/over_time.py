"""
domains/over_time.py: where the figures of a sheet of totals went.

A sheet with one row a month (or a quarter, a year; or one for each product)
is about how its figures move. Only the first measure of a file was looked
at, as an average record: visitors that doubled in 18 months, a product that
fell by 40% while another grew by as much, were "No finding stands out".

Every measure is judged, p adjusted for all of them, and every line of the
first ones. A movement is told by the first and the last quarter of the
periods, the same figures as on the exhibits; what caused it is not in the
data, and the cards say so.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from app.engines.domains.base import build_insight, group_columns
from app.services.columns import Summary, event_date, named, summary_of
from app.services.stat_guards import HEADLINE_P, Move, bh_adjust, p_eq, series_move
from app.services.wording import count

logger = logging.getLogger(__name__)

MOST_CARDS = 3               # measures with a card of their own
MOST_LINES = 30              # products or regions compared
MOST_GROUPINGS = 3
# A line that is this small a part of the whole is no news.
MIN_SHARE = 0.03

# More of these is what the work is for, though no target says so.
_REACH = ("visitor", "visit", "session", "signup", "sign up", "registration", "subscriber",
          "customer", "client", "user", "member", "student", "follower", "order", "booking",
          "lead", "download", "install", "unit sold", "unit", "sold", "enrolment", "enrollment")


@dataclass
class Went:
    """One line of figures, period by period."""
    name: str                    # the measure, or the product or region
    values: pd.Series
    names: List[str]             # what each period is called
    unit: str
    move: Optional[Move]         # None without a direction beyond chance

    @property
    def up(self) -> bool:
        return self.move.last > self.move.first

    percent: bool = False        # a rate: 42 to 46 is no "rose 10%"

    @property
    def far(self) -> str:
        """"rose 38%", "fell 12%", "went from -4,200 to 1,800"."""
        from app.engines.chart_exporter import fmt_pair
        if self.move.pct is None or self.percent:
            return "went from {} to {}".format(*fmt_pair(self.move.first, self.move.last))
        return "{} {:.0f}%".format("rose" if self.up else "fell", self.move.pct)

    @property
    def over(self) -> str:
        return count(len(self.values), self.unit)

    @property
    def ends(self) -> tuple:
        """What its two ends are called: "the first 4 months", "the last 4"."""
        k = self.move.ends
        return ((self.names[0], self.names[-1]) if k == 1 else
                ("the first " + count(k, self.unit), "the last {}".format(k)))


def _told_together(lines: List[Went]) -> List[Went]:
    """The same lines without the movements that chance explains once all of
    them are looked at together."""
    from scipy import stats
    p = []
    for w in lines:
        y = w.values.to_numpy(dtype=float)
        p.append(w.move.p if w.move else
                 float(stats.linregress(np.arange(len(y)), y).pvalue) if np.ptp(y) else 1.0)
    for w, q in zip(lines, bh_adjust(p)):
        if q >= HEADLINE_P:
            w.move = None
    return lines


def _went(df: pd.DataFrame, measure: str, summary: Summary, name: str = "") -> Optional[Went]:
    from app.engines.chart_exporter import _by_period
    values, names, unit, _cut = _by_period(df, measure, event_date(df), summary)
    values = values.astype(float)
    if len(values) < 4 or not np.isfinite(values.to_numpy()).all():
        return None
    return Went(name or measure, values, names, unit, series_move(values.to_numpy()),
                named(measure, "rate", "percent", "pct", "share", "ratio", "margin"))


def measures_over_time(df: pd.DataFrame, summary: Summary) -> List[Went]:
    """Every measure's line, the main one first."""
    from app.engines.chart_exporter import _measures
    from app.services.columns import PLANS, money_column
    measures = [m for m in _measures(df) if not named(m, *PLANS)]
    first = money_column(df)[0]
    measures.sort(key=lambda m: m != first)
    return _told_together([w for w in (_went(df, m, summary) for m in measures) if w])


@dataclass
class Apart:
    """Lines of one measure that went different ways."""
    measure: str
    group: str
    whole: Went
    fell: Optional[Went]         # the one that lost and the one that gained most
    rose: Optional[Went]
    lines: List[Went]
    better: int                  # +1 when more of the measure is good, -1 when less is
    adds: bool                   # whether its lines are totals


def lines_apart(df: pd.DataFrame, summary: Summary, measures: List[Went]) -> Optional[Apart]:
    """The grouping whose lines pull apart the most, or None: when they all
    go one way, that is what the total says."""
    from app.engines.chart_exporter import adds_up
    best, most = None, 0.0
    for whole in [w for w in measures if adds_up(df, w.name)][:2] or measures[:1]:
        size = float(np.abs(whole.values).mean()) or 1.0
        for g in group_columns(df)[:MOST_GROUPINGS]:
            if not 2 <= df[g].nunique() <= MOST_LINES:
                continue
            lines = []
            for name, rows in df.groupby(g, observed=True):
                w = _went(rows, whole.name, summary, str(name))
                if w is not None and len(w.values) >= 0.7 * len(whole.values):
                    lines.append(w)
            lines = _told_together(lines) if lines else []
            by = {up: sorted((w for w in lines if w.move and w.up is up and
                              abs(w.move.last - w.move.first) >= MIN_SHARE * size),
                             key=lambda w: -abs(w.move.last - w.move.first))
                  for up in (True, False)}
            fell, rose = (by[False] or [None])[0], (by[True] or [None])[0]
            total = whole.move and whole.up
            if not (fell and rose or fell and not (whole.move and not total)
                    or rose and not total):
                continue
            pull = min(abs(w.move.last - w.move.first) for w in (fell, rose) if w) / size
            if pull * (2 if fell and rose else 1) > most:
                best = Apart(whole.name, g, whole, fell, rose, lines,
                             _better(whole.name, df[whole.name]), adds_up(df, whole.name))
                most = pull * (2 if fell and rose else 1)
    return best


def _better(name: str, series) -> int:
    """+1 when more of it is good, -1 when less is, 0 when nothing says."""
    from app.engines.benchmarking import metric_direction
    return metric_direction(name, series) or int(named(name, *_REACH))


def _amounts(w: Went) -> str:
    """"12,400 on average over the first 4 months, 23,900 over the last 4"."""
    from app.engines.chart_exporter import fmt_pair
    first, last = fmt_pair(w.move.first, w.move.last)
    begin, end = w.ends
    return ("from {} in {} to {} in {}" if w.move.ends == 1 else
            "{} on average over {}, {} over {}").format(first, begin, last, end)


def _season(w: Went) -> str:
    short = {"month": 24, "quarter": 8}.get(w.unit, 0)
    return " Under two years of data cannot tell a trend from a season." if len(w.values) < short \
        else ""


def _evidence(w: Went) -> str:
    each = {"month": "monthly", "quarter": "quarterly", "year": "yearly"}[w.unit]
    return ("A straight line through the {} {} figures explains {:.0f}% of how they differ "
            "(R²={:.2f}, p{}).".format(len(w.values), each, w.move.r2 * 100, w.move.r2,
                                       p_eq(w.move.p)))


def _parts(df: pd.DataFrame, measures: List[Went], said, out: Dict) -> None:
    """Who holds how much of the main measure. Of a sheet "Branch wise sales"
    the report only told that the total did not move. `said`: findings that
    may tell it already."""
    from app.engines.chart_exporter import _groupings, _label, adds_up
    from app.engines.domains.cash import CAME, WENT
    from app.engines.domains.sales import _shares
    if {CAME, WENT} <= set(df.columns):
        return                               # a statement tells who was paid
    main = next((w.name for w in measures if adds_up(df, w.name)), None)
    by = next((g for g in _groupings(df) if 2 <= df[g].nunique() <= MOST_LINES), None)
    if main is None or by is None or any("by '{}'".format(by) in str(f) for f in said):
        return
    held = df.groupby(by, observed=True)[main].sum()
    if len(held) > 1 and (held >= 0).all() and held.sum():
        out["findings"].append("{} by '{}': {}.".format(_label(main), by, _shares(held)))


def over_time_insights(df: pd.DataFrame, told=(), said=()) -> Dict:
    """Insights, findings, risks and what they compared, of a sheet of totals;
    empty for any other file. `told`: ("", measure) where a card says it;
    `said`: the findings so far."""
    out: Dict = {"insights": [], "findings": [], "risks": [], "opportunities": [], "actions": [],
                 "compared": set()}
    try:
        summary = summary_of(df)
        if summary is None:
            return out
        measures = measures_over_time(df, summary)
        if not measures:
            return out
        apart = lines_apart(df, summary, measures)
        if apart is not None:
            _apart_card(df, apart, out)
        _parts(df, measures, said, out)
        moved = [w for w in measures if w.move and ("", w.name) not in told]
        moved.sort(key=lambda w: (w is not measures[0], -(w.move.pct or 100)))
        for w in moved[:MOST_CARDS]:
            _went_card(df, w, out)
        for w in moved[MOST_CARDS:MOST_CARDS + 3]:
            out["findings"].append(_finding(w))
        from app.engines.chart_exporter import _label
        still = [_label(w.name) for w in measures if not w.move and ("", w.name) not in told
                 and not (apart and apart.whole is w)]
        if still:
            out["findings"].append("No clear trend over the {}: {}{}.".format(
                measures[0].over, ", ".join(still[:6]),
                " and {} more".format(len(still) - 6) if len(still) > 6 else ""))
        out["compared"] |= {("", w.name) for w in measures}
    except Exception:
        logger.warning("movements over time failed", exc_info=True)
    return out


def _finding(w: Went) -> str:
    from app.engines.chart_exporter import _label, fmt_pair
    if " from " not in w.far:
        said = "{}: {}".format(w.far, _amounts(w))
    elif w.move.ends == 1:
        said = "went " + _amounts(w)
    else:                                    # each figure once
        first, last = fmt_pair(w.move.first, w.move.last)
        said = "went from {} on average over {} to {} over {}".format(
            first, w.ends[0], last, w.ends[1])
    return "{} {} (R²={:.2f}, p{}).".format(_label(w.name), said, w.move.r2, p_eq(w.move.p))


def _went_card(df, w: Went, out: Dict) -> None:
    from app.engines.chart_exporter import _label
    better = _better(w.name, df[w.name])
    # With no way to tell, a fall is raised and a rise is only stated.
    bad = (better > 0) != w.up if better else not w.up
    far = w.move.pct is None or w.move.pct >= 20
    label = _label(w.name)
    title = "{} {} over {}".format(label, w.far, w.over)
    out["findings"].append(_finding(w))
    out["insights"].append(build_insight(
        title=title,
        problem="{}: {}.".format(label, _amounts(w)),
        cause=("The data shows the rise, not its cause." if w.up else
               "The data shows the fall, not its cause.") + _season(w),
        evidence=_evidence(w),
        action="1. Find the {} in which it began  2. List what changed then: prices, people, "
               "campaigns, suppliers  3. {}".format(
                   w.unit, "Decide what to undo first" if bad else
                   "Decide what is worth doing more of"),
        impact="", severity=("high" if far and better else "warning") if bad
        else "positive" if better else "info", category="trend"))
    if bad:
        out["risks"].append(title + ".")
    elif better:
        out["opportunities"].append(title + ".")


def _lead(a: Apart) -> tuple:
    """The line to look at first, and the one that went the other way."""
    if not (a.fell and a.rose):
        return a.fell or a.rose, None
    return (a.rose, a.fell) if a.better < 0 else (a.fell, a.rose)


def apart_title(a: Apart) -> str:
    lead, other = _lead(a)
    if other is None:
        return "'{}' {} over {}, against the total".format(lead.name, lead.far, lead.over)
    return "'{}' {} over {} while '{}' {}".format(
        lead.name, lead.far, lead.over, other.name, other.far)


def apart_said(a: Apart) -> List[str]:
    """The amounts, and what the lines come to together."""
    from app.engines.chart_exporter import _label, fmt_pair
    lead, _ = _lead(a)
    begin, end = lead.ends
    return ["{}{}, {} against {}: {}.".format(
        _label(a.measure), " a " + lead.unit if a.adds else "", end, begin,
        "; ".join("'{}' from {} to {}".format(w.name, *fmt_pair(w.move.first, w.move.last))
                  for w in _lead(a) if w)),
        "All {} lines together {}.".format(
            len(a.lines), "show no clear trend" if a.whole.move is None else a.whole.far)]


def _shares(a: Apart) -> str:
    """How the make-up of the whole changed, or ""."""
    from app.engines.chart_exporter import _label, _mid
    if not a.adds or any((w.values < 0).any() for w in a.lines):
        return ""
    k = max(1, len(a.whole.values) // 4)
    first, last = (pd.Series([float(w.values.reindex(at).sum()) for w in a.lines])
                   for at in (a.whole.values.index[:k], a.whole.values.index[-k:]))
    if not first.sum() or not last.sum():
        return ""
    first, last = first / first.sum() * 100, last / last.sum() * 100
    i = int((last - first).abs().to_numpy().argmax())
    if abs(last[i] - first[i]) < 5:
        return ""
    begin, end = _lead(a)[0].ends
    return "'{}' went from {:.0f}% of all {} in {} to {:.0f}% in {}.".format(
        a.lines[i].name, first[i], _mid(_label(a.measure)), begin, last[i], end)


def _apart_card(df, a: Apart, out: Dict) -> None:
    title, (lead, _) = apart_title(a), _lead(a)
    bad = lead.up if a.better < 0 else not lead.up
    share = _shares(a)
    if share:
        out["findings"].append(share)
    out["insights"].append(build_insight(
        title=title,
        problem=" ".join(apart_said(a)),
        cause="The total hides that its lines go different ways. The data shows which, not why."
              + _season(lead),
        evidence=_evidence(lead),
        action="1. Look at '{}' by itself, {} by {}  2. {}  3. Plan each line by its own "
               "direction, not by the total".format(
                   lead.name, lead.unit, lead.unit,
                   "Find what changed there and not in the other lines" if lead.up else
                   "Check whether another line took over what it lost"),
        impact="", severity="warning" if bad else "info", category="trend"))
    if bad:
        out["risks"].append(title + ".")
    out["compared"].add((a.group, a.measure))
