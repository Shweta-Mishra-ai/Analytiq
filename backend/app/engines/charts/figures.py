"""
engines/charts/figures.py — the numbers a chart shows.

A chart, the sentence above it and the table under it used to work these
out separately. The bars were totals and the sentence averages, so the
page could name one region as highest in the picture and another beside
it; the trend line was drawn by month while its paragraph compared the
first half of the file with the second in whatever order the rows came.

Everything that draws, describes or tabulates a chart starts here.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from app.engines import periods
from app.engines.charts.style import (
    _agg_for_metric, _is_share, _pretty, _reference_line, reader,
)
from app.engines.present import signed, truncate, value as _value
from app.engines.statistics import correlation_table

logger = logging.getLogger(__name__)

# A group this small moves on one record, so it is drawn and not named as
# the best or the worst.
STEADY = 10


@dataclass
class Grouped:
    """One measure across the groups of a column, largest first."""
    dimension: str
    metric: str
    how: str                            # "sum" or "mean"
    share: bool                         # a yes/no column: values are rates
    values: pd.Series                   # every group
    drawn: int                          # and how many of them are drawn
    counts: pd.Series
    means: pd.Series
    unsure: pd.Series                   # the standard error of each mean
    reference: float
    reference_label: str
    records: int

    @property
    def measure(self) -> str:
        """What the bars are: "Total Revenue", "Attrition rate"."""
        name = _pretty(self.metric)
        if self.share:
            return "{} rate".format(name)
        said = name.lower().split()[0] if name else ""
        prefix = "Total" if self.how == "sum" else "Average"
        if said in (prefix.lower(), prefix.lower()[:3]):
            return name
        return "{} {}".format(prefix, name)

    def ends(self) -> Optional[Tuple]:
        """(highest, lowest) among the groups with enough records."""
        steady = self.values[self.counts.reindex(self.values.index) >= STEADY]
        if len(steady) < 2:
            return None
        return steady.index[0], steady.index[-1]

    def beyond_chance(self) -> bool:
        """Whether the best and the worst differ by more than groups of
        this size differ anyway. With twenty groups some pair always looks
        far apart, so the bar rises with the number of pairs."""
        ends = self.ends()
        if ends is None:
            return False
        high, low = self.means[ends[0]], self.means[ends[1]]
        either = float(np.hypot(self.unsure[ends[0]], self.unsure[ends[1]]))
        if not np.isfinite(either) or either <= 0:
            return high != low
        k = len(self.values)
        limit = NormalDist().inv_cdf(1 - 0.05 / (k * (k - 1)))
        return abs(high - low) / either > limit

    def finding(self) -> str:
        ends = self.ends()
        if ends is None:
            return ""
        write = reader(self.values, self.share)
        high, low = (float(self.values[name]) for name in ends)
        top, bottom = (truncate(_value(name), 34) for name in ends)
        if len(self.values) > self.drawn:
            return "{} is highest for {}, at {}. The {} largest of {} " \
                   "groups are drawn.".format(self.measure, top, write(high),
                                              self.drawn, len(self.values))
        if abs(high - low) < 0.03 * max(abs(high), 1e-9):
            return "{} is much the same in every {}: {} to {}.".format(
                self.measure, _pretty(self.dimension), write(low), write(high))
        if len(self.values) == 2:
            return "{} is {} for {} against {} for {}.".format(
                self.measure, write(high), top, write(low), bottom)
        return "{} is highest for {}, at {}, and lowest for {}, at {}.".format(
            self.measure, top, write(high), bottom, write(low))


def by_group(df: pd.DataFrame, dimension: str, metric: str,
             most: int = 15) -> Optional[Grouped]:
    column = pd.to_numeric(df[metric], errors="coerce")
    frame = pd.DataFrame({"_by": df[dimension], "_y": column}).dropna()
    if frame.empty:
        return None
    how, _ = _agg_for_metric(metric, df[metric])
    groups = frame.groupby("_by", observed=True)["_y"]
    values = groups.agg(how).sort_values(ascending=False)
    named = frame.rename(columns={"_y": metric})
    reference, label = _reference_line(
        named, metric, values.rename(metric).reset_index(), how)
    return Grouped(dimension, metric, how, _is_share(df[metric]), values,
                   min(most, len(values)), groups.size(), groups.mean(),
                   groups.sem(), reference, label, len(frame))


@dataclass
class OverTime:
    """One measure per period, in the order the periods came."""
    metric: str
    how: str
    share: bool
    grain: str                          # day, week, month, quarter, year
    values: pd.Series                   # indexed by the period's name
    records: int
    left_out: List[str] = field(default_factory=list)

    @property
    def measure(self) -> str:
        name = _pretty(self.metric)
        if self.share:
            return "{} rate per {}".format(name, self.grain)
        if self.how == "sum":
            return "{} per {}".format(name, self.grain)
        said = name.lower().split()[0] if name else ""
        return "{}{} per {}".format("" if said == "average" else "Average ",
                                    name, self.grain)

    @property
    def step(self) -> float:
        """How far one period usually lands from the one before it."""
        return float(self.values.diff().abs().median())

    @property
    def halves(self) -> Tuple[float, float]:
        half = len(self.values) // 2
        return (float(self.values.iloc[:half].mean()),
                float(self.values.iloc[-half:].mean()))

    @property
    def moved(self) -> bool:
        """Whether the second half of the time differs from the first by
        more than a line that only wobbles would.

        The first point against the last says nothing about that: a shop
        with one good opening day was reported as "down 48%".
        """
        n, (before, after) = len(self.values), self.halves
        if n < 6 or abs(after - before) < 0.03 * max(abs(before), 1e-12):
            return False
        # What a level with noise around it gives: its spread from its
        # steps, and from that how far two half-averages drift apart.
        chance = 2 * (self.step / 0.954) / np.sqrt(n)
        return abs(after - before) > 2.5 * chance

    def finding(self) -> str:
        v, write = self.values, reader(self.values, self.share)
        if len(v) < 6:
            return "{} went from {} in {} to {} in {}.".format(
                self.measure, write(v.iloc[0]), v.index[0], write(v.iloc[-1]),
                v.index[-1])
        before, after = self.halves
        if not self.moved:
            return "{} shows no lasting rise or fall: it averages {}, and " \
                   "has been between {} and {}.".format(
                       self.measure, write(v.mean()), write(v.min()),
                       write(v.max()))
        up = after > before
        by = "{:.1f} points".format(abs(after - before) * 100) if self.share \
            else "{:.0f}%".format(abs(after - before) / abs(before) * 100) \
            if before else ""
        return "{} {}{}: it averaged {} in the first half of the time shown " \
               "and {} in the second.".format(
                   self.measure, "rose" if up else "fell",
                   " by " + by if by else "", write(before), write(after))


def over_time(df: pd.DataFrame, dates: str, metric: str) -> Optional[OverTime]:
    when = periods.as_dates(df[dates])
    values = pd.to_numeric(df[metric], errors="coerce")
    known = when.notna() & values.notna()
    when, values = when[known], values[known]
    if len(values) < 2:
        return None
    grain = periods.for_a_chart(when)
    if grain is None:
        return None
    how, _ = _agg_for_metric(metric, df[metric])
    series, left_out = periods.grouped(when, values, grain, how)
    if len(series) < 2:
        return None
    series.index = [periods.name(t, grain) for t in series.index]
    return OverTime(metric, how, _is_share(df[metric]), grain, series,
                    len(values), left_out)


def correlated(df: pd.DataFrame, most: int = 10) -> Optional[pd.DataFrame]:
    """The matrix a correlation chart shows, or None for fewer than two
    columns that could be in it."""
    from app.engines.pdf_primitives import is_id_col

    cols = [c for c in df.select_dtypes(include="number").columns
            if not is_id_col(c, df[c]) and not str(c).endswith("__was_missing")
            and df[c].nunique(dropna=True) > 1]
    if len(cols) < 2:
        return None
    matrix = correlation_table(df, cols)
    if len(cols) > most:
        # The columns most involved in a strong relationship, not the
        # first ten in the file: a genuinely strong pair could be missing
        # from the chart only because both columns happen to sit late.
        strength = matrix.abs().mask(np.eye(len(matrix), dtype=bool), 0.0)
        kept = strength.max(axis=1).sort_values(ascending=False).index[:most]
        cols = [c for c in cols if c in set(kept)]
        matrix = matrix.loc[cols, cols]
    # Which of the close ones are close because one column is worked out
    # from the other. It goes with the matrix: the names alone do not say.
    from app.services.stat_guards import holds_by_arithmetic
    matrix.attrs["arithmetic"] = {
        frozenset((a, b))
        for a, b, r in pairs(matrix, least=CLOSE, obvious=True)[:12]
        if holds_by_arithmetic(df, a, b, r)}
    return matrix


# The weakest relationship worth a reader's time: a tenth of what one
# column does goes with the other.
CLOSE = 0.3


def pairs(matrix: Optional[pd.DataFrame], least: float = 0.15,
          obvious: bool = False) -> List[Tuple]:
    """(column, column, r), strongest first, without the pairs that say
    only that a total goes with what it is a total of."""
    found = []
    cols = [] if matrix is None else list(matrix.columns)
    worked_out = () if matrix is None else matrix.attrs.get("arithmetic", ())
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            r = float(matrix.loc[a, b])
            if abs(r) >= least and (
                    obvious or not (frozenset((a, b)) in worked_out
                                    or _obvious(a, b, r))):
                found.append((a, b, r))
    found.sort(key=lambda p: -abs(p[2]))
    return found


def _obvious(a, b, r) -> bool:
    try:
        from app.engines.story_engine import _is_tautological_pair
        return abs(r) > 0.995 or bool(_is_tautological_pair(str(a), str(b)))
    except Exception:
        logger.debug("pair check unavailable", exc_info=True)
        return abs(r) > 0.995


def matrix_finding(matrix: pd.DataFrame) -> str:
    """The closest pairs in the picture. All of them: it named the closest
    that was not obvious, under a picture with a darker cell in it."""
    found = pairs(matrix, least=CLOSE, obvious=True)
    if not found:
        return ""
    said = ["{} and {} (r = {})".format(_pretty(a), _pretty(b), signed(r, 2))
            for a, b, r in found[:2]]
    return "The closest link is between {}{}.".format(
        said[0], ", then between " + said[1] if len(said) > 1 else "")


@dataclass
class Spread:
    """How one measure's values are spread."""
    metric: str
    values: pd.Series
    edges: np.ndarray
    shown: pd.Series                    # what falls within the edges
    beyond: int                         # and how many do not
    limit: float

    def finding(self) -> str:
        ends = [float(self.values.quantile(q)) for q in (0.1, 0.5, 0.9)]
        write = reader(ends)
        low, middle, high = (write(v) for v in ends)
        return "The median {} is {}, and eight records in ten lie between " \
               "{} and {}.".format(_pretty(self.metric), middle, low, high)


def spread(df: pd.DataFrame, metric: str, bins: int = 24) -> Optional[Spread]:
    values = pd.to_numeric(df[metric], errors="coerce")
    values = values[np.isfinite(values)].astype(float)
    if values.nunique() < 2:
        return None
    low, high = float(values.min()), float(values.max())
    # A handful of very large values pressed everything else into one bar
    # on the left of an otherwise empty chart.
    top = float(values.quantile(0.99))
    limit = top if high - top > 0.5 * max(top - low, 1e-12) else high
    shown = values[values <= limit]
    whole = bool((shown == shown.round()).all())
    if whole and limit - low <= 30:
        # One bar to a number: a five-point scale cut into twenty-four
        # had nineteen gaps in it.
        edges = np.arange(low - 0.5, limit + 1.0, 1.0)
    else:
        edges = np.linspace(low, limit, bins + 1)
    return Spread(metric, values, edges, shown, len(values) - len(shown),
                  limit)
