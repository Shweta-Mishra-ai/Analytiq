"""
services/time_steps.py: files whose rows follow each other in time.

Two lines that both move over time look linked whatever they are about: in 97
of 100 monthly files of unrelated measures the report stated a "strong
relationship" (r=-0.97, p<0.001) between two of them. The test of a
correlation takes every row for a fresh observation, and this month's row is
mostly last month's.

Where the rows are one a month, a week or a day, or one of each for every
shop, measures are therefore compared by how they change from one row to the
next, and the test allows for changes that still depend on the ones before.
On rows that do not depend on each other this gives the same correlation.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from app.services.columns import _periods_from, event_date, period_word

logger = logging.getLogger(__name__)

# Rows of one date for each shop: this share of them may repeat all the same.
_REPEATS = 0.02
# Steps are "from one month to the next" when most of them are one long.
_REGULAR = 0.6
# How far back a change may still depend on earlier ones.
_LAGS = 12

_SECONDS = {1: "second", 60: "minute", 3600: "hour", 86400: "day", 7 * 86400: "week"}
_MONTHS = {1: "month", 3: "quarter", 12: "year"}


@dataclass(frozen=True)
class Steps:
    """Each row beside the one before it in its own line."""
    unit: str                # "month", "day"…; "reading" where it has no name
    rows: np.ndarray         # positions of the rows, line by line in order of time
    before: np.ndarray       # the position of the row before each
    line: np.ndarray         # which shop or region each belongs to
    when: np.ndarray         # the month or day of each, as a number from 0

    def changes(self, df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
        """From each row to the next, beside what its shop usually changes by:
        five shops that each go their own way are five pairs, not 115."""
        v = df[cols].to_numpy(dtype=float, na_value=np.nan)
        out = pd.DataFrame(v[self.rows] - v[self.before], columns=cols)
        return out - out.groupby(self.line).transform("mean") if self.lines > 1 else out

    @property
    def lines(self) -> int:
        return len(np.unique(self.line))

    def worth(self, changes: pd.DataFrame) -> np.ndarray:
        """For each pair of columns, how many changes stand for one
        independent pair (Bartlett): a wobble around a level goes up after it
        went down, in both columns, and a slow drift goes on drifting. Shops
        that rise and fall in the same months are not independent either."""
        z = changes.rank().to_numpy(dtype=np.float32)
        z = z - np.nanmean(z, axis=0)
        z = np.nan_to_num(z, copy=False)
        whole = np.maximum((z * z).sum(axis=0), 1e-9)
        out = np.ones((z.shape[1], z.shape[1]))
        for k in range(1, min(_LAGS, len(z) // 4) + 1):
            same = self.line[k:] == self.line[:-k]
            r = (z[k:][same] * z[:-k][same]).sum(axis=0) / whole
            out += 2 * np.outer(r, r)
        lines = np.bincount(self.when).astype(float)          # at each date
        at_once = float((lines ** 2).sum() / lines.sum())
        if at_once > 1.5:
            by_date = pd.DataFrame(z).groupby(self.when).sum().to_numpy()
            r = ((by_date ** 2).sum(axis=0) / whole - 1) / (at_once - 1)
            out += (at_once - 1) * np.outer(r, r)
        return np.maximum(out, 1.0) * len(z) / max(len(z) - self.lines + 1, 1)


def steps_of(df: pd.DataFrame) -> Optional[Steps]:
    """How the rows follow each other in time, or None for a file of orders,
    people or anything else whose rows stand on their own."""
    if len(df) < 8:
        return None
    try:
        at, unit = _places(df)
        if at is None:
            return None
        known = np.flatnonzero(at.notna().to_numpy())
        at = at.iloc[known].to_numpy()
        times = len(np.unique(at))
        if times < 8 or len(known) < 0.9 * len(df):
            return None
        line = _lines(df.iloc[known], at, times)
        if line is None:
            return None
        order = np.lexsort((at, line))
        gap, same = np.diff(at[order]), np.diff(line[order]) == 0
        step = same & (gap > 0)
        if step.sum() < 0.7 * len(df):
            return None
        length, often = np.unique(gap[step], return_counts=True)
        if often.max() < _REGULAR * step.sum():
            return None
        usual, now = float(length[often.argmax()]), order[1:][step]
        return Steps(_called(usual, unit), known[now], known[order[:-1][step]],
                     line[now], np.unique(at[now], return_inverse=True)[1])
    except Exception:
        logger.warning("steps in time not read", exc_info=True)
        return None


def _places(df: pd.DataFrame) -> Tuple[Optional[pd.Series], str]:
    """(each row's place in time, what one step of it is)."""
    date = event_date(df)
    if date is not None:
        d = df[date]
        if getattr(d.dt, "tz", None) is not None:
            d = d.dt.tz_localize(None)
        if (d.dt.is_month_start | d.dt.is_month_end)[d.notna()].all():
            return d.dt.year * 12 + d.dt.month, "month"
        return (d - d.min()).dt.total_seconds(), "second"
    p, _ = _periods_from(df)
    if p is None or p.dropna().empty:
        return None, ""
    first, unit = p.dropna().iloc[0], period_word(p)
    if isinstance(first, pd.Period):
        return pd.to_numeric(p.map(lambda v: v.ordinal, na_action="ignore"), errors="coerce"), unit
    return (p, unit) if pd.api.types.is_number(first) else (None, "")


def _called(step: float, unit: str) -> str:
    if unit == "month":
        return _MONTHS.get(int(step), "reading")
    if unit != "second":
        return unit if step == 1 else "reading"
    days = step / 86400
    return (_SECONDS.get(int(step)) or
            ("month" if 28 <= days <= 31 else "year" if 365 <= days <= 366 else "reading"))


def _lines(df: pd.DataFrame, at: np.ndarray, times: int) -> Optional[np.ndarray]:
    """Which line each row belongs to: all of them the same one when no date
    repeats, or the shop, or the shop and the product. None when a date
    repeats within every one of them: those are orders."""
    from app.engines.domains.base import measure_columns
    n = len(df)

    def one_a_date(codes) -> bool:
        return pd.DataFrame({"l": codes, "t": at}).duplicated().mean() <= _REPEATS

    none = np.zeros(n, dtype=np.int64)
    if one_a_date(none):
        return none
    measures = set(measure_columns(df))
    labels, size = {}, 1.0
    for c in df.columns:
        if c in measures or pd.api.types.is_datetime64_any_dtype(df[c]):
            continue
        codes = pd.factorize(df[c])[0]
        values = int(codes.max()) + 1
        if 2 <= values <= n / 8:
            labels[c] = codes
            size *= values
    if size * times < n * (1 - _REPEATS):
        return None

    def together(names) -> np.ndarray:
        out = none
        for c in names:
            out = pd.factorize(out * (int(labels[c].max()) + 2) + labels[c] + 1)[0]
        return out

    names = sorted(labels, key=lambda c: -int(labels[c].max()))
    if not names or not one_a_date(together(names)):
        return None
    # The fewest of them that will do: a weekday or "holiday: yes" is no line.
    for c in sorted(labels, key=lambda c: int(labels[c].max())):
        fewer = [x for x in names if x != c]
        if fewer and one_a_date(together(fewer)):
            names = fewer
    return together(names)
