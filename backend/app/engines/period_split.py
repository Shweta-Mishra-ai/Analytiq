"""
engines/period_split.py — one file, compared with itself over time.

Comparing needed two uploads, so with one file the page had a single
sentence on it. Most files already hold the earlier period: what a reader
wants beside this quarter is last quarter, and it is in the rows above.

"The last 30 days" is counted back from the newest date in the file, not
from today. A file exported in March is about March.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional, Tuple

import pandas as pd

from app.engines.domains.base import is_id_column

logger = logging.getLogger(__name__)

# Fewer than this on either side and a difference is a few rows.
FEWEST = 30

# A column of names or notes is not a mix of categories that can shift.
MOST_CATEGORIES = 50

_WINDOWS = ((365, "Last 12 months against the 12 before"),
            (90, "Last 90 days against the 90 before"),
            (30, "Last 30 days against the 30 before"),
            (7, "Last 7 days against the 7 before"))
_HALVES = "Second half of the file against the first"

_DAY = pd.Timedelta(days=1)


@dataclass
class Period:
    key: str
    label: str
    earlier: str
    later: str
    rows_earlier: int
    rows_later: int


def date_column(df: pd.DataFrame) -> Optional[str]:
    """The date the rows are about: the fullest one that spans time."""
    best, most = None, 0
    for col in df.select_dtypes(include=["datetime", "datetimetz"]).columns:
        when = df[col].dropna()
        if len(when) > most and when.max() - when.min() >= _DAY:
            best, most = col, len(when)
    return best


def _days(df: pd.DataFrame, col: str) -> pd.Series:
    when = df[col]
    if getattr(when.dt, "tz", None) is not None:
        when = when.dt.tz_localize(None)
    return when.dt.normalize()


def _bounds(days: pd.Series, key: str) -> Tuple[pd.Timestamp, ...]:
    """First and last day of the earlier period, then of the later one."""
    first, last = days.min(), days.max()
    if key == "halves":
        # Two stretches of equal length; an odd day out is left off the
        # front, where it would otherwise make one side longer.
        length = ((last - first).days + 1) // 2
    else:
        length = int(key)
    start = last - _DAY * (length - 1)
    return start - _DAY * length, start - _DAY, start, last


def _said(a: pd.Timestamp, b: pd.Timestamp) -> str:
    def one(t):
        return f"{t.day} {t:%b %Y}"
    return one(a) if a == b else f"{one(a)} – {one(b)}"


def periods(df: pd.DataFrame, col: Optional[str]) -> List[Period]:
    """The comparisons this file can carry, longest first."""
    if col is None:
        return []
    days = _days(df, col)
    span = (days.max() - days.min()).days + 1
    found = []
    for key, label in [(str(n), said) for n, said in _WINDOWS
                       if span >= 2 * n] + [("halves", _HALVES)]:
        a, b, c, d = _bounds(days, key)
        before = int(days.between(a, b).sum())
        after = int(days.between(c, d).sum())
        if min(before, after) >= FEWEST:
            found.append(Period(key, label, _said(a, b), _said(c, d),
                                before, after))
    return found


def split(df: pd.DataFrame, col: str, period: Period
          ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """(earlier rows, later rows), holding only what can be compared.

    Dates always differ between two periods, and a customer number is not
    a measure, so neither is a change in the business.
    """
    keep = []
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_datetime64_any_dtype(s) or is_id_column(c, s):
            continue
        if (not pd.api.types.is_numeric_dtype(s)
                and s.nunique() > MOST_CATEGORIES):
            continue
        keep.append(c)
    days = _days(df, col)
    a, b, c, d = _bounds(days, period.key)
    return df.loc[days.between(a, b), keep], df.loc[days.between(c, d), keep]
