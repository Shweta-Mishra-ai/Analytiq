"""
engines/periods.py — grouping records into days, weeks, months and years.

The trend chart, the projection and the finance page each did this their
own way. The projection worked by the day for any file with a sale a day,
so two years of sales were projected three days ahead; it took the twelve
days of a month that the file happened to end in for a whole month, and
projected the collapse onwards. One place decides which period suits a
file, what a period is called, and whether it is complete.
"""
from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import pandas as pd

logger = logging.getLogger(__name__)

# Labelled by the day each one opens. Weeks run Monday to Sunday.
RULES = {"day": "D", "week": "W-MON", "month": "MS", "quarter": "QS",
         "year": "YS"}
GRAINS = tuple(RULES)


def as_dates(values) -> pd.Series:
    """Dates without a time zone; what cannot be read is missing."""
    when = pd.Series(pd.to_datetime(values, errors="coerce"))
    if getattr(when.dt, "tz", None) is not None:
        when = when.dt.tz_localize(None)
    return when


def opens(when: pd.Series, grain: str) -> pd.Series:
    """The day the period of each date opens."""
    day = when.dt.normalize()
    if grain == "day":
        return day
    if grain == "week":
        return day - pd.to_timedelta(day.dt.weekday, unit="D")
    letter = {"month": "M", "quarter": "Q", "year": "Y"}[grain]
    return day.dt.to_period(letter).dt.start_time


def name(opened: pd.Timestamp, grain: str) -> str:
    if grain in ("day", "week"):
        return "{} {}".format(opened.day, opened.strftime("%b %Y"))
    if grain == "month":
        return opened.strftime("%b %Y")
    if grain == "quarter":
        return "Q{} {}".format(opened.quarter, opened.year)
    return str(opened.year)


def following(opened: pd.Timestamp, grain: str, count: int
              ) -> List[pd.Timestamp]:
    """The next `count` periods after this one."""
    return list(pd.date_range(opened, periods=count + 1,
                              freq=RULES[grain])[1:])


def open_ends(when: pd.Series, grain: str) -> Tuple[bool, bool]:
    """Whether the first and the last period are only partly in the file.

    A file exported on the 12th holds twelve days of that month, and
    beside a whole one it reads as a collapse. Judged against how far
    apart the file's own dates lie: one figure a month, all stamped the
    first, is a whole month each.
    """
    days = when.dropna().dt.normalize().drop_duplicates().sort_values()
    if grain == "day" or len(days) < 3:
        return False, False
    usual = max(3.0, 1.5 * float(days.diff().dt.days.median()))
    opened = opens(days, grain)
    first, last = days.iloc[0], days.iloc[-1]
    closes = following(opened.iloc[-1], grain, 1)[0] - pd.Timedelta(days=1)
    return ((first - opened.iloc[0]).days > usual,
            (closes - last).days > usual)


def grouped(when: pd.Series, values: pd.Series, grain: str, how: str
            ) -> Tuple[pd.Series, List[str]]:
    """(one figure per period, names of the periods left out).

    A total for part of a period is not a total for it, so an unfinished
    first or last one is left out of a sum; an average over part of a
    month is still an average.
    """
    frame = pd.DataFrame({"t": when, "y": values}).dropna()
    if frame.empty:
        return pd.Series(dtype=float), []
    series = frame.groupby(opens(frame["t"], grain))["y"].agg(how)
    series = series.astype(float).asfreq(RULES[grain])
    # No sales in a week is a week of nothing. No ratings in it is not a
    # rating of nought.
    series = series.fillna(0.0) if how in ("sum", "count") else series.dropna()
    left_out: List[str] = []
    if how in ("sum", "count") and len(series) >= 4:
        first, last = open_ends(frame["t"], grain)
        if first:
            left_out.append(name(series.index[0], grain))
            series = series.iloc[1:]
        if last:
            left_out.append(name(series.index[-1], grain))
            series = series.iloc[:-1]
    return series, left_out


def count_of(when: pd.Series, grain: str) -> int:
    """How many periods lie between the first date and the last."""
    seen = opens(when.dropna(), grain)
    if seen.empty:
        return 0
    return len(pd.date_range(seen.min(), seen.max(), freq=RULES[grain]))


def usual_gap(when: pd.Series) -> float:
    """Days from one date in the file to the next one, typically.

    Between dates, not between records: a shop with forty sales a day has
    no time at all between most of its rows.
    """
    days = when.dropna().dt.normalize().drop_duplicates().sort_values()
    if len(days) < 2:
        return 0.0
    return float(days.diff().dt.days.median())


def finest(when: pd.Series) -> str:
    """The shortest period these dates can fill: a file with one figure a
    month has nothing to say about a week."""
    gap = usual_gap(when)
    for grain, reach in (("day", 1.5), ("week", 10), ("month", 45),
                         ("quarter", 120)):
        if gap <= reach:
            return grain
    return "year"


def for_a_chart(when: pd.Series) -> Optional[str]:
    """The shortest period that is both filled and few enough to draw."""
    most = {"day": 45, "week": 40, "month": 40, "quarter": 40, "year": 200}
    for grain in GRAINS[GRAINS.index(finest(when)):]:
        if 2 <= count_of(when, grain) <= most[grain]:
            return grain
    return None


def for_a_projection(when: pd.Series, least: int) -> str:
    """Months wherever there is a year of them, as that is what a business
    plans by; weeks or days for a file too short to have a year in it."""
    shortest = finest(when)
    for grain in ("month", "week", "day"):
        if GRAINS.index(grain) < GRAINS.index(shortest):
            break
        if count_of(when, grain) - sum(open_ends(when, grain)) >= least:
            return grain
    return shortest
