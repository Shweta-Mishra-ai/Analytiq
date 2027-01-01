"""
engines/date_reading.py — a column of text as dates.

"01/04/24" is the 1st of April in India and most of the world and the 4th of
January in the United States, and nothing in the value says which. The whole
column does: some day in it is above 12, or every date is the first of a
month, or only one of the two orders runs forward. The order is settled once
for the column and then holds for every value.

pandas settles it from the first value alone, and for a year of two digits it
does not settle it at all but guesses value by value: of a bank statement from
April to March 37% of the dates had their day and month swapped, without a
word.
"""
from __future__ import annotations

import logging
import re
import warnings
from typing import Optional, Tuple

import pandas as pd

logger = logging.getLogger(__name__)

# 1/4/24, 01-04-2024, 2024.04.01, with or without a time of day after it.
_NUMBERS = re.compile(r"^\s*(\d{1,4})\s?([-/.])\s?(\d{1,2})\s?\2\s?(\d{1,4})(?:(?:T|[\s,]+)(\d{1,2}[:.]\d{2}.*?))?\s*$")
# 2024-04-01, 2024-04-01T09:30:00.123Z, 2024-04-01 09:30+05:30: as systems write them.
_ISO = (r"^\s*(\d{4}-\d\d-\d\d(?:[T ]\d\d:\d\d(?::\d\d(?:\.\d+)?)?)?)"
        r"(?:\s*(Z|[+-]\d\d:?\d\d))?\s*$")
# "Jan-23" and "Mar'24": a month and a year, as Excel writes them.
_MONTH_YEAR = re.compile(
    r"^\s*(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?[\s\-/'’]*(\d{2})\s*$", re.I)
_TIME_ONLY = r"\s*\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?\s*(?:[ap]\.?m\.?)?\s*"


def parse_dates(s: pd.Series) -> pd.Series:
    """The values of `s` as dates, those that are none as missing."""
    return read_dates(s)[0]


def read_dates(s: pd.Series) -> Tuple[pd.Series, str]:
    """(the dates, how an order that the column leaves open was read: "day
    first", or "" when it does not).

    A column can mix ways of writing: 2025-03-03 from a system's export,
    13/10/2024 typed in Excel, 3 Mar 2025. Each kind is read by itself; as one
    lot every value but the first kind's became a blank."""
    values = pd.Series(s.dropna().unique())
    text = values.astype(str)
    if text.head(50).str.match(_ISO).all():
        found = _from_systems(s)
        if found is not None:
            return found, ""
    parts = text.str.extract(_NUMBERS)
    numbers = parts[0].notna() & (parts[0].str.len() != 3) & (parts[3].str.len() != 3)
    out = pd.Series(pd.NaT, index=values.index, dtype="datetime64[us]")
    read = ""
    if numbers.any():
        out[numbers], read = _from_numbers(parts[numbers])
    if not numbers.all():
        rest = _from_words(values[~numbers])
        if pd.api.types.is_datetime64_any_dtype(rest):
            if getattr(rest.dt, "tz", None) is not None:
                if numbers.any():
                    rest = rest.dt.tz_localize(None)
                else:
                    out = out.dt.tz_localize("UTC").dt.tz_convert(rest.dt.tz)
            out[~numbers] = rest
        elif not numbers.any():
            return _from_words(s), ""
    return s.map(dict(zip(values, out))).pipe(pd.to_datetime), read


def _from_systems(s: pd.Series) -> Optional[pd.Series]:
    """A column all written as 2024-04-01T09:30:00Z, or None. One time zone
    throughout is kept. With two, which is one place before and after the
    clocks change, the times stay as they read there."""
    parts = s.astype("string").str.extract(_ISO)
    n = int(s.notna().sum())
    if not n or int(parts[0].notna().sum()) != n:
        return None
    when = pd.to_datetime(parts[0], format="ISO8601", errors="coerce")
    zones = parts[1].dropna()
    if len(zones) == n and zones.nunique() == 1:
        return when.dt.tz_localize(pd.Timestamp("2000-01-01T00:00" + zones.iloc[0]).tz)
    return when


def _from_numbers(p: pd.DataFrame) -> Tuple[pd.Series, str]:
    a, b, c = (pd.to_numeric(p[k]) for k in (0, 2, 3))
    first_is_year = p[0].str.len() == 4
    short = ~first_is_year & (p[3].str.len() <= 2)
    if short.any() and _year_first(a[short], c[short]):
        first_is_year = first_is_year | short
    year, month, day = a.copy(), b.copy(), c.copy()
    last = ~first_is_year
    read = ""
    if last.any():
        days_first, sure = _day_first(a[last], b[last], c[last])
        year[last] = c[last]
        day[last], month[last] = (a[last], b[last]) if days_first else (b[last], a[last])
        read = "" if sure else "day first"
    # Two digits: 69 to 99 are of the last century, as everywhere.
    year = year.where(year >= 100, year + 2000 - 100 * (year >= 69))
    when = pd.to_datetime(pd.DataFrame({"year": year, "month": month, "day": day}), errors="coerce")
    at = p[4].notna()
    if at.any():
        # A date that can be read in one way only, and then its time.
        written = when[at].dt.strftime("%Y-%m-%d") + " " + p.loc[at, 4].str.replace(".", ":", n=1, regex=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            full = pd.to_datetime(written, errors="coerce")
            lost = full.isna() & when[at].notna()
            if lost.any():
                full[lost] = pd.to_datetime(written[lost], errors="coerce", format="mixed", utc=True) \
                    .dt.tz_localize(None)
        when[at] = full.dt.tz_localize(None) if getattr(full.dt, "tz", None) is not None else full
    return when, read


def _year_first(a: pd.Series, c: pd.Series) -> bool:
    """24/04/01 for the 1st of April 2024: rare, and only where the last
    numbers would be years still to come and the first ones are not."""
    now = pd.Timestamp.now().year % 100 + 1
    return bool((a > 31).any() and (c <= 31).all()
                or (c > now).any() and (c <= 31).all() and (a <= now).all() and a.nunique() < c.nunique())


def _day_first(a: pd.Series, b: pd.Series, c: pd.Series) -> Tuple[bool, bool]:
    """(whether the first number is the day, whether the column shows it)."""
    days, months = int(((a > 12) & (b <= 12)).sum()), int(((b > 12) & (a <= 12)).sum())
    if days or months:
        return days > months, True
    # Every date is the first of a month, or all are of one month; the same
    # date each year is the first of a month too.
    one_a, one_b = a.nunique() == 1, b.nunique() == 1
    if one_a != one_b:
        same = a if one_a else b
        return (same is a) == (int(same.iloc[0]) == 1), True
    if one_a and c.nunique() > 1 and (a.iloc[0] == 1) != (b.iloc[0] == 1):
        return bool(a.iloc[0] == 1), True
    if len(a) > 2:
        by_day, by_month = ((c * 10_000 + m * 100 + d).diff().dropna() for d, m in ((a, b), (b, a)))
        runs = [bool((x >= 0).all() or (x <= 0).all()) for x in (by_day, by_month)]
        if runs[0] != runs[1]:
            return runs[0], True
    # As most of the world writes it, all but the United States.
    return True, bool((a == b).all())


def _from_words(s: pd.Series) -> pd.Series:
    """Dates with the month in letters, or in a form only pandas knows.

    A value without a year is no date. pandas fills in what is missing: "Jan"
    became January of the year 1, "Jan-23" the 23rd of January of the year 1,
    and a time of day, "13:08", today's date."""
    text = s.astype("string")
    s = s.mask(text.str.fullmatch(_TIME_ONLY, case=False).fillna(False).astype(bool))
    short = text.str.extract(_MONTH_YEAR)
    if len(short) and short[0].notna().sum() >= 0.95 * max(int(s.notna().sum()), 1) \
            and short[1].nunique() < 20:                 # not the days of a month
        return pd.to_datetime(short[0].str[:3].str.title() + short[1], format="%b%y",
                              errors="coerce")
    with warnings.catch_warnings():
        # Trying both orders on purpose: pandas warns that ISO dates ignore
        # dayfirst, and that it fell back to per-value parsing.
        warnings.simplefilter("ignore", UserWarning)
        month_first = pd.to_datetime(s, errors="coerce")
        day_first = pd.to_datetime(s, errors="coerce", dayfirst=True)
    found = day_first if day_first.notna().sum() > month_first.notna().sum() else month_first
    if pd.api.types.is_datetime64_any_dtype(found):
        found = found.where(found.dt.year >= 1000)
    return found


def from_eight_digits(s: pd.Series) -> Optional[pd.Series]:
    """20240401 or 01042024 as dates, or None. Only for a column called a date:
    numbers of eight digits are too often something else."""
    known = pd.to_numeric(s, errors="coerce").dropna()
    if len(known) < 3 or len(known) < 0.95 * s.notna().sum() or (known % 1 != 0).any() \
            or not known.between(1_01_1900, 31_12_2100).all():
        return None
    text = known.astype("int64").astype(str).str.zfill(8)
    head, tail = text.str[:4].astype(int), text.str[4:].astype(int)
    if head.between(1900, 2100).all():
        out = pd.to_datetime(text, format="%Y%m%d", errors="coerce")
    elif tail.between(1900, 2100).all():
        out = parse_dates(text.str[:2] + "/" + text.str[2:4] + "/" + text.str[4:])
    else:
        return None
    return out.reindex(s.index) if out.notna().mean() >= 0.95 else None
