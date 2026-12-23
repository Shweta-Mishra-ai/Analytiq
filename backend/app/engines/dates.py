"""
engines/dates.py — reading dates that were written as text.

25/03/2024 is the way most of the world writes a date and it was read
month first: the pattern was taken from the first row, every date after
the 12th of a month was then unreadable, and the column stayed text. The
file lost its trend, its projection and its customer analysis, and
nothing said why. Where no day was past the 12th the dates *were* read,
as the wrong ones.

Which part is the day is a property of the whole column, so the whole
column decides it, once, here. Where nothing in the file settles it the
reading is an assumption, and it is reported as one.
"""
from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)

DAY, MONTH = "day", "month"

# Beyond this share, dates written the other way round are not slips but a
# second format, and which one an 04/05 belongs to cannot be known.
SLIPS = 0.02

# How much of a column has to read as a date before it is one.
ENOUGH = 0.9

_TIME = (r"(?:(?:\s*,\s*|\s+|T)"
         r"(?P<time>\d{1,2}:\d{2}(?::\d{2}(?:[.,]\d+)?)?\s*(?:[AaPp]\.?[Mm]\.?)?)"
         r"\s*(?:Z|UTC|GMT|[+-]\d{2}:?\d{2})?)?")
_WEEKDAY = r"(?:(?:mon|tue|wed|thu|fri|sat|sun)[a-z]*\.?,?\s+)?"
_NAMED = r"(?P<name>[A-Za-z]{3,9})\.?"
_NTH = r"(?:st|nd|rd|th)?"

_FULL = {
    "year first": r"(?P<y>\d{4})(?P<s>[-/. ])(?P<m>\d{1,2})(?P=s)(?P<d>\d{1,2})",
    "packed": r"(?P<y>(?:19|20)\d{2})(?P<m>[01]\d)(?P<d>[0-3]\d)",
    "numbers": r"(?P<a>\d{1,2})(?P<s>[-/. ])(?P<b>\d{1,2})(?P=s)(?P<y>\d{4}|\d{2})",
    "day, name": (r"(?P<d>\d{1,2})" + _NTH + r"[\s\-/.,]*(?:of\s+)?" + _NAMED
                  + r"[\s\-/.,]*'?(?P<y>\d{4}|\d{2})"),
    "name, day": (_NAMED + r"[\s\-/.]*(?P<d>\d{1,2})" + _NTH
                  + r"(?:\s*,\s*|\s+|[-/])(?P<y>\d{4})"),
}
_MONTHLY = {
    "name, year": _NAMED + r"[\s\-/.,]*'?(?P<y>\d{4}|\d{2})",
    "year, month": r"(?P<y>\d{4})[-/](?P<m>\d{1,2})",
}
_PATTERNS = {k: re.compile("^" + _WEEKDAY + p + _TIME + "$", re.I)
             for k, p in _FULL.items()}
_MONTH_PATTERNS = {k: re.compile("^" + p + "$", re.I)
                   for k, p in _MONTHLY.items()}

_MONTHS = {name: i + 1 for i, name in enumerate(
    ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct",
     "nov", "dec"))}
_WHOLE = ("january", "february", "march", "april", "may", "june", "july",
          "august", "september", "october", "november", "december")

_WORDS = {"date", "dates", "time", "datetime", "timestamp", "created",
          "updated", "modified", "day", "dob", "birth", "joined", "joining",
          "hired", "hire", "month", "period", "week", "quarter", "dt", "ds",
          "due", "deadline", "expiry", "expires"}


@dataclass
class Reading:
    """A column read as dates; what could not be read is missing."""
    values: pd.Series
    share: float                 # of the cells that hold anything
    order: str = ""              # DAY or MONTH, where the text left it open
    settled: bool = True         # whether the data itself decided the order
    unread: List[str] = field(default_factory=list)
    turned: int = 0              # cells a spreadsheet had turned round


def named_like_a_date(name) -> bool:
    text = str(name)
    words = {w.lower() for w in re.findall(r"[A-Z]?[a-z]+|[A-Z]+", text)}
    return bool(words & _WORDS) or "date" in text.lower()


def usual_order() -> str:
    """How an 04/05 is read when nothing in the file says."""
    said = os.environ.get("DATE_ORDER", "").strip().lower()
    return MONTH if said.startswith("m") else DAY


def _month(name) -> Optional[int]:
    if not isinstance(name, str):
        return None
    low = name.lower()
    if low == "sept":
        return 9
    number = _MONTHS.get(low[:3])
    return number if number and _WHOLE[number - 1].startswith(low) else None


def _taken_apart(text: pd.Series, named: bool) -> pd.DataFrame:
    """The parts of each value: y, m, d, or a and b where the order is
    open, and the time of day."""
    parts = pd.DataFrame(index=text.index,
                         columns=["y", "m", "d", "a", "b", "time"], dtype=object)
    left = text
    patterns = dict(_PATTERNS)
    if named:
        patterns.update(_MONTH_PATTERNS)
    for kind, pattern in patterns.items():
        if left.empty:
            break
        found = left.astype(object).str.extract(pattern)
        hit = found["y"].notna()
        if "name" in found:
            found["m"] = found["name"].map(_month)
            hit &= found["m"].notna()
        if kind == "numbers" and not named:
            # 1.10.24 is a date under "order date" and a version, a part
            # number or a score anywhere else.
            hit &= found["y"].astype(str).str.len() == 4
        if kind in _MONTH_PATTERNS:
            found["d"] = 1
        found = found[hit]
        for col in parts.columns.intersection(found.columns):
            parts.loc[found.index, col] = found[col]
        left = left[~hit]
    return parts


def _order_of(a: pd.Series, b: pd.Series, weight: pd.Series):
    """(order, settled) — order is "" for a column holding both."""
    day_first = int(weight[(a > 12) & (b <= 12)].sum())
    month_first = int(weight[(b > 12) & (a <= 12)].sum())
    if day_first or month_first:
        less, more = sorted((day_first, month_first))
        if less > SLIPS * (less + more):
            return "", True
        return (DAY if day_first > month_first else MONTH), True
    # One figure a month is stamped the first: the part that never moves
    # off 1 is the day.
    if (a == 1).all() and b.nunique() > 2:
        return DAY, False
    if (b == 1).all() and a.nunique() > 2:
        return MONTH, False
    return None, False


def _put_together(parts: pd.DataFrame, order: str) -> pd.Series:
    num = parts[["y", "m", "d", "a", "b"]].apply(pd.to_numeric,
                                                 errors="coerce")
    first, second = ("d", "m") if order != MONTH else ("m", "d")
    num[first] = num[first].fillna(num["a"])
    num[second] = num[second].fillna(num["b"])
    short = num["y"] < 100
    num.loc[short, "y"] += (num["y"][short] < 69).map({True: 2000, False: 1900})
    when = pd.to_datetime(pd.DataFrame(
        {"year": num["y"], "month": num["m"], "day": num["d"]}),
        errors="coerce")
    timed = parts["time"].notna()
    if timed.any():
        clock = (parts["time"][timed].astype(str)
                 .str.replace(".m.", "m", regex=False)
                 .str.replace(",", ".", regex=False))
        clock = pd.to_datetime("2000-01-01 " + clock, errors="coerce",
                               format="mixed")
        when = when.astype("datetime64[ns]")
        when.loc[timed] += (clock - pd.Timestamp("2000-01-01"))
    return when


def turn_round(when: pd.Series) -> pd.Series:
    """The same dates with day and month exchanged."""
    when = pd.Series(pd.to_datetime(when))
    swapped = pd.to_datetime(pd.DataFrame(
        {"year": when.dt.year, "month": when.dt.day, "day": when.dt.month}),
        errors="coerce")
    return swapped + (when - when.dt.normalize())


def can_turn(when: pd.Series) -> bool:
    days = when.dropna().dt.day
    return bool(len(days)) and int(days.max()) <= 12


def read(values, named: bool = True, order: Optional[str] = None
         ) -> Optional[Reading]:
    """Text as dates, or None where it holds none.

    `named` says the column is called something like a date, which lets
    shorter forms count; `order` is what the rest of the file writes, for
    a column that does not settle it.
    """
    series = pd.Series(values)
    if pd.api.types.is_datetime64_any_dtype(series):
        return Reading(series, 1.0)
    stamps = series.map(lambda v: hasattr(v, "year") and hasattr(v, "month"))
    already = pd.to_datetime(series.where(stamps), errors="coerce")
    if getattr(already.dt, "tz", None) is not None:
        already = already.dt.tz_localize(None)
    text = series[~stamps & series.notna()].astype(str).str.strip()
    text = text[text != ""]
    filled = int(stamps.sum()) + len(text)
    if not filled:
        return None
    if text.empty:
        return Reading(already, 1.0)

    # Each distinct value once: a column of a million rows holds a few
    # hundred days.
    counts = text.value_counts()
    different = pd.Series(counts.index.astype(object), index=counts.index)
    if len(different) > 400:
        # Most text columns are not dates; do not read one to the end.
        some = _taken_apart(different.sample(200, random_state=0), named)
        if some["y"].notna().mean() < 0.5:
            return None
    parts = _taken_apart(different, named)
    if not parts["y"].notna().any():
        return None

    open_ones = parts["a"].notna()
    settled, turned = True, 0
    decided = ""
    if open_ones.any():
        a = pd.to_numeric(parts["a"][open_ones])
        b = pd.to_numeric(parts["b"][open_ones])
        found, settled = _order_of(a, b, counts[open_ones])
        if found == "":
            return None
        decided = found or order or usual_order()
        # Opened on a computer set to the other order, a spreadsheet turns
        # every date it can into a real one the wrong way round, and
        # leaves the rest, whose day is past the 12th, as text.
        if (stamps.sum() >= 5 and len(text) >= 5 and settled
                and can_turn(already) and not parts["m"].notna().any()
                and ((a > 12) | (b > 12)).all()):
            already = turn_round(already)
            turned = int(stamps.sum())

    when = _put_together(parts, decided)
    result = already.astype("datetime64[ns]")
    result.loc[text.index] = text.map(when).astype("datetime64[ns]").values
    bad = different[when.isna()]
    share = float(result.notna().sum()) / filled
    return Reading(result, share, decided, settled,
                   [str(v) for v in bad.head(3)], turned)


def as_dates(values) -> pd.Series:
    """Whatever can be read as a date, without a time zone; the rest is
    missing. For a column already chosen as the dates of a file."""
    series = pd.Series(values)
    if pd.api.types.is_datetime64_any_dtype(series):
        when = series
    elif pd.api.types.is_numeric_dtype(series):
        when = _packed_numbers(series)
        if when is None:
            when = pd.to_datetime(series, errors="coerce")
    else:
        found = read(series)
        when = found.values if found is not None else None
        if when is None or when.isna().sum() > series.isna().sum():
            # Quarters, week numbers and the like. Never a date in
            # numbers that was refused above for holding both orders.
            rest = series if when is None else series[when.isna()]
            text = rest.astype(str).str.strip()
            rest = rest.where(~text.str.match(r"^\d{1,2}([-/. ])\d{1,2}\1\d"))
            loose = pd.Series(pd.to_datetime(rest, errors="coerce",
                                             format="mixed", utc=True))
            loose = loose.dt.tz_localize(None)
            when = loose if when is None else when.fillna(loose)
    when = pd.Series(when)
    if getattr(when.dt, "tz", None) is not None:
        when = when.dt.tz_localize(None)
    return when


def _packed_numbers(series: pd.Series) -> Optional[pd.Series]:
    """20240325 stored as a number."""
    held = series.dropna()
    if held.empty or not held.between(19000101, 21001231).all():
        return None
    if (held % 1 != 0).any():
        return None
    found = read(series.astype("Int64").astype(object).where(series.notna()))
    return found.values if found is not None and found.share >= ENOUGH else None


def is_date_like(series: pd.Series, name="") -> bool:
    """Whether a column holds dates, stored as such or written out."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    if pd.api.types.is_bool_dtype(series):
        return False
    if pd.api.types.is_numeric_dtype(series):
        return named_like_a_date(name) and _packed_numbers(series) is not None
    found = read(series, named=named_like_a_date(name))
    return found is not None and found.share >= ENOUGH


# Text that is a label even when it looks like a date.
_LABELS = {"id", "code", "sku", "phone", "version", "mobile"}


def convert(df: pd.DataFrame, warnings: Optional[list] = None
            ) -> Dict[str, str]:
    """Turn the written dates of a file into dates, in place.

    Returns the columns whose order was assumed, with the order used, so
    that whoever owns the file can say it is the other one.
    """
    readings: Dict[str, Reading] = {}
    both: List[str] = []
    for col in df.columns:
        series, named = df[col], named_like_a_date(col)
        words = {w.lower() for w in re.findall(r"[A-Z]?[a-z]+|[A-Z]+",
                                               str(col))}
        if (words & _LABELS and not named
                or pd.api.types.is_datetime64_any_dtype(series)
                or pd.api.types.is_bool_dtype(series)
                or isinstance(series.dtype, pd.CategoricalDtype)):
            continue
        if pd.api.types.is_numeric_dtype(series):
            when = _packed_numbers(series) if named else None
            if when is not None:
                df[col] = when
            continue
        found = read(series, named=named)
        if found is None:
            if named and _holds_both(series):
                both.append(str(col))
        elif found.share >= ENOUGH:
            readings[col] = found

    known = {r.order for r in readings.values() if r.order and r.settled}
    file_order = known.pop() if len(known) == 1 else None
    assumed: Dict[str, str] = {}
    for col, found in readings.items():
        if file_order and found.order and not found.settled:
            found = read(df[col], named=named_like_a_date(col),
                         order=file_order)
            if found.order != file_order:   # one figure a month, said so
                assumed[str(col)] = found.order
        elif found.order and not found.settled:
            assumed[str(col)] = found.order
        df[col] = found.values
        if warnings is None:
            continue
        if found.unread:
            lost = round((1 - found.share) * int(_filled(found, df[col])))
            warnings.append(
                "{} in '{}' could not be read as {} and {} left blank "
                "(for example '{}').".format(
                    "1 entry" if lost == 1 else "{:,} entries".format(lost),
                    col, "a date" if lost == 1 else "dates",
                    "was" if lost == 1 else "were", found.unread[0]))
        if found.turned:
            warnings.append(
                "A spreadsheet had exchanged day and month in {:,} dates of "
                "'{}'. They were put back: every date left as text there "
                "has its {} first.".format(
                    found.turned, col, found.order))
    if warnings is not None:
        for col, order in assumed.items():
            warnings.append(assumption(col, order, df[col]))
        for col in both:
            warnings.append(
                "Left '{}' as text: some of its dates are written day first "
                "and some month first, so 04/05 could be either. Write them "
                "one way to include them.".format(col))
    return assumed


def _filled(found: Reading, when: pd.Series) -> float:
    return when.notna().sum() / found.share if found.share else 0


def _holds_both(series: pd.Series) -> bool:
    text = series.dropna().astype(str).str.strip().drop_duplicates()
    if text.empty:
        return False
    parts = _taken_apart(text.reset_index(drop=True), True)
    return bool(parts["a"].notna().mean() >= ENOUGH)


def assumed_of(col: str) -> str:
    return "Dates in '{}' were read".format(col)


def assumption(col: str, order: str, when: pd.Series) -> str:
    """What was assumed, shown on a date from the file itself."""
    held = when.dropna()
    differ = held[held.dt.day != held.dt.month]
    if differ.empty:
        return "{} {} first.".format(assumed_of(col), order)
    shown = differ.iloc[0]
    first, second = ((shown.day, shown.month) if order == DAY
                     else (shown.month, shown.day))
    return ("{} {} first: {:02d}/{:02d}/{} is {} {}. "
            "Nothing in the file says which, so check it.".format(
                assumed_of(col), order, first, second, shown.year, shown.day,
                shown.strftime("%B %Y")))
