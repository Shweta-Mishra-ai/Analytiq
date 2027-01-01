"""
engines/sheet_layout.py — which part of a sheet is its table.

People upload the sheets their office makes: a title and a period above the
table, the region written once beside its five products, a total below each
block, a column for each month, "Source: ledger" at the end. Read as a plain
table, a sheet with a title had no numbers at all or lost its first columns
without a word, a "Total" row doubled every sum, and twelve columns of months
gave neither a trend nor a comparison.

Two rules. Nothing is left out or turned without a sentence that says so. And
a row is a total only when it adds up: a petrol brand is called "Total", a
toothpaste "Colgate Total", and "Average" can be a grade.
"""
from __future__ import annotations

import csv
import io
import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Callable, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from app.i18n import sheet_words as hindi
from app.services.columns import named, words
from app.services.wording import count

logger = logging.getLogger(__name__)

TOP = 60                  # rows read to find where the table begins
_FOR_A_REPORT = re.compile(
    r"^The table begins in row \d|left out of the figures|^'.*' is left out: |filled in on each of them\.$"
    r"|: they were read as rows, |: the table was turned, | no figures yet and (?:is|are) left out\.$"
    r"|^The dates in '.*' can be read with the day or the month first, ")


def is_layout_note(text) -> bool:
    """True for a note of what was left out or turned in the sheet, which a
    reader of the report has to know as well: whoever adds up the file's
    column of months or its rows gets another figure."""
    return isinstance(text, str) and bool(_FOR_A_REPORT.search(text))


def quoted_in(notes) -> List[str]:
    """What the layout notes quote of the file. A title or a "Total" row is no
    longer in the table, and is still the file's own word."""
    return [q for n in notes or [] if is_layout_note(n) for q in re.findall(r"'([^']+)'", n)]


_NAMELESS = re.compile(r"^(?:Unnamed: \d+.*|Column_\d+|)$")


# ── cells ─────────────────────────────────────────────────

def _blank(v) -> bool:
    if isinstance(v, str):
        return not v.strip() or bool(_NAMELESS.match(v.strip()))
    return v is None or v is pd.NaT or isinstance(v, float) and v != v


def written(v) -> str:
    """A header cell as text: 2019, not "2019.0"; "2023-01-01" for a date."""
    if isinstance(v, (datetime, date)):
        return v.strftime("%Y-%m-%d" if not getattr(v, "hour", 0) else "%Y-%m-%d %H:%M")
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    return "" if _blank(v) else re.sub(r"\s+", " ", str(v)).strip()


_MONTH = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?"
          r"|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?")
_FOUR = r"(?:19|20)\d\d"
_YEAR = r"(?:(?:fy|cy|ay)\s*'?)?" + _FOUR + r"(?:\s*[-/–]\s*(?:\d{4}|\d{2}))?|(?:fy|cy|ay)\s*'?\d\d(?:\s*[-/–]\s*\d\d)?"
_PERIODS = {
    "Date": _FOUR + r"-\d\d-\d\d",
    "Month": (_MONTH + r"(?:[\s\-/,'’]*(?:" + _FOUR + r"|\d\d))?|" + _FOUR + r"[\s\-/]+" + _MONTH
              + "|" + _FOUR + r"[-/](?:0?[1-9]|1[0-2])|(?:0?[1-9]|1[0-2])[-/]" + _FOUR),
    "Quarter": (r"(?:q|qtr|quarter)\s*[1-4](?:[\s\-/,'’]*(?:" + _YEAR + r"|\d\d))?|(?:" + _YEAR
                + r")[\s\-/,]*q[1-4]"),
    "Year": _YEAR,
}
_WHOLE = {k: re.compile("^(?:" + p + ")$", re.I) for k, p in _PERIODS.items()}
_AFTER = {k: re.compile(r"^(?P<what>.*[^\s_\-:(,])(?:[\s_:,(]+|\s*-\s*)(?P<when>" + p + r")\)?$", re.I)
          for k, p in _PERIODS.items()}
_BEFORE = {k: re.compile(r"^(?P<when>" + p + r")(?:[\s_:,)]+|\s*-\s*)(?P<what>[^\d\s(].*)$", re.I)
           for k, p in _PERIODS.items()}


def period_in(name) -> Optional[Tuple[str, str, str]]:
    """("Month", "Jan-23", "") for a column named "Jan-23", and ("Year",
    "2021", "Sales") for "Sales 2021"; None for a name without a period."""
    text = written(name)
    for kind, whole in _WHOLE.items():
        if whole.match(text):
            return kind, text, ""
    for kind in _PERIODS:
        for shape in (_AFTER[kind], _BEFORE[kind]):
            m = shape.match(text)
            if m:
                return kind, m.group("when").strip(), m.group("what").strip(" _-:(")
    return None


def _a_number(v) -> bool:
    if isinstance(v, bool) or isinstance(v, (datetime, date)):
        return False
    if isinstance(v, (int, float, np.integer, np.floating)):
        return True
    text = re.sub(r"[,\s%₹$€£()]", "", str(v))
    try:
        float(text)
        return True
    except ValueError:
        return False


def _a_name(v) -> bool:
    """Whether a cell can be the name of a column: text, or a period."""
    whole = any(w.match(written(v)) for w in _WHOLE.values())
    return whole or not _a_number(v) and not isinstance(v, (datetime, date))


# ── where the table begins ────────────────────────────────

def header_at(grid: List[list]) -> int:
    """The row that names the columns: the first full one, all of it names,
    below rows that are nearly empty. 0 whenever that is in doubt."""
    filled = [sum(not _blank(v) for v in row) for row in grid]
    full = [n for n in filled if n]
    usual = float(np.percentile(full, 75)) if full else 0
    if usual < 2 or filled[0] >= 0.75 * usual and filled[0] >= 2:
        return 0
    for i in range(1, min(len(grid) - 1, 25)):
        if filled[i] < max(2, 0.75 * usual):
            continue
        cells = [written(v) for v in grid[i] if not _blank(v)]
        if not all(_a_name(v) for v in grid[i] if not _blank(v)) or len(set(cells)) < 0.5 * len(cells):
            return 0
        # In a table of words nothing tells its names from its first row,
        # except that a title above it leaves all but one cell empty.
        below = [row for row, n in zip(grid[i + 1:], filled[i + 1:]) if n >= 2]
        figures = any(np.mean([_a_number(v) for v in col if not _blank(v)] or [0]) >= 0.6
                      for col in zip(*[list(r) + [None] * (len(grid[i]) - len(r)) for r in below]))
        if not (figures or max(filled[:i]) <= 1 and usual >= 3):
            return 0
        return i - 1 if _upper_half(grid[i - 1], grid[i]) else i
    return 0


def _upper_half(above: list, names: list) -> bool:
    """Whether the row above the names is the upper half of them: "Region",
    "2023" and "2024" over two columns called "Sales" and two "Units". It was
    taken for a title, and the years were gone. A title stands over names that
    are complete and differ."""
    up = [k for k, v in enumerate(above) if not _blank(v)]
    own = [written(v) for v in names] + [""] * (len(above) - len(names))
    if len(up) < 2 or not all(_a_name(above[k]) for k in up):
        return False
    alone = sum(not own[k] for k in up)
    given = [n for n in own if n]
    return 0 < alone < len(up) or len(set(given)) < len(given) and len(up) - alone >= 2


def _title(rows: List[list]) -> List[str]:
    return [t for t in (" ".join(written(v) for v in row if not _blank(v)) for row in rows) if t]


def title_note(row: int, title: List[str]) -> str:
    quoted = ", ".join("'{}'".format(t[:60]) for t in title[:3]) + (", …" if len(title) > 3 else "")
    return "The table begins in row {}. {} above it {} no part of the data{}.".format(
        row, "The rows" if row > 2 else "The row", "are" if row > 2 else "is",
        " ({})".format(quoted) if quoted else "")


@dataclass
class Start:
    """How to read a text file whose table does not begin with its first line."""
    lines: int                       # to pass over, the names included
    names: List[str]
    title: List[str] = field(default_factory=list)
    row: int = 1                     # where the names stand, for a sentence about it


def csv_start(text: str, sep: str) -> Optional[Start]:
    """None for a file that begins with its names. A title without commas made
    the reader take the first columns for the names of the rows and drop them;
    so did a comma at the end of every line of data."""
    reader = csv.reader(io.StringIO(text), delimiter=sep)
    grid, ends = [], []
    try:
        for row in reader:
            grid.append(row)
            ends.append(reader.line_num)
            if len(grid) >= TOP:
                break
    except csv.Error:
        return None
    if len(grid) < 2:
        return None
    at = header_at(grid)
    widths = Counter(len(r) for r in grid[at + 1:] if any(c.strip() for c in r))
    if not widths:
        return None
    width, n = widths.most_common(1)[0]
    names = grid[at]
    if width < 2 or n < 0.5 * sum(widths.values()) or not at and len(names) >= width:
        return None
    if not at and len(names) < 2:
        return None                                  # one name above rows of many
    names = [written(v) for v in names]
    short = width - len(names)
    if short == 1 and not all(_blank(r[-1]) for r in grid[at + 1:] if len(r) == width):
        names = [""] + names                         # R names the rows, but not their column
    else:
        names += [""] * short
    return Start(ends[at], names, _title(grid[:at]), ends[at - 1] + 1 if at else 1)


def excel_table(df: pd.DataFrame, notes: List[str]) -> Tuple[pd.DataFrame, List[str]]:
    """(the table of a sheet that was read as if it began in its first row,
    the lines of its title)."""
    grid = [list(df.columns)] + df.head(TOP).values.tolist()
    at = header_at(grid)
    if not at:
        return df, []
    body = df.iloc[at:].reset_index(drop=True)
    body.columns = [written(v) or "Unnamed: {}".format(i) for i, v in enumerate(grid[at])]
    title = _title(grid[:at])
    notes.append(title_note(at + 1, title))
    return body.infer_objects(), title


# ── rows and columns that hold nothing of the table ───────

def _text(s: pd.Series) -> bool:
    return pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)


def _as_read(s: pd.Series) -> pd.Series:
    """The column as it would have been read without the rows that were taken
    out: a line of units under the names made text of every number."""
    s = s.infer_objects()
    if _text(s):
        numbers = pd.to_numeric(s, errors="coerce")
        if s.notna().any() and numbers.notna().eq(s.notna()).all() \
                and not s.astype("string").str.match(r"^\s*[+-]?0\d").fillna(False).any():
            return _whole(numbers)
        return s
    return _whole(s)


def _whole(s: pd.Series) -> pd.Series:
    """Whole numbers that a blank in a row now gone had turned to 1001.0."""
    if pd.api.types.is_float_dtype(s) and len(s) and s.notna().all() \
            and np.isfinite(s).all() and (s % 1 == 0).all() and s.abs().max() < 2 ** 53:
        return s.astype("int64")
    return s


def _second_line(df: pd.DataFrame) -> Optional[List[str]]:
    """The names of a table whose names take two rows: "2023" over "Sales" and
    "Units", or "Sales" over "(INR)". None when the first row is a record."""
    if len(df) < 4 or df.shape[1] < 3:
        return None
    first, below = df.iloc[0], df.iloc[1:200]
    filled = [c for c in df.columns if not _blank(first[c])]
    over = [c for c in filled if not _a_number(first[c]) and _text(df[c])
            and np.mean([_a_number(v) for v in below[c] if not _blank(v)] or [0]) >= 0.9]
    if len(over) < 2 or len(over) < 0.6 * len(filled):
        return None
    names, group = [], ""
    for c in df.columns:
        own = "" if _blank(str(c)) else str(c)
        # A year written over each of its columns, which pandas counts: "2023.1".
        once = re.sub(r"\.\d+$", "", own)
        own = once if once != own and (once in df.columns or once.isdigit() and int(once) in df.columns) else own
        group = own or group
        line = written(first[c])
        names.append(" ".join(x for x in (group if line else own, line) if x))
    return names


def without_empty(df: pd.DataFrame, notes: List[str]) -> pd.DataFrame:
    """The table without unnamed empty columns, empty rows, names repeated on
    every printed page, and remarks below it."""
    nothing = [i for i, c in enumerate(df.columns) if _blank(str(c)) and df.iloc[:, i].isna().all()]
    if nothing and len(nothing) < df.shape[1]:
        df = df.iloc[:, [i for i in range(df.shape[1]) if i not in set(nothing)]]
    changed = False
    if df.columns.is_unique and (names := _second_line(df)):
        df = df.iloc[1:]
        df.columns = names
        changed = True
        notes.append("The names of the columns take two rows and were read together: {}.".format(
            ", ".join("'{}'".format(n) for n in names[:4]) + (", …" if len(names) > 4 else "")))
    if df.empty:
        return df
    filled = df.notna().sum(axis=1).to_numpy()
    for c in df.columns[[_text(df.iloc[:, i]) for i in range(df.shape[1])]] if (filled <= 2).any() else []:
        if df.columns.tolist().count(c) == 1:
            filled = filled - df[c].map(lambda v: isinstance(v, str) and not v.strip()).to_numpy(dtype=int)
    keep = filled > 0
    empty = int((~keep).sum())
    # Remarks: at the end, one cell of text in rows that have three or more.
    usual = np.median(filled[keep]) if keep.any() else 0
    remarks = []
    if usual >= 3:
        for i in range(len(df) - 1, max(-1, len(df) - 21), -1):
            if not filled[i]:
                continue
            cell = next(v for v in df.iloc[i] if not _blank(v)) if filled[i] == 1 else None
            if not isinstance(cell, str) or _a_number(cell):
                break
            remarks.append((i, cell))
    if len(remarks) < 0.2 * keep.sum() + 3:
        for i, _cell in remarks:
            keep[i] = False
    else:
        remarks = []
    again = _names_again(df)
    if again is not None:
        keep &= ~again
        notes.append("{} the names of the columns once more and {} left out.".format(
            "A row repeats" if again.sum() == 1 else "{:,} rows repeat".format(int(again.sum())),
            "is" if again.sum() == 1 else "are"))
    if empty:
        notes.append("{} left out.".format(
            "An empty row was" if empty == 1 else "{:,} empty rows were".format(empty)))
    if remarks:
        said = ", ".join("'{}'".format(c[:60]) for _i, c in remarks[::-1][:3])
        notes.append("{} below the table {} no data and {} left out: {}.".format(
            count(len(remarks), "row"), "holds" if len(remarks) == 1 else "hold",
            "is" if len(remarks) == 1 else "are", said))
    if keep.all() and not changed:
        return df
    df = df[keep].reset_index(drop=True)
    return pd.concat([_as_read(df.iloc[:, i]) for i in range(df.shape[1])], axis=1)


def _names_again(df: pd.DataFrame) -> Optional[np.ndarray]:
    if not _text(df.iloc[:, 0]):
        return None
    same = (df.iloc[:, 0] == str(df.columns[0])).to_numpy(dtype=bool)
    if not same.any() or same.mean() > 0.2:
        return None
    names = [str(c) for c in df.columns]
    for i in np.flatnonzero(same):
        same[i] = [written(v) for v in df.iloc[i]] == names
    return same if same.any() else None


# ── totals ────────────────────────────────────────────────

_TOTALS = {"total", "totals", "grand total", "grand totals", "sub total", "subtotal", "sub totals",
           "subtotals", "net total", "overall total", "total amount", "sum", "sum total", "overall",
           "all", "g total"} | hindi.TOTALS
_IN_TOTALS = re.compile(r"\b(?:sub)?totals?\b|^all\b|^overall\b|^sum of\b|" + hindi.IN_TOTALS, re.I)
_WORKED_OUT = {"average": "mean", "avg": "mean", "mean": "mean", hindi.AVERAGE: "mean", "median": "median",
               "max": "max", "maximum": "max", "highest": "max", "min": "min", "minimum": "min",
               "lowest": "min"}
_OF = re.compile(r"\s*\b(?:sub[\s-]?)?totals?\b\s*(?:of|for)?\s*:?\s*", re.I)   # "North" of "North Total"
_BLOCKS = 40              # how many blocks back a total is looked for


def _plain(v) -> str:
    text = re.sub(r"\([^)]*\)", " ", str(v)).replace("-", " ")
    return re.sub(r"\s+", " ", re.sub(r"[:*.=_–—]+", " ", text)).strip().casefold()


def _said(s: pd.Series) -> np.ndarray:
    """What the labels say of their rows: 3 a total, 2 a total of something,
    1 an average or the like, 0 nothing."""
    out = np.zeros(len(s), dtype=np.int8)
    if len(s) > 100_000 and s.nunique() > 50_000:
        ends = np.r_[0:50, len(s) - 50:len(s)]       # a name on every row
        out[ends] = _said(s.iloc[ends])
        return out
    kinds = {}
    for v in s.dropna().unique():
        if isinstance(v, str) and len(v) <= 80:
            label = _plain(v)
            kind = (3 if label in _TOTALS else 1 if label in _WORKED_OUT
                    else 2 if _IN_TOTALS.search(label) else 0)
            if kind:
                kinds[v] = kind
    return s.map(kinds).fillna(0).to_numpy(dtype=np.int8) if kinds else out


def _unit(x: np.ndarray) -> float:
    """The last place the figures are written to: 1, 0.1, 0.01 …"""
    known = x[np.isfinite(x)][:5000]
    return next((10.0 ** -d for d in range(5) if np.allclose(known, np.round(known, d), atol=1e-9)), 1e-6)


def _sums(figures: Dict[str, np.ndarray], base: np.ndarray, at: np.ndarray, groups: List[np.ndarray]):
    """For each row `at`: which of its figures are the sum of the same records,
    and of how many. Those right above or below it, back to the start or to an
    earlier total; all of them; or those with the same other labels, one of
    `groups`. One block for all the columns: among eighty blocks the sum of
    some of them fits a small number by chance."""
    n, k = len(base), len(at)
    edges, here = np.r_[0, at, n], np.arange(1, k + 1)  # every place a block can begin or end
    first, last = np.zeros(k, dtype=np.int64), np.full(k, n)
    spans = [(first, at), (first, last), (at, last)]
    for back in range(1, min(_BLOCKS if k <= 5000 else 4, k) + 1):
        spans += [(edges[np.maximum(here - back, 0)], at), (at, edges[np.minimum(here + back, k + 1)])]
    rows = np.r_[0, np.cumsum(base)]
    many = [rows[b] - rows[a] for a, b in spans]
    for g in groups:
        size = np.bincount(g, weights=base)[g][at]
        many.append(np.where(size >= 2, size, 0))
    fits = {}
    for c, x in figures.items():
        value, v, unit = np.where(base & np.isfinite(x), x, 0.0), x[at], _unit(x)
        upto = np.r_[0.0, np.cumsum(value)]
        come = [upto[b] - upto[a] for a, b in spans] + [np.bincount(g, weights=value)[g][at] for g in groups]
        fits[c] = np.array([
            (np.abs(s - v) <= unit * (0.5 * np.sqrt(np.maximum(m, 1)) + 0.5) + 1e-9 * np.abs(v)) & (m > 0)
            & (np.abs(v) > 0.5 * unit) for s, m in zip(come, many)])
    best = np.sum(list(fits.values()), axis=0).argmax(axis=0), np.arange(k)
    return {c: f[best] for c, f in fits.items()}, np.array(many)[best]


def _figures(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """The columns that hold amounts, as numbers; not codes, years or dates."""
    from app.engines.domains.base import is_calendar_number, is_id_column
    out = {}
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_bool_dtype(s) or pd.api.types.is_datetime64_any_dtype(s):
            continue
        if not pd.api.types.is_numeric_dtype(s):
            known = s.dropna()
            if not _text(s) or known.empty or not len(known) or \
                    np.mean([_a_number(v) for v in known.iloc[:200]]) < 0.8:
                continue
            s = pd.to_numeric(s, errors="coerce")
        if s.notna().any() and not is_id_column(c, s) and not is_calendar_number(c, s):
            out[c] = s.to_numpy(dtype=float)
    return out


@dataclass
class Totals:
    """What was taken for totals and why."""
    rows: np.ndarray                                 # of the table, left out
    adds: Set[str] = field(default_factory=set)      # columns whose sum the sheet gives itself
    names: List[str] = field(default_factory=list)
    of: Set[str] = field(default_factory=set)        # "North" of "North Total"


def find_totals(df: pd.DataFrame) -> Tuple[Optional[Totals], List[str]]:
    """The rows that sum up others, and what to say of them."""
    n = len(df)
    if n < 3:
        return None, []
    labels = [c for c in df.columns if _text(df[c])]
    said = {c: _said(df[c]) for c in labels}
    says = np.max(list(said.values()), axis=0) if labels else np.zeros(n, dtype=np.int8)
    figures = None
    nameless = np.zeros(n, dtype=bool)
    ends = [i for i in (0, n - 2, n - 1) if df[labels].iloc[i].map(_blank).all()] if labels else []
    if ends or says.any():
        figures = _figures(df)
        labels = [c for c in labels if c not in figures]
        if labels:
            nameless = df[labels].isna().all(axis=1).to_numpy(copy=True)
            if nameless.mean() > 0.25:
                nameless[:] = False                  # a column that is often left blank
    if not figures or not (says.any() or nameless.any()):
        return None, []
    # A product called "Colgate Total" is no total, nor is a brand "Total", and
    # what the real one adds up includes them.
    ends = np.zeros(n, dtype=bool)
    ends[[0, -1]] = True
    for marked in (says > 0, says >= 3, (says >= 3) & ends):
        found = _totals_among(df, labels, figures, said, says, marked, nameless & ~marked)
        if found is not None:
            return found
    return None, []


def _alike(df, labels, said, says, at) -> np.ndarray:
    """A number for each row `at`: the same for those with the same word for a
    total in the same column. They are all totals, or none is."""
    kind = np.full(len(at), -1)
    for c in labels:
        here = (kind < 0) & (says[at] >= 2) & (said[c][at] == says[at])
        if here.any():
            exact = says[at][here] == 3
            names = df[c].iloc[at[here]]
            codes = names.map({v: _plain(v) for v in names.unique()}).where(exact, "").factorize()[0]
            kind[here] = codes + kind.max() + 1
    return kind


def _totals_among(df, labels, figures, said, says, marked, nameless):
    n = len(df)
    at = np.flatnonzero(marked | nameless)
    if not len(at) or len(at) > 0.6 * n:
        return None
    base = ~(marked | nameless)
    if base.sum() < 2:
        return None
    # "Male, Female, Total" for each State, wherever those rows stand.
    groups = [df.groupby([df[x] for x in labels if x != c], dropna=False, observed=True).ngroup().to_numpy()
              for c in labels if len(labels) >= 2 and (said[c][at] >= 2).sum() >= 2]
    fits, many = _sums(figures, base, at, groups)
    unit = {c: _unit(x) for c, x in figures.items()}
    held = {c: np.isfinite(x[at]) & (np.nan_to_num(x[at]) != 0) for c, x in figures.items()}
    plain = [c for c in figures if not named(c, "average", "avg", "percent", "rate", "price", "per")]
    hits = np.sum(list(fits.values()), axis=0)
    of = np.sum([held[c] for c in plain], axis=0) if plain else np.zeros(len(at))
    most = np.sum([fits[c] for c in plain], axis=0) > 0.5 * of if plain else hits > 0

    def over(size):
        """Whether one of the figures that fit is a number of that size, in
        its own last place: few sums come near such a one by chance."""
        return np.any([fits[c] & (np.abs(np.nan_to_num(figures[c][at])) >= size * unit[c]) for c in figures], axis=0)

    ends = np.isin(at, (0, n - 1)) & (says[at] == 3)
    # "North Total" where there is a "North" says what it adds up.
    owns = np.zeros(len(at), dtype=bool)
    for c in labels:
        part = said[c][at] == 2
        if part.any():
            names, known = df[c].iloc[at[part]], {_plain(v) for v in df[c].dropna().unique()}
            owns[part] |= names.map({v: _OF.sub("", v) != v and _plain(_OF.sub("", v)) in known
                                     for v in names.unique()}).to_numpy(bool)
    good = (hits > 0) & (most | ends | owns | over(200) & (many >= 2))
    total = np.zeros(len(at), dtype=bool)
    kind = np.where(marked[at], _alike(df, labels, said, says, at), -1)
    for g in range(kind.max() + 1):
        of_kind = kind == g
        share, size = good[of_kind].mean(), int(of_kind.sum())
        total |= of_kind & (good if share >= 0.6 else good & over(500 * size))
        if size >= 5 and share >= 0.9:
            total |= of_kind                         # all totals, if some were typed wrong
    # A row without any label: a total, or a record somebody did not label.
    bare = nameless[at]
    fit = bare & (hits >= np.maximum(1, 0.6 * of)) & ((hits >= 2) | over(100) & (many >= 3))
    total |= fit if fit.sum() >= 0.6 * bare.sum() else fit & over(500 * int(bare.sum()))

    left, adds, wrong = np.zeros(n, dtype=bool), {c for c in figures if fits[c][total].any()}, []
    left[at[total]] = True
    off = int((total & (hits == 0)).sum())
    few = np.flatnonzero(~total & (ends | marked[at] & (says[at] == 1)))[:200]
    for i in at[few]:
        if sum(not _blank(v) for v in df[labels].iloc[i]) > 1:
            continue
        if says[i] == 1:
            left[i] = _worked_out(df, labels, figures, i, base)
            continue
        # Labelled as the total of the table and nothing else, but the rows do
        # not add up to it: some of them are missing, or it was typed. Only a
        # figure of that size, or a second empty label, tells it from a brand
        # with that name.
        has = [c for c, x in figures.items() if np.isfinite(x[i]) and x[i]]
        whole = {c: float(np.nansum(figures[c][base])) for c in has}
        near = [c for c in has if whole[c] and figures[c][i] / whole[c] >= 0.8]
        if has and (len(labels) >= 2 or len(near) >= 0.5 * len(has)):
            left[i] = True
            wrong.append((i, near[:1], whole))
    if not left.any():
        return None
    # A label that speaks of totals and is none goes back among the records;
    # the others then have to add up with it.
    back = (marked | nameless) & ~left
    if back.any() and says[left].max(initial=0) >= 2:
        again = _totals_among(df, labels, figures, said, says, marked & left, nameless & left)
        if again is not None or not wrong:
            return again
    rows = np.flatnonzero(left)
    called = np.full(len(rows), "", dtype=object)
    for c in reversed(labels):
        here = said[c][rows] > 0
        called[here] = [written(v) for v in df[c].iloc[rows[here]]]
    names = called.tolist()
    of_what = {_OF.sub("", x).strip() for x in set(names)}
    return (Totals(rows, adds, names, of_what - {""}),
            _totals_said(names, left, wrong, figures, len(df), off))


def _worked_out(df, labels, figures, i, base) -> bool:
    """Whether a row called "Average" or "Max" is that of the rows above it."""
    how = next(_WORKED_OUT[_plain(df[c].iloc[i])] for c in labels
               if _plain(df[c].iloc[i]) in _WORKED_OUT)
    above = base & (np.arange(len(base)) < i)
    right = has = 0
    for x in figures.values():
        known = x[above & np.isfinite(x)]
        if not np.isfinite(x[i]) or len(known) < 2:
            continue
        has += 1
        want = float(getattr(np, how)(known))
        right += abs(want - x[i]) <= 0.006 * abs(want) + _unit(x)
    return has > 0 and right >= 0.5 * has


def _totals_said(names, left, wrong, figures, n, off) -> List[str]:
    rows = np.flatnonzero(left)
    typed = {i for i, _near, _whole_ in wrong}
    notes = []
    sums = [(i, name) for i, name in zip(rows, names) if i not in typed]
    if len(sums) == 1:
        i, name = sums[0]
        notes.append("{}{} {} and is left out of the figures.".format(
            "The last row" if i == n - 1 else "The first row" if not i else "Row {:,}".format(i + 1),
            " ('{}')".format(name) if name else " has no label,",
            "is worked out from the others" if _plain(name) in _WORKED_OUT else "adds up other rows"))
    elif sums:
        some = list(dict.fromkeys(x for _i, x in sums if x))
        quoted = ", ".join("'{}'".format(x) for x in some[:3]) + (", …" if len(some) > 3 else "")
        notes.append("{:,} rows{} add up other rows and are left out of the figures{}.".format(
            len(sums), " ({})".format(quoted) if quoted else "",
            "; {:,} of them do not match the rows they should add up".format(off) if off else ""))
    for i, near, whole in wrong:
        name = names[list(rows).index(i)]
        c = near[0] if near else next(iter(whole))
        notes.append("The row '{}' is left out of the figures. It gives {} for '{}'; the other rows "
                     "come to {}.".format(name, _amount(figures[c][i]), c, _amount(whole[c])))
    return notes


def _amount(x: float) -> str:
    return "{:,.0f}".format(x) if abs(x) >= 1000 or float(x).is_integer() else "{:,.2f}".format(x)


def without_totals(df: pd.DataFrame, notes: List[str]) -> Tuple[pd.DataFrame, Optional[Totals]]:
    """The table without the rows that sum up others: a "Total" row counted as
    a record doubled every sum."""
    try:
        found, said = find_totals(df)
        if found is None or len(df) - len(found.rows) < 2:
            return df, None
        df = df.drop(index=df.index[found.rows]).reset_index(drop=True)
        notes.extend(said)
        return pd.concat([_as_read(df.iloc[:, i]) for i in range(df.shape[1])], axis=1), found
    except Exception:
        logger.warning("looking for rows of totals failed", exc_info=True)
        return df, None


# ── a label written once for the rows below it ────────────

def labels_filled(df: pd.DataFrame, notes: List[str], totals: Optional[Totals] = None,
                  merged: Callable[[], Set[str]] = set) -> pd.DataFrame:
    """The table with a label on every row where the sheet gives it once for a
    block: only the first of a region's products counted for the region.

    A column of names that somebody left blank here and there looks alike, and
    filled in, orders would go to the wrong customer. It is a label for a
    block only where the cells are merged, a total closes the block by its
    name, or each block lists the same things."""
    done, starts, cells = [], None, None
    for i, c in enumerate(df.columns):
        s = df[c]
        given = ~s.map(_blank).to_numpy(dtype=bool) if _text(s) else s.notna().to_numpy()
        if not _text(s) or given.all() or not given[:1].all() or not 0.02 < given.mean() <= 0.7:
            break
        if starts is not None and (starts & ~given).any():
            break
        found = set(s[given].astype(str).str.strip())
        closed = bool(totals and totals.of) and len(found & totals.of) >= 0.8 * len(found)
        if not closed and not _same_in_each(df, i, given):
            cells = merged() if cells is None else cells
            long = np.diff(np.r_[np.flatnonzero(given), len(df)]) > 1
            over = s[given][long].astype(str).str.strip()
            if over.empty or over.isin(cells).mean() < 0.8:
                break
        done.append(c)
        starts = given
    if not done:
        return df
    df = df.copy(deep=False)
    for c in done:
        df[c] = df[c].where(~df[c].map(_blank).astype(bool)).ffill()
    notes.append("{} given once for several rows; {} filled in on each of them.".format(
        ", ".join("'{}'".format(c) for c in done) + (" is" if len(done) == 1 else " are"),
        "it was" if len(done) == 1 else "they were"))
    return df


def _same_in_each(df: pd.DataFrame, i: int, given: np.ndarray) -> bool:
    block = np.cumsum(given)
    if block[-1] < 2 or len(df) < 2 * block[-1]:
        return False
    for c in df.columns[i + 1:]:
        s = df[c]
        if pd.api.types.is_numeric_dtype(s) and not named(c, "year", "month", "quarter", "week"):
            continue
        if s.notna().mean() < 0.95:
            continue
        pairs = pd.DataFrame({"block": block, "of": s.astype(str).to_numpy()})
        if pairs.duplicated().any():
            return False
        return bool(pairs.groupby("of")["block"].nunique().mean() >= 0.5 * block[-1])
    return False


# ── a column for each month ───────────────────────────────

_FIGURE = "Figure"        # nothing says of what, and nothing that it can be added up
SUMMED = "Figures"        # nor of what, but the sheet adds them up itself
_NOT_THE_MEASURE = ("sales team", "sales rep", "sales person", "sales force", "sales executive",
                    "sales manager", "sales staff")
_OTHER_MEASURES = {"attendance", "temperature", "rainfall", "price", "prices", "rating", "score",
                   "scores", "marks", "rate", "rates", "percent", "headcount", "stock", "inventory",
                   "balance", "production", "output", "demand", "consumption", "population",
                   "salaries", "salary", "wages", "rent", "cogs", "margin", "ratio", "average"}


def _measures_in(text) -> List[str]:
    from app.engines.chart_exporter import _ADDITIVE
    found = []
    for w in words(text):
        if w == "figures":
            continue                                 # "Sales figures 2024" are sales
        if w in _ADDITIVE or w in _OTHER_MEASURES or w + "s" in _ADDITIVE:
            if w.rstrip("s") not in [f.rstrip("s") for f in found]:
                found.append(w)
    return found


def measure_named(texts: List[str]) -> str:
    """What the figures are, in the words of the sheet's title or the file's
    name: "Sales" of "Sales by region 2024"; "" when they name none or two."""
    for text in texts:
        found = _measures_in(text) if not named(text, *_NOT_THE_MEASURE) else []
        if len(found) == 1:
            return found[0].capitalize()
        if found:
            return ""
    return ""


def different_figures(s: pd.Series) -> bool:
    """Whether the rows are different figures, "Sales", "Rent", "Net profit",
    and not regions or products: those cannot be added up, and each becomes a
    column of its own."""
    from app.engines.domains.plans import _MEASURES, _TEAMS, _WHO, _comes_in
    found = [str(v) for v in s.dropna()]
    if not 2 <= len(found) <= 60 or len(set(found)) < len(found):
        return False
    if named(s.name, *_MEASURES):
        return True
    if named(s.name, *_WHO) or any(named(v, *_TEAMS) for v in found):
        return False
    measures = [v for v in found if _measures_in(v) or "%" in v]
    # Income beside a result: a statement, whatever its other lines are called.
    result = [v for v in found if named(v, "profit", "surplus", "ebitda", "ebit", "net income", "total expense",
                                        "total cost")]
    return len(measures) >= 0.5 * len(found) or bool(result) and any(_comes_in(v) for v in found)


def periods_as_rows(df: pd.DataFrame, notes: List[str], texts: List[str] = (),
                    totals: Optional[Totals] = None, most: int = 1_000_000) -> pd.DataFrame:
    """A table with a column for each month as one with a row for each month:
    nothing that compares, adds up or forecasts reads time from the names of
    columns."""
    try:
        return _turned(df, notes, list(texts), totals, most)
    except Exception:
        logger.warning("reading periods from the names of columns failed", exc_info=True)
        return df


def _turned(df, notes, texts, totals, most):
    found = {c: p for c in df.columns if (p := period_in(c))}
    if len(found) < 3:
        return df
    kind = Counter(p[0] for p in found.values()).most_common(1)[0][0]
    time = {c: p for c, p in found.items() if p[0] == kind}
    spans = list(dict.fromkeys(p[1] for p in time.values()))
    what = list(dict.fromkeys(p[2] for p in time.values()))
    if len(spans) < 3 or len(time) != len(spans) * len(what) or kind in df.columns \
            or len(df) * len(spans) > most:
        return df
    figures = {c: pd.to_numeric(df[c], errors="coerce") if not pd.api.types.is_bool_dtype(df[c]) else None
               for c in time}
    if any(x is None or x.notna().sum() < 0.9 * df[c].notna().sum() for c, x in figures.items()):
        return df
    held = pd.DataFrame(figures)
    if kind == "Quarter" and all(len(s) <= 3 for s in spans) and held.stack().nunique() <= 10:
        return df                                    # the answers to questions Q1 to Q4
    rest = [c for c in df.columns if c not in time]
    from app.engines.domains.base import is_id_column
    numbers = [c for c in rest if pd.api.types.is_numeric_dtype(df[c]) and not is_id_column(c, df[c])]
    whole = held.sum(axis=1, min_count=1)
    adds = [c for c in numbers if len(what) == 1 and np.allclose(
        df[c].fillna(0), whole.fillna(0), rtol=0.002, atol=1)]
    drop = [c for c in numbers if c in adds or named(
        c, "total", "sum", "average", "mean", "growth", "change", "max", "min", "ytd", "cagr")]
    if len(drop) < len(numbers):
        return df                                    # a figure of the whole row, repeated in every month
    labels = [c for c in rest if c not in numbers]
    if df[labels].duplicated().mean() > 0.02 if labels else len(df) > 1:
        return df
    # Months still to come stand there empty, or with a nought.
    done = [s for s in spans if (held[[c for c, p in time.items() if p[1] == s]].fillna(0) != 0).any(axis=None)]
    if not done:
        return df
    ahead = spans[spans.index(done[-1]) + 1:]
    spans = spans[:spans.index(done[-1]) + 1]
    unit = kind.lower()
    said = "The {} columns '{}' to '{}' are {}s".format(len(time), list(time)[0], list(time)[-1], unit)
    line = next((c for c in labels if different_figures(df.loc[held.notna().any(axis=1), c])), None)
    if line is not None and len(what) == 1:
        body = held[held.notna().any(axis=1)]
        out = body.T
        out.columns = [written(v) for v in df.loc[body.index, line]]
        out = out.loc[[c for c, p in time.items() if p[1] in spans]].reset_index(drop=True)
        out.insert(0, kind, spans)
        some = ", ".join("'{}'".format(c) for c in out.columns[1:4]) + (", …" if out.shape[1] > 4 else "")
        notes.append("{} and the rows different figures ({}): the table was turned, with one row for "
                     "each {} and one column for each figure.".format(said, some, unit))
    else:
        proven = bool(adds) or bool(totals and totals.adds & set(time))
        value = {w: w or measure_named(texts) or (SUMMED if proven else _FIGURE) for w in what}
        parts = []
        for s in spans:
            part = df[labels].copy()
            part[kind] = s
            for w in what:
                part[value[w]] = held[next(c for c, p in time.items() if p[1] == s and p[2] == w)]
            parts.append(part)
        out = pd.concat(parts, ignore_index=True).dropna(subset=list(value.values()), how="all")
        out = out.reset_index(drop=True)
        each = ", ".join("'{}'".format(c) for c in labels[:3]) + " and " + unit if labels else unit
        notes.append("{}: they were read as rows, one for each {}, with the {} in {}.".format(
            said, each, "figures" if len(what) > 1 else "figure",
            ", ".join("'{}'".format(v) for v in dict.fromkeys(value.values()))))
    for c in drop:
        off = df[c].notna() & ~np.isclose(df[c].fillna(0), whole.fillna(0), rtol=0.002, atol=1)
        notes.append("'{}' is left out: {}.".format(
            c, "it is the sum of the {}s".format(unit) if c in adds else
            "it does not match the sum of the {}s in {:,} of {}".format(
                unit, int(off.sum()), count(len(df), "row")) if named(c, "total", "sum") else
            "it belongs to a whole row, not to one {}".format(unit)))
    if ahead:
        notes.append("{} no figures yet and {} left out.".format(
            "'{}' has".format(ahead[0]) if len(ahead) == 1 else
            "'{}' to '{}' have".format(ahead[0], ahead[-1]), "is" if len(ahead) == 1 else "are"))
    return out
