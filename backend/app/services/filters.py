"""
services/filters.py — Power BI-style cross-filtering.
A filter is {"column": str, "op": str, "value": any}.
Applied server-side before any chart/KPI computation, so every
dashboard tile reflects the same slicer state.
"""
from __future__ import annotations
import logging
import operator

from typing import Any, List

import pandas as pd

from app.services.dtypes import is_categorical_like

logger = logging.getLogger(__name__)

_COMPARE = {"eq": operator.eq, "gt": operator.gt, "lt": operator.lt,
            "gte": operator.ge, "lte": operator.le}


class FilterError(ValueError):
    """A filter that cannot be applied as written."""


def matches(s: pd.Series, op: str, val: Any) -> pd.Series:
    """Which values of a column meet a condition. Dates are compared as
    dates, a day without a time meaning all of that day; numbers as numbers,
    so that 5 finds 5.0; text as written or, when nothing is written so,
    whatever its capitals. A blank meets no condition but "ne"."""
    if op == "ne":
        return ~matches(s, "eq", val)
    if op == "in":
        out = pd.Series(False, index=s.index)
        for v in val if isinstance(val, list) else [val]:
            out |= matches(s, "eq", v)
        return out
    if op == "between":
        lo, hi = val
        return matches(s, "gte", lo) & matches(s, "lte", hi)
    if op == "contains":
        # Literal match: the value is what the user typed, not a regex.
        return s.notna() & s.astype(str).str.contains(str(val), case=False, na=False,
                                                      regex=False)
    if op not in _COMPARE:
        raise FilterError(f"Unknown filter operator '{op}'")
    if pd.api.types.is_datetime64_any_dtype(s):
        t = pd.to_datetime(val)
        if (t.tzinfo is None) != (s.dt.tz is None):
            t = t.tz_localize(s.dt.tz)
        whole_day = t == t.normalize() and ":" not in str(val)
        return _COMPARE[op](s.dt.normalize() if whole_day else s, t)
    if not is_categorical_like(s):
        return (s.notna() & _COMPARE[op](s, float(val))).astype(bool)
    if op != "eq":
        numbers = pd.to_numeric(s, errors="coerce")
        if not numbers.notna().any():
            raise FilterError(f"'{s.name}' holds text, so nothing in it is more or less than "
                              f"{val!r}.")
        return _COMPARE[op](numbers, float(val))
    text = s.astype(str)
    found = s.notna() & (text == str(val))
    if found.any():
        return found
    return s.notna() & (text.str.casefold() == str(val).casefold())


def apply_filters(df: pd.DataFrame, filters: List[dict] | None) -> pd.DataFrame:
    """Apply every filter, or raise FilterError naming the one that failed.

    A filter that could not be applied used to be skipped silently, so the
    dashboard showed unfiltered totals under a filter bar saying otherwise
    — a stale filter on a column cleaning had dropped, a non-numeric bound,
    or a "contains" value with a regex metacharacter like "(" all did it.
    """
    if not filters:
        return df
    out = df
    for f in filters:
        col = f.get("column")
        op = (f.get("op") or "eq").lower()
        val = f.get("value")
        if col not in out.columns:
            raise FilterError(
                f"The filter on '{col}' no longer applies — that column is not "
                f"in the dataset (cleaning may have removed it). Remove the filter.")
        try:
            out = out[matches(out[col], op, val)]
        except FilterError:
            raise
        except Exception as e:
            raise FilterError(
                f"The filter {op} {val!r} cannot be applied to '{col}': {e}") from e
    return out


def field_catalog(df: pd.DataFrame, max_unique: int = 50) -> list[dict]:
    """Column metadata for the dashboard builder / slicer dropdowns."""
    fields = []
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_datetime64_any_dtype(s):
            kind = "datetime"
        elif not is_categorical_like(s):
            kind = "numeric"
        else:
            kind = "categorical"
        entry: dict[str, Any] = {
            "name": str(col),
            "kind": kind,
            "missing_pct": round(float(s.isna().mean()) * 100, 1),
            "unique": int(s.nunique()),
        }
        if kind == "categorical" and s.nunique() <= max_unique:
            entry["values"] = [str(v) for v in s.dropna().unique().tolist()[:max_unique]]
        if kind == "numeric":
            clean = pd.to_numeric(s, errors="coerce").dropna()
            if len(clean):
                entry["min"] = float(clean.min())
                entry["max"] = float(clean.max())
        if kind == "datetime":
            clean = s.dropna()
            if len(clean):
                entry["min"] = str(clean.min())
                entry["max"] = str(clean.max())
        fields.append(entry)
    return fields
