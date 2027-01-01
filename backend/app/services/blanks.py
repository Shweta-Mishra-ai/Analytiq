"""
services/blanks.py — which empty cells are missing.

Each line of a bank statement has an amount under "Debit" or under "Credit".
The other cell is empty because there is nothing to write there. It was
counted as missing: a flawless statement was "not ready to analyse, 'Deposit'
is 70% missing", and auto-clean deleted every deposit as "too sparse".
"""
from __future__ import annotations

import logging
from typing import FrozenSet

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def either_or(df: pd.DataFrame) -> FrozenSet:
    """The columns of figures of which each row fills one and only one: debit
    and credit, paid in and paid out. An empty cell there says "none"."""
    n = len(df)
    some = {}
    for c in df.columns[:300]:
        if df.columns.is_unique and pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c]):
            held = df[c].notna().to_numpy()
            if 0.01 * n <= held.sum() <= 0.99 * n:
                some[c] = held
    if n < 10 or len(some) < 2:
        return frozenset()
    names, held = list(some), np.column_stack(list(some.values())).astype(np.float32)
    both, each = held.T @ held, held.sum(axis=0)
    # A line of a statement without an amount, such as "Opening balance", and
    # one that has two are allowed in every hundred.
    pair = (both <= 0.01 * n) & (np.add.outer(each, each) - both >= 0.97 * n)
    return frozenset(names[i] for i in np.flatnonzero(pair.any(axis=1)))


def missing(df: pd.DataFrame) -> pd.DataFrame:
    """`df.isna()`, without the empty cells that say "none"."""
    out = df.isna()
    for c in either_or(df):
        out[c] = False
    return out


def missing_pct(df: pd.DataFrame) -> float:
    """The share of cells that are missing, in percent."""
    return float(missing(df).to_numpy().mean() * 100) if df.size else 0.0
