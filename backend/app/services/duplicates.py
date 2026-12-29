"""
services/duplicates.py — rows that repeat another row in every column.

An order exported twice is a fault in the file. Two people who gave the same
four answers are not, and deleting one of them deletes a person: auto-clean
removed 1,187 of the 2,000 answers to a four-question survey, and the report
called the file "not ready to analyse".

Nothing in the two rows tells the cases apart, but the rest of the table
does. Deal the values of one column out again at random. Copies stop agreeing,
except by luck; where so few different rows are possible that many are bound
to be alike, about as many are alike as before.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# At most this many columns are dealt out again, those with most different
# values first.
_MAX_TRIED = 30
# Below this share of the rows, copies move no figure enough to matter.
MINOR_SHARE = 0.01


@dataclass(frozen=True)
class Repeats:
    """Rows equal to an earlier row in every column: either copies of it, or
    records that are alike because few different rows are possible."""
    copies: int = 0
    alike: int = 0


def repeated_rows(df: pd.DataFrame) -> Repeats:
    if len(df) < 2 or not df.shape[1]:
        return Repeats()
    try:
        return _repeated_rows(df)
    except Exception:
        # A column of values that cannot be compared (lists in a cell).
        logger.warning("repeated rows could not be judged; counted as copies", exc_info=True)
        return Repeats(copies=int(df.astype(str).duplicated().sum()))


def _repeated_rows(df: pd.DataFrame) -> Repeats:
    from scipy.stats import binom, poisson
    rng = np.random.default_rng(0)
    # One random number for each value of each column; a row is their sum.
    parts, agree = [], []
    for i in range(df.shape[1]):
        codes, values = pd.factorize(df.iloc[:, i], use_na_sentinel=False)
        numbers = rng.integers(0, 2**64, size=max(len(values), 1), dtype=np.uint64)
        parts.append(numbers[codes])
        shares = np.bincount(codes) / len(codes)
        agree.append(float((shares ** 2).sum()))     # two random rows have the same value
    rows = np.sum(parts, axis=0, dtype=np.uint64)

    def repeats(sums) -> int:
        in_order = np.sort(sums)
        return int((in_order[1:] == in_order[:-1]).sum())
    found = repeats(rows)
    if not found:
        return Repeats()
    tried = [i for i in np.argsort(agree, kind="stable") if agree[i] <= .8][:_MAX_TRIED]
    for i in tried:
        p, others = agree[i], rows - parts[i]

        def dealt() -> int:
            return repeats(others + rng.permutation(parts[i]))
        first = dealt()
        if ((first / found - p) / (1 - p) < .5
                or binom.sf(first - 1, found, p) >= .01 / len(tried)):
            continue             # copies agree this often after a new deal too
        usual = float(np.mean([dealt() for _ in range(5)]))
        # Most of the repeats are there again after a new deal. Unless a new
        # deal gives far more: then rows were copied and this column edited.
        if (usual / found - p) / (1 - p) >= .5 and poisson.cdf(found, usual) >= .01:
            return Repeats(alike=found)
    return Repeats(copies=found)
