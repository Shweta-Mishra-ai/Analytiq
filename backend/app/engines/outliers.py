"""One rule for unusual values, used everywhere a report counts outliers.

Five places counted outliers their own way (1.5x IQR in the profiler, the
statistics table and the health score, 3x IQR in the cleaner), so one
report could give three different counts for the same column. Plain IQR
fences also mislabel two things that are not errors at all:

* the long right tail of an amount (order values, salaries): with a skew
  of 2, the 1.5x IQR fence flags around one record in twelve, every one of
  them a genuine large order;
* a common level of a discrete column: a 20% discount given on 577 orders
  sits above the fence of a column that is mostly 0 and 5%, but a value
  shared by hundreds of records is a level, not an outlier.

The fences here are Tukey's, with the fence on the long-tail side widened
for skew by the medcouple (Hubert & Vandervieren, 2008, "An adjusted
boxplot for skewed distributions"). The other side keeps the usual
Q1 - k*IQR or Q3 + k*IQR. The published adjusted boxplot also moves the
short side inwards; on a mixture (ordinary orders plus one month at twice
the level) that tightened the low fence onto the ordinary orders and
flagged 38 of them. Widening only, the rule flags a subset of what plain
Tukey fences flag, never more. A value shared by at least 1% of the
records (and at least 5 of them) is never flagged.
"""
from __future__ import annotations

import logging
from typing import Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Above this many values the medcouple is estimated on a fixed random
# subset; 3,000 values pin it to within about 0.02.
_MC_SAMPLE = 3000
# Hubert & Vandervieren validated the adjustment for -0.6 <= MC <= 0.6.
_MC_LIMIT = 0.6
MIN_VALUES = 10
# A value held by this share of the records (and at least _LEVEL_MIN of
# them) is a level of the column, not an outlier.
_LEVEL_SHARE = 0.01
_LEVEL_MIN = 5


def _numbers(values) -> np.ndarray:
    arr = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float)
    return arr[np.isfinite(arr)]


def _medcouple(v: np.ndarray) -> float:
    """The median, over every pair of a value above the median and one below
    it, of (above - below) / (above + below), each a distance to the median.

    Found by bisection on how many pairs exceed a threshold, which sorted
    distances give at once. Working out all the pairs, as statsmodels does,
    took a tenth of a second a column, most of the time a wide file took."""
    z = np.sort(v) - np.median(v)
    above, below = z[z >= 0], -z[z <= 0][::-1]
    pairs = len(above) * len(below)
    # Values equal to the median pair up as -1, 0 and 1 in equal shares.
    ties = int((above == 0).sum())
    above = above[ties:]

    def at_rank(rank: int) -> float:
        """The value that `rank` of the pairs reach or exceed."""
        lo, hi = -1.0, 1.0
        for _ in range(45):
            t = (lo + hi) / 2
            over = (int(np.searchsorted(below, above * ((1 - t) / (1 + t))).sum())
                    + ties * (ties - 1) // 2 + (ties if t < 0 else 0))
            lo, hi = (t, hi) if over >= rank else (lo, t)
        return hi
    middle = pairs // 2
    if pairs % 2:
        return at_rank(middle + 1)
    return (at_rank(middle) + at_rank(middle + 1)) / 2


def medcouple(v: np.ndarray) -> float:
    """The medcouple of `v`, a robust measure of skew between -1 and 1, kept
    within the range the fences were validated for."""
    if v.size > _MC_SAMPLE:
        v = np.random.default_rng(0).choice(v, _MC_SAMPLE, replace=False)
    return float(np.clip(_medcouple(v), -_MC_LIMIT, _MC_LIMIT))


def fences(values, k: float = 1.5) -> Optional[Tuple[float, float]]:
    """The bounds outside which a value counts as unusual, or None when
    the column cannot be tested (too few values, or no spread between its
    quartiles)."""
    v = _numbers(values)
    if v.size < MIN_VALUES:
        return None
    q1, q3 = np.percentile(v, [25, 75])
    iqr = q3 - q1
    if not iqr > 0:
        return None
    mc = medcouple(v)
    # exp(3|MC|) is the published widening of the long-tail fence; the
    # short side keeps Tukey's fence (see the module docstring).
    if mc >= 0:
        lo, hi = q1 - k * iqr, q3 + k * np.exp(3 * mc) * iqr
    else:
        lo, hi = q1 - k * np.exp(-3 * mc) * iqr, q3 + k * iqr
    return float(lo), float(hi)


def common_levels(values) -> set:
    """Values held by enough records to be a level of the column."""
    v = _numbers(values)
    if v.size == 0:
        return set()
    counts = pd.Series(v).value_counts()
    need = max(_LEVEL_MIN, _LEVEL_SHARE * v.size)
    return {float(x) for x in counts[counts >= need].index}


def mask(series: pd.Series, k: float = 1.5,
         bounds: Optional[Tuple[float, float]] = None) -> pd.Series:
    """True for each unusual value of `series` (blanks are never unusual)."""
    s = pd.to_numeric(series, errors="coerce")
    out = pd.Series(False, index=series.index)
    b = bounds if bounds is not None else fences(s, k)
    if b is None:
        return out
    lo, hi = b
    out = (s < lo) | (s > hi)
    if out.any():
        # A level is judged against all the records, not only the flagged.
        levels = common_levels(s)
        if levels:
            out &= ~s.isin(list(levels))
    return out.astype(bool)


def count(series: pd.Series, k: float = 1.5) -> int:
    return int(mask(series, k).sum())


def skew_label(skew: Optional[float]) -> str:
    """Bulmer's bands (1979): below 0.5 symmetric, 0.5 to 1 moderate,
    above 1 heavy. The one set of words every section uses."""
    if skew is None or not np.isfinite(skew):
        return "approximately symmetric"
    side = "right" if skew > 0 else "left"
    if abs(skew) < 0.5:
        return "approximately symmetric"
    if abs(skew) < 1:
        return "moderately {}-skewed".format(side)
    return "heavily {}-skewed".format(side)


HEAVY_SKEW = 1.0


def is_discrete(values, max_levels: int = 12) -> bool:
    """A scale or a set of levels (ratings, discount steps, quantities):
    its median can sit on one level and hide the rest, so the advice to
    report the median instead of the mean does not apply."""
    v = _numbers(values)
    return 0 < np.unique(v).size <= max_levels
