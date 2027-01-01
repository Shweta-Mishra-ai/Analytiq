"""
services/stat_guards.py — statistical honesty helpers.

Used by insight/correlation code so the app never reports a relationship
that doesn't survive basic scrutiny:
  - minimum sample size,
  - p-values with Benjamini-Hochberg correction across the whole family
    of tests (many column pairs tested → many false positives otherwise),
  - effect-size floors,
  - a confidence label the UI/reports can show next to every claim.
"""
from __future__ import annotations
import logging

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

MIN_N = 30            # below this, report nothing
EFFECT_FLOOR = 0.30   # |r| below this is noise for business narratives
FDR_Q = 0.05          # accepted false-discovery rate
# A difference below either of these is not worth a reader's time, however
# certain it is: how one-sided a comparison is (Cramér's V, or by rank; both
# from 0 to 1), and the gap between two averages in per cent.
MIN_STRENGTH = 0.1
SMALL_GAP_PCT = 5


def p_eq(p) -> str:
    """A p-value as a report prints it after the letter p: "=0.012",
    "=0.40" or "<0.001". "p=0.000", "p=<0.001" and "p=1.2e-05" all appeared
    in reports; none is a way to write a p-value (APA 7th ed., 6.36)."""
    try:
        p = float(p)
    except (TypeError, ValueError):
        return "=n/a"
    if p != p:
        return "=n/a"
    if p < 0.001:
        return "<0.001"
    if p < 0.01:
        return "={:.3f}".format(p)
    return "={:.2f}".format(p)


def bh_adjust(pvals: List[float]) -> List[float]:
    """Benjamini-Hochberg adjusted p-values (q-values)."""
    m = len(pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvals[i])
    adjusted = [0.0] * m
    prev = 1.0
    for rank_from_end, idx in enumerate(reversed(order)):
        rank = m - rank_from_end
        q = min(prev, pvals[idx] * m / rank)
        adjusted[idx] = q
        prev = q
    return adjusted


def confidence_label(n: int, q: float, effect: float) -> str:
    """high / medium / low confidence for a correlation-style finding."""
    e = abs(effect)
    if n >= 100 and q < 0.01 and e >= 0.5:
        return "high"
    if n >= MIN_N and q < FDR_Q and e >= EFFECT_FLOOR:
        return "medium"
    return "low"


def cramers_v(chi2: float, n: int, n_rows: int, n_cols: int) -> float:
    """Cramér's V — effect size for a contingency table.

    A chi-square p-value only says "not independent"; on a large table it
    goes significant for a difference too small to act on. V rescales the
    statistic to 0–1 so a finding can be judged on strength, not just on
    whether it cleared 0.05.
    """
    k = min(n_rows, n_cols)
    if n <= 0 or k <= 1:
        return 0.0
    try:
        return float((chi2 / (n * (k - 1))) ** 0.5)
    except (ValueError, ZeroDivisionError):
        logger.debug("cramers_v failed for chi2=%r n=%r", chi2, n, exc_info=True)
        return 0.0


def chi2_validity(expected) -> tuple:
    """Is a chi-square result trustworthy for this table?

    Returns (is_valid, reason). Pearson's chi-square relies on a normal
    approximation that degrades when expected cell counts are small; the
    standard rule is that no expected count may fall below 1 and at most
    20% may fall below 5. Below that, the p-value is not interpretable and
    Fisher's exact test is the correct choice.

    This was previously unchecked — every chi2_contingency call in the app
    took the p-value at face value, so a sparse crosstab could produce a
    confident "significant driver" that would not survive review.
    """
    try:
        import numpy as _np
        exp = _np.asarray(expected, dtype=float)
        if exp.size == 0:
            return False, "empty contingency table"
        n_below_5 = int((exp < 5).sum())
        pct_below_5 = n_below_5 / exp.size * 100
        if float(exp.min()) < 1:
            return False, ("an expected cell count is below 1 — chi-square is "
                           "not valid for this table")
        if pct_below_5 > 20:
            return False, (f"{pct_below_5:.0f}% of expected cell counts are "
                           "below 5 (limit 20%) — chi-square is unreliable here")
        return True, ""
    except Exception:
        logger.warning("chi2 validity check failed", exc_info=True)
        return False, "could not verify chi-square assumptions"


def chi2_association(ct) -> Optional[dict]:
    """Chi-square test of independence with its assumptions actually checked.

    Returns None when the table cannot support the test, so callers skip
    the finding instead of reporting an uninterpretable p-value. On success
    returns chi2, p, dof, n, Cramér's V and an effect label.
    """
    try:
        from scipy import stats as _st
        chi2, p, dof, expected = _st.chi2_contingency(ct)
    except Exception:
        logger.debug("chi2_contingency failed", exc_info=True)
        return None

    valid, reason = chi2_validity(expected)
    if not valid:
        logger.debug("chi-square skipped: %s", reason)
        return None

    n = int(getattr(ct, "values", ct).sum())
    v = cramers_v(float(chi2), n, *getattr(ct, "shape", (2, 2)))
    label = ("negligible" if v < 0.1 else "small" if v < 0.3
             else "moderate" if v < 0.5 else "strong")
    return {"chi2": float(chi2), "p": float(p), "dof": int(dof), "n": n,
            "cramers_v": round(v, 4), "effect_label": label}


def significant_findings(tested: List[Tuple[float, Optional[dict]]],
                         level: float = FDR_Q) -> List[dict]:
    """The findings that hold up against every test that was made to find
    them, each with its adjusted p-value ("q_value"). `level`: HEADLINE_P
    where the first of them is told by itself.

    `tested` has (p, finding) for each test, and None for the finding where
    the difference is too small to report: that test was made all the same.
    The scans for drivers adjusted only the columns that had already passed
    p < 0.05, which adjusts next to nothing: more than half of all tables of
    random numbers were given a "root cause", and as many staff files an
    "attrition driver"."""
    return [{**finding, "q_value": round(float(q), 6)}
            for (_, finding), q in zip(tested, bh_adjust([p for p, _ in tested]))
            if finding is not None and q < level]


def gap_pct(a: float, b: float) -> Optional[float]:
    """How far `a` is from `b`, in per cent of `b`. None where a percentage
    would mislead: from zero, or from a loss to a profit."""
    if a == b:
        return 0.0
    return abs(a - b) / abs(b) * 100 if a * b > 0 else None


@dataclass
class Trend:
    """How a measure's average moves over the periods of a file."""
    unit: str                # "month", "week" or "day"
    periods: int             # how many of them hold records
    ends: int                # how many of them "first" and "last" cover
    first: float             # the average record in the first and last ones
    last: float
    pct: Optional[float]     # None where a percentage would mean nothing
    p: float
    r2: float
    moved: bool              # more than chance, and far enough to matter


# One comparison that becomes a card, or a headline, of its own. At the usual
# 0.05, 60 staff files of random numbers got five critical findings ("Of the
# least satisfied employees 19% left, against 14% of the rest"): each file is
# asked several such questions. Between the two a difference "could still be
# chance", and the text says that.
HEADLINE_P = 0.01

MIN_PERIODS = 10          # fewer points than this do not show a direction
TREND_P = HEADLINE_P
MIN_MOVE_PCT = 10         # a smaller change is "steady", however certain
MIN_MOVE_SD = 0.5         # the same floor where a percentage means nothing


def fit_trend(dates, values) -> Optional[Trend]:
    """Is the average of `values` moving over time? None when the dates cover
    too few periods to tell.

    The line goes through the averages of the months (of the weeks or days in
    a shorter file), not through the single records. Those vary so much that a
    line through them explains next to nothing: amounts that rose by 70% were
    reported as "no trend beyond ordinary variation (R²=0.07, p<0.001)". It
    also keeps thousands of records of the same few months from making a small
    wobble between months look certain.

    The line only decides whether there is a direction. How far it went is
    told by the first and the last quarter of the periods: a line through a
    sudden jump of 70% ends 120% above where it began."""
    import pandas as pd
    from scipy import stats as scipy_stats
    v = pd.to_numeric(pd.Series(values), errors="coerce").astype("float64")
    d = pd.Series(dates)
    known = v.notna() & np.isfinite(v) & d.notna()
    v, d = v[known], d[known]
    if getattr(d.dt, "tz", None) is not None:
        d = d.dt.tz_localize(None)
    # Twelve monthly totals are twelve points, not a sample of twelve.
    if len(v) < (MIN_PERIODS if d.dt.to_period("M").is_unique else MIN_N):
        return None
    for unit, freq in (("month", "M"), ("week", "W"), ("day", "D")):
        g = v.groupby(d.dt.to_period(freq)).agg(["mean", "size", "sum"])
        if len(g) >= MIN_PERIODS:
            break
    else:
        return None
    x = np.asarray([p.ordinal for p in g.index], dtype=float)
    y = g["mean"].to_numpy()
    # A month cut off after two days counts for as little as it holds.
    w = np.minimum(g["size"].to_numpy(dtype=float), float(g["size"].median()))
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    sxx = float((w * (x - mx) ** 2).sum())
    syy = float((w * (y - my) ** 2).sum())
    slope = float((w * (x - mx) * (y - my)).sum()) / sxx
    left = max(syy - slope ** 2 * sxx, 0.0)
    if syy <= 1e-12 * max(my * my, 1e-12) * float(w.sum()):
        p, r2 = 1.0, 0.0                     # the same average in every period
    else:
        r2 = 1 - left / syy
        se = (left / (len(g) - 2) / sxx) ** 0.5
        p = 0.0 if se == 0 else float(2 * scipy_stats.t.sf(abs(slope) / se, len(g) - 2))
    ends = max(3, len(g) // 4)
    first = float(g["sum"].iloc[:ends].sum() / g["size"].iloc[:ends].sum())
    last = float(g["sum"].iloc[-ends:].sum() / g["size"].iloc[-ends:].sum())
    pct = (last - first) / first * 100 if first > 0 and (v >= 0).all() else None
    far = abs(pct) >= MIN_MOVE_PCT if pct is not None \
        else abs(last - first) >= MIN_MOVE_SD * float(v.std())
    return Trend(unit, len(g), ends, first, last, pct, p, float(r2),
                 bool(p < TREND_P and far and (last > first) == (slope > 0)))


@dataclass
class Move:
    """How far a line of evenly spaced points went from end to end."""
    first: float             # the average of the first `ends` points
    last: float
    ends: int
    pct: Optional[float]     # None where a percentage would mean nothing
    p: float = 0.0
    r2: float = 1.0


def series_move(values) -> Optional[Move]:
    """Where the points of a line went, or None when they show no direction
    beyond chance. The first point and the last of a line that only wobbles
    always differ: "went from 15,814 in Jan 2023 to 13,979 in Nov 2024 (-12%)"
    was the title over sales without any trend."""
    from scipy import stats as scipy_stats
    y = np.asarray(values, dtype=float)
    if len(y) < 4 or not np.isfinite(y).all() or np.ptp(y) == 0:
        return None
    fit = scipy_stats.linregress(np.arange(len(y)), y)
    ends = max(1, len(y) // 4)
    first, last = float(y[:ends].mean()), float(y[-ends:].mean())
    pct = gap_pct(last, first)
    far = pct >= MIN_MOVE_PCT if pct is not None \
        else abs(last - first) >= MIN_MOVE_SD * float(y.std())
    if not (fit.pvalue < TREND_P and far and (last > first) == (fit.slope > 0)):
        return None
    return Move(first, last, ends, pct, float(fit.pvalue), float(fit.rvalue ** 2))


def value_gap(here: np.ndarray, rest: np.ndarray) -> Optional[Tuple[float, Optional[dict]]]:
    """A measure on some records against the others: (p, gap), by the
    Mann-Whitney test. None with fewer than five values on either side.

    gap is {"here", "rest", "pct", "strength"}: the two averages, how far
    apart they are (gap_pct), and the difference on the scale of Cramér's V,
    so that a measure and a category can be ranked against each other. It is
    None where the difference is too small to report, or where a few extreme
    values pull the averages one way while most values lie the other."""
    here, rest = here[~np.isnan(here)], rest[~np.isnan(rest)]
    n_here, n_rest = len(here), len(rest)
    if n_here < 5 or n_rest < 5:
        return None
    from scipy import stats as _st
    u, p = _st.mannwhitneyu(here, rest, alternative="two-sided")
    p = float(p) if p == p else 1.0
    # How much more often a value from here is the larger of a pair drawn
    # from both sides: from -1 (never) through 0 to 1 (always).
    lean = 2 * float(u) / (n_here * n_rest) - 1
    a, b = float(here.mean()), float(rest.mean())
    pct = gap_pct(a, b)
    if (abs(lean) < MIN_STRENGTH or (pct is not None and pct <= SMALL_GAP_PCT)
            or np.sign(lean) != np.sign(a - b)):
        return p, None
    share = n_here / (n_here + n_rest)
    return p, {"here": a, "rest": b, "pct": pct,
               "strength": round(abs(lean) * (3 * share * (1 - share)) ** 0.5, 4)}


def same_ratio(y, x, by, scatter: Optional[float] = None) -> Optional[float]:
    """p of all groups having one ratio of totals, sum(y) / sum(x): conversions
    for each click, or revenue for each unit spent. None when the file cannot
    say.

    Judged by how far each row lies from the ratio of all rows, scaled to the
    row's size (Welch's analysis of variance; the plain one under five rows a
    group, where it is the one that keeps to its p). Ten campaigns drawn from
    one mix were "different" in 198 of 200 files when every click counted as
    independent, and in up to 99 of 100 when the rows' own ratios were ranked
    and budgets differed: the ratio of a small row varies more.

    `scatter`: how much a group's y varies by chance, as a multiple of what is
    expected of it (1 for a count of independent things). It is all there is
    to go by where groups have one row each; without it they are not judged.
    """
    import pandas as pd
    from scipy import stats as _st
    d = pd.DataFrame({"y": pd.to_numeric(y, errors="coerce"),
                      "x": pd.to_numeric(x, errors="coerce"), "g": by})
    d = d[np.isfinite(d["y"]) & np.isfinite(d["x"]) & (d["x"] > 0) & d["g"].notna()]
    rows = d.groupby("g", observed=True).size()
    several = rows.index[rows >= 2]
    if len(rows) < 2 or d["y"].sum() <= 0:
        return None
    if len(several) >= 2 and 2 * len(several) >= len(rows):
        d = d[d["g"].isin(several)]
        away = (d["y"] - d["x"] * d["y"].sum() / d["x"].sum()) / np.sqrt(d["x"])
        parts = [v.to_numpy() for _, v in away.groupby(d["g"], observed=True)]
        even = min(len(v) for v in parts) < 5 or any(np.ptp(v) == 0 for v in parts)
        with np.errstate(divide="ignore", invalid="ignore"):
            p = float(_st.f_oneway(*parts, equal_var=even).pvalue)
        # Rows that all sit on their group's ratio: equal, or plainly not.
        return p if p == p else float(np.ptp([v.mean() for v in parts]) < 1e-9)
    if scatter:
        t = d.groupby("g", observed=True)[["y", "x"]].sum()
        share, got = (t["x"] / t["x"].sum()).to_numpy(), t["y"].to_numpy() / scatter
        due = share * got.sum()
        far = ((got - due) ** 2 / due).sum()
        if due.min() >= 5:
            return float(_st.chi2.sf(far, len(t) - 1))
        # Too few for that formula: dealt out at random, how often are they as
        # uneven as this?
        n = max(1, round(got.sum()))
        dealt = np.random.default_rng(0).multinomial(n, share / share.sum(), 2000)
        by_luck = ((dealt - n * share) ** 2 / (n * share)).sum(axis=1)
        return float((1 + (by_luck >= far - 1e-9).sum()) / 2001)
    return None


def filter_correlations(results: List[dict]) -> List[dict]:
    """Apply the full honesty pipeline to correlation dicts that carry
    'r', 'p' and 'n'. Returns only findings that survive, each annotated
    with 'q' (adjusted p) and 'confidence'."""
    tested = [r for r in results if r.get("n", 0) >= MIN_N]
    if not tested:
        return []
    qvals = bh_adjust([r["p"] for r in tested])
    out = []
    for r, q in zip(tested, qvals):
        if q < FDR_Q and abs(r["r"]) >= EFFECT_FLOOR:
            r = dict(r)
            r["q"] = round(float(q), 5)
            r["confidence"] = confidence_label(r["n"], q, r["r"])
            out.append(r)
    return out
