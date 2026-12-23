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

from typing import List, Optional

import numpy as np
from scipy.stats import false_discovery_control

logger = logging.getLogger(__name__)

MIN_N = 30            # below this, report nothing
EFFECT_FLOOR = 0.30   # |r| below this is noise for business narratives
FDR_Q = 0.05          # accepted false-discovery rate


def bh_adjust(pvals: List[float]) -> List[float]:
    """Benjamini-Hochberg adjusted p-values (q-values).

    scipy does the arithmetic — this used to be fifteen hand-rolled
    lines, and they agreed with scipy to float epsilon on every random
    family tested, so there was nothing to keep but the bug below.

    A p-value that is not a number is treated as 1.0: no evidence. That
    case is not hypothetical. A constant column — one budget repeated
    down every row — makes both Pearson and Spearman return NaN, and the
    hand-rolled version sorted the NaN into the middle of the family and
    produced q-values for it and for its neighbours that were simply
    wrong. A finding with no evidence must never clear the gate.
    """
    m = len(pvals)
    if m == 0:
        return []

    clean = np.array([
        p if isinstance(p, (int, float)) and np.isfinite(p) and 0.0 <= p <= 1.0
        else 1.0
        for p in (float(x) if x is not None else 1.0 for x in pvals)
    ], dtype=float)

    return [float(q) for q in false_discovery_control(clean, method="bh")]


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


def apply_fdr(findings: List[dict], p_key: str = "p",
              q_key: str = "q") -> List[dict]:
    """Annotate a family of tests with Benjamini-Hochberg q-values.

    Scanning every column for "drivers" runs dozens of tests at α=0.05; on
    20 independent columns roughly one false positive is expected by pure
    chance. Reporting that as a driver is how an analysis loses a review.
    Callers should filter on the q-value, not the raw p.
    """
    if not findings:
        return []
    qs = bh_adjust([float(f.get(p_key, 1.0)) for f in findings])
    out = []
    for f, q in zip(findings, qs):
        f = dict(f)
        f[q_key] = round(float(q), 6)
        out.append(f)
    return out


# ── Restatements of the target ────────────────────────────
# A column computed from another one — the same figure in thousands, an
# exact copy under a second name, a log or a rank of it — correlates with
# its source almost perfectly. Every driver, cause and scenario engine in
# the app ranks candidates by strength of association, so a restatement
# wins every time and the app announces a tautology as its headline:
#
#     "Top driver: 'revenue_k' — the low group averages 0.14 against 0.62
#      for the high group on Revenue K. Bring to high-performer level."
#
# Low revenue is not caused by low revenue. Naming is no way to catch this
# ('units_sold' vs 'qty_shipped' share no words), so the test is on the
# numbers: a near-perfect linear OR rank relationship means one column is
# computed from the other, not that it explains it.
#
# The threshold is deliberately extreme. Genuine business drivers do not
# reach |r| = 0.999 — at that point the two columns are the same
# measurement — so the guard suppresses restatements without ever
# suppressing a real finding.
RESTATEMENT_R = 0.999
RESTATEMENT_MIN_N = 20

# Restatement is a structural property of two columns, not a statistical
# estimate that needs every row: if one is the other rescaled, a slice
# shows it just as plainly. Spearman ranks its input, so checking every
# pair of 40 columns at 50,000 rows took a full BI run from 0.5s to 16s.
# An evenly-spaced stride keeps the full range of the data (a head slice
# would not, on a file sorted by one of the columns) and puts the check
# back under a tenth of a second.
RESTATEMENT_SAMPLE = 5_000


def is_restatement(a, b) -> bool:
    """True when two numeric series are the same measurement rewritten.

    Catches unit changes and copies (near-perfect Pearson) and monotone
    transforms such as a log or a rank (near-perfect Spearman). Returns
    False whenever it cannot tell — too few paired values, no variation,
    a failed computation — so an unclear case is reported, not hidden.
    """
    import pandas as pd

    try:
        paired = pd.concat([pd.Series(a).reset_index(drop=True),
                            pd.Series(b).reset_index(drop=True)],
                           axis=1).dropna()
        if len(paired) < RESTATEMENT_MIN_N:
            return False
        if len(paired) > RESTATEMENT_SAMPLE:
            paired = paired.iloc[::(len(paired) // RESTATEMENT_SAMPLE)]
        x, y = paired.iloc[:, 0], paired.iloc[:, 1]
        if x.nunique() < 2 or y.nunique() < 2:
            return False
        for method in ("pearson", "spearman"):
            r = x.corr(y, method=method)
            if r is not None and abs(float(r)) >= RESTATEMENT_R:
                return True
    except Exception:
        logger.debug("is_restatement: suppressed exception", exc_info=True)
    return False


# ── Groupings of the measure being grouped ────────────────
# Words that turn a measure into a grouping of itself. "AgeGroup" is Age;
# "SalaryBand" is Salary. They carry no meaning of their own, so they are
# dropped before the two names are compared.
BINNING_WORDS = {
    "group", "groups", "band", "bands", "bracket", "brackets", "bucket",
    "buckets", "range", "ranges", "tier", "tiers", "slab", "slabs",
    "category", "categories", "class", "classes", "segment", "segments",
    "level", "levels", "bin", "bins", "quartile", "quintile", "decile",
}


def name_words(name: str) -> set:
    """The words in a column name, split on case and punctuation."""
    import re as _re
    spaced = _re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", str(name)).lower()
    return {w for w in _re.split(r"[^a-z0-9]+", spaced) if w}


# How close consecutive bands must sit to read as a binning rather than
# two separate populations. Bins tile a range, so the gap between them is
# rounding; anything wider is a hole, and a hole is a finding.
BIN_ADJACENCY = 0.02


def is_binned_from(df, cat: str, num: str) -> bool:
    """True when the categories are simply ranges of the numeric column.

    Names do not always give it away: `SalarySlab` is `MonthlyIncome` in
    bands, and no comparison of the two names can know that. The data
    says so plainly — every record in one band holds a value below every
    record in the next, with no overlap.

    Reporting that one band earns more than another is reporting the
    definition of the bands.
    """
    try:
        pair = df[[cat, num]].dropna()
        if len(pair) < 30:
            return False
        bounds = pair.groupby(cat, observed=True)[num].agg(["min", "max"])
        if len(bounds) < 2:
            return False
        bounds = bounds.sort_values("min")
        lows, highs = bounds["min"].tolist(), bounds["max"].tolist()
        # Non-overlapping is necessary and nowhere near sufficient. Two
        # branches whose readings average 60 and 120 do not overlap
        # either, and that is the most valuable finding in the file — an
        # earlier version of this check suppressed exactly that.
        #
        # What separates a binning is that the bands *tile* the range:
        # every value falls in some band, so consecutive bands touch.
        # Two genuinely different populations leave a hole between them.
        # Measured: a real two-group effect left a gap of 17% of the
        # range; a four-band cut of income left 0.5%.
        if any(lows[i + 1] < highs[i] for i in range(len(lows) - 1)):
            return False
        span = highs[-1] - lows[0]
        if span <= 0:
            return False
        widest_gap = max((lows[i + 1] - highs[i]
                          for i in range(len(lows) - 1)), default=0)
        return widest_gap / span <= BIN_ADJACENCY
    except Exception:
        logger.debug("bin check failed for %s x %s", cat, num, exc_info=True)
        return False


# ── Columns the grouping simply sets ──────────────────────
# A rate card, a budget line, a standard fee: the value is assigned per
# category rather than measured within it, so it has no spread inside a
# group at all. Comparing the two reports the file's own construction.

# How little variation inside a group counts as "none". Not zero: a
# budget carried at 52,000 for eleven months and 51,998 for one is still
# a set figure, and floating-point division leaves dust behind.
DETERMINED_CV = 0.02

# Below this many groups the check has too little to go on -- a two-value
# category with tight groups is often a real and important effect.
DETERMINED_MIN_GROUPS = 3


def is_determined_by(df, cat: str, num: str) -> bool:
    """True when the category *sets* the numeric column rather than
    influencing it.

    `budget` is assigned per `account`, so every Payroll row carries the
    same figure. A significance test on that returns p<0.001 and an 8.7x
    spread, and the report led with "CRITICAL: Payroll and Travel differ
    on Budget" -- which says only that the payroll budget is larger than
    the travel budget, marked as the most urgent finding in the file.

    The signature is no spread *within* any group while the groups differ
    from each other. A real driver leaves variation behind: employees in
    the same department earn different salaries.
    """
    try:
        pair = df[[cat, num]].dropna()
        if len(pair) < 30:
            return False
        grouped = pair.groupby(cat, observed=True)[num]
        sizes = grouped.size()
        usable = sizes[sizes >= 5]
        if len(usable) < DETERMINED_MIN_GROUPS:
            return False
        stats = grouped.agg(["mean", "std"]).loc[usable.index]
        overall = float(pair[num].std())
        if not overall or overall <= 0:
            return False
        # Every group has to be flat, not just the average of them: one
        # constant band among five real ones is a fact about that band.
        for mean, sd in zip(stats["mean"], stats["std"]):
            scale = abs(float(mean)) if abs(float(mean)) > 1e-9 else overall
            if float(sd or 0.0) / scale > DETERMINED_CV:
                return False
        # And the groups must actually differ, or this is a constant
        # column and a different problem entirely.
        return float(stats["mean"].std() or 0.0) > 0


    except Exception:
        logger.debug("determination check failed for %s x %s",
                     cat, num, exc_info=True)
        return False


# ── Columns built out of the target ───────────────────────
# The restatement check above catches a column that IS the target
# rewritten. This catches the next case out: a column COMPOSED from it.
# revenue = quantity x unit_price correlates with quantity at r≈0.83 —
# a real association, nowhere near the restatement threshold — and the
# root-cause engine duly reported "what separates the low quantity group
# from the high one most is revenue", then recommended raising revenue
# to fix quantity. Revenue is downstream of quantity; that is the arrow
# pointing backwards.
COMPOSITION_R = 0.999
# How much of a value's own spread, in ratios, may be left once the product
# is taken out of it.
PRODUCT_LEFT_OVER = 0.2
# Composition is structural, like restatement, so it needs a slice of
# the rows rather than all of them — and it is O(columns) per candidate
# on top of the O(candidates) loop that calls it, so on a 50,000-row,
# 40-column frame the unsampled version took a BI run to 11s. Same
# stride, same reason.
COMPOSITION_SAMPLE = 4_000
COMPOSITION_MAX_OTHERS = 12


def _product_but_for_a_rate(whole, product) -> bool:
    """Whether `whole` is `product` times a factor that hardly moves.

    Order values net of a discount follow quantity x price at r = 0.98,
    short of COMPOSITION_R, and "what separates small orders from large
    ones is Revenue" was printed as a finding. Ratios are what tell it
    from a relationship: here the one left over varies by a few percent
    while the values themselves run over a factor of ten or more.
    """
    import numpy as np

    kept = (whole > 0) & (product > 0)
    if kept.mean() < 0.95 or kept.sum() < 30:
        return False
    left = np.log(whole[kept]) - np.log(product[kept])
    own = float(np.log(whole[kept]).std())
    return own > 0 and float(left.std()) <= PRODUCT_LEFT_OVER * own


# How exact an identity between columns has to be, as the share of a
# column's spread that the others leave over. Rounding to the cent leaves
# some.
IDENTITY_LEFT_OVER = 1e-3


def holds_by_arithmetic(df, a: str, b: str, r: float = 1.0) -> bool:
    """Whether two columns go together because one is worked out from the
    other: revenue and units, revenue and net profit.

    `is_composed_of` knows a product and a sum of two. A profit is what is
    left of a revenue after three or four costs, so the last test is for
    any exact identity: one column rebuilt from the others, with the
    second in it and pulling the way the two were seen to move. Costs and
    profit are both parts of a revenue, and that they grow together is
    news about the business and not about the sum.
    """
    if is_composed_of(df, a, b) or is_composed_of(df, b, a):
        return True
    try:
        numeric = df.select_dtypes(include="number")
        if a not in numeric.columns or b not in numeric.columns:
            return False
        varied = [c for c in numeric.columns if numeric[c].nunique() > 1]
        others = [c for c in varied if c not in (a, b)]
        rows = numeric[[a, b] + others[:COMPOSITION_MAX_OTHERS]].dropna()
        if len(rows) > COMPOSITION_SAMPLE:
            rows = rows.iloc[::(len(rows) // COMPOSITION_SAMPLE)]
        # With few rows to a column anything can be rebuilt from anything.
        if len(rows) < 10 * rows.shape[1]:
            return False
        spread = rows.std()
        if (spread <= 0).any():
            return False
        z = ((rows - rows.mean()) / spread).to_numpy(dtype=float)
        weight, *_ = np.linalg.lstsq(z[:, 1:], z[:, 0], rcond=None)
        left = float(np.std(z[:, 0] - z[:, 1:] @ weight))
        return (left <= IDENTITY_LEFT_OVER
                and abs(float(weight[0])) > 0.05
                and float(weight[0]) * r > 0)
    except Exception:
        logger.debug("no identity test for %s and %s", a, b, exc_info=True)
        return False


def is_composed_of(df, candidate: str, target: str) -> bool:
    """True when `candidate` is the target combined with another column.

    Tests the two ways a business metric is normally built — a product
    (revenue = units x price) and a sum (total = base + tax) — against
    every other numeric column. A near miss is a real relationship and
    belongs in the report, except one: a product that is only a discount
    or a tax away from exact is still that product.
    """
    import pandas as pd

    try:
        numeric = df.select_dtypes(include="number")
        if candidate not in numeric.columns or target not in numeric.columns:
            return False
        if len(numeric) > COMPOSITION_SAMPLE:
            numeric = numeric.iloc[::(len(numeric) // COMPOSITION_SAMPLE)]
        c, t = numeric[candidate], numeric[target]
        if c.nunique() < 2 or t.nunique() < 2:
            return False

        others = [col for col in numeric.columns
                  if col not in (candidate, target)][:COMPOSITION_MAX_OTHERS]
        for other in others:
            x = numeric[other]
            if x.nunique() < 2:
                continue
            if _product_but_for_a_rate(c, t * x):
                logger.info("'%s' is '%s' times '%s', give or take a rate",
                            candidate, target, other)
                return True
            for combined in (t * x, t + x):
                try:
                    r = c.corr(combined)
                except Exception:
                    logger.debug("composition corr failed for %s vs %s+%s",
                                 candidate, target, other, exc_info=True)
                    continue
                if r is not None and abs(float(r)) >= COMPOSITION_R:
                    logger.info("'%s' is '%s' combined with '%s'",
                                candidate, target, other)
                    return True
    except Exception:
        logger.debug("is_composed_of: suppressed exception", exc_info=True)
    return False
