"""
engines/statistics.py — the statistical decisions the rest of the app
makes, made once and made correctly.

Three mistakes were spread across the engines, each of them the kind that
looks rigorous and is not.

**A significance test answering a magnitude question.** Normality was
decided by Shapiro-Wilk at p<0.05. At n=1,470 that test rejects
essentially any real data: monthly income with a skew of 0.48 and a
kurtosis of 0.65 — normal enough for any practical purpose — came back
"Non-Normal", and so did every other column in the file. The report then
recommended non-parametric tests throughout on the strength of it. The
power of a normality test grows with n, so at large n it stops answering
"is this normal enough to use a t-test" and starts answering "is n
large". Shape has to be judged on shape.

**A p-value printed as zero.** `round(p, 6)` on a p-value of 1e-40 gives
0.0, and the report said "p=0.0000". No evidence makes a hypothesis
impossible; a floor and a "<" are the honest rendering.

**A point estimate with no interval.** A correlation of 0.66 on 1,470
rows and one on 40 rows were printed identically.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

logger = logging.getLogger(__name__)

# Below this a p-value is reported as a bound rather than a number: it is
# past the point where floating point carries meaning, and far past the
# point where the difference between 1e-17 and 1e-40 changes a decision.
P_FLOOR = 1e-16

# Shape thresholds for "normal enough to use a parametric test". These are
# the conventional applied limits (Kline; Curran, West & Finch): well
# inside them, t-tests and Pearson correlations behave.
MAX_SKEW = 1.0
MAX_EXCESS_KURTOSIS = 2.0

# Above this many rows a normality test's p-value is ignored in favour of
# shape, because its power makes rejection near-certain.
TEST_TRUSTWORTHY_UP_TO = 300


def format_p(p: Optional[float]) -> str:
    """A p-value as it should appear in a document."""
    if p is None or (isinstance(p, float) and not math.isfinite(p)):
        return "—"
    p = float(p)
    if p < 0.001:
        return "p < 0.001"
    return "p = {:.3f}".format(p)


def clamp_p(p: Optional[float]) -> Optional[float]:
    """A p-value never rounded to a literal zero."""
    if p is None:
        return None
    try:
        value = float(p)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    return max(value, P_FLOOR)


@dataclass
class NormalityVerdict:
    normal_enough: bool
    basis: str              # "shape" or "test"
    skew: float
    excess_kurtosis: float
    test_name: str = ""
    p_value: Optional[float] = None
    note: str = ""


def assess_normality(series) -> Optional[NormalityVerdict]:
    """Is this column normal enough to analyse with parametric methods?

    Not "would a normality test reject it" — at any useful sample size it
    will. Skew and excess kurtosis answer the question that actually
    determines whether a t-test or a Pearson correlation is safe, and
    they do not get more damning as the data gets bigger.

    The test still runs and is still reported, because a reader who wants
    it should have it; it just does not decide anything on a large
    sample.
    """
    try:
        clean = pd.Series(series).dropna().astype(float)
    except (TypeError, ValueError):
        return None
    n = len(clean)
    if n < 8 or clean.nunique() < 3:
        return None

    skew = float(clean.skew())
    kurt = float(clean.kurtosis())          # pandas returns excess kurtosis
    if not (math.isfinite(skew) and math.isfinite(kurt)):
        return None

    test_name, p_value = "", None
    try:
        if n <= 5000:
            _stat, p_value = scipy_stats.shapiro(clean)
            test_name = "Shapiro-Wilk"
        else:
            _stat, p_value = scipy_stats.normaltest(clean)
            test_name = "D'Agostino-Pearson"
        p_value = clamp_p(p_value)
    except Exception:
        logger.debug("normality test failed", exc_info=True)

    shape_ok = abs(skew) <= MAX_SKEW and abs(kurt) <= MAX_EXCESS_KURTOSIS

    if n <= TEST_TRUSTWORTHY_UP_TO and p_value is not None:
        # Small sample: the test is the better guide, because shape
        # statistics are themselves unstable here.
        normal = bool(p_value > 0.05)
        basis = "test"
        note = ("{} on {:,} rows, {}.".format(test_name, n, format_p(p_value)))
    else:
        normal = shape_ok
        basis = "shape"
        note = ("Skew {:.2f}, excess kurtosis {:.2f} on {:,} rows. At this "
                "sample size a normality test rejects almost any real "
                "column, so the decision rests on shape; {} returned {} "
                "for the record.".format(skew, kurt, n, test_name,
                                         format_p(p_value)))
    return NormalityVerdict(normal_enough=normal, basis=basis, skew=round(skew, 4),
                            excess_kurtosis=round(kurt, 4), test_name=test_name,
                            p_value=p_value, note=note)


@dataclass
class CorrelationEstimate:
    r: float
    ci_low: float
    ci_high: float
    p_value: Optional[float]
    n: int
    method: str
    strength: str
    significant: bool


def correlation_with_ci(x, y, method: str = "pearson",
                        confidence: float = 0.95) -> Optional[CorrelationEstimate]:
    """A correlation with the interval that says how firm it is.

    Fisher's z transform: r is bounded and its sampling distribution is
    skewed near ±1, so the interval is built in z space and mapped back.
    A correlation printed without one invites the reader to treat 0.66 on
    forty rows the same as 0.66 on fourteen hundred.
    """
    try:
        a = pd.Series(x).astype(float)
        b = pd.Series(y).astype(float)
        mask = a.notna() & b.notna()
        a, b = a[mask], b[mask]
        n = int(len(a))
        if n < 10 or a.nunique() < 3 or b.nunique() < 3:
            return None
        if method == "spearman":
            r, p = scipy_stats.spearmanr(a, b)
        else:
            r, p = scipy_stats.pearsonr(a, b)
        r = float(r)
        if not math.isfinite(r):
            return None

        # Fisher z, with the Spearman standard error correction.
        z = np.arctanh(np.clip(r, -0.999999, 0.999999))
        se = (1.06 / math.sqrt(n - 3)) if method == "spearman" \
            else (1.0 / math.sqrt(n - 3))
        crit = float(scipy_stats.norm.ppf(1 - (1 - confidence) / 2))
        lo, hi = np.tanh(z - crit * se), np.tanh(z + crit * se)
        p = clamp_p(p)
        return CorrelationEstimate(
            r=round(r, 4), ci_low=round(float(lo), 4),
            ci_high=round(float(hi), 4), p_value=p, n=n, method=method,
            strength=correlation_strength(r),
            significant=bool(p is not None and p < 0.05),
        )
    except Exception:
        logger.debug("correlation estimate failed", exc_info=True)
        return None


# A column with no more values than this holds a choice from a list: a
# price, a plan, a rating.
_CHOICES = 12


def far_out(series, reach: float = 1.5) -> pd.Series:
    """Which values lie far from the rest: more than `reach` times the
    width of the middle half beyond it. Missing ones do not.

    One rule for every page that counts them; there were eight copies of
    it. What they all got wrong is a choice from a short list. A shop sold
    at four prices, one of them in a quarter of its orders, and the report
    said that a quarter of the prices were outliers and to find out which
    were mistakes. A value that many records share is not one, unless it
    stands so far off that it looks like a code: 999 for "not known".
    """
    values = pd.to_numeric(pd.Series(series), errors="coerce").astype(float)
    none = pd.Series(False, index=values.index)
    known = values[np.isfinite(values)]
    if len(known) < 4:
        return none
    q1, q3 = float(known.quantile(0.25)), float(known.quantile(0.75))
    width = q3 - q1
    if not width > 0:
        return none
    out = (values < q1 - reach * width) | (values > q3 + reach * width)
    if not out.any():
        return none
    records = known.value_counts()
    if len(records) <= _CHOICES:
        rest = known[~out.reindex(known.index)]
        near = 5 * (rest.max() - rest.min())
        usual = [v for v, n in records.items()
                 if n >= max(3, 0.01 * len(known))
                 and rest.min() - near <= v <= rest.max() + near]
        out &= ~values.isin(usual)
    return out


def near_normal(series) -> bool:
    """Whether a column's shape allows a Pearson correlation."""
    verdict = assess_normality(series)
    return bool(verdict and verdict.normal_enough)


def correlation_table(df: pd.DataFrame, columns) -> pd.DataFrame:
    """Every pair's correlation, as the one figure the reports print.

    Pearson's where both columns are near enough to normal, the rank
    correlation otherwise. The summary used one, the table the other and
    the chart a third choice: the same two columns were +0.51, "moderate",
    on one page and +0.47, "strong", on another.
    """
    columns = list(columns)
    ranked = df[columns].corr(method="spearman")
    plain = {c: near_normal(df[c]) for c in columns}
    if sum(plain.values()) >= 2:
        straight = df[columns].corr()
        for a in columns:
            for b in columns:
                if plain[a] and plain[b]:
                    ranked.loc[a, b] = straight.loc[a, b]
    return ranked


def correlation_strength(r: float) -> str:
    """Cohen's conventional bands, named consistently everywhere.

    0.66 was being called "moderate" in one place and "strong" in
    another, in the same report.
    """
    a = abs(float(r))
    if a >= 0.7:
        return "very strong"
    if a >= 0.5:
        return "strong"
    if a >= 0.3:
        return "moderate"
    if a >= 0.1:
        return "weak"
    return "negligible"


def cohens_d(a, b) -> Optional[float]:
    """Standardised difference between two group means (pooled SD)."""
    try:
        x = pd.Series(a).dropna().astype(float)
        y = pd.Series(b).dropna().astype(float)
        if len(x) < 3 or len(y) < 3:
            return None
        pooled = math.sqrt(((len(x) - 1) * x.var(ddof=1)
                            + (len(y) - 1) * y.var(ddof=1))
                           / (len(x) + len(y) - 2))
        if pooled == 0:
            return None
        return float((x.mean() - y.mean()) / pooled)
    except Exception:
        logger.debug("cohen's d failed", exc_info=True)
        return None


def effect_label(value: float, kind: str = "d") -> str:
    """Plain words for an effect size, by its own conventional bands."""
    v = abs(float(value))
    if kind == "eta":            # eta-squared / epsilon-squared
        if v >= 0.14:
            return "large"
        if v >= 0.06:
            return "moderate"
        if v >= 0.01:
            return "small"
        return "negligible"
    if kind == "v":              # Cramer's V
        if v >= 0.5:
            return "large"
        if v >= 0.3:
            return "moderate"
        if v >= 0.1:
            return "small"
        return "negligible"
    if v >= 0.8:                 # Cohen's d
        return "large"
    if v >= 0.5:
        return "moderate"
    if v >= 0.2:
        return "small"
    return "negligible"


def is_worth_reporting(p_value: Optional[float], effect: Optional[float],
                       kind: str = "d") -> bool:
    """Significant AND large enough to change a decision.

    At n=1,470 a difference in average age of one year clears p<0.05 with
    an effect size of 0.002. Reporting it as a finding invites someone to
    act on nothing.
    """
    if p_value is None or p_value >= 0.05:
        return False
    if effect is None:
        return True
    return effect_label(effect, kind) != "negligible"


def compare_groups(group_arrays: list, is_normal: bool):
    """(statistic, p-value, test name) for k groups.

    Three tests, chosen by what the data supports rather than by what is
    familiar:

    * **Kruskal-Wallis** when the values are not normal. It compares
      ranks, so a skewed distribution or an outlier does not decide the
      result.
    * **Welch's ANOVA** when they are normal but the groups have
      different spread — the common case with real business data, where
      a small segment is almost always more variable than a large one.
    * **One-way ANOVA** only when normality and equal variance both
      hold, which is the only situation its assumptions are met.

    Every fallback is downward, to a test that assumes less.
    """
    if not is_normal or len(group_arrays) < 2:
        stat, p = scipy_stats.kruskal(*group_arrays)
        return stat, p, "Kruskal-Wallis"

    equal_var = True
    try:
        _, lev_p = scipy_stats.levene(*group_arrays)
        equal_var = lev_p > 0.05
    except Exception:
        # Levene's own failure (a zero-variance group, say) is not
        # evidence of equal variance, but assuming unequal is the safe
        # direction: Welch is valid either way.
        logger.debug("Levene's test failed; assuming unequal variances",
                     exc_info=True)
        equal_var = False

    if not equal_var:
        try:
            from statsmodels.stats.oneway import anova_oneway
            result = anova_oneway(group_arrays, use_var="unequal")
            return float(result.statistic), float(result.pvalue), "Welch's ANOVA"
        except Exception:
            # No statsmodels, or it refused these groups. Kruskal-Wallis
            # rather than plain ANOVA: it assumes less than the test we
            # just ruled out, which is the whole point of having checked.
            logger.debug("Welch's ANOVA unavailable; using Kruskal-Wallis",
                         exc_info=True)
            stat, p = scipy_stats.kruskal(*group_arrays)
            return stat, p, "Kruskal-Wallis"

    try:
        stat, p = scipy_stats.f_oneway(*group_arrays)
        return stat, p, "One-Way ANOVA"
    except Exception:
        stat, p = scipy_stats.kruskal(*group_arrays)
        return stat, p, "Kruskal-Wallis"
