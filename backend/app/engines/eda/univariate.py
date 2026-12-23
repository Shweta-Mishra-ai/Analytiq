"""
engines/eda/univariate.py — one column at a time.

Distribution shape, spread, outliers, entropy, and which named
distribution (if any) describes the column. The distribution fitting in
particular is the part with the sharp edges — see _fit_distribution for
why it samples and why it ranks candidates by BIC rather than by
goodness of fit.
"""
from __future__ import annotations

import logging
import math

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

logger = logging.getLogger(__name__)

from typing import Dict, Tuple

from scipy.stats import (anderson, kstest, normaltest,
                         shapiro)

from app.engines.plain_language import (entropy_plain, kurtosis_plain,
                                        normality_plain,
                                        outliers_plain, skew_plain)
from app.engines.eda.results import UnivariateResult
from app.engines.statistics import assess_normality, clamp_p


#  UNIVARIATE ANALYSIS
# ══════════════════════════════════════════════════════════

def _modified_zscore_outliers(s: pd.Series) -> int:
    """Modified Z-score (Iglewicz & Hoaglin) — robust to non-normal data."""
    median = s.median()
    mad    = np.median(np.abs(s - median))
    if mad == 0:
        return 0
    mz = 0.6745 * (s - median) / mad
    return int((np.abs(mz) > 3.5).sum())


def _entropy(series: pd.Series) -> float:
    """Shannon entropy — measures diversity of categories."""
    vc   = series.value_counts(normalize=True)
    return float(-np.sum(vc * np.log2(vc + 1e-10)))


#: Distribution fitting is done on a sample this size. Two reasons, and
#: the second matters more than the first.
#:
#: Cost: fitting five distributions by numerical maximum likelihood over
#: a whole column took 2.9 seconds on 100,000 rows, which was most of the
#: EDA run. The fitted parameters are indistinguishable at this size.
#:
#: 2,000 rather than more: measured, the identification is stable at this
#: size and degrades at 1,000 (an exponential column started coming back
#: as gamma), while the cost falls with the sample.
#:
#: Meaning: the Kolmogorov-Smirnov test's power grows with n, so past a
#: few thousand rows it rejects every candidate — real data is never
#: exactly lognormal — and every p-value collapses to zero. Which is how
#: the previous version of this function came to report "norm" for
#: clearly lognormal data: with all p-values at 0.0 and the running best
#: initialised to 0, `p > best_p` was never true and it returned its own
#: untried default.
FIT_SAMPLE_SIZE = 2_000

#: A KS statistic (not p-value) above this means no candidate described
#: the data well. Reported as "no standard distribution fits" rather than
#: silently naming one — the honest answer for a bimodal column or a
#: mixture, which business data very often is.
MAX_FIT_DISTANCE = 0.15

#: Two candidates closer than this in BIC are not distinguishable — a gap
#: under 2 is "not worth more than a bare mention" on the usual scale
#: (Kass & Raftery, 1995). Inside it the simpler one is reported: a gamma
#: with a shape of 144 beat a normal by 1.2 on textbook-normal data, and
#: the two curves were the same curve.
BIC_TIE = 2.0


def _fit_distribution(s: pd.Series) -> Tuple[str, Dict]:
    """Which common distribution best describes this column.

    Ranked by the KS *statistic* rather than its p-value. The statistic
    is a distance — how far the fitted curve sits from the data — and it
    stays meaningful at any sample size. The p-value answers a different
    question ("could this have come from that distribution"), and at
    scale the answer is always no, which makes it useless for choosing
    between candidates even though it looks like a quality score.
    """
    values = s.dropna()
    if len(values) < 20:
        return "unknown", {}

    if len(values) > FIT_SAMPLE_SIZE:
        # Deterministic seed: the same column must produce the same
        # answer on every report build, or two runs of the same analysis
        # disagree about the data's shape.
        values = values.sample(FIT_SAMPLE_SIZE, random_state=0)

    fits = []
    for dist_name in ("norm", "lognorm", "expon", "gamma", "uniform"):
        try:
            dist = getattr(scipy_stats, dist_name)
            params = dist.fit(values)
            # The fitted curve itself, not its name plus `args`. scipy
            # 1.18 swaps the name "norm" for a bare special function that
            # takes no location or scale, so the call raised, the except
            # below swallowed it, and no column could ever come back as
            # normal again.
            distance, p = kstest(values, dist(*params).cdf)
            # Bayesian information criterion: twice the negative
            # log-likelihood plus log(n) per fitted parameter.
            #
            # Ranking by goodness of fit alone hands the win to whichever
            # candidate has the most parameters — a three-parameter gamma
            # imitates a two-parameter normal closely enough to edge past
            # it, and textbook-normal data was being reported as "gamma"
            # for exactly that reason. A penalty is needed.
            #
            # BIC rather than AIC because these candidates are nested:
            # exponential *is* gamma with the shape fixed at 1, so gamma
            # can always match it. AIC's flat penalty of 2 per parameter
            # is too weak to prefer the simpler form, and exponential data
            # came back as gamma. BIC's log(n) penalty — about 7.6 at this
            # sample size — is enough, and it is the right criterion here
            # anyway: AIC optimises predictive accuracy, BIC identifies
            # which model generated the data, and identification is the
            # question being asked.
            nnlf = float(dist.nnlf(params, values))
            bic = math.log(len(values)) * len(params) + 2 * nnlf
            if not math.isfinite(bic):
                continue
        except Exception:
            # A warning, not a debug line. A candidate that cannot be
            # scored is removed from the contest without a trace, and the
            # answer that comes back still looks like one.
            logger.warning("could not fit %s", dist_name, exc_info=True)
            continue
        fits.append((bic, len(params), dist_name, distance, p, params))

    if not fits:
        return "unknown", {}

    lowest = min(f[0] for f in fits)
    contenders = [f for f in fits if f[0] - lowest < BIC_TIE]
    bic, _k, best_dist, best_distance, p, params = min(
        contenders, key=lambda f: (f[1], f[0]))
    best_params = {
        "params": params,
        "bic": round(bic, 2),
        "ks_distance": round(float(best_distance), 4),
        "ks_p": round(float(p), 4),
        "fitted_on": int(len(values)),
    }

    if best_distance > MAX_FIT_DISTANCE:
        # Naming a distribution that does not fit is worse than saying
        # so: the shape drives which summary statistics and which tests
        # are appropriate downstream.
        return "none", {"closest": best_dist,
                        "ks_distance": round(float(best_distance), 4),
                        "note": "No standard distribution describes this "
                                "column well — it may be bimodal, mixed, "
                                "or heavily rounded."}
    return best_dist, best_params


def _plain_span(days: int) -> str:
    """A duration a person would say out loud."""
    if days >= 730:
        return "{:.1f} years".format(days / 365.25)
    if days >= 60:
        return "{:.0f} months".format(days / 30.44)
    if days >= 14:
        return "{:.0f} weeks".format(days / 7)
    return "{:,} days".format(days)


def _describe_period(clean, result):
    """What a date column covers, and how densely.

    Split out of analyze_univariate so the "too few values" guard can
    let a date column through: three numbers are too few to describe a
    distribution, and two dates are enough to state a range.
    """
    n = len(clean)
    result.dtype = "datetime"
    if n == 0:
        result.interpretation = "No dates in this column."
        result.plain = "This column has no dates in it."
        return result

    first, last = clean.min(), clean.max()
    # Inclusive: 1 Jan to 2 Jan is two days of coverage, not one.
    # The exclusive count read "375 of the 374 days".
    span_days = int((last.normalize() - first.normalize()).days) + 1
    result.min_val = float(first.timestamp())
    result.max_val = float(last.timestamp())
    result.range_val = float(span_days)
    result.unique_count = int(clean.nunique())

    # How densely the period is covered. A year of daily orders with
    # 300 distinct days has holidays in it; one with 12 has monthly
    # rollups, and no trend line drawn on it means what it appears to.
    days_present = int(clean.dt.normalize().nunique())
    density = days_present / span_days if span_days > 1 else 1.0
    grain = ("about daily" if density >= 0.6 else
             "about weekly" if density >= 0.12 else
             "about monthly" if density >= 0.025 else
             "sparse")

    result.interpretation = (
        "{} to {} — {:,} days, {:,} of them with records ({}).".format(
            first.date(), last.date(), span_days, days_present, grain))
    result.plain = (
        "Runs from {} to {}, about {}. Records land on {:,} of the "
        "{:,} days in that window, so the coverage is {}.".format(
            first.strftime("%d %b %Y"), last.strftime("%d %b %Y"),
            _plain_span(span_days), days_present, span_days, grain)
        if span_days > 1 else
        "Every record shares one date, {}.".format(
            first.strftime("%d %b %Y")))
    return result


def analyze_univariate(series: pd.Series) -> UnivariateResult:
    """Full univariate analysis for one column."""
    name  = str(series.name)
    clean = series.dropna()
    n     = len(clean)

    result = UnivariateResult(
        column=name, dtype=str(series.dtype),
        n=n, missing=int(series.isna().sum()),
        missing_pct=round(series.isna().mean() * 100, 2),
        unique_count=int(clean.nunique()),
    )

    # Dates first. Three values are too few to describe a distribution
    # and plenty to state a period — "runs from 1 Jan to 3 Mar" needs
    # two — so a short date column answered "Too few values for
    # analysis" when it had the one answer a reader wanted.
    if n and pd.api.types.is_datetime64_any_dtype(clean):
        return _describe_period(clean, result)

    if n < 3:
        result.interpretation = "Too few values for analysis."
        return result

    # ── Categorical ───────────────────────────────────────
    if series.dtype == object or str(series.dtype) == "str":
        vc = clean.value_counts()
        result.top_value   = str(vc.index[0])[:40] if len(vc) > 0 else None
        result.top_pct     = round(vc.iloc[0] / n * 100, 2) if len(vc) > 0 else None
        result.entropy     = round(_entropy(clean), 4)
        uniq_pct           = clean.nunique() / n
        if uniq_pct > 0.8:
            result.interpretation = (
                "High cardinality ({} unique / {} rows = {:.0f}%) — "
                "likely an ID or free-text column. Not suitable for grouping.".format(
                    clean.nunique(), n, uniq_pct * 100))
        elif result.top_pct and result.top_pct > 80:
            result.interpretation = (
                "Dominated by '{}' ({:.0f}%) — "
                "low variance, limited analytical value.".format(
                    result.top_value, result.top_pct))
        else:
            result.interpretation = (
                "{} categories. Top: '{}' ({:.0f}%). "
                "Entropy={:.2f} (higher = more diverse).".format(
                    clean.nunique(), result.top_value,
                    result.top_pct or 0, result.entropy or 0))
        # Entropy is a number about balance; the plain reading says
        # balance. A reader deciding whether to split a KPI by this
        # column needs to know one group carries most of the records.
        result.plain = entropy_plain(
            result.column, result.entropy, clean.nunique(),
            result.top_value, result.top_pct)
        return result

    # ── Numeric ───────────────────────────────────────────
    s = clean.astype(float)

    # Descriptive
    result.mean     = round(float(s.mean()), 6)
    result.median   = round(float(s.median()), 6)
    result.std      = round(float(s.std()), 6)
    result.variance = round(float(s.var()), 6)
    result.min_val  = round(float(s.min()), 6)
    result.max_val  = round(float(s.max()), 6)
    result.range_val = round(result.max_val - result.min_val, 6)
    result.q1       = round(float(s.quantile(0.25)), 6)
    result.q3       = round(float(s.quantile(0.75)), 6)
    result.iqr      = round(result.q3 - result.q1, 6)
    result.p5       = round(float(s.quantile(0.05)), 6)
    result.p95      = round(float(s.quantile(0.95)), 6)
    result.cv       = round(result.std / abs(result.mean), 4) if result.mean != 0 else 0

    try:
        mode_val   = float(s.mode().iloc[0])
        result.mode = round(mode_val, 6)
    except Exception:
        logger.debug("analyze_univariate: suppressed exception", exc_info=True)

    # Distribution shape
    skew = float(s.skew())
    kurt = float(s.kurtosis())
    result.skewness = round(skew, 4)
    result.kurtosis = round(kurt, 4)

    if abs(skew) < 0.5:
        result.skew_label = "Approximately symmetric"
    elif 0.5 <= abs(skew) < 1:
        result.skew_label = "Moderately {}".format(
            "right-skewed" if skew > 0 else "left-skewed")
    else:
        result.skew_label = "Heavily {}".format(
            "right-skewed" if skew > 0 else "left-skewed")

    if kurt > 3:
        result.kurtosis_label = "Leptokurtic — heavy tails, extreme values likely"
    elif kurt < -1:
        result.kurtosis_label = "Platykurtic — light tails, few extremes"
    else:
        result.kurtosis_label = "Mesokurtic — normal-like tails"

    # Normality tests
    sample = s.sample(min(n, 5000), random_state=42)
    try:
        sw_stat, sw_p = shapiro(sample)
        result.shapiro_stat = round(float(sw_stat), 6)
        result.shapiro_p    = round(float(sw_p), 6)
    except Exception:
        logger.debug("analyze_univariate: suppressed exception", exc_info=True)

    try:
        da_stat, da_p = normaltest(s)
        result.dagostino_stat = round(float(da_stat), 6)
        result.dagostino_p    = round(float(da_p), 6)
    except Exception:
        logger.debug("analyze_univariate: suppressed exception", exc_info=True)

    # SciPy 1.17 warns on every call that leaves `method` unset, and from
    # 1.19 `critical_values` is gone entirely — at which point this block
    # would have raised into the bare `except` below and the statistic
    # would have quietly stopped appearing, with nothing to say why.
    # Asking for the p-value directly is the supported form and is the
    # number a reader can actually use; the 5% critical value it replaces
    # was written to the result and never read by anything.
    try:
        try:
            ad_result = anderson(sample, dist="norm", method="interpolate")
            result.anderson_p = round(float(ad_result.pvalue), 6)
        except TypeError:       # SciPy < 1.17 has no `method` argument
            ad_result = anderson(sample, dist="norm")
            result.anderson_critical = round(
                float(ad_result.critical_values[2]), 6)
        result.anderson_stat = round(float(ad_result.statistic), 6)
    except Exception:
        logger.debug("analyze_univariate: suppressed exception", exc_info=True)

    # Normality decided on shape, not on a vote between three
    # significance tests. All three answer the same over-powered
    # question at scale — at n=1,470 each of them rejects a column with
    # a skew of 0.48, so a majority of three is a majority of three wrong
    # answers. The test statistics stay in the output for a reader who
    # wants them; they no longer decide anything on a large sample.
    verdict = assess_normality(s)
    if verdict is None:
        result.is_normal = None
        result.normality_verdict = "Not assessed"
    else:
        result.is_normal = verdict.normal_enough
        result.normality_basis = verdict.basis
        result.normality_verdict = (
            "Normal enough for parametric tests (skew {:.2f}, excess "
            "kurtosis {:.2f})".format(verdict.skew, verdict.excess_kurtosis)
            if verdict.normal_enough else
            "Too skewed or heavy-tailed for parametric tests (skew {:.2f}, "
            "excess kurtosis {:.2f})".format(verdict.skew,
                                             verdict.excess_kurtosis))
    # p-values are floored rather than rounded to a literal zero.
    result.shapiro_p   = clamp_p(result.shapiro_p)
    result.dagostino_p = clamp_p(result.dagostino_p)

    # Outliers — 3 methods
    if result.iqr and result.iqr > 0:
        lo = result.q1 - 1.5 * result.iqr
        hi = result.q3 + 1.5 * result.iqr
        result.iqr_lower       = round(lo, 4)
        result.iqr_upper       = round(hi, 4)
        result.outliers_iqr    = int(((s < lo) | (s > hi)).sum())

    if result.std and result.std > 0:
        z = np.abs((s - result.mean) / result.std)
        result.outliers_zscore = int((z > 3).sum())

    result.outliers_modz = _modified_zscore_outliers(s)
    result.outlier_pct   = round(result.outliers_iqr / n * 100, 2)

    # Method recommendation
    result.recommended_method = (
        "Z-Score (data is normal)" if result.is_normal
        else "Modified Z-Score (robust, non-normal data)"
    )

    # Distribution fit
    if n >= 30:
        try:
            result.best_fit_dist, result.best_fit_params = _fit_distribution(s)
        except Exception:
            logger.debug("analyze_univariate: suppressed exception", exc_info=True)

    # Plain English interpretation
    mean_vs_median = abs(result.mean - result.median)
    rel_diff = mean_vs_median / abs(result.median) if result.median != 0 else 0

    if rel_diff > 0.1:
        central = "Mean ({:.2f}) and median ({:.2f}) differ by {:.0f}% — use median for reporting.".format(
            result.mean, result.median, rel_diff * 100)
    else:
        central = "Mean ({:.2f}) and median ({:.2f}) are close — distribution is symmetric.".format(
            result.mean, result.median)

    outlier_note = ""
    if result.outlier_pct > 5:
        outlier_note = " {:.1f}% outliers detected — validate before analysis.".format(
            result.outlier_pct)

    result.interpretation = "{} {} {} {}".format(
        result.skew_label + ".",
        central,
        result.kurtosis_label + ".",
        outlier_note
    ).strip()

    # The same column described without the vocabulary. Sentences that
    # would say nothing for this column are dropped rather than padded.
    result.plain = " ".join(part for part in (
        skew_plain(result.column, result.skewness,
                   result.mean, result.median),
        normality_plain(result.column, result.is_normal),
        kurtosis_plain(result.column, result.kurtosis),
        outliers_plain(result.column, result.outlier_pct,
                       result.outliers_iqr),
    ) if part).strip()

    return result


# ══════════════════════════════════════════════════════════