"""
eda_engine.py — Senior analyst level EDA.
Proper statistical tests, not just describe().
"""
import logging
import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
import warnings
warnings.filterwarnings("ignore")

from scipy import stats as scipy_stats
from scipy.stats import anderson, kstest, normaltest, shapiro

from app.services.dtypes import is_categorical_like, MONTH_END, text_columns

logger = logging.getLogger(__name__)


from app.services.stat_guards import p_eq  # noqa: E402

# ══════════════════════════════════════════════════════════
#  DATA CLASSES
# ══════════════════════════════════════════════════════════

@dataclass
class UnivariateResult:
    column:          str
    dtype:           str
    n:               int
    missing:         int
    missing_pct:     float
    # Descriptive
    mean:            Optional[float] = None
    median:          Optional[float] = None
    mode:            Optional[float] = None
    std:             Optional[float] = None
    variance:        Optional[float] = None
    cv:              Optional[float] = None   # coefficient of variation
    min_val:         Optional[float] = None
    max_val:         Optional[float] = None
    range_val:       Optional[float] = None
    q1:              Optional[float] = None
    q3:              Optional[float] = None
    iqr:             Optional[float] = None
    p5:              Optional[float] = None   # 5th percentile
    p95:             Optional[float] = None   # 95th percentile
    # Distribution shape
    skewness:        Optional[float] = None
    skew_label:      Optional[str]   = None
    kurtosis:        Optional[float] = None
    kurtosis_label:  Optional[str]   = None
    # Normality tests
    shapiro_stat:    Optional[float] = None
    shapiro_p:       Optional[float] = None
    dagostino_stat:  Optional[float] = None
    dagostino_p:     Optional[float] = None
    anderson_stat:   Optional[float] = None
    anderson_critical: Optional[float] = None
    is_normal:       Optional[bool]  = None
    normality_verdict: Optional[str] = None
    # Outliers — multiple methods
    outliers_iqr:    int = 0
    outliers_zscore: int = 0
    outliers_modz:   int = 0   # modified z-score
    outlier_pct:     float = 0.0
    recommended_method: str = "IQR"
    iqr_lower:       Optional[float] = None
    iqr_upper:       Optional[float] = None
    # Distribution fit
    best_fit_dist:   Optional[str]   = None
    best_fit_params: Optional[Dict]  = None
    # Categorical
    unique_count:    int = 0
    top_value:       Optional[str]   = None
    top_pct:         Optional[float] = None
    entropy:         Optional[float] = None   # information entropy
    interpretation:  str = ""


@dataclass
class BivariateResult:
    col_a:           str
    col_b:           str
    test_name:       str
    statistic:       float
    p_value:         float
    is_significant:  bool
    effect_size:     Optional[float] = None
    effect_label:    Optional[str]   = None   # small/medium/large
    interpretation:  str = ""
    recommendation:  str = ""


@dataclass
class GroupComparisonResult:
    numeric_col:     str
    group_col:       str
    n_groups:        int
    test_used:       str
    statistic:       float
    p_value:         float
    is_significant:  bool
    effect_size:     Optional[float] = None
    effect_label:    Optional[str]   = None
    group_stats:     Dict = field(default_factory=dict)
    interpretation:  str = ""


@dataclass
class MulticollinearityResult:
    feature:         str
    vif:             float   # at most MAX_VIF
    verdict:         str   # "OK", "Moderate", "High", "Severe"
    interpretation:  str


@dataclass
class TimeSeriesResult:
    column:          str
    date_col:        str
    adf_stat:        Optional[float] = None
    adf_p:           Optional[float] = None
    is_stationary:   Optional[bool]  = None
    trend:           Optional[str]   = None   # "upward", "downward", "flat"
    seasonality:     Optional[str]   = None
    interpretation:  str = ""


@dataclass
class EDAReport:
    n_rows:          int
    n_cols:          int
    numeric_cols:    List[str]
    categorical_cols: List[str]
    datetime_cols:   List[str]
    univariate:      Dict[str, UnivariateResult] = field(default_factory=dict)
    # The strongest of the pairs, and of the measures by group, that were
    # tested; and how many were tested and how many differ from chance.
    correlations:    List[BivariateResult]       = field(default_factory=list)
    pairs_tested:    int = 0
    pairs_linked:    int = 0
    group_comparisons: List[GroupComparisonResult] = field(default_factory=list)
    groups_tested:   int = 0
    groups_different: int = 0
    multicollinearity: List[MulticollinearityResult] = field(default_factory=list)
    time_series:     List[TimeSeriesResult]      = field(default_factory=list)
    key_findings:    List[str]                   = field(default_factory=list)
    warnings:        List[str]                   = field(default_factory=list)


# ══════════════════════════════════════════════════════════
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


def _entropy(counts: pd.Series) -> float:
    """Shannon entropy of a column's value counts: how evenly they spread."""
    share = counts / counts.sum()
    return float(-np.sum(share * np.log2(share + 1e-10)))


def _fit_distribution(s: pd.Series) -> Tuple[Optional[str], Dict]:
    """Try fitting common distributions; return the best one the KS test
    does not reject, or (None, {}) when every candidate is rejected or none
    could be fitted. "norm" used to be returned as the default whatever the
    data, and the normal fit itself always failed (see below), so the page
    named a distribution no test had supported."""
    distributions = ["norm", "lognorm", "expon", "gamma", "uniform"]
    best_dist, best_p, best_params = None, 0.0, {}
    # Fitted on a fixed sample of 5,000. Maximum-likelihood fits on every
    # value of a 60,000-row column took 17 s of an 18 s page, and the KS test
    # on that many values rejects every distribution anyway.
    if len(s) > 5000:
        s = s.sample(5000, random_state=42)
    for dist_name in distributions:
        try:
            dist   = getattr(scipy_stats, dist_name)
            params = dist.fit(s)
            # The frozen distribution's cdf: passing the name with args
            # breaks for "norm" on current SciPy (its cdf is called with
            # loc and scale as extra positional arguments and raises).
            _, p   = kstest(s, dist(*params).cdf)
            if p > best_p:
                best_p      = p
                best_dist   = dist_name
                best_params = {"params": params, "ks_p": round(p, 4)}
        except Exception:
            logger.debug("_fit_distribution: %s could not be fitted", dist_name,
                         exc_info=True)
            continue
    if best_p < 0.05:
        return None, {}
    return best_dist, best_params


def normality(s: pd.Series) -> Dict:
    """Whether a column is normally distributed, by the majority of three
    tests on the same values: at most 5,000 of them, because on more every one
    of the tests rejects real data for departures nobody would notice."""
    sample, out, votes = s.astype(float).sample(min(len(s), 5000), random_state=42), {}, []
    try:
        stat, p = shapiro(sample)
        out.update(shapiro_stat=round(float(stat), 6), shapiro_p=round(float(p), 6))
        votes.append(p > 0.05)
    except Exception:
        logger.warning("normality: Shapiro-Wilk failed", exc_info=True)
    try:
        stat, p = normaltest(sample)
        out.update(dagostino_stat=round(float(stat), 6), dagostino_p=round(float(p), 6))
        votes.append(p > 0.05)
    except Exception:
        logger.warning("normality: D'Agostino failed", exc_info=True)
    try:
        test = anderson(sample, dist="norm")
        stat, critical = float(test.statistic), float(test.critical_values[2])
        out.update(anderson_stat=round(stat, 6), anderson_critical=round(critical, 6))
        votes.append(stat < critical)
    except Exception:
        logger.warning("normality: Anderson-Darling failed", exc_info=True)
    out["is_normal"] = bool(votes) and sum(votes) / len(votes) >= 0.5
    return out


def analyze_univariate(series: pd.Series) -> UnivariateResult:
    """Full univariate analysis for one column."""
    name  = str(series.name)
    clean = series.dropna()
    n     = len(clean)
    unique = int(clean.nunique())

    result = UnivariateResult(
        column=name, dtype=str(series.dtype),
        n=n, missing=len(series) - n,
        missing_pct=round((1 - n / len(series)) * 100, 2) if len(series) else 0.0,
        unique_count=unique,
    )

    if n < 3:
        result.interpretation = "Too few values for analysis."
        return result

    # ── Categorical ───────────────────────────────────────
    # Any text, category or boolean column — the old dtype test missed
    # pandas' "string" and "category" dtypes and booleans.
    if is_categorical_like(series):
        vc = clean.value_counts()
        result.top_value   = str(vc.index[0])[:40] if len(vc) > 0 else None
        result.top_pct     = round(vc.iloc[0] / n * 100, 2) if len(vc) > 0 else None
        result.entropy     = round(_entropy(vc), 4)
        if unique / n > 0.8:
            result.interpretation = (
                "A different value on almost every row ({:,} of {:,}), so it names "
                "records rather than grouping them.".format(unique, n))
        elif len(vc) == 2:
            # A two-value column is often the outcome itself (left / stayed,
            # returned / kept); it was dismissed as "low variance, limited
            # analytical value".
            result.interpretation = "'{}' on {:.0f}% of rows and '{}' on {:.0f}%.".format(
                str(vc.index[0])[:40], vc.iloc[0] / n * 100,
                str(vc.index[1])[:40], vc.iloc[1] / n * 100)
        elif result.top_pct and result.top_pct > 80:
            result.interpretation = (
                "'{}' on {:.0f}% of rows; the other {} values share the rest.".format(
                    result.top_value, result.top_pct, unique - 1))
        else:
            result.interpretation = (
                "{:,} values; the most common is '{}' ({:.0f}% of rows).".format(
                    unique, result.top_value, result.top_pct or 0))
        return result

    # ── Dates ─────────────────────────────────────────────
    # A date column is not a quantity; it used to reach the numeric branch,
    # fail on astype(float), and drop out of the table without a word.
    if pd.api.types.is_datetime64_any_dtype(series):
        lo, hi = clean.min(), clean.max()
        result.interpretation = "Dates from {} to {} ({:,} distinct).".format(
            lo.date(), hi.date(), unique)
        return result

    # ── Numeric ───────────────────────────────────────────
    s = clean.astype(float)
    if unique == 1:
        result.mean = result.median = float(s.iloc[0])
        result.interpretation = "Every value is {:,.6g}, so there is nothing to analyse.".format(
            float(s.iloc[0]))
        return result

    # Descriptive
    p5, q1, median, q3, p95 = (float(v) for v in s.quantile([0.05, 0.25, 0.5, 0.75, 0.95]))
    result.mean     = round(float(s.mean()), 6)
    result.median   = round(median, 6)
    result.std      = round(float(s.std()), 6)
    result.variance = round(float(s.var()), 6)
    result.min_val  = round(float(s.min()), 6)
    result.max_val  = round(float(s.max()), 6)
    result.range_val = round(result.max_val - result.min_val, 6)
    result.q1       = round(q1, 6)
    result.q3       = round(q3, 6)
    result.iqr      = round(result.q3 - result.q1, 6)
    result.p5       = round(p5, 6)
    result.p95      = round(p95, 6)
    result.cv       = round(result.std / abs(result.mean), 4) if result.mean != 0 else 0

    try:
        mode_val   = float(s.mode().iloc[0])
        result.mode = round(mode_val, 6)
    except Exception:
        logger.warning("analyze_univariate: suppressed exception", exc_info=True)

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

    # pandas returns EXCESS kurtosis (normal = 0). The cut-off here was 3 —
    # the raw-kurtosis value — so an excess of 2.5, clearly heavy-tailed,
    # was called "normal-like" while the Statistics page called it heavy.
    if kurt > 1:
        result.kurtosis_label = "Leptokurtic — heavy tails, extreme values likely"
    elif kurt < -1:
        result.kurtosis_label = "Platykurtic — light tails, few extremes"
    else:
        result.kurtosis_label = "Mesokurtic — normal-like tails"

    for name, value in normality(s).items():
        setattr(result, name, value)
    result.normality_verdict = (
        "NORMAL (p>0.05 majority)" if result.is_normal
        else "NON-NORMAL (p<0.05 majority)"
    )

    # Outliers — 3 methods
    from app.engines import outliers as _outliers
    bounds = _outliers.fences(s)
    if bounds is not None:
        # The report's one rule: Tukey's fences adjusted for skew.
        result.iqr_lower       = round(bounds[0], 4)
        result.iqr_upper       = round(bounds[1], 4)
        result.outliers_iqr    = int(_outliers.mask(s, bounds=bounds).sum())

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
            logger.warning("analyze_univariate: suppressed exception", exc_info=True)

    # Plain English interpretation
    mean_vs_median = abs(result.mean - result.median)
    rel_diff = mean_vs_median / abs(result.median) if result.median != 0 else 0

    # Plain words: "Platykurtic — light tails, few extremes" and "Mean
    # (59333.39) and median (59766.00) are close" told a reader nothing.
    from app.engines.chart_exporter import fmt
    parts = ["A typical value is {} (the median); half lie between {} and {}.".format(
        fmt(median), fmt(q1), fmt(q3))]
    if rel_diff > 0.1:
        parts.append("The average, {}, is {}: the {} values lie further from the middle."
                     .format(fmt(result.mean),
                             *(("higher", "large") if result.mean > result.median
                               else ("lower", "small"))))
    if result.outlier_pct > 5:
        parts.append("{:.0f}% of values sit far from the rest; check a few of them before "
                     "relying on averages.".format(result.outlier_pct))
    result.interpretation = " ".join(parts)

    return result


# ══════════════════════════════════════════════════════════
#  BIVARIATE ANALYSIS
# ══════════════════════════════════════════════════════════

def _effect_label(r: float) -> str:
    r = abs(r)
    return ("Negligible" if r < 0.1 else "Small" if r < 0.3
            else "Medium" if r < 0.5 else "Large")


# How many of the pairs, and of the measures by group, are listed.
MAX_LISTED = 30


def analyze_relationships(df: pd.DataFrame, measures: Optional[List[str]] = None
                          ) -> Tuple[List[BivariateResult], int, int]:
    """The strongest relationships between measures; how many pairs were
    tested; how many move together by more than chance. `df` is the whole
    table: its dates say whether the rows follow each other in time.

    The same correlations as the report's: this page had a calculation of its
    own, which compared each column only with the next seven, so the closest
    pair of a wide table could go unseen."""
    from app.engines.domains.base import correlations, from_one_to_the_next
    pairs = correlations(df, min_r=0.0, of=measures)
    out = []
    for e in pairs[:MAX_LISTED]:
        res = BivariateResult(
            col_a=e["col_a"], col_b=e["col_b"],
            test_name="Spearman rank correlation" + (" of the changes" if e["step"] else ""),
            statistic=e["r"], p_value=e["q"], is_significant=e["significant"],
            effect_size=abs(e["r"]), effect_label=_effect_label(e["r"]))
        _describe_correlation(res, from_one_to_the_next(e))
        out.append(res)
    return out, len(pairs), sum(e["significant"] for e in pairs)


def _describe_correlation(res: BivariateResult, over: str = "") -> None:
    """`over`: " from one month to the next" where it is the changes of rows
    that follow each other in time."""
    p_txt = "adjusted p" + p_eq(res.p_value)
    together = ("rise together" if res.statistic > 0 else "move in opposite directions") + over
    if res.is_significant and res.effect_label in ("Medium", "Large"):
        res.interpretation = ("'{}' and '{}' {} (r={:.2f}, {}).".format(
            res.col_a, res.col_b, together, res.statistic, p_txt))
        res.recommendation = ("A clear link, though it does not say which one drives the "
                              "other, or whether something else drives both.")
    elif res.is_significant:
        res.interpretation = ("'{}' and '{}' {}{} (r={:.2f}, {}).".format(
            res.col_a, res.col_b, together, ", but only slightly" if over else " slightly",
            res.statistic, p_txt))
        res.recommendation = "Real but small — too weak to plan around."
    else:
        res.interpretation = ("No link between '{}' and '{}' beyond chance{} (r={:.2f}, {}).".format(
            res.col_a, res.col_b, " in how they change" + over if over else "", res.statistic, p_txt))
        res.recommendation = "Treat them as unrelated."


def compare_groups(df: pd.DataFrame, measures: List[str], groupings: List[str]
                   ) -> Tuple[List[GroupComparisonResult], int, int]:
    """Every measure across every grouping by the Kruskal-Wallis test: the
    largest differences; how many comparisons were made; how many differ by
    more than chance.

    Only the first three measures and groupings in the file used to be
    compared, whichever they were. Each measure is sorted once; the test is
    then a sum of its ranks by group. p is adjusted for every comparison
    made, not only for those listed."""
    from app.engines.domains.base import ranks_among
    from app.services.stat_guards import FDR_Q, bh_adjust
    codes = {}
    for g in groupings:
        c, names = pd.factorize(df[g])
        codes[g] = (c, len(names))
    found = []
    for m in measures:
        values = df[m].to_numpy(dtype=float, na_value=np.nan)
        present, order = ~np.isnan(values), np.argsort(values, kind="stable")
        whole = None             # its ranks when every value is in a group
        for g, (code, n_names) in codes.items():
            rows = present & (code >= 0)
            size = np.bincount(code[rows], minlength=n_names)
            big = size >= 5      # groups that can be tested
            if big.sum() < 2:
                continue
            rows &= big[code]
            if size[big].sum() == present.sum():
                whole = ranks_among(values, order, present) if whole is None else whole
                ranks = whole
            else:
                ranks = ranks_among(values, order, rows)
            size, total = size[big], np.bincount(code[rows], ranks, n_names)[big]
            spread = float(((ranks - ranks.mean()) ** 2).sum())
            if not spread:
                continue
            # Epsilon squared, the share of the spread in the ranks that the
            # groups account for; and the statistic, corrected for ties.
            share = float((size * (total / size - ranks.mean()) ** 2).sum()) / spread
            if share > 1 - 1e-9:
                continue       # fixed for each group (a rep's quota): not an outcome
            stat = (len(ranks) - 1) * share
            found.append((share, stat, float(scipy_stats.chi2.sf(stat, len(size) - 1)),
                          m, g, len(size)))
    if not found:
        return [], 0, 0
    adjusted = bh_adjust([f[2] for f in found])
    different = [q < FDR_Q for q in adjusted]
    out = []
    for i in sorted(range(len(found)), key=lambda i: -found[i][0])[:MAX_LISTED]:
        share, stat, _p, m, g, n_groups = found[i]
        table = (df[[m, g]].dropna().groupby(g, observed=True)[m]
                 .agg(["size", "mean", "median", "std"]))
        table = table[table["size"] >= 5]
        res = GroupComparisonResult(
            numeric_col=m, group_col=g, n_groups=n_groups, test_used="Kruskal-Wallis",
            statistic=round(stat, 4), p_value=round(float(adjusted[i]), 6),
            is_significant=bool(different[i]), effect_size=round(share, 4),
            effect_label=("Negligible" if share < 0.01 else "Small" if share < 0.06
                          else "Medium" if share < 0.14 else "Large"),
            group_stats={str(k): {"n": int(r["size"]), "mean": round(float(r["mean"]), 4),
                                  "median": round(float(r["median"]), 4),
                                  "std": round(float(r["std"]), 4)}
                         for k, r in table.iterrows()})
        _describe_group_comparison(res)
        out.append(res)
    return out, len(found), sum(different)


def _describe_group_comparison(res: GroupComparisonResult) -> None:
    from app.engines.chart_exporter import fmt_pair
    p_txt = "adjusted p" + p_eq(res.p_value)
    if not res.is_significant:
        res.interpretation = (
            "'{}' does not differ between the {} '{}' groups by more than chance "
            "({}).".format(res.numeric_col, res.n_groups, res.group_col, p_txt))
        return
    if res.effect_label == "Negligible":
        # With enough rows a difference nobody would notice is "significant".
        res.interpretation = (
            "'{}' is nearly the same in the {} '{}' groups: they differ by more than "
            "chance ({}), but too little to matter.".format(
                res.numeric_col, res.n_groups, res.group_col, p_txt))
        return
    # The test compares typical values; a scale of a few whole numbers can
    # have the same median in every group, and then the averages say it.
    stats = res.group_stats
    key, word = ("median", "Typical")
    if len({s["median"] for s in stats.values()}) == 1:
        key, word = ("mean", "Average")
    high = max(stats, key=lambda g: stats[g][key])
    low = min(stats, key=lambda g: stats[g][key])
    shown_high, shown_low = fmt_pair(stats[high][key], stats[low][key])
    res.interpretation = (
        "{} '{}' is highest in '{}' ({}) and lowest in '{}' ({}) of the {} '{}' groups, "
        "a gap larger than chance ({}).".format(
            word, res.numeric_col, high, shown_high, low, shown_low,
            res.n_groups, res.group_col, p_txt))


# ══════════════════════════════════════════════════════════
#  MULTICOLLINEARITY — VIF
# ══════════════════════════════════════════════════════════

# A column the others determine completely (a copy, a total beside its parts)
# has an infinite VIF, which cannot be sent to the page and stopped it.
MAX_VIF = 1000.0
# Fewer rows than this beyond the number of columns, and columns of plain
# noise explain each other.
SPARE_ROWS = 10


def analyze_vif(df: pd.DataFrame, measures: Optional[List[str]] = None
                ) -> List[MulticollinearityResult]:
    """
    Variance Inflation Factor for numeric columns.
    VIF > 10 = serious multicollinearity.

    The diagonal of the inverse of the correlation matrix, which is what a
    regression of each column on the others gives; fitting those on every row
    took 8 s for 30 columns of 250,000 rows. The hair added to the matrix's
    diagonal keeps it invertible when columns determine each other, and
    changes a VIF of 1,000 by less than one.

    Of rows that follow each other in time it is the changes that are
    compared: rainfall "repeated" the sales of a shop because both went up.
    """
    from app.services.time_steps import steps_of
    if measures is None:
        measures = list(df.select_dtypes(include="number").columns)
    steps = steps_of(df)
    X = steps.changes(df, measures) if steps is not None else df[measures].astype(float)
    # A column with no values or a single value has no variance to share.
    num_cols = [c for c in measures if X[c].nunique(dropna=True) > 1]
    # Twelve rows are explained by any eleven columns, whatever they hold.
    if len(num_cols) < 2 or len(X) - len(num_cols) < SPARE_ROWS:
        return []
    X = X[num_cols]
    R = np.corrcoef(X.fillna(X.median()).to_numpy(), rowvar=False)
    inverse = np.linalg.inv(R + 1e-8 * np.eye(len(num_cols)))

    results = []
    for col, vif in zip(num_cols, np.clip(np.diag(inverse), 1.0, MAX_VIF)):
        if vif < 5:
            verdict, interp = "OK", "No multicollinearity issue."
        elif vif < 10:
            verdict, interp = "Moderate", "Some correlation with other features — monitor."
        elif vif < 20:
            verdict, interp = "High", "High multicollinearity — consider removing or combining."
        elif vif < MAX_VIF:
            verdict, interp = "Severe", "Severe multicollinearity — remove from model."
        else:
            verdict, interp = "Severe", "The other columns determine it: it adds nothing to them."
        results.append(MulticollinearityResult(
            feature=col, vif=round(float(vif), 2), verdict=verdict, interpretation=interp))
    return sorted(results, key=lambda x: x.vif, reverse=True)


# ══════════════════════════════════════════════════════════
#  TIME SERIES
# ══════════════════════════════════════════════════════════

def analyze_time_series(
    df: pd.DataFrame, date_col: str, value_col: str,
) -> TimeSeriesResult:
    """Whether the measure moves over time, by the test the report uses, and
    the ADF stationarity test of its monthly averages.

    That test needs years of months: of 10 to 24 it called half of all series
    of plain noise "not stationary", and one random walk in four stationary."""
    from app.services.stat_guards import fit_trend

    result = TimeSeriesResult(column=value_col, date_col=date_col)

    try:
        ts = (df.set_index(date_col)[value_col]
                .resample(MONTH_END).mean()
                .dropna())

        if len(ts) >= 60 and ts.nunique() > 1:
            from statsmodels.tsa.stattools import adfuller
            adf_out        = adfuller(ts.values, autolag="AIC")
            result.adf_stat = round(float(adf_out[0]), 4)
            result.adf_p    = round(float(adf_out[1]), 6)
            result.is_stationary = result.adf_p < 0.05

        t = fit_trend(df[date_col], df[value_col])
        if t is None:
            result.interpretation = ("The dates cover too few days, or too few records, to "
                                     "see a trend.")
            return result
        result.trend = ("No significant trend" if not t.moved else
                        "Upward trend" if t.last > t.first else "Downward trend")

        # One plain statement. "Downward trend | Stationary — mean and
        # variance are stable over time" contradicted itself: the
        # stationarity test is about the wiggles around a trend.
        every = {"month": "monthly", "week": "weekly", "day": "daily"}[t.unit]
        if not t.moved:
            result.interpretation = ("Over {} {}s the {} average moves up and down with no "
                                     "lasting trend.".format(t.periods, t.unit, every))
        else:
            from app.engines.chart_exporter import fmt_pair
            first, last = fmt_pair(t.first, t.last)
            result.interpretation = (
                "Over {} {u}s the {} average trends {}: {} in the first {} {u}s, {} in the last "
                "{} {u}s.".format(t.periods, every, "up" if t.last > t.first else "down",
                                  first, t.ends, last, t.ends, u=t.unit))

    except Exception:
        logger.warning("trend of '%s' could not be worked out", value_col, exc_info=True)
        result.interpretation = "The trend of this measure could not be worked out."

    return result


# ══════════════════════════════════════════════════════════
#  KEY FINDINGS GENERATOR
# ══════════════════════════════════════════════════════════

def _generate_key_findings(report: "EDAReport") -> List[str]:
    findings = []

    # Non-normal columns
    measures = set(report.numeric_cols)
    # Whether a column is "normal" is a choice of test for the analysis,
    # made automatically; it is not a finding for the reader.

    # High outlier columns
    outlier_cols = [
        (col, r.outlier_pct) for col, r in report.univariate.items()
        if r.outlier_pct and r.outlier_pct > 5 and col in measures
    ]
    if outlier_cols:
        worst = max(outlier_cols, key=lambda x: x[1])
        findings.append(
            "'{}' has the most unusual values: {:.0f}% of them sit far from the rest. "
            "Check a few before trusting its averages.".format(*worst)
        )

    # Skewed columns
    skewed = [
        col for col, r in report.univariate.items()
        if r.skewness and abs(r.skewness) > 2 and col in measures
    ]
    if skewed:
        findings.append(
            "{} {} a long tail of large values, so {} median describes a typical "
            "record better than {} average.".format(
                ", ".join("'{}'".format(c) for c in skewed[:3]),
                "has" if len(skewed) == 1 else "have",
                "its" if len(skewed) == 1 else "their", "its" if len(skewed) == 1 else "their"))

    # Relationships and differences large enough to matter, leaving out pairs
    # that follow from what the columns are (a price and a revenue).
    from app.engines.story_engine import is_obvious_pair
    for r in report.correlations:
        if (r.is_significant and 0.5 <= abs(r.statistic) < 0.99
                and not is_obvious_pair(r.col_a, r.col_b)):
            findings.append("'{}' and '{}' {} closely (r={:.2f}).".format(
                r.col_a, r.col_b,
                "rise and fall together" if r.statistic > 0 else "move in opposite directions",
                r.statistic))
            break
    for g in report.group_comparisons:
        if g.is_significant and g.effect_label != "Negligible":
            findings.append(g.interpretation)
            break

    # VIF issues
    severe_vif = [r for r in report.multicollinearity if r.vif >= 10]
    if severe_vif:
        findings.append(
            "{} largely repeat{} what other columns already say; a model gains little "
            "from having all of them.".format(
                ", ".join("'{}'".format(r.feature) for r in severe_vif[:3]),
                "s" if len(severe_vif) == 1 else ""))

    return findings


# ══════════════════════════════════════════════════════════
#  MAIN ENTRY POINT
# ══════════════════════════════════════════════════════════

MAX_DESCRIBED = 30


def run_eda(df: pd.DataFrame) -> EDAReport:
    """
    Full EDA pipeline, on every row.

    It looked at 50,000 rows picked at random from a longer table and gave
    their counts of rows, blanks, unusual and distinct values, their lowest
    and highest, as the table's; and a row number with gaps in it no longer
    looked like one, so it was analysed as a measure.
    """
    # Measures only: identifiers, flags and the month a row belongs to are
    # not quantities, and an ID sorted by date reads as a "trend".
    from app.engines.domains.base import (
        group_columns, is_id_column, labels_as_text, measure_columns)
    df = labels_as_text(df)
    num_cols  = measure_columns(df)
    cat_cols  = [c for c in text_columns(df) if not is_id_column(c, df[c])]
    dt_cols   = df.select_dtypes(include="datetime").columns.tolist()

    report = EDAReport(
        n_rows=len(df), n_cols=len(df.columns),
        numeric_cols=num_cols, categorical_cols=cat_cols,
        datetime_cols=dt_cols,
    )

    # 1. Univariate
    if len(df.columns) > MAX_DESCRIBED:
        report.warnings.append("The first {} of {} columns are described one by one; the "
                               "relationships and group differences below cover all of "
                               "them.".format(MAX_DESCRIBED, len(df.columns)))
    for col in df.columns[:MAX_DESCRIBED]:
        try:
            r = analyze_univariate(df[col])
            if is_id_column(col, df[col]):
                # An ID's "distribution" (kurtosis of employee numbers) is
                # meaningless; say what the column is instead.
                r.interpretation = ("An identifier: it names records, so its values are "
                                    "not analysed.")
                for attr in ("kurtosis_label", "normality_verdict", "recommended_method",
                             "skew_label"):
                    if hasattr(r, attr):
                        setattr(r, attr, "")
            report.univariate[col] = r
        except Exception:
            logger.warning("run_eda: suppressed exception", exc_info=True)
            continue

    # 2. Relationships between measures
    try:
        report.correlations, report.pairs_tested, report.pairs_linked = \
            analyze_relationships(df, num_cols)
    except Exception:
        logger.warning("run_eda: suppressed exception", exc_info=True)

    # 3. Measures across groups
    groupings = group_columns(df)
    varying = [c for c in num_cols if df[c].nunique(dropna=True) > 1]
    try:
        report.group_comparisons, report.groups_tested, report.groups_different = \
            compare_groups(df, varying, groupings)
    except Exception:
        logger.warning("run_eda: suppressed exception", exc_info=True)

    # 4. Multicollinearity
    if len(num_cols) >= 2:
        try:
            report.multicollinearity = analyze_vif(df, num_cols)
        except Exception:
            logger.warning("run_eda: suppressed exception", exc_info=True)

    # 5. Time series
    if dt_cols and num_cols:
        # The date things happened on: a trend over dates of birth is none.
        from app.services.columns import event_date
        when = event_date(df)
        for num_col in num_cols[:2] if when else []:
            report.time_series.append(analyze_time_series(df, when, num_col))

    # 6. Key findings
    report.key_findings = _generate_key_findings(report)

    return report

