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
from scipy.stats import (
    shapiro, normaltest, kstest, anderson,
    ttest_ind, mannwhitneyu, f_oneway, kruskal,
    chi2_contingency, pointbiserialr, spearmanr, pearsonr,
    levene, bartlett
)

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
    test_used:       str   # ANOVA or Kruskal-Wallis
    statistic:       float
    p_value:         float
    is_significant:  bool
    effect_size:     Optional[float] = None
    effect_label:    Optional[str]   = None
    group_stats:     Dict = field(default_factory=dict)
    interpretation:  str = ""
    post_hoc:        List[str] = field(default_factory=list)


@dataclass
class MulticollinearityResult:
    feature:         str
    vif:             float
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
    trend_slope:     Optional[float] = None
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
    correlations:    List[BivariateResult]       = field(default_factory=list)
    group_comparisons: List[GroupComparisonResult] = field(default_factory=list)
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


def _entropy(series: pd.Series) -> float:
    """Shannon entropy — measures diversity of categories."""
    vc   = series.value_counts(normalize=True)
    return float(-np.sum(vc * np.log2(vc + 1e-10)))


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
        result.entropy     = round(_entropy(clean), 4)
        uniq_pct           = clean.nunique() / n
        if uniq_pct > 0.8:
            result.interpretation = (
                "A different value on almost every row ({:,} of {:,}), so it names "
                "records rather than grouping them.".format(clean.nunique(), n))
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
                    result.top_value, result.top_pct, clean.nunique() - 1))
        else:
            result.interpretation = (
                "{} values; the most common is '{}' ({:.0f}% of rows).".format(
                    clean.nunique(), result.top_value, result.top_pct or 0))
        return result

    # ── Dates ─────────────────────────────────────────────
    # A date column is not a quantity; it used to reach the numeric branch,
    # fail on astype(float), and drop out of the table without a word.
    if pd.api.types.is_datetime64_any_dtype(series):
        lo, hi = clean.min(), clean.max()
        result.interpretation = "Dates from {} to {} ({:,} distinct).".format(
            lo.date(), hi.date(), clean.nunique())
        return result

    # ── Numeric ───────────────────────────────────────────
    s = clean.astype(float)
    if s.nunique() == 1:
        result.mean = result.median = float(s.iloc[0])
        result.interpretation = "Every value is {:,.6g}, so there is nothing to analyse.".format(
            float(s.iloc[0]))
        return result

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

    # Normality tests
    sample = s.sample(min(n, 5000), random_state=42)
    try:
        sw_stat, sw_p = shapiro(sample)
        result.shapiro_stat = round(float(sw_stat), 6)
        result.shapiro_p    = round(float(sw_p), 6)
    except Exception:
        logger.warning("analyze_univariate: suppressed exception", exc_info=True)

    try:
        da_stat, da_p = normaltest(s)
        result.dagostino_stat = round(float(da_stat), 6)
        result.dagostino_p    = round(float(da_p), 6)
    except Exception:
        logger.warning("analyze_univariate: suppressed exception", exc_info=True)

    try:
        ad_result = anderson(sample, dist="norm")
        result.anderson_stat     = round(float(ad_result.statistic), 6)
        result.anderson_critical = round(float(ad_result.critical_values[2]), 6)
    except Exception:
        logger.warning("analyze_univariate: suppressed exception", exc_info=True)

    # Consensus normality — majority of tests
    normal_votes = 0
    total_votes  = 0
    if result.shapiro_p is not None:
        total_votes += 1
        if result.shapiro_p > 0.05:
            normal_votes += 1
    if result.dagostino_p is not None:
        total_votes += 1
        if result.dagostino_p > 0.05:
            normal_votes += 1
    if result.anderson_stat is not None and result.anderson_critical is not None:
        total_votes += 1
        if result.anderson_stat < result.anderson_critical:
            normal_votes += 1

    result.is_normal = (normal_votes / max(total_votes, 1)) >= 0.5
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
        fmt(result.median), fmt(float(s.quantile(0.25))), fmt(float(s.quantile(0.75))))]
    if rel_diff > 0.1:
        parts.append("The average, {}, is pulled {} by a few {} values, so quote the "
                     "median.".format(fmt(result.mean), "up" if result.mean > result.median
                                      else "down",
                                      "large" if result.mean > result.median else "small"))
    if result.outlier_pct > 5:
        parts.append("{:.0f}% of values sit far from the rest; check a few of them before "
                     "relying on averages.".format(result.outlier_pct))
    result.interpretation = " ".join(parts)

    return result


# ══════════════════════════════════════════════════════════
#  BIVARIATE ANALYSIS
# ══════════════════════════════════════════════════════════

def _cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """Cohen's d effect size for two groups."""
    pooled_std = np.sqrt(
        ((len(a) - 1) * a.std()**2 + (len(b) - 1) * b.std()**2)
        / (len(a) + len(b) - 2)
    )
    return float(abs(a.mean() - b.mean()) / pooled_std) if pooled_std > 0 else 0.0


def _effect_label(d: float) -> str:
    if d < 0.2:
        return "Negligible"
    elif d < 0.5:
        return "Small"
    elif d < 0.8:
        return "Medium"
    else:
        return "Large"


def analyze_bivariate_numeric(
    df: pd.DataFrame, col_a: str, col_b: str,
    is_normal_a: bool, is_normal_b: bool,
) -> BivariateResult:
    """
    Numeric vs Numeric bivariate test.
    Picks Pearson (normal) or Spearman (non-normal).
    """
    common = df[[col_a, col_b]].dropna()
    a, b   = common[col_a].values, common[col_b].values

    if len(common) < 10:
        return BivariateResult(
            col_a=col_a, col_b=col_b,
            test_name="N/A", statistic=0, p_value=1,
            is_significant=False,
            interpretation="Insufficient data.")

    if is_normal_a and is_normal_b:
        r, p       = pearsonr(a, b)
        test_name  = "Pearson Correlation"
        effect_s   = abs(r)
        effect_lbl = ("Negligible" if effect_s < 0.1 else
                      "Small" if effect_s < 0.3 else
                      "Medium" if effect_s < 0.5 else "Large")
    else:
        r, p       = spearmanr(a, b)
        test_name  = "Spearman Rank Correlation"
        effect_s   = abs(r)
        effect_lbl = ("Negligible" if effect_s < 0.1 else
                      "Small" if effect_s < 0.3 else
                      "Medium" if effect_s < 0.5 else "Large")

    res = BivariateResult(
        col_a=col_a, col_b=col_b,
        test_name=test_name,
        statistic=round(float(r), 4),
        p_value=round(float(p), 6),
        is_significant=p < 0.05,
        effect_size=round(float(effect_s), 4),
        effect_label=effect_lbl,
    )
    _describe_correlation(res)
    return res


def _describe_correlation(res: BivariateResult, adjusted: bool = False) -> None:
    """Write the text from the result's final p and significance — it is
    rewritten after the multiple-comparison correction, which used to flip
    is_significant while the text still described the raw p."""
    p_txt = "{}{}".format("adjusted p" if adjusted else "p",
                          "<0.001" if res.p_value < 0.001 else "={:.3f}".format(res.p_value))
    together = "rise together" if res.statistic > 0 else "move in opposite directions"
    if res.is_significant and res.effect_label in ("Medium", "Large"):
        res.interpretation = ("'{}' and '{}' {} (r={:.2f}, {}).".format(
            res.col_a, res.col_b, together, res.statistic, p_txt))
        res.recommendation = ("A clear link, though it does not say which one drives the "
                              "other, or whether something else drives both.")
    elif res.is_significant:
        res.interpretation = ("'{}' and '{}' {} slightly (r={:.2f}, {}).".format(
            res.col_a, res.col_b, together, res.statistic, p_txt))
        res.recommendation = "Real but small — too weak to plan around."
    else:
        res.interpretation = ("No link between '{}' and '{}' beyond chance (r={:.2f}, {}).".format(
            res.col_a, res.col_b, res.statistic, p_txt))
        res.recommendation = "Treat them as unrelated."


def analyze_group_comparison(
    df: pd.DataFrame,
    numeric_col: str,
    group_col: str,
    is_normal: bool,
) -> GroupComparisonResult:
    """
    Compare numeric column across groups.
    Uses ANOVA (normal) or Kruskal-Wallis (non-normal).
    With eta-squared effect size.
    """
    groups     = df.groupby(group_col)[numeric_col].apply(
        lambda x: x.dropna().values
    )
    groups     = {k: v for k, v in groups.items() if len(v) >= 3}
    n_groups   = len(groups)

    if n_groups < 2:
        return GroupComparisonResult(
            numeric_col=numeric_col, group_col=group_col,
            n_groups=n_groups, test_used="N/A",
            statistic=0, p_value=1, is_significant=False,
            interpretation="Need at least 2 groups with 3+ samples.")

    group_arrays = list(groups.values())

    # Choose test
    if is_normal and n_groups >= 2:
        # Check variance homogeneity first
        try:
            _, lev_p = levene(*group_arrays)
            equal_var = lev_p > 0.05
        except Exception:
            equal_var = True

        try:
            stat, p   = f_oneway(*group_arrays)
            test_name = "One-Way ANOVA"
        except Exception:
            stat, p   = kruskal(*group_arrays)
            test_name = "Kruskal-Wallis"
    else:
        stat, p   = kruskal(*group_arrays)
        test_name = "Kruskal-Wallis"

    # Eta-squared effect size
    all_values = np.concatenate(group_arrays)
    grand_mean = all_values.mean()
    ss_between = sum(len(g) * (g.mean() - grand_mean)**2 for g in group_arrays)
    ss_total   = sum((all_values - grand_mean)**2)
    eta_sq     = ss_between / ss_total if ss_total > 0 else 0
    eta_lbl    = ("Negligible" if eta_sq < 0.01 else
                  "Small" if eta_sq < 0.06 else
                  "Medium" if eta_sq < 0.14 else "Large")

    # Group stats
    group_stats = {}
    for grp, vals in groups.items():
        group_stats[str(grp)] = {
            "n":      len(vals),
            "mean":   round(float(vals.mean()), 4),
            "median": round(float(np.median(vals)), 4),
            "std":    round(float(vals.std()), 4),
        }

    sig = p < 0.05
    res = GroupComparisonResult(
        numeric_col=numeric_col, group_col=group_col,
        n_groups=n_groups, test_used=test_name,
        statistic=round(float(stat), 4),
        p_value=round(float(p), 6),
        is_significant=sig,
        effect_size=round(float(eta_sq), 4),
        effect_label=eta_lbl,
        group_stats=group_stats,
    )
    _describe_group_comparison(res)
    return res


def _describe_group_comparison(res: GroupComparisonResult, adjusted: bool = False) -> None:
    sig = res.is_significant
    p_name = "adjusted p" if adjusted else "p"
    p_txt = "{}{}".format(p_name, "<0.001" if res.p_value < 0.001
                          else "={:.2f}".format(res.p_value))
    if sig:
        res.interpretation = (
            "'{}' differs between the {} '{}' groups by more than chance would explain "
            "({}; the groups account for {:.0f}% of its variation).".format(
                res.numeric_col, res.n_groups, res.group_col, p_txt,
                (res.effect_size or 0) * 100))
    else:
        res.interpretation = (
            "'{}' does not differ between the {} '{}' groups by more than chance "
            "({}).".format(res.numeric_col, res.n_groups, res.group_col, p_txt))
    res.post_hoc = []
    if sig and res.n_groups > 2:
        res.post_hoc.append(
            "The groups are not all alike; the group averages show which ones "
            "stand apart.")
    elif sig and res.n_groups == 2:
        # Kruskal-Wallis compares typical values, so the direction comes
        # from the medians; the means can disagree when extremes differ.
        key = "median" if "Kruskal" in res.test_used else "mean"
        (g1, s1), (g2, s2) = list(res.group_stats.items())[:2]
        hi, lo = ((g1, g2) if s1[key] > s2[key] else (g2, g1))
        res.post_hoc.append(
            "'{}' has significantly higher {} '{}' than '{}' ({:.2f} vs {:.2f}).".format(
                hi, "typical" if key == "median" else "average", res.numeric_col, lo,
                max(s1[key], s2[key]), min(s1[key], s2[key])))


# ══════════════════════════════════════════════════════════
#  MULTICOLLINEARITY — VIF
# ══════════════════════════════════════════════════════════

def analyze_vif(df: pd.DataFrame) -> List[MulticollinearityResult]:
    """
    Variance Inflation Factor for numeric columns.
    VIF > 10 = serious multicollinearity.
    """
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer

    # A column with no values or a single value has no variance to share:
    # SimpleImputer drops all-empty columns (so the frame no longer matched
    # its column list and the whole section was lost), and a constant column
    # scored R^2=1 and was called "severe multicollinearity".
    num_cols = [c for c in df.select_dtypes(include="number").columns
                if df[c].nunique(dropna=True) > 1]
    if len(num_cols) < 2:
        return []

    # Prep
    X = df[num_cols].copy()
    X = pd.DataFrame(
        SimpleImputer(strategy="median").fit_transform(X),
        columns=num_cols
    )

    results = []
    for i, col in enumerate(num_cols):
        try:
            y      = X[col].values
            X_rest = X.drop(columns=[col]).values
            r2     = LinearRegression().fit(X_rest, y).score(X_rest, y)
            vif    = 1 / (1 - r2) if r2 < 1 else float("inf")
            vif    = round(float(vif), 2)

            if vif < 5:
                verdict = "OK"
                interp  = "No multicollinearity issue."
            elif vif < 10:
                verdict = "Moderate"
                interp  = "Some correlation with other features — monitor."
            elif vif < 20:
                verdict = "High"
                interp  = "High multicollinearity — consider removing or combining."
            else:
                verdict = "Severe"
                interp  = "Severe multicollinearity — remove from model."

            results.append(MulticollinearityResult(
                feature=col, vif=vif,
                verdict=verdict, interpretation=interp,
            ))
        except Exception:
            logger.warning("analyze_vif: suppressed exception", exc_info=True)
            continue

    return sorted(results, key=lambda x: x.vif, reverse=True)


# ══════════════════════════════════════════════════════════
#  TIME SERIES
# ══════════════════════════════════════════════════════════

def analyze_time_series(
    df: pd.DataFrame, date_col: str, value_col: str,
) -> TimeSeriesResult:
    """ADF stationarity test + trend detection."""
    from statsmodels.tsa.stattools import adfuller

    result = TimeSeriesResult(column=value_col, date_col=date_col)

    try:
        ts = (df.set_index(date_col)[value_col]
                .resample(MONTH_END).mean()
                .dropna())

        if len(ts) < 10:
            result.interpretation = ("Only {} months of data — at least 10 are needed to "
                                     "see a trend.".format(len(ts)))
            return result

        # ADF test
        adf_out        = adfuller(ts.values, autolag="AIC")
        result.adf_stat = round(float(adf_out[0]), 4)
        result.adf_p    = round(float(adf_out[1]), 6)
        result.is_stationary = result.adf_p < 0.05

        # Trend — linear regression on time index
        x = np.arange(len(ts))
        slope, intercept, r_val, p_val, _ = scipy_stats.linregress(x, ts.values)
        result.trend_slope = round(float(slope), 6)
        if abs(r_val) < 0.2 or p_val > 0.05:
            result.trend = "No significant trend"
        elif slope > 0:
            result.trend = "Upward trend"
        else:
            result.trend = "Downward trend"

        # One plain statement. "Downward trend | Stationary — mean and
        # variance are stable over time" contradicted itself: the
        # stationarity test is about the wiggles around a trend.
        months = len(ts)
        if result.trend == "No significant trend":
            result.interpretation = ("Over {} months the monthly average moves up and "
                                     "down with no lasting trend.".format(months))
        else:
            from app.engines.chart_exporter import fmt
            fitted = intercept + slope * np.array([0, months - 1])
            result.interpretation = (
                "Over {} months the monthly average trends {}, from about {} to {} on the "
                "fitted line.".format(months, "up" if slope > 0 else "down",
                                      fmt(float(fitted[0])), fmt(float(fitted[1]))))

    except Exception as e:
        result.interpretation = "Time series analysis failed: {}".format(str(e))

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

    # Strong correlations
    strong_corr = [
        r for r in report.correlations
        if r.is_significant and r.effect_size and r.effect_size >= 0.5
    ]
    if strong_corr:
        top = strong_corr[0]
        findings.append(
            "'{}' and '{}' {} closely (r={:.2f}).".format(
                top.col_a, top.col_b,
                "rise and fall together" if top.statistic > 0 else "move in opposite directions",
                top.statistic)
        )

    # Group differences
    sig_groups = [r for r in report.group_comparisons if r.is_significant]
    if sig_groups:
        top = sig_groups[0]
        findings.append(
            "'{}' differs between '{}' groups by more than chance would explain "
            "(p{}).".format(top.numeric_col, top.group_col, p_eq(top.p_value))
        )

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

def run_eda(df: pd.DataFrame, max_rows: int = 50_000) -> EDAReport:
    """
    Full EDA pipeline.
    Returns EDAReport with all analyses.
    """
    if len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=42).reset_index(drop=True)

    # Measures only: identifiers and booleans are not quantities, and an ID
    # sorted by date reads as a "trend".
    from app.engines.domains.base import is_id_column
    num_cols  = [c for c in df.select_dtypes(include="number").columns
                 if not pd.api.types.is_bool_dtype(df[c]) and not is_id_column(c, df[c])]
    cat_cols  = [c for c in text_columns(df) if not is_id_column(c, df[c])]
    dt_cols   = df.select_dtypes(include="datetime").columns.tolist()

    report = EDAReport(
        n_rows=len(df), n_cols=len(df.columns),
        numeric_cols=num_cols, categorical_cols=cat_cols,
        datetime_cols=dt_cols,
    )

    # 1. Univariate — all columns
    for col in df.columns[:30]:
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

    # 2. Correlations — numeric pairs. Only columns that vary: an empty
    # column was reported as "no link (r=0.00)" — a coefficient invented for
    # data that is not there — a constant one as "r=nan", and both padded
    # the multiple-testing family that real pairs are adjusted against.
    normality = {
        col: report.univariate[col].is_normal or False
        for col in num_cols if col in report.univariate
    }
    varying = [c for c in num_cols if df[c].nunique(dropna=True) > 1]
    for i in range(len(varying)):
        for j in range(i+1, min(len(varying), i+8)):
            col_a, col_b = varying[i], varying[j]
            try:
                res = analyze_bivariate_numeric(
                    df, col_a, col_b,
                    normality.get(col_a, False),
                    normality.get(col_b, False),
                )
                report.correlations.append(res)
            except Exception:
                logger.warning("run_eda: suppressed exception", exc_info=True)
                continue

    # Benjamini-Hochberg across the whole family of pairwise tests:
    # is_significant is re-decided on adjusted p, so testing many pairs
    # doesn't manufacture "significant" findings.
    if report.correlations:
        from app.services.stat_guards import FDR_Q, bh_adjust
        qvals = bh_adjust([c.p_value for c in report.correlations])
        for c, q in zip(report.correlations, qvals):
            c.is_significant = bool(q < FDR_Q)
            c.p_value = round(float(q), 6)   # store adjusted p (q-value)
            _describe_correlation(c, adjusted=True)

    report.correlations.sort(
        key=lambda x: abs(x.statistic), reverse=True
    )

    # 3. Group comparisons — top numeric vs top categorical
    useful_cats = [c for c in cat_cols if 2 <= df[c].nunique() <= 15]
    for cat in useful_cats[:3]:
        for num in varying[:3]:
            try:
                res = analyze_group_comparison(
                    df, num, cat, normality.get(num, False)
                )
                report.group_comparisons.append(res)
            except Exception:
                logger.warning("run_eda: suppressed exception", exc_info=True)
                continue

    # The same correction for the group comparisons, which are also a family.
    tested = [g for g in report.group_comparisons if g.test_used != "N/A"]
    if tested:
        from app.services.stat_guards import FDR_Q, bh_adjust
        for g, q in zip(tested, bh_adjust([g.p_value for g in tested])):
            g.is_significant = bool(q < FDR_Q)
            g.p_value = round(float(q), 6)
            _describe_group_comparison(g, adjusted=True)

    # 4. Multicollinearity
    if len(num_cols) >= 2:
        try:
            report.multicollinearity = analyze_vif(df[num_cols])
        except Exception:
            logger.warning("run_eda: suppressed exception", exc_info=True)

    # 5. Time series
    if dt_cols and num_cols:
        for dt_col in dt_cols[:1]:
            for num_col in num_cols[:2]:
                try:
                    res = analyze_time_series(df, dt_col, num_col)
                    report.time_series.append(res)
                except Exception:
                    logger.warning("run_eda: suppressed exception", exc_info=True)
                    continue

    # 6. Key findings
    report.key_findings = _generate_key_findings(report)

    return report

