import logging
import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


from app.services.stat_guards import p_eq  # noqa: E402

from app.services.dtypes import text_columns


@dataclass
class ColumnStats:
    name: str
    dtype: str
    # Descriptive
    mean: Optional[float] = None
    median: Optional[float] = None
    std: Optional[float] = None
    variance: Optional[float] = None
    min_val: Optional[float] = None
    max_val: Optional[float] = None
    range_val: Optional[float] = None
    q1: Optional[float] = None
    q3: Optional[float] = None
    iqr: Optional[float] = None
    # Distribution shape
    skewness: Optional[float] = None
    skew_label: Optional[str] = None   # "right-skewed", "left-skewed", "symmetric"
    kurtosis: Optional[float] = None
    kurtosis_label: Optional[str] = None  # "leptokurtic", "platykurtic", "mesokurtic"
    # Normality
    is_normal: Optional[bool] = None
    normality_label: Optional[str] = None  # "Normal", "Non-Normal"
    # Outliers
    outlier_count_iqr: int = 0
    outlier_count_zscore: int = 0
    outlier_pct: float = 0.0
    # Missing
    missing_count: int = 0
    missing_pct: float = 0.0
    # Categorical specific
    unique_count: int = 0
    top_value: Optional[str] = None
    top_value_pct: Optional[float] = None
    cardinality_label: Optional[str] = None  # "low", "medium", "high"


@dataclass
class CorrelationInsight:
    """Spearman's rank correlation of two measures, the one every page, chart
    and report quotes, so that no two of them give a pair different figures."""
    col_a: str
    col_b: str
    r: float
    p_value: float     # adjusted for every pair tested
    is_significant: bool
    strength: str      # "strong", "moderate", "weak"
    direction: str     # "positive", "negative"
    label: str         # human-readable
    step: str = ""     # "month": of the changes from one month to the next


@dataclass
class DatasetStats:
    rows: int
    cols: int
    numeric_cols: List[str]
    categorical_cols: List[str]
    datetime_cols: List[str]
    # Excluded on purpose, not dropped: identifiers have no meaningful
    # mean, spread or correlation.
    identifier_cols: List[str] = field(default_factory=list)
    column_stats: Dict[str, ColumnStats] = field(default_factory=dict)
    correlations: List[CorrelationInsight] = field(default_factory=list)   # the strongest


def analyze(df: pd.DataFrame) -> DatasetStats:
    """
    Full statistical analysis of a DataFrame.
    Runs proper stats — not just describe().
    """
    # Measures only — identifiers were correlated with everything ("weak
    # negative correlation between employee_id and tenure_years"), and a
    # flag's "mean" is a proportion, described elsewhere.
    from app.engines.domains.base import is_id_column, labels_as_text, measure_columns
    df = labels_as_text(df)
    id_cols   = [c for c in df.columns if is_id_column(c, df[c])]
    num_cols  = measure_columns(df)
    cat_cols  = [c for c in text_columns(df) if c not in id_cols]
    dt_cols   = df.select_dtypes(include="datetime").columns.tolist()

    ds = DatasetStats(
        rows=len(df), cols=len(df.columns),
        numeric_cols=num_cols,
        categorical_cols=cat_cols,
        datetime_cols=dt_cols,
        identifier_cols=id_cols,
    )

    # ── Per-column stats ───────────────────────────────────
    for col in num_cols:
        ds.column_stats[col] = _numeric_stats(df[col], col)

    for col in cat_cols:
        ds.column_stats[col] = _categorical_stats(df[col], col)

    ds.correlations = _correlation_analysis(df)
    return ds


def _numeric_stats(s: pd.Series, name: str) -> ColumnStats:
    cs = ColumnStats(name=name, dtype=str(s.dtype))
    clean = s.dropna()
    n = len(clean)

    cs.missing_count = int(s.isna().sum())
    cs.missing_pct   = round(cs.missing_count / max(len(s), 1) * 100, 1)
    cs.unique_count  = int(s.nunique())

    if n < 3:
        return cs

    # ── Descriptive ───────────────────────────────────────
    cs.mean     = round(float(clean.mean()), 4)
    cs.median   = round(float(clean.median()), 4)
    cs.std      = round(float(clean.std()), 4)
    cs.variance = round(float(clean.var()), 4)
    cs.min_val  = round(float(clean.min()), 4)
    cs.max_val  = round(float(clean.max()), 4)
    cs.range_val = round(cs.max_val - cs.min_val, 4)
    cs.q1       = round(float(clean.quantile(0.25)), 4)
    cs.q3       = round(float(clean.quantile(0.75)), 4)
    cs.iqr      = round(cs.q3 - cs.q1, 4)

    # ── Skewness ──────────────────────────────────────────
    skew = float(clean.skew())
    cs.skewness = round(skew, 4)
    if skew > 1:
        cs.skew_label = "heavily right-skewed"
    elif skew > 0.5:
        cs.skew_label = "moderately right-skewed"
    elif skew < -1:
        cs.skew_label = "heavily left-skewed"
    elif skew < -0.5:
        cs.skew_label = "moderately left-skewed"
    else:
        cs.skew_label = "approximately symmetric"

    # ── Kurtosis ──────────────────────────────────────────
    kurt = float(clean.kurtosis())  # excess kurtosis
    cs.kurtosis = round(kurt, 4)
    if kurt > 1:
        cs.kurtosis_label = "leptokurtic (heavy tails)"
    elif kurt < -1:
        cs.kurtosis_label = "platykurtic (light tails)"
    else:
        cs.kurtosis_label = "mesokurtic (normal-like tails)"

    # ── Normality test ────────────────────────────────────
    from app.engines.eda_engine import normality
    tests = normality(clean)
    cs.is_normal       = tests["is_normal"]
    cs.normality_label = "Normal" if cs.is_normal else "Non-Normal"

    # ── Outliers — the report's one rule (skew-adjusted fences) ──
    from app.engines import outliers as _outliers
    cs.outlier_count_iqr = _outliers.count(clean)

    # ── Outliers — Z-score (|z| > 3) ──────────────────────
    if cs.std and cs.std > 0:
        z_scores = np.abs((clean - cs.mean) / cs.std)
        cs.outlier_count_zscore = int((z_scores > 3).sum())

    cs.outlier_pct = round(cs.outlier_count_iqr / max(n, 1) * 100, 1)

    return cs


def _categorical_stats(s: pd.Series, name: str) -> ColumnStats:
    cs = ColumnStats(name=name, dtype=str(s.dtype))
    n  = len(s)

    cs.missing_count = int(s.isna().sum())
    cs.missing_pct   = round(cs.missing_count / max(n, 1) * 100, 1)
    cs.unique_count  = int(s.nunique())

    vc = s.value_counts()
    if len(vc) > 0:
        cs.top_value     = str(vc.index[0])[:40]
        cs.top_value_pct = round(vc.iloc[0] / max(n, 1) * 100, 1)

    uniq_pct = cs.unique_count / max(n, 1)
    if uniq_pct > 0.8:
        cs.cardinality_label = "high (likely ID/free text)"
    elif cs.unique_count <= 10:
        cs.cardinality_label = "low (good for grouping)"
    else:
        cs.cardinality_label = "medium"

    return cs


MAX_PAIRS = 200


def _correlation_analysis(df: pd.DataFrame) -> List[CorrelationInsight]:
    """The strongest pairs, of all of them: it looked at the first twelve
    measures only, and quoted Pearson's r where the report shows Spearman's."""
    from app.engines.domains.base import correlations, from_one_to_the_next
    out = []
    for e in correlations(df, min_r=0.0)[:MAX_PAIRS]:
        said = ("{} {} correlation" if e["significant"] else "No reliable correlation").format(
            e["strength"].title(), e["direction"])
        out.append(CorrelationInsight(
            col_a=e["col_a"], col_b=e["col_b"], r=e["r"], p_value=e["q"],
            is_significant=e["significant"], strength=e["strength"], direction=e["direction"],
            label="{} between '{}' and '{}'{} (r={:.2f}, adjusted p{})".format(
                said, e["col_a"], e["col_b"], from_one_to_the_next(e), e["r"], p_eq(e["q"])),
            step=e["step"]))
    return out
