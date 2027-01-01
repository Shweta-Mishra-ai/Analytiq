"""
core/data_profiler.py
=====================
Production-grade data profiling engine.
Handles ALL dataset types: HR, Ecommerce, Finance, Healthcare, General.
Robust against: mixed types, inf values, large files, dirty data.
NO Streamlit imports.
"""
import logging
import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

from app.engines.outliers import HEAVY_SKEW  # noqa: E402


# ══════════════════════════════════════════════════════════
#  DATA CLASSES
# ══════════════════════════════════════════════════════════

from app.services.dtypes import text_columns
from app.services.columns import PLANS, named
from app.services.duplicates import repeated_rows
from app.services.wording import agree, count


@dataclass
class ColumnProfile:
    name:             str
    dtype:            str
    inferred_type:    str      # "numeric", "categorical", "datetime", "id", "constant", "text"

    # Completeness
    missing_count:    int
    missing_pct:      float

    # Uniqueness
    unique_count:     int
    unique_pct:       float
    is_id_like:       bool
    is_constant:      bool

    # Numeric stats (None for non-numeric)
    mean:             Optional[float] = None
    median:           Optional[float] = None
    std:              Optional[float] = None
    min_val:          Optional[float] = None
    max_val:          Optional[float] = None
    q25:              Optional[float] = None
    q75:              Optional[float] = None
    skewness:         Optional[float] = None
    has_outliers:     bool = False
    outlier_count:    int  = 0
    outlier_pct:      float = 0.0
    far_outliers:     int  = 0       # beyond Tukey's far fences as well

    # Categorical stats
    top_value:        Optional[str]  = None
    top_value_pct:    Optional[float] = None
    value_counts:     Dict = field(default_factory=dict)

    # Samples
    sample_values:    List = field(default_factory=list)
    stats:            Dict = field(default_factory=dict)

    # Quality
    quality_score:    float = 100.0
    quality_issues:   List[str] = field(default_factory=list)


@dataclass
class DatasetProfile:
    rows:                  int
    cols:                  int
    total_cells:           int
    missing_cells:         int
    missing_pct:           float
    duplicate_rows:        int
    duplicate_pct:         float
    overall_quality_score: float
    column_profiles:       List[ColumnProfile]
    numeric_cols:          List[str]
    categorical_cols:      List[str]
    datetime_cols:         List[str]
    id_cols:               List[str]
    constant_cols:         List[str]
    high_missing_cols:     List[str]    # >30% missing
    high_outlier_cols:     List[str]    # >10% outliers
    recommendations:       List[str]
    # Summary for quick access
    n_issues:              int = 0
    data_quality_grade:    str = "A"    # A/B/C/D/F
    # Rows equal to another one without being a copy of it (duplicates.py).
    alike_rows:            int = 0


# ══════════════════════════════════════════════════════════
#  SAFE NUMERIC EXTRACTION
# ══════════════════════════════════════════════════════════

def _safe_numeric_array(s: pd.Series) -> np.ndarray:
    """
    Extract clean float64 numpy array from any series.
    Removes: NaN, inf, -inf, non-numeric.
    Safe for ALL data types including mixed columns.
    """
    try:
        # Force numeric conversion
        arr = pd.to_numeric(s, errors="coerce").values.astype(float)
        # Remove NaN and infinite
        arr = arr[np.isfinite(arr)]
        return arr
    except Exception:
        return np.array([], dtype=float)


def _safe_percentile(arr: np.ndarray, q: float) -> Optional[float]:
    """Safe percentile — returns None if array too small."""
    try:
        if len(arr) < 4:
            return None
        return float(np.percentile(arr, q))
    except Exception:
        return None


# ══════════════════════════════════════════════════════════
#  COLUMN TYPE INFERENCE
# ══════════════════════════════════════════════════════════

def _infer_column_type(s: pd.Series) -> str:
    """
    Infer semantic column type beyond dtype.
    Returns: "numeric", "categorical", "datetime", "id", "constant", "text", "binary"
    """
    n      = len(s)
    unique = s.nunique(dropna=True)

    if unique <= 1:
        return "constant"

    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"

    if pd.api.types.is_bool_dtype(s):
        return "binary"

    if pd.api.types.is_numeric_dtype(s):
        if unique == 2:
            return "binary"
        # Numeric ID detection — strict rules
        if unique / max(n, 1) > 0.95 and n > 50:
            # The rule every page shares. Parts of names decided here:
            # "monkey_count" held "key", "paid_amount" "id_".
            from app.engines.domains.base import is_id_column
            if is_id_column(s.name, s):
                return "id"
        return "numeric"

    # Object/string columns
    if unique / max(n, 1) > 0.85 and n > 50:
        # URL/link columns are always ID-like
        from app.services.columns import named
        if named(s.name, "url", "link", "href", "img", "image", "photo", "thumbnail", "src",
                 "path", "uri"):
            return "id"
        sample  = s.dropna().astype(str).head(30)
        avg_len = float(sample.str.len().mean())
        # Short strings with high uniqueness → ID codes
        if avg_len < 20:
            return "id"
        # Long strings → free text
        return "text"

    if unique <= 50:
        return "categorical"

    return "text"


# ══════════════════════════════════════════════════════════
#  COLUMN PROFILER
# ══════════════════════════════════════════════════════════

def _profile_column(df: pd.DataFrame, col: str) -> ColumnProfile:
    """
    Full profile of one column.
    Robust: never crashes regardless of data type or quality.
    """
    s = df[col]
    n = len(s)

    missing     = int(s.isnull().sum())
    missing_pct = round(missing / max(n, 1) * 100, 1)
    unique      = int(s.nunique(dropna=True))
    unique_pct  = round(unique / max(n, 1) * 100, 1)
    inferred    = _infer_column_type(s)

    # ── Default values ─────────────────────────────────────
    mean = median = std = min_val = max_val = None
    q25 = q75 = skewness = None
    has_outliers  = False
    outlier_count = 0
    outlier_pct   = 0.0
    far_outliers  = 0
    top_value     = None
    top_value_pct = None
    value_counts  = {}
    stats         = {}
    quality_issues = []

    # ── Numeric analysis ───────────────────────────────────
    if inferred in ("numeric", "binary") and pd.api.types.is_numeric_dtype(s):
        arr = _safe_numeric_array(s)

        if len(arr) >= 4:
            mean    = round(float(np.mean(arr)), 6)
            median  = round(float(np.median(arr)), 6)
            std     = round(float(np.std(arr, ddof=1)), 6) if len(arr) > 1 else 0.0
            min_val = round(float(np.min(arr)), 6)
            max_val = round(float(np.max(arr)), 6)

            q25_v = _safe_percentile(arr, 25)
            q75_v = _safe_percentile(arr, 75)

            if q25_v is not None and q75_v is not None:
                q25 = round(q25_v, 6)
                q75 = round(q75_v, 6)
                iqr = q75_v - q25_v

                # Outliers by the one rule every section uses (skew-adjusted
                # fences; a common level is never an outlier).
                if iqr > 0:
                    from app.engines import outliers as _outliers
                    outlier_count = _outliers.count(pd.Series(arr))
                    has_outliers  = outlier_count > 0
                    outlier_pct   = round(outlier_count / max(n, 1) * 100, 1)
                    if outlier_pct > 5:
                        far_outliers = _outliers.count(pd.Series(arr), 3.0)

            # Skewness
            try:
                if std and std > 0:
                    skewness = round(float(pd.Series(arr).skew()), 4)
            except Exception:
                logger.warning("_profile_column: suppressed exception", exc_info=True)

            stats = {
                "mean":   mean,   "median": median,
                "std":    std,    "min":    min_val,
                "max":    max_val,"q25":    q25,
                "q75":    q75,    "skew":   skewness,
            }

        # Quality issues for numeric
        if missing_pct > 0:
            quality_issues.append("{:.1f}% missing".format(missing_pct))
        if outlier_pct > 10:
            quality_issues.append("{:.1f}% outliers".format(outlier_pct))
        if skewness and abs(skewness) > 2:
            quality_issues.append("heavily skewed ({:.1f})".format(skewness))

    # ── Categorical analysis ───────────────────────────────
    elif inferred in ("categorical", "id", "text", "constant"):
        try:
            vc = s.value_counts(dropna=True)
            if len(vc) > 0:
                top_value     = str(vc.index[0])[:50]
                top_value_pct = round(vc.iloc[0] / max(n - missing, 1) * 100, 1)
                # Store value counts for low-cardinality columns
                if unique <= 20:
                    value_counts = {
                        str(k): int(v)
                        for k, v in vc.head(20).items()
                    }
        except Exception:
            logger.warning("_profile_column: suppressed exception", exc_info=True)

        if missing_pct > 0:
            quality_issues.append("{:.1f}% missing".format(missing_pct))
        if inferred == "constant":
            quality_issues.append("constant value — no variance")
        if inferred == "id":
            quality_issues.append("ID column — exclude from analysis")

    # ── Datetime analysis ──────────────────────────────────
    elif inferred == "datetime":
        try:
            clean_dt = s.dropna()
            if len(clean_dt) > 0:
                min_val = None  # datetimes handled differently
                stats["min_date"] = str(clean_dt.min())
                stats["max_date"] = str(clean_dt.max())
                stats["date_range_days"] = (clean_dt.max() - clean_dt.min()).days
        except Exception:
            logger.warning("_profile_column: suppressed exception", exc_info=True)

    # ── Quality score ──────────────────────────────────────
    score = 100.0
    score -= (missing_pct / 100) * 50          # missing: up to -50
    if has_outliers:
        score -= min(outlier_pct * 0.5, 15)    # outliers: up to -15
    if unique <= 1 and n > 1:
        score -= 20                             # constant: -20
    if inferred == "id":
        score = min(score, 80)                  # ID cols capped at 80
    score = max(0.0, round(score, 1))

    # Safe sample values
    try:
        sample_raw = s.dropna().unique()[:5]
        sample_values = [str(v)[:50] for v in sample_raw.tolist()]
    except Exception:
        sample_values = []

    return ColumnProfile(
        name=col,
        dtype=str(s.dtype),
        inferred_type=inferred,
        missing_count=missing,
        missing_pct=missing_pct,
        unique_count=unique,
        unique_pct=unique_pct,
        is_id_like=(inferred == "id"),
        is_constant=(inferred == "constant"),
        mean=mean, median=median, std=std,
        min_val=min_val, max_val=max_val,
        q25=q25, q75=q75, skewness=skewness,
        has_outliers=has_outliers,
        outlier_count=outlier_count,
        outlier_pct=outlier_pct,
        far_outliers=far_outliers,
        top_value=top_value,
        top_value_pct=top_value_pct,
        value_counts=value_counts,
        sample_values=sample_values,
        stats=stats,
        quality_score=score,
        quality_issues=quality_issues,
    )


# ══════════════════════════════════════════════════════════
#  RECOMMENDATIONS ENGINE
# ══════════════════════════════════════════════════════════

def _missing_measures(df: pd.DataFrame) -> List[str]:
    """One line for each measure missing on 10% or more of rows, naming the
    group the gaps concentrate in when that is beyond chance."""
    from scipy.stats import chi2_contingency
    from app.engines.domains.base import is_id_column
    from app.services.dtypes import text_columns
    out = []
    from app.services.blanks import either_or
    none = either_or(df)
    groups = [c for c in text_columns(df)
              if 2 <= df[c].nunique() <= 30 and not is_id_column(c, df[c])]
    for col in df.select_dtypes(include="number").columns:
        if pd.api.types.is_bool_dtype(df[col]) or is_id_column(col, df[col]) or col in none:
            continue
        miss = df[col].isna()
        rate = float(miss.mean())
        if rate < 0.10 or rate >= 1:
            continue
        line = "'{}' is missing on {:.0f}% of rows".format(col, rate * 100)
        best = None
        for g in groups:
            table = pd.crosstab(df[g], miss)
            if table.shape[1] < 2 or table.shape[0] < 2:
                continue
            try:
                p_value = float(chi2_contingency(table)[1])
            except ValueError:
                continue
            by = miss.groupby(df[g]).mean()
            top = by.idxmax()
            rest = float(miss[df[g] != top].mean())
            if p_value < 0.01 and by[top] >= 2 * max(rest, 1e-9) and (df[g] == top).sum() >= 30:
                if best is None or p_value < best[0]:
                    best = (p_value, g, top, float(by[top]), rest)
        if best:
            line += " — {:.0f}% of rows with '{}' = '{}', against {:.0f}% of the rest".format(
                best[3] * 100, best[1], best[2], best[4] * 100)
        out.append(line + "; figures for it cover only the rows that have a value.")
    return out[:3]


def _generate_recommendations(
    profiles:     List[ColumnProfile],
    dup_rows:     int,
    alike_rows:   int,
    missing:      int,
    total:        int,
    n_rows:       int,
    identifiers:  set,
    totals:       bool = False,
    balance:      Optional[str] = None,
) -> List[str]:
    """
    Senior analyst level recommendations.
    Plain English, no jargon, no emojis (PDF safe).
    Prioritized: Critical → Warning → Info.
    """
    recs = []

    # Critical: Duplicates
    if dup_rows > 0:
        dup_pct = dup_rows / max(n_rows, 1) * 100
        recs.append(
            "{:,} duplicate rows ({:.1f}% of the data) — remove them before "
            "analysis; they inflate counts and totals.".format(dup_rows, dup_pct)
        )
    elif alike_rows:
        recs.append(
            "{} the same as another in every column. With so few possible rows that is "
            "expected, so all of them are counted.".format(
                count(alike_rows, "row") + " " + agree(alike_rows, "is", "are")))

    # Critical: High missing overall
    miss_pct_overall = missing / max(total, 1) * 100
    if miss_pct_overall > 20:
        recs.append(
            "{:.1f}% of all values are missing, which limits what the analysis can "
            "rely on. Review how the data is collected before drawing "
            "conclusions.".format(miss_pct_overall)
        )

    # Per-column issues — sorted by severity
    drop_cols   = []
    impute_cols = []
    outlier_cols= []
    skew_cols   = []
    id_cols     = []
    const_cols  = []

    id_gaps = []
    for p in profiles:
        if p.is_constant:
            # One target for all is what the results are measured against.
            if not named(p.name, *PLANS):
                const_cols.append(p.name)
        elif p.name in identifiers:
            # "Customer ID" stored as a number with blanks is still an
            # identifier: "fill it with the median" would hand the blank
            # rows to a customer who never placed them.
            id_cols.append(p.name)
            if p.missing_pct > 1:
                id_gaps.append((p.name, p.missing_pct))
        elif p.missing_pct > 50:
            drop_cols.append((p.name, p.missing_pct))
        elif p.missing_pct > 5:
            impute_cols.append((p.name, p.missing_pct, p.inferred_type))
        if p.name == balance:
            continue        # a statement's balance goes up and down: no value of it is odd
        # Of thirty ordinary values two or three lie outside the near fences
        # now and then: that alone called one column of noise in twelve odd.
        if p.outlier_pct > 5 and p.far_outliers >= 2:
            outlier_cols.append((p.name, p.outlier_count, p.outlier_pct))
        # A scale or a set of levels (discount steps, ratings) is left out:
        # its median can sit on one level and hide the rest.
        if (p.skewness and abs(p.skewness) > HEAVY_SKEW and p.unique_count > 12
                and p.mean is not None and p.median is not None
                and not (p.is_constant or p.is_id_like)):
            skew_cols.append(p)

    for col, pct in id_gaps[:3]:
        recs.append(
            "'{}' is blank on {:.1f}% of rows. An identifier cannot be filled "
            "in — any value would assign those rows to someone they do not "
            "belong to — so figures per '{}' cover only the rows that have "
            "one.".format(col, pct, col))

    # Constant columns
    if const_cols:
        k = len(const_cols)
        recs.append(
            "{} {} a single value ({}) and {} nothing to the analysis.".format(
                count(k, "column"), agree(k, "holds", "hold"),
                ", ".join(const_cols[:3]), agree(k, "adds", "add"))
        )

    # High missing — recommend drop
    for col, pct in drop_cols[:3]:
        recs.append(
            "'{}' is {:.1f}% empty; filling in that much would invent more than it "
            "recovers, so leave it out unless it is essential.".format(col, pct)
        )

    # Missing — recommend imputation
    # Amounts are never filled in (the cleaner leaves them blank, and a
    # line above says so); only other numbers get the median advice.
    from app.engines.data_cleaner import is_amount
    numeric_impute = [(c,p) for c,p,t in impute_cols if t == "numeric" and not is_amount(c)]
    cat_impute     = [(c,p) for c,p,t in impute_cols if t != "numeric"]

    if numeric_impute:
        k = len(numeric_impute)
        recs.append(
            "{} {} gaps — {}. If {} filled, use the median, which outliers do "
            "not distort.".format(
                count(k, "numeric column"), agree(k, "has", "have"),
                ", ".join(["'{}' ({:.0f}%)".format(c,p) for c,p in numeric_impute[:3]]),
                agree(k, "it is", "they are"))
        )

    if cat_impute:
        k = len(cat_impute)
        recs.append(
            "{} {} gaps — {}. Fill {} with an explicit 'Unknown' rather than the "
            "most common value.".format(
                count(k, "text column"), agree(k, "has", "have"),
                ", ".join(["'{}' ({:.0f}%)".format(c,p) for c,p in cat_impute[:3]]),
                agree(k, "it", "them"))
        )

    # Outliers
    if len(outlier_cols) == 1:
        col, cnt, pct = outlier_cols[0]
        recs.append(
            "'{}' has {:,} unusual values ({:.1f}% of rows), far outside the rest "
            "of the column. Check whether they are entry errors or genuine "
            "extremes before removing any.".format(col, cnt, pct))
    elif outlier_cols:
        top_out = max(outlier_cols, key=lambda x: x[2])
        recs.append(
            "{} columns have many unusual values; most in '{}' ({:,} values, "
            "{:.1f}% of rows). Check whether they are entry errors or genuine "
            "extremes before removing any.".format(
                len(outlier_cols), top_out[0], top_out[1], top_out[2]))

    # Skewness: what it does to the average, in the column's own figures.
    from app.engines.chart_exporter import fmt
    # A sheet of totals has no typical record: its large values are its large lines.
    for p in sorted(skew_cols, key=lambda p: -abs(p.skewness))[:0 if totals else 2]:
        if p.skewness > 0:
            recs.append(
                "'{}' is heavily right-skewed: a few large values lift its average "
                "({}) well above the typical record (median {}), so quote the "
                "median for a typical record; totals are unaffected.".format(
                    p.name, fmt(p.mean), fmt(p.median)))
        else:
            recs.append(
                "'{}' is heavily left-skewed: a few small values pull its average "
                "({}) well below the typical record (median {}), so quote the "
                "median for a typical record; totals are unaffected.".format(
                    p.name, fmt(p.mean), fmt(p.median)))

    # ID columns
    if id_cols:
        recs.append(
            "Identifier columns ({}) name records and are left out of every "
            "statistic.".format(", ".join(id_cols[:4]))
        )

    # Positive finding
    good_cols = [p for p in profiles if p.quality_score >= 95]
    if len(good_cols) >= len(profiles) * 0.7:
        recs.append(
            "{} of {} columns score 95 or more for quality.".format(
                len(good_cols), len(profiles))
        )

    return recs


# ══════════════════════════════════════════════════════════
#  MAIN PROFILER
# ══════════════════════════════════════════════════════════

# The one quality grade scale. The health report used to grade the same
# score on its own scale (A+ to D, other cut-offs), so a file was "Grade A"
# in the main report and "Grade A+" in the health report sent with it.
QUALITY_GRADES = ((90, "A", "Excellent"), (75, "B", "Good"),
                  (60, "C", "Fair"), (45, "D", "Needs Work"), (0, "F", "Poor"))


def quality_grade(score: float) -> str:
    """The letter grade for a 0-100 data-quality score."""
    return next(g for floor, g, _ in QUALITY_GRADES if score >= floor)


def quality_label(grade: str) -> str:
    """The word that goes with a grade letter: "A" is "Excellent"."""
    return next((label for _, g, label in QUALITY_GRADES if g == grade), "")


def profile_dataset(df: pd.DataFrame) -> DatasetProfile:
    """
    Run complete data quality profiling.
    Handles any dataset — HR, Ecommerce, Finance, Healthcare, General.
    Robust to: mixed types, inf values, large files, dirty data.
    """
    # ── Pre-clean: replace infinities globally ─────────────
    try:
        df = df.copy()
        num_cols_all = df.select_dtypes(include="number").columns
        if len(num_cols_all) > 0:
            df[num_cols_all] = df[num_cols_all].replace(
                [np.inf, -np.inf], np.nan)
    except Exception:
        logger.warning("profile_dataset: suppressed exception", exc_info=True)

    # ── Dataset-level stats ────────────────────────────────
    numeric_cols     = df.select_dtypes(include="number").columns.tolist()
    categorical_cols = text_columns(df)
    datetime_cols    = df.select_dtypes(include="datetime").columns.tolist()

    total_cells   = df.shape[0] * df.shape[1]
    from app.services.blanks import either_or, missing
    none          = either_or(df)
    missing_cells = int(missing(df).to_numpy().sum())
    repeats       = repeated_rows(df)
    dup_rows      = repeats.copies

    # ── Profile each column ────────────────────────────────
    col_profiles = []
    for col in df.columns:
        try:
            col_profiles.append(_profile_column(df if col not in none else df[df[col].notna()], col))
        except Exception:
            # Absolute fallback — never crash
            col_profiles.append(ColumnProfile(
                name=col,
                dtype=str(df[col].dtype),
                inferred_type="unknown",
                missing_count=int(df[col].isna().sum()),
                missing_pct=round(df[col].isna().mean()*100, 1),
                unique_count=0, unique_pct=0.0,
                is_id_like=False, is_constant=False,
                quality_score=50.0,
            ))

    # ── Composite quality score ────────────────────────────
    completeness = (1 - missing_cells / max(total_cells, 1)) * 100
    dedup_score  = (1 - dup_rows / max(len(df), 1)) * 100
    col_health   = sum(p.quality_score for p in col_profiles) / max(len(col_profiles), 1)
    overall      = round(completeness*0.60 + dedup_score*0.30 + col_health*0.10, 1)

    grade = quality_grade(overall)

    # ── Categorize columns ────────────────────────────────
    id_cols          = [p.name for p in col_profiles if p.is_id_like]
    constant_cols    = [p.name for p in col_profiles if p.is_constant]
    high_missing     = [p.name for p in col_profiles if p.missing_pct > 30]
    high_outlier     = [p.name for p in col_profiles if p.outlier_pct > 10]

    # ── Recommendations ───────────────────────────────────
    from app.engines.domains.base import is_id_column
    from app.engines.domains.cash import statement_of
    from app.engines.domains.totals import held_totals
    statement = statement_of(df)
    recs     = _generate_recommendations(
        col_profiles, dup_rows, repeats.alike, missing_cells, total_cells, len(df),
        identifiers={p.name for p in col_profiles
                     if p.is_id_like or is_id_column(p.name, df[p.name])},
        totals=bool(held_totals(df)), balance=statement.balance if statement else None)
    # A measure missing on many rows, said first: its totals and averages
    # cover only part of the data. "87.6% of cells are filled" hid a profit
    # column missing on 37% of rows and on 92% of one region's.
    recs = _missing_measures(df) + recs
    n_issues = len([p for p in col_profiles if p.quality_issues])

    return DatasetProfile(
        rows=len(df),
        cols=len(df.columns),
        total_cells=total_cells,
        missing_cells=missing_cells,
        missing_pct=round(missing_cells / max(total_cells, 1) * 100, 1),
        duplicate_rows=dup_rows,
        alike_rows=repeats.alike,
        duplicate_pct=round(dup_rows / max(len(df), 1) * 100, 1),
        overall_quality_score=overall,
        column_profiles=col_profiles,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        datetime_cols=datetime_cols,
        id_cols=id_cols,
        constant_cols=constant_cols,
        high_missing_cols=high_missing,
        high_outlier_cols=high_outlier,
        recommendations=recs,
        n_issues=n_issues,
        data_quality_grade=grade,
    )
