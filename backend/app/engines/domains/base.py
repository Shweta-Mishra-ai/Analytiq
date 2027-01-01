"""
core/engines/base.py
Shared dataclasses, helpers, and stat primitives used by all domain engines.
Single source of truth — import from here, never from story_engine directly.
"""
from __future__ import annotations
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from app.services.columns import words

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════
#  DATACLASSES
# ══════════════════════════════════════════════════════════

@dataclass
class Insight:
    title:    str
    problem:  str
    cause:    str
    evidence: str
    action:   str
    impact:   str
    severity: str        # critical | high | warning | positive | info
    category: str = "general"
    confidence: str = ""  # High | Medium | Low — how strong the evidence is
    # Share of all the revenue the finding concerns (0.15 for 15%), when it
    # has one: the recommendations table ranks its step by the same rule
    # as the key messages' steps.
    revenue_share: Optional[float] = None


# Display ladder: clients read Critical/High/Medium/Low, not the internal
# 'warning'/'info' mix (the reviewer's "everything reads HIGH" complaint).
_SEVERITY_DISPLAY = {
    "critical": "CRITICAL", "high": "HIGH", "warning": "MEDIUM",
    "medium": "MEDIUM", "info": "LOW", "low": "LOW",
    "positive": "STRENGTH",
}
_SEVERITY_RANK = {"critical": 0, "high": 1, "warning": 2, "medium": 2,
                  "info": 3, "low": 3, "positive": 4}


def severity_display(sev: str) -> str:
    return _SEVERITY_DISPLAY.get(str(sev).lower(), "INFO")


_ID_NAME_TOKENS = ("id", "ids", "uuid", "guid", "index", "idx", "code",
                   "ref", "reference", "key", "number", "no", "sku", "rowid")
# Words that name an identifier and nothing else.
_STRONG_ID_TOKENS = {"id", "ids", "uuid", "guid", "sku", "rowid"}
# Words that also name measures: "Number of Employees", "No of Visits",
# "Price Index", "Satisfaction Index". By name alone every one of these was
# an identifier and left out of every statistic and model: a churn model
# lost "Number of Support Calls", a revenue model "Price Index".
_WEAK_ID_TOKENS = {"index", "idx", "code", "ref", "reference", "key", "number", "no"}
# Whole numbers under one of these names alone ("Store", "Dept No") are
# labels. Shop numbers were averaged and correlated with sales.
_LABEL_NAMES = {"store", "shop", "branch", "outlet", "warehouse", "depot", "plant", "site",
                "dept", "department", "team", "region", "zone", "district", "territory",
                "ward", "route", "zip", "zipcode", "postcode", "pincode", "country", "state",
                "city", "channel", "cluster", "segment", "category", "group", "type", "batch",
                "shift", "gender", "sex"}


def names_groups(series) -> bool:
    """A code that stands for many rows each (shop 7, region_code "N") names a
    group to compare, not one row."""
    s = series.dropna()
    k = s.nunique()
    return 2 <= k <= 60 and len(s) >= 10 * k


def _is_label_number(tokens: set, series) -> bool:
    import pandas as _pd
    if (series is None or not _pd.api.types.is_numeric_dtype(series)
            or _pd.api.types.is_bool_dtype(series)):
        return False
    named_for = tokens - {"no", "num", "number"}
    if len(named_for) != 1 or not named_for <= _LABEL_NAMES:
        return False
    s = series.dropna()
    return bool(len(s)) and bool((s == s.round()).all())


def _values_look_like_ids(tokens: set, series) -> bool:
    """For a column with an ambiguous name: do its values identify rows?
    Text does (codes, references). Numbers do only when they are whole and
    nearly all different (row numbers, invoice numbers); fractions and
    counts that repeat are measures. "Number of" / "No of" is a count."""
    import pandas as _pd
    from app.services.dtypes import is_text_dtype
    if series is None:
        return True
    if series.dropna().nunique() <= 2:
        return False         # a yes/no flag ("Key Account") names no row
    if is_text_dtype(series):
        return True
    if "of" in tokens and tokens & {"number", "no"}:
        return False
    if _pd.api.types.is_bool_dtype(series) or not _pd.api.types.is_numeric_dtype(series):
        return True
    s = _pd.to_numeric(series, errors="coerce").dropna()
    if s.empty:
        return True
    whole = bool((s == s.round()).all())
    if not whole:
        return False
    if tokens & {"code", "ref", "reference", "key"}:
        return True          # numeric codes are labels, not quantities
    return s.nunique() >= 0.9 * len(s)


def is_id_column(col: str, series=None) -> bool:
    """
    True when a column is an identifier, not a measure. Identifiers must be
    excluded from correlation, benchmarking, Pareto, root-cause and predictive
    features — a 'Pareto of Response ID' is meaningless. Combines a name check
    (whole-word 'id'/'code'/'ref'…) with a value check (all-unique or a
    monotonic 1-step sequence).

    A role the user confirmed for the column decides it outright."""
    from app.services.column_roles import role_of
    confirmed = role_of(col, series)
    if confirmed:
        return confirmed.get("role") == "identifier"
    tokens = set(words(col))
    if (tokens & _STRONG_ID_TOKENS or _is_label_number(tokens, series)
            or (tokens & _WEAK_ID_TOKENS and _values_look_like_ids(tokens, series))):
        # "region_code" with four values is the main way to group the file.
        # It was left out of every comparison as an identifier.
        from app.services.dtypes import is_text_dtype
        return series is None or not (is_text_dtype(series) and names_groups(series))
    # An order or invoice number named only for what it numbers ("Invoice",
    # "Order", "Receipt") is still an identifier when its values are text.
    # Not "Invoice Amount" or "Order Total": a measure word makes it one.
    if (len(tokens) == 1 and tokens & {"invoice", "order", "receipt",
                                              "transaction", "booking"}
            and series is not None):
        from app.services.dtypes import is_text_dtype
        if is_text_dtype(series):
            return True
    # Value-based: only a near-perfect consecutive INTEGER sequence (1,2,3,…)
    # is treated as an identifier. A continuous measure can be all-unique too,
    # so 'all distinct' alone must NOT flag it — that mislabels real metrics.
    if series is not None:
        try:
            import pandas as _pd
            s = series.dropna()
            if len(s) > 20 and _pd.api.types.is_integer_dtype(s) \
                    and s.nunique() >= 0.98 * len(s):
                d = s.sort_values().diff().dropna()
                if len(d) and (d == 1).mean() > 0.95:
                    return True
        except Exception:
            logger.debug("is_id_column value check failed for %r", col)
    return False


# The part of a date a whole number under each name stands for.
_CALENDAR = {"year": (1900, 2100), "yr": (1900, 2100), "month": (1, 12), "quarter": (1, 4),
             "qtr": (1, 4), "week": (1, 53), "weekday": (0, 7), "dow": (0, 7), "day": (0, 31),
             "hour": (0, 23), "hr": (0, 23)}
_CALENDAR_WITH = {"no", "num", "number", "of", "the", "in", "order", "sale", "sales", "sold",
                  "invoice", "transaction", "booking", "purchase", "fiscal", "calendar",
                  "report", "start", "end"} | set(_CALENDAR)


def is_calendar_number(col, series) -> bool:
    """A year, month, weekday or hour written as a number, few enough to
    compare by. "Average month 6.4" is not a figure; the busiest month is."""
    import pandas as _pd
    from app.services.column_roles import role_of
    if (not _pd.api.types.is_numeric_dtype(series) or _pd.api.types.is_bool_dtype(series)
            or role_of(col, series)):
        return False
    tokens = set(words(col))
    parts = tokens & set(_CALENDAR)
    if not parts or not tokens <= _CALENDAR_WITH:
        return False
    s = series.dropna()
    if s.empty or not (s == s.round()).all() or s.nunique() > 60:
        return False
    return any(low <= s.min() and s.max() <= high for low, high in (_CALENDAR[t] for t in parts))


def _only_a_label(col, series) -> bool:
    """True or false, 0/1, 1/2, or a part of a date."""
    import pandas as _pd
    from app.services.column_roles import role_of
    if _pd.api.types.is_bool_dtype(series):
        return True
    if not _pd.api.types.is_numeric_dtype(series) or role_of(col, series):
        return False
    if series.nunique() == 2:
        return {float(v) for v in series.dropna().unique()} in ({0., 1.}, {1., 2.}, {-1., 1.})
    return is_calendar_number(col, series)


def measure_columns(df) -> List[str]:
    """The columns that hold a quantity: numbers that are not identifiers,
    0/1 flags or parts of a date."""
    import pandas as _pd
    return [c for c in df.columns
            if _pd.api.types.is_numeric_dtype(df[c]) and not _pd.api.types.is_bool_dtype(df[c])
            and not is_id_column(c, df[c]) and not _only_a_label(c, df[c])]


def group_columns(df) -> List[str]:
    """The columns that split the rows into groups large enough to compare."""
    from app.services.dtypes import is_categorical_like
    found = []
    for c in df.columns:
        s = df[c]
        if (is_categorical_like(s) and not is_id_column(c, s)) or _only_a_label(c, s):
            k = s.nunique()
            if 2 <= k <= 60 and s.notna().sum() >= 5 * k:
                found.append(c)
    return found


def labels_as_text(df):
    """The table with its flags and parts of a date as text, so that groups
    are compared by them and nothing averages them."""
    import pandas as _pd
    from app.services.column_roles import as_labels
    out = df.copy(deep=False)
    for c in df.columns:
        if _pd.api.types.is_bool_dtype(df[c]):
            out[c] = df[c].map({True: "Yes", False: "No"}).astype("str")
        elif _only_a_label(c, df[c]):
            out[c] = as_labels(df[c])
    return out


def duplicated_key(df) -> "tuple[str, int] | None":
    """The row key that repeats when it should not: (column, repeats).

    Only a column meant to name each row can be duplicated. In an orders
    table order_id is that key; customer_id repeats because customers order
    more than once, and flagging it called an ordinary sales file "not
    ready to analyse". So: if any identifier is unique, the table has its
    key and the others are references. Otherwise an identifier is treated
    as the key when the table records no events (no date column: one row
    per entity is expected), or when it is nearly unique — a few repeats in
    a column of distinct values is a duplicate, while systematic repetition
    alongside a date is the same customer coming back. An identifier that
    stands for two rows or more on average names what the rows are about.
    """
    ids = []
    for col in df.columns:
        try:
            if not is_id_column(col, df[col]):
                continue
            s = df[col].dropna()
            if len(s) >= 10:
                ids.append((col, s))
        except Exception:
            logger.debug("duplicated_key: skipped %r", col, exc_info=True)
    if any(s.is_unique for _, s in ids):
        return None
    has_events = any(str(t).startswith("datetime") for t in df.dtypes)
    for col, s in ids:
        repeats = int(s.duplicated().sum())
        if repeats and s.nunique() >= (0.9 if has_events else 0.5) * len(s):
            return str(col), repeats
    return None


def infer_confidence(evidence: str, severity: str = "") -> str:
    """
    Grade how strongly the DATA supports an insight, from its evidence text.
    Turns the significance work already computed (p-values, sample sizes,
    'hypothesis', 'not significant') into a client-readable High/Medium/Low.
    """
    t = (evidence or "").lower()
    # Explicitly weak evidence
    if any(k in t for k in ("not statistically significant", "sampling noise",
                            "sample too small", "not testable", "could not",
                            "significance not")):
        return "Low"
    # Strong significance
    import re
    if ("p<0.001" in t.replace(" ", "")) or ("p < 0.001" in t):
        return "High"
    m = re.search(r'p\s*[=<]\s*([0-9.]+)', t)
    if m:
        try:
            pval = float(m.group(1))
            return "High" if pval < 0.01 else "Medium" if pval < 0.05 else "Low"
        except (ValueError, TypeError):
            logger.debug("confidence: unparseable p-value %r", m.group(1))
    if "statistically significant" in t:
        return "High"
    # Hypotheses / association-only framing = medium at best
    if any(k in t for k in ("hypothesis", "association only", "not causation",
                            "consistent with", "may ")):
        return "Medium"
    return "Medium"


@dataclass
class AttritionAnalysis:
    rate:             float
    n_left:           int
    n_total:          int
    severity:         str
    top_drivers:      List[Dict]
    dept_attrition:   Dict
    salary_attrition: Dict
    # Current employees in the bottom band of the satisfaction scale, and
    # their share of all current ones.
    n_low_satisfaction:   int
    low_satisfaction_pct: float
    cost_estimate:    str
    interpretation:   str
    # Replacement cost range from the data (leavers × their median salary ×
    # Gallup's 0.5–2.0), when a numeric salary column exists; else None.
    cost_low:         Optional[float] = None
    cost_high:        Optional[float] = None
    # Chi-square p for "do departments differ in attrition", None when the
    # test could not be run. Without it the report labelled departments
    # HIGH or OK off a fixed threshold, whatever the test said.
    dept_p:           Optional[float] = None
    # The satisfaction column that count was taken from, or None when there
    # is none — the count is then 0 and must not be shown.
    satisfaction_col: Optional[str] = None

    @property
    def lead(self) -> Optional[Dict]:
        """What goes most with leaving, for a sentence or a card of its own.
        The table lists also what could still be chance, each with its p."""
        from app.services.stat_guards import HEADLINE_P
        return next((d for d in self.top_drivers if d.get("q_value", 1.0) < HEADLINE_P), None)


@dataclass
class StoryReport:
    domain:              str = "general"
    domain_confidence:   float = 0.0
    executive_summary:   str = ""
    key_findings:        List[str] = field(default_factory=list)
    business_risks:      List[str] = field(default_factory=list)
    opportunities:       List[str] = field(default_factory=list)
    recommended_actions: List[str] = field(default_factory=list)
    insights:            List[Insight] = field(default_factory=list)
    anomalies:           List[str] = field(default_factory=list)
    attrition:           Optional[AttritionAnalysis] = None
    data_quality_verdict: str = ""
    analysis_confidence:  str = ""


# ══════════════════════════════════════════════════════════
#  STAT HELPERS  (Spearman throughout — non-parametric)
# ══════════════════════════════════════════════════════════

def infer_scale_bounds(obs_min: float, obs_max: float):
    """Infer a rating/score scale's THEORETICAL bounds from its observed max.

    Satisfaction/rating/engagement scores come on a handful of standard scales
    (0-1, 1-5, 1-7, 1-10, 0-100). Thresholding on observed min/max mis-reads
    data that doesn't span the whole scale (all 4-5 on a 1-5 Likert reads as
    "mediocre"); hard-coding a single scale (e.g. treating every rating as /5)
    mis-reads 1-10 or 0-100 data. Map to the nearest standard scale and only
    widen to observed values if the data spills outside it. Returns (lo, hi).
    """
    if obs_max <= 1.0:
        lo, hi = 0.0, 1.0
    elif obs_max <= 5.0:
        lo, hi = 1.0, 5.0
    elif obs_max <= 7.0:
        lo, hi = 1.0, 7.0
    elif obs_max <= 10.0:
        lo, hi = 1.0, 10.0
    elif obs_max <= 100.0:
        lo, hi = 0.0, 100.0
    else:
        lo, hi = 0.0, obs_max
    return min(lo, obs_min), max(hi, obs_max)


def scale_bounds(s: pd.Series):
    """The (lowest, highest) score of the scale these answers were given on.

    Many staff surveys score 1 to 4. When a tenth or more of the answers sit
    on 4 and none of a hundred or more goes above it, the scale ends there:
    read as 1 to 5, a perfectly ordinary file was told that satisfaction is
    critical."""
    v = pd.to_numeric(s, errors="coerce").dropna().astype(float)
    if v.empty:
        return 0.0, 1.0
    top = float(v.max())
    lo, hi = infer_scale_bounds(float(v.min()), top)
    if (len(v) >= 100 and top in (3.0, 4.0, 6.0) and (v % 1 == 0).all()
            and (v == top).mean() >= 0.10):
        hi = top
    return lo, hi


def col_stats(s: pd.Series) -> Dict:
    """
    Per-column statistics. Uses robust (non-parametric) measures throughout.
    Raises on empty series — callers must guard.
    """
    s = s.dropna()
    if len(s) < 3:
        return {}
    # Boolean/object-backed numeric columns fail numpy percentile with
    # "boolean subtract not supported" — same failure family as the
    # data_cleaner.py production crash. Force a clean float64 array first.
    # NOTE: pd.to_numeric does NOT convert bool dtype — must cast explicitly.
    if s.dtype == bool:
        s = s.astype(float)
    elif not pd.api.types.is_numeric_dtype(s):
        try:
            s = pd.to_numeric(s, errors="coerce").dropna()
        except Exception:
            logger.warning("col_stats: numeric coercion failed for non-numeric series", exc_info=True)
            return {}
        if len(s) < 3:
            return {}
    n = len(s)
    q1, med, q3 = float(np.percentile(s, 25)), float(np.percentile(s, 50)), float(np.percentile(s, 75))
    iqr = q3 - q1
    mean_v = float(s.mean())
    std_v  = float(s.std())
    try:
        skew_v = float(scipy_stats.skew(s))
    except Exception:
        skew_v = 0.0
        logger.debug("skew computation failed for column — data nearly constant")
    try:
        kurt_v = float(scipy_stats.kurtosis(s))
    except Exception:
        kurt_v = 0.0
        logger.debug("kurtosis computation failed for column — data nearly constant")
    from app.engines import outliers as _outliers
    bounds   = _outliers.fences(s)
    out_mask = _outliers.mask(pd.Series(s), bounds=bounds) if bounds else pd.Series(False, index=range(n))
    out_pct  = float(out_mask.mean() * 100)
    cv       = std_v / abs(mean_v) if mean_v != 0 else 0.0
    return {
        "n": n, "mean": mean_v, "median": med,
        "std": std_v, "cv": cv,
        "q1": q1, "q3": q3, "iqr": iqr,
        "min": float(s.min()), "max": float(s.max()),
        "skew": skew_v, "kurtosis": kurt_v,
        "outlier_pct": out_pct,
        "outliers": int(out_mask.sum()),
        "fence_lo": bounds[0] if bounds else None,
        "fence_hi": bounds[1] if bounds else None,
        "p10": float(np.percentile(s, 10)),
        "p90": float(np.percentile(s, 90)),
    }


def _corr_entry(a, b, r: float, p: float, step: str = "") -> Dict:
    strength = ("strong" if abs(r) >= 0.7 else "moderate" if abs(r) >= 0.4 else "weak")
    return {"col_a": a, "col_b": b,
            "r": round(r, 4), "p": round(float(p), 6),
            "r2": round(r ** 2, 4),
            "strength": strength,
            "direction": "positive" if r > 0 else "negative",
            # "month" where the rows follow each other in time: then r is that
            # of the changes from one month to the next.
            "step": step,
            "significant": p < 0.05}


def from_one_to_the_next(pair: Dict) -> str:
    """" from one month to the next" for a correlation of changes, else ""."""
    step = pair.get("step")
    return " from one {0} to the next".format(step) if step else ""


def ranks_among(values: np.ndarray, order: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """The ranks of values[keep] among themselves, ties sharing their average,
    from the sort order of the whole column."""
    rows = order[keep[order]]
    v = values[rows]
    first = np.flatnonzero(np.r_[True, v[1:] != v[:-1]])
    size = np.diff(np.r_[first, len(v)])
    out = np.empty(len(values))
    out[rows] = np.repeat(first + (size + 1) / 2, size)
    return out[keep]


def _p_of_r(r, n):
    """The p-value of a rank correlation, by the t-approximation SciPy uses."""
    r, free = np.asarray(r, dtype=float), np.maximum(np.asarray(n, dtype=float) - 2, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = r * np.sqrt(free / (1 - r * r))
        p = 2 * scipy_stats.t.sf(np.abs(t), free)
    return np.where(np.abs(r) >= 1.0, 0.0, np.where(free > 0, p, 1.0))


# Pairs with gaps are ranked again on exactly the rows they share, strongest
# first: this many of them, and more while the rows ranked stay below this.
_EXACT_PAIRS, _EXACT_ROWS = 50, 20_000_000


def _rank_correlations(df: pd.DataFrame, cols: List[str]):
    """(r, n) as matrices: every pair of columns correlated by rank on the
    rows both have, each column ranked once on its own values.

    Exact where neither column has gaps, and close where one has: within a
    few hundredths, or a tenth when what is missing depends on the value. A
    sum over the rows, so it is taken a block at a time and the table is
    never held in memory a second time in full precision."""
    ranks = np.empty((len(df), len(cols)), dtype=np.float32)     # exact to 8 million rows
    for j, c in enumerate(cols):
        ranks[:, j] = df[c].rank().to_numpy()
    k, middle = len(cols), len(df) / 2
    n, sx, sxx, sxy = (np.zeros((k, k)) for _ in range(4))
    for start in range(0, len(df), 50_000):
        block = ranks[start:start + 50_000].astype(float) / middle - 1     # from -1 to 1
        has = (~np.isnan(block)).astype(float)
        block = np.nan_to_num(block, copy=False)
        n += has.T @ has
        sx += block.T @ has             # a's sum over the rows b has too
        sxx += (block * block).T @ has
        sxy += block.T @ block
    with np.errstate(divide="ignore", invalid="ignore"):
        spread = sxx - sx * sx / n
        r = (sxy - sx * sx.T / n) / np.sqrt(spread * spread.T)
        # Constant on the rows they share: there is nothing to correlate.
        r[np.minimum(spread, spread.T) <= 1e-9 * n] = np.nan
    return np.clip(r, -1.0, 1.0), n


def correlations(df: pd.DataFrame, min_r: float = 0.25,
                 of: Optional[List[str]] = None) -> List[Dict]:
    """
    Spearman correlations — robust to non-normal distributions.
    Returns pairs sorted by |r| descending, filtered to |r| >= min_r.

    Give the whole table and name the columns to compare in `of`: its dates
    tell whether the rows follow each other in time. Then it is the changes
    from one to the next that are correlated (services/time_steps.py), and
    each entry says so in "step".

    Each entry carries its own p ("p"), the p adjusted for every pair
    tested ("q", Benjamini-Hochberg) and "significant", decided on q. The
    adjustment runs over all pairs, before the |r| filter: adjusting only
    the pairs that passed it, or not at all, let a chance correlation on a
    small file into the executive summary as "'X' and 'Y' rise together".

    All pairs are correlated at once. A pair with gaps is ranked again on
    the rows both have, as SciPy does, if it is among the strongest: done for
    every pair, 500 columns with gaps took over a minute.
    """
    # Identifiers must not be correlated (a 'Response ID vs X' correlation is
    # spurious). Exclude them up front.
    from app.services.time_steps import steps_of
    cols = [c for c in (df if of is None else df[of]).select_dtypes(include="number").columns
            if not is_id_column(c, df[c]) and not pd.api.types.is_bool_dtype(df[c])
            and df[c].nunique(dropna=True) >= 2 and not is_calendar_number(c, df[c])]
    if len(cols) < 2:
        return []
    steps, one_or_other = steps_of(df), _one_or_the_other(df, cols)
    if steps is not None:
        df = steps.changes(df, cols)
    R, N = _rank_correlations(df, cols)
    a, b = np.triu_indices(len(cols), k=1)
    keep = np.isfinite(R[a, b]) & (N[a, b] >= 10) & ~one_or_other[a, b]
    a, b = a[keep], b[keep]
    r, n = R[a, b], N[a, b]

    gaps = N[a, a] != N[b, b]
    gaps |= n != N[a, a]
    strongest = np.argsort(-np.abs(r), kind="stable")
    strongest = strongest[gaps[strongest] & (np.abs(r[strongest]) >= min_r - 0.15)]
    strongest = strongest[:max(_EXACT_PAIRS, _EXACT_ROWS // len(df))]
    column = {}
    for i in strongest:
        for j in (a[i], b[i]):
            if j not in column:
                v = df[cols[j]].to_numpy(dtype=float, na_value=np.nan)
                column[j] = v, np.argsort(v, kind="stable"), ~np.isnan(v)
        (va, order_a, has_a), (vb, order_b, has_b) = column[a[i]], column[b[i]]
        both = has_a & has_b
        r[i] = np.clip(np.corrcoef(ranks_among(va, order_a, both),
                                   ranks_among(vb, order_b, both))[0, 1], -1.0, 1.0)

    if steps is not None:
        n = n / steps.worth(df)[a, b]
    results = [_corr_entry(cols[i], cols[j], float(x), float(p), steps.unit if steps else "")
               for i, j, x, p in zip(a, b, r, _p_of_r(r, n))]
    from app.services.stat_guards import FDR_Q, bh_adjust
    for e, q in zip(results, bh_adjust([e["p"] for e in results])):
        e["q"] = round(float(q), 6)
        e["significant"] = bool(q < FDR_Q)
    results = [e for e in results if abs(e["r"]) >= min_r]
    results.sort(key=lambda x: abs(x["r"]), reverse=True)
    return results


def _one_or_the_other(df: pd.DataFrame, cols: List[str]) -> np.ndarray:
    """Which pairs of columns are never filled together, as a matrix. The debit
    and the credit of a statement "move in opposite directions" because each
    row is one of them; that is how the list is written, not a finding."""
    out = np.zeros((len(cols), len(cols)), dtype=bool)
    # One credit in fifty lines is enough: of a list with few receipts the
    # debit is hardly ever 0.
    some = [j for j, c in enumerate(cols) if (df[c] == 0).mean() >= 0.02]
    if len(some) < 2:
        return out
    held = np.column_stack([(df[cols[j]].fillna(0) != 0).to_numpy(dtype=np.float32) for j in some])
    both, each = held.T @ held, held.sum(axis=0)
    out[np.ix_(some, some)] = both <= 0.02 * np.minimum.outer(each, each)
    return out


def correlation(df: pd.DataFrame, a: str, b: str) -> "tuple[float, float, int, dict]":
    """(r, p, rows compared, the pair) of two named columns, by the same rule
    as `correlations`, whatever kind of number they are."""
    from app.services.time_steps import steps_of
    steps = steps_of(df)
    table = steps.changes(df, [a, b]) if steps is not None else df[[a, b]].astype(float)
    both = table.notna().all(axis=1)
    # Ranked on exactly the rows that have both.
    r, n = (m[0, 1] for m in _rank_correlations(table[both].reset_index(drop=True), [a, b]))
    alone = n / steps.worth(table)[0, 1] if steps is not None else n
    return float(r), float(_p_of_r(r, alone)), int(n), {"step": steps.unit if steps else ""}


def build_insight(
    title: str, problem: str, cause: str,
    evidence: str, action: str, impact: str,
    severity: str = "info", category: str = "general",
    revenue_share: Optional[float] = None,
) -> Insight:
    return Insight(
        title=title, problem=problem, cause=cause,
        evidence=evidence, action=action, impact=impact,
        severity=severity, category=category, revenue_share=revenue_share,
    )
