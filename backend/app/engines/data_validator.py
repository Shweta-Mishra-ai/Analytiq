"""
data_validator.py
Validates DataFrame before analysis.
Catches garbage data early — never let bad data reach analysis layer.
"""
import os
import logging
import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple

logger = logging.getLogger(__name__)


# ── Config ────────────────────────────────────────────────
MAX_FILE_MB       = 200
# Two years of a mid-sized shop's order lines is about a million rows; the
# old 1,000,000 cap refused that export and told the client to sample it,
# which breaks every total in a business report. Override with MAX_ROWS.
MAX_ROWS          = int(os.environ.get("MAX_ROWS", "2000000"))
MIN_ROWS          = 2
MIN_COLS          = 1
MAX_COLS          = 500
SAMPLE_THRESHOLD  = 100_000   # rows above this → auto-sample for heavy ops


from app.services.dtypes import text_columns
from app.services.wording import agree, count


@dataclass
class ValidationResult:
    is_valid: bool
    errors:   List[str] = field(default_factory=list)   # blocking issues
    warnings: List[str] = field(default_factory=list)   # non-blocking
    was_sampled: bool    = False
    sample_size: int     = 0
    original_rows: int   = 0
    memory_mb: float     = 0.0


def validate_file_size(size_bytes: int) -> Tuple[bool, str]:
    """Check file size before reading."""
    from app.config import config
    limit = config.max_file_mb          # the deployment's setting, not a constant
    size_mb = size_bytes / (1024 * 1024)
    if size_mb > limit:
        return False, "File too large ({:.1f} MB). Maximum allowed: {} MB.".format(
            size_mb, limit)
    return True, ""


def validate_dataframe(df: pd.DataFrame) -> ValidationResult:
    """
    Full validation of a loaded DataFrame.
    Returns ValidationResult — caller decides whether to proceed.
    """
    result = ValidationResult(is_valid=True)
    result.original_rows = len(df)

    # Memory estimate
    try:
        result.memory_mb = round(df.memory_usage(deep=True).sum() / (1024*1024), 2)
    except Exception:
        result.memory_mb = 0.0

    # ── Blocking checks ───────────────────────────────────

    # Empty file
    if len(df) == 0:
        result.is_valid = False
        result.errors.append("Dataset is empty — no rows found.")
        return result

    if len(df.columns) == 0:
        result.is_valid = False
        result.errors.append("Dataset has no columns.")
        return result

    # Too few rows
    if len(df) < MIN_ROWS:
        result.is_valid = False
        result.errors.append(
            "The dataset has only {}; at least {} are needed.".format(
                count(len(df), "row"), MIN_ROWS))

    # Too many columns
    if len(df.columns) > MAX_COLS:
        result.is_valid = False
        result.errors.append(
            "Dataset has {} columns — maximum allowed is {}.".format(
                len(df.columns), MAX_COLS))

    # Too many rows
    if len(df) > MAX_ROWS:
        result.is_valid = False
        result.errors.append(
            "Dataset has {:,} rows — maximum allowed is {:,}. "
            "Please sample your data before uploading.".format(
                len(df), MAX_ROWS))

    # All columns are empty
    non_empty = [c for c in df.columns if df[c].notna().any()]
    if len(non_empty) == 0:
        result.is_valid = False
        result.errors.append("All columns are empty.")

    if not result.is_valid:
        return result

    # ── Non-blocking warnings ─────────────────────────────

    # High missing rate overall
    total_cells   = df.shape[0] * df.shape[1]
    missing_cells = df.isna().sum().sum()
    missing_pct   = missing_cells / max(total_cells, 1) * 100
    if missing_pct > 50:
        result.warnings.append(
            "{:.1f}% of all cells are missing — "
            "analysis results may be unreliable.".format(missing_pct))
    elif missing_pct > 20:
        result.warnings.append(
            "{:.1f}% missing data detected — "
            "imputation will be applied.".format(missing_pct))

    # All-null rows
    all_null_rows = df.isna().all(axis=1).sum()
    if all_null_rows > 0:
        result.warnings.append(
            "{} found. Auto-clean on the Data Quality page removes {}.".format(
                count(all_null_rows, "fully empty row"), agree(all_null_rows, "it", "them")))

    # Duplicate rows
    dup_count = df.duplicated().sum()
    if dup_count > 0:
        dup_pct = dup_count / len(df) * 100
        result.warnings.append(
            # This said "will be removed", and nothing removed them: every
            # total, average and report counted them until the client ran
            # Auto-clean, which the message gave no reason to do.
            "{:,} duplicate rows ({:.1f}%). They are counted in every total "
            "until you run Auto-clean on the Data Quality page.".format(
                dup_count, dup_pct))

    # Labels written several ways ("South", "south ", "SOUTH"): until
    # Auto-clean merges them, every breakdown shows each spelling as its
    # own group, and the dashboard drew "south" as a tiny fifth region.
    for col in df.columns:
        s = df[col]
        if not (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)):
            continue
        texts = s.dropna()
        texts = texts[texts.map(lambda v: isinstance(v, str))]
        n_labels = texts.nunique()
        if n_labels < 2 or n_labels > 200 or n_labels > 0.5 * max(len(texts), 1):
            continue
        labels = texts.unique()
        canon = pd.Series(labels).str.strip().str.casefold()
        if canon.nunique() < len(labels):
            groups = pd.Series(labels).groupby(canon.values).apply(list)
            example = next(g for g in groups if len(g) > 1)
            result.warnings.append(
                "'{}' has labels written in more than one way (e.g. {}), so each is "
                "counted as a separate group until you run Auto-clean on the Data "
                "Quality page.".format(col, ", ".join("'{}'".format(x) for x in example[:3])))

    # Problematic column names
    bad_names = [c for c in df.columns
                 if not str(c).strip()
                 or str(c).startswith("Unnamed")
                 or str(c).strip() != str(c)]
    if bad_names:
        result.warnings.append(
            "{} {} blank, unnamed, or whitespace-padded {} — {} will be "
            "cleaned.".format(count(len(bad_names), "column"),
                              agree(len(bad_names), "has a", "have"),
                              agree(len(bad_names), "name", "names"),
                              agree(len(bad_names), "it", "they")))

    # Infinite values
    num_df = df.select_dtypes(include="number")
    inf_count = np.isinf(num_df.values).sum() if len(num_df.columns) > 0 else 0
    if inf_count > 0:
        result.warnings.append(
            "{} found — {} treated as blank.".format(
                count(inf_count, "infinite value"), agree(inf_count, "it is", "they are")))

    # Mixed type columns (mostly numeric but some strings)
    for col in text_columns(df)[:20]:
        sample = df[col].dropna().head(100)
        if len(sample) == 0:
            continue
        num_like = pd.to_numeric(sample, errors="coerce").notna().mean()
        if 0.3 < num_like < 0.85:
            result.warnings.append(
                "'{}' has mixed types ({:.0f}% numeric-like) — "
                "verify this column's data.".format(col, num_like * 100))

    # Large memory warning
    if result.memory_mb > 500:
        result.warnings.append(
            "Dataset uses {:.0f} MB in memory — "
            "some operations may be slow.".format(result.memory_mb))

    # Large row count → will be sampled
    if len(df) > SAMPLE_THRESHOLD:
        result.was_sampled  = True
        result.sample_size  = SAMPLE_THRESHOLD
        result.warnings.append(
            "Dataset has {:,} rows. Heavy analysis operations will use "
            "a representative sample of {:,} rows for performance.".format(
                len(df), SAMPLE_THRESHOLD))

    return result


def sanitize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply all non-destructive fixes:
    - Drop fully empty rows/cols
    - Clean column names
    - Replace infinities with NaN
    - Strip string whitespace
    Returns cleaned copy.
    """
    df = df.copy()

    # Drop all-null rows and columns
    df.dropna(how="all", inplace=True)
    df.dropna(axis=1, how="all", inplace=True)

    # Clean column names
    new_cols = []
    seen     = {}
    for col in df.columns:
        clean = str(col).strip()
        if not clean or clean.lower().startswith("unnamed"):
            clean = "column_{}".format(len(seen) + 1)
        # Deduplicate
        if clean in seen:
            seen[clean] += 1
            clean = "{}_{}".format(clean, seen[clean])
        else:
            seen[clean] = 0
        new_cols.append(clean)
    df.columns = new_cols

    # Replace infinities
    num_cols = df.select_dtypes(include="number").columns
    if len(num_cols) > 0:
        df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan)

    return df


def get_analysis_sample(df: pd.DataFrame, n: int = SAMPLE_THRESHOLD,
                         random_state: int = 42) -> pd.DataFrame:
    """
    Return full df if small, else a stratified sample.
    Always reproducible via random_state.
    """
    if len(df) <= n:
        return df
    return df.sample(n=n, random_state=random_state).reset_index(drop=True)

