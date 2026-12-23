"""
engines/readiness.py — is this data fit to analyse yet?

The app would happily run correlations, segmentation and a client PDF
over a file where the revenue column is text, half the rows are a
duplicated export, and the date column is unparsed strings. Every figure
that comes out is arithmetically correct and describes something other
than the client's business. Nothing anywhere said so.

This module answers one question before any analysis runs: **is the data
ready, and if not, exactly what has to happen first.** It draws a hard
line between:

  - **Blockers** — analysis run now would mislead. A numeric column
    stored as text is silently excluded from every statistic; duplicate
    identity keys double every sum. These are not warnings, they are
    reasons the output would be wrong.
  - **Advisories** — worth fixing, but the analysis is still valid.

It also records the governance facts a consultant has to know before
sending anything anywhere: what personal data is in the file, whether
values have been imputed, and how much of the file is actually
observed rather than filled in.

Deliberately not a cleaner. It reports; `data_cleaner` fixes.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import List

import pandas as pd

from app.engines.domains.base import is_id_column
from app.engines.present import join_and, plural
from app.services.dtypes import is_text_dtype, text_columns

logger = logging.getLogger(__name__)

# A text column where this share of values parse as numbers is a number
# column that lost its type somewhere — an export with thousands
# separators, a currency symbol, or a stray "N/A".
NUMERIC_TEXT_SHARE = 0.80
DATE_TEXT_SHARE = 0.80
# Above this, a statistic is describing imputed values as much as
# observed ones.
HEAVY_MISSING_PCT = 40.0
MIN_ROWS_FOR_ANALYSIS = 30
# An identifier that is this close to one value per row was meant to have
# exactly one.
NEARLY_A_KEY = 0.90
# What an issue is about when it is not about one column.
WHOLE_FILE = "Whole file"
ALL_COLUMNS = "All columns"


@dataclass
class ReadinessIssue:
    column: str
    issue: str
    consequence: str      # what goes wrong in the analysis if this stands
    fix: str
    blocking: bool


@dataclass
class ReadinessReport:
    ready: bool = True
    rows: int = 0
    columns: int = 0
    issues: List[ReadinessIssue] = field(default_factory=list)
    personal_data_columns: List[str] = field(default_factory=list)
    observed_pct: float = 100.0
    summary: str = ""

    @property
    def blockers(self) -> List[ReadinessIssue]:
        return [i for i in self.issues if i.blocking]

    @property
    def advisories(self) -> List[ReadinessIssue]:
        return [i for i in self.issues if not i.blocking]


# ══════════════════════════════════════════════════════════
#  Personal data
# ══════════════════════════════════════════════════════════

def find_personal_data(df: pd.DataFrame) -> List[str]:
    """Columns that say who somebody is, by name or by what is in them.

    Classified by the engine that writes the governance page, so that the
    two cannot disagree in one report. This drives a disclosure, not a
    block: it is the client's data and their decision, but a report that
    leaves the building with 3,000 email addresses in an appendix is the
    kind of thing that ends an engagement.
    """
    from app.engines.governance import says_who
    return says_who(df)


# ══════════════════════════════════════════════════════════
#  Checks
# ══════════════════════════════════════════════════════════

def _numeric_share(s: pd.Series) -> float:
    sample = s.dropna().astype(str).str.strip()
    sample = sample[sample != ""]
    if sample.empty:
        return 0.0
    cleaned = (sample.str.replace(r"[,\s]", "", regex=True)
                     .str.replace(r"^[\$₹€£]", "", regex=True)
                     .str.replace(r"%$", "", regex=True))
    return float(pd.to_numeric(cleaned, errors="coerce").notna().mean())


def _date_share(s: pd.Series) -> float:
    sample = s.dropna().astype(str).head(500)
    if sample.empty:
        return 0.0
    # A bare integer year or an id like "20240001" parses as a date and
    # would otherwise turn every numeric-looking id column into a
    # "date stored as text" finding.
    if sample.str.fullmatch(r"\d+").mean() > 0.5:
        return 0.0
    try:
        parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    except (ValueError, TypeError):
        return 0.0
    return float(parsed.notna().mean())


def _check_types(df: pd.DataFrame, issues: List[ReadinessIssue]) -> None:
    for col in text_columns(df):
        s = df[col]
        if is_id_column(col, s):
            continue
        if _numeric_share(s) >= NUMERIC_TEXT_SHARE:
            issues.append(ReadinessIssue(
                column=str(col),
                issue="numbers are stored as text",
                consequence=(
                    "This column is excluded from every mean, correlation, "
                    "chart and model — the analysis proceeds without it and "
                    "says nothing about the omission."),
                fix=("Convert to a numeric type after stripping separators "
                     "and currency symbols (auto-clean does this)."),
                blocking=True))
        elif _date_share(s) >= DATE_TEXT_SHARE:
            issues.append(ReadinessIssue(
                column=str(col),
                issue="dates are stored as text",
                consequence=(
                    "No trend, seasonality or time-series analysis can run "
                    "on this column, and it sorts alphabetically — "
                    "'10 Jan' before '2 Feb'."),
                fix="Parse to a datetime type.",
                blocking=True))


def _check_missing(df: pd.DataFrame, issues: List[ReadinessIssue]) -> None:
    for col in df.columns:
        pct = float(df[col].isna().mean() * 100)
        if pct >= 100:
            issues.append(ReadinessIssue(
                column=str(col), issue="entirely empty",
                consequence="Carries no information and clutters every table.",
                fix="Drop the column.", blocking=False))
        elif pct >= HEAVY_MISSING_PCT:
            issues.append(ReadinessIssue(
                column=str(col),
                issue=f"{pct:.0f}% missing",
                consequence=(
                    "Any average or correlation using this column is "
                    "computed on a minority of the rows, and if it is "
                    "imputed the result is largely invented."),
                fix=("Source the missing values, or accept the column as "
                     "descriptive only and keep it out of conclusions."),
                blocking=True))


def _check_duplicates(df: pd.DataFrame, issues: List[ReadinessIssue]) -> None:
    exact = int(df.duplicated().sum())
    if exact:
        issues.append(ReadinessIssue(
            column=ALL_COLUMNS,
            issue="{:,} duplicate {} ({:.1f}%)".format(
                exact, plural(exact, "row"), exact / max(len(df), 1) * 100),
            consequence=(
                "Every count, sum and average is inflated by the repeated "
                "rows, and a segment that happens to be duplicated looks "
                "larger than it is."),
            fix="Remove exact duplicates (auto-clean does this).",
            blocking=True))

    for col, repeats in _broken_keys(df):
        issues.append(ReadinessIssue(
            column=str(col),
            issue="identifier repeats for {:,} {}".format(
                repeats, plural(repeats, "row")),
            consequence=(
                "One entity appears more than once, so it is counted "
                "more than once in every total. Exact-duplicate "
                "removal does not catch this because the other "
                "columns differ."),
            fix=("Confirm whether these are genuine repeat events or "
                 "an unresolved join, and aggregate to one row per "
                 "entity if they are not."),
            blocking=True))


def _broken_keys(df: pd.DataFrame) -> list:
    """The identifiers that should have named each row once and do not.

    A customer has many orders, so a customer's number repeating in a list
    of orders is what the list is for. Every file of sales was told it was
    "not ready to analyse" on account of it.
    """
    shares, repeats = {}, {}
    for col in df.columns:
        try:
            if not is_id_column(col, df[col]):
                continue
            known = df[col].dropna()
            if len(known) < 10:
                continue
            repeats[col] = int(known.duplicated().sum())
            shares[col] = 1 - repeats[col] / len(known)
        except Exception:
            logger.debug("duplicate-key check failed for %s", col, exc_info=True)
    if not shares or max(shares.values()) == 1:
        # The rows have a name of their own. What repeats refers to
        # something else: a customer, a shop, a manager.
        return []
    broken = [col for col, share in shares.items() if share >= NEARLY_A_KEY]
    if not broken and not _has_dates(df):
        # Without a date the rows are not events, and the same customer
        # listed twice is a customer counted twice.
        broken = [col for col, share in shares.items() if share >= 0.5]
    return [(col, repeats[col]) for col in broken]


def _has_dates(df: pd.DataFrame) -> bool:
    return any(pd.api.types.is_datetime64_any_dtype(df[c])
               or (is_text_dtype(df[c])
                   and _date_share(df[c]) >= DATE_TEXT_SHARE)
               for c in df.columns)


def _check_shape(df: pd.DataFrame, issues: List[ReadinessIssue]) -> None:
    if len(df) < MIN_ROWS_FOR_ANALYSIS:
        issues.append(ReadinessIssue(
            column=WHOLE_FILE,
            issue="only {} {}".format(len(df), plural(len(df), "row")),
            consequence=(
                f"Below about {MIN_ROWS_FOR_ANALYSIS} rows, a difference "
                "between groups cannot be distinguished from chance, so any "
                "finding is a description of these rows rather than "
                "evidence about the business."),
            fix="Analyse a fuller extract, or read the figures as indicative.",
            blocking=True))

    # An all-empty column is already reported by the missing-data check;
    # listing it again as "holds a single value" is the same defect twice.
    constant = [str(c) for c in df.columns
                if len(df) > 1 and df[c].nunique(dropna=True) <= 1
                and not df[c].isna().all()]
    if constant:
        issues.append(ReadinessIssue(
            column=", ".join(constant[:6]),
            issue=("holds a single value" if len(constant) == 1 else
                   f"{len(constant)} columns that hold a single value"),
            consequence=(
                "A value that never changes cannot explain any difference, "
                "and it will appear in tables as though it might."),
            fix=("Drop {}, or confirm the extract was filtered as "
                 "intended.".format("it" if len(constant) == 1 else "them")),
            blocking=False))

    numeric = df.select_dtypes(include="number").columns
    measures = [c for c in numeric if not is_id_column(c, df[c])]
    if not measures:
        issues.append(ReadinessIssue(
            column=WHOLE_FILE,
            issue="no measurable quantity",
            consequence=(
                "There is nothing to average, trend or compare — only "
                "labels and identifiers. Analysis can count rows and "
                "nothing else."),
            fix=("Include the value column (revenue, quantity, score, "
                 "duration) this data is about."),
            blocking=True))


def _check_mixed_types(df: pd.DataFrame, issues: List[ReadinessIssue]) -> None:
    for col in text_columns(df):
        sample = df[col].dropna().head(500)
        if len(sample) < 20:
            continue
        share = _numeric_share(sample)
        if 0.25 < share < NUMERIC_TEXT_SHARE:
            issues.append(ReadinessIssue(
                column=str(col),
                issue=f"mixed numbers and text ({share * 100:.0f}% numeric)",
                consequence=(
                    "Sorting, grouping and any threshold applied to this "
                    "column treat '1,200' and 'not recorded' as two labels "
                    "of equal standing."),
                fix=("Separate the real values from the placeholder text, "
                     "then convert."),
                blocking=False))


# ══════════════════════════════════════════════════════════
#  Entry point
# ══════════════════════════════════════════════════════════

def assess_readiness(df: pd.DataFrame) -> ReadinessReport:
    """Everything that has to be true before analysis means anything."""
    report = ReadinessReport(rows=len(df), columns=int(df.shape[1]))
    if df.empty:
        report.ready = False
        report.issues.append(ReadinessIssue(
            column=WHOLE_FILE, issue="no rows",
            consequence="There is nothing to analyse.",
            fix="Upload a file with data in it.", blocking=True))
        report.summary = "This dataset is empty."
        return report

    issues: List[ReadinessIssue] = []
    for check in (_check_shape, _check_types, _check_missing,
                  _check_duplicates, _check_mixed_types):
        try:
            check(df, issues)
        except Exception:
            logger.warning("readiness check %s failed", check.__name__,
                           exc_info=True)

    report.issues = issues
    report.ready = not any(i.blocking for i in issues)
    report.personal_data_columns = find_personal_data(df)
    total_cells = max(int(df.size), 1)
    report.observed_pct = float((1 - df.isna().sum().sum() / total_cells) * 100)
    report.summary = _summarise(report)
    return report


def _summarise(report: ReadinessReport) -> str:
    n_block = len(report.blockers)
    if report.ready:
        base = (
            "This dataset is ready to analyse: {:,} rows across {} columns, "
            "{:.1f}% of cells populated.".format(
                report.rows, report.columns, report.observed_pct))
        tidying = len(report.advisories)
        if tidying:
            base += (" {} {} worth tidying but {} not affect the validity "
                     "of the analysis.".format(
                         tidying, plural(tidying, "point is", "points are"),
                         plural(tidying, "does", "do")))
    else:
        first = report.blockers[0]
        where = {WHOLE_FILE: "the whole file",
                 ALL_COLUMNS: "all columns"}.get(
                     first.column, "'{}'".format(first.column))
        base = (
            "This dataset is not ready to analyse. {} {} would make the "
            "output wrong rather than merely untidy. {} {}: {}.".format(
                n_block, plural(n_block, "issue"),
                "It is in" if n_block == 1 else "The first is in", where,
                first.issue))
    personal = report.personal_data_columns
    if personal:
        base += (" It contains personal data in {} {}: {}. Confirm the "
                 "client has agreed to it being processed and remove it "
                 "from anything shared.".format(
                     len(personal), plural(len(personal), "column"),
                     join_and(personal, limit=5)))
    return base


def readiness_payload(report: ReadinessReport) -> dict:
    """JSON-friendly shape for the API and the report builders."""
    def _issue(i: ReadinessIssue) -> dict:
        return {"column": i.column, "issue": i.issue,
                "consequence": i.consequence, "fix": i.fix,
                "blocking": i.blocking}

    return {
        "ready": report.ready,
        "rows": report.rows,
        "columns": report.columns,
        "observed_pct": round(report.observed_pct, 2),
        "summary": report.summary,
        "blockers": [_issue(i) for i in report.blockers],
        "advisories": [_issue(i) for i in report.advisories],
        "personal_data_columns": report.personal_data_columns,
    }
