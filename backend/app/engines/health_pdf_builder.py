"""
engines/health_pdf_builder.py — the health report as a PDF.

What state a file is in, what it shows, and what to do about both. Made of
the same blocks as the analysis report, on the same pages, so that two
documents from one product look like it.
"""
from __future__ import annotations

import logging
from datetime import datetime
from types import SimpleNamespace
from typing import List, Optional

import pandas as pd

from app.engines.domains.base import correlations
from app.engines.imprint import pdf_info, prepared_for
from app.engines.pdf.cover import build_cover, with_cover
from app.engines.pdf.data_sections import (
    _measures, _measures_table, _recommendations, has_measures,
)
from app.engines.pdf.document import lay_out
from app.engines.pdf.narrative_sections import _exec_summary
from app.engines.pdf.primitives import (
    Paragraph, _clean, _facts, _figure, _gtable, _insight_card, _kpi_row,
    _note, _panel, _sec, Gap, is_id_col,
)
from app.engines.pdf.theme import (
    SIDE, THEMES, W, _domain_theme, _ReportCanvas, _styles,
)
from app.engines.present import (
    count, in_words, label, num, plural, quality_score, sentence, signed,
    truncate, value,
)
from app.services.dtypes import fields_by_kind, is_yes_no

logger = logging.getLogger(__name__)

# Other modules' name for the shared cleaner.
_clean_text = _clean

REPORT_TITLE = "Data Health & Business Insights"

# How many columns the inventory lists, and how many pairs.
COLUMNS, PAIRS = 40, 8


def build_health_pdf(df: pd.DataFrame, niche: str, health: dict,
                     insights: list, fname: str,
                     agency_name: str = "",
                     executive_summary: str = "",
                     key_findings: Optional[List[str]] = None,
                     risks: Optional[List[str]] = None,
                     opportunities: Optional[List[str]] = None,
                     actions: Optional[List[str]] = None,
                     mark: str = "", client_name: str = "") -> bytes:
    """Client-facing data health and business insights report.

    The narrative arguments are optional, and a section with nothing to say
    is neither printed nor listed.
    """
    def words(thing):
        return in_words(thing, df.columns)

    (executive_summary, key_findings, risks, opportunities, actions,
     insights) = map(words, (
         executive_summary, list(key_findings or []), list(risks or []),
         list(opportunities or []), list(actions or []),
         [{**card, "parts": None, **words(card.get("parts") or {})}
          for card in insights or []]))

    theme_name = _domain_theme(niche)
    T = THEMES[theme_name]
    s, CW = _styles(T), W - 2 * SIDE
    today = datetime.now().strftime("%B %d, %Y")
    charts = _charts(df, theme_name)
    pairs = _pairs(df)

    from app.engines.report_blueprints import blueprint_for
    findings_title = "{} — Findings".format(blueprint_for(niche).label)

    parts = [("Data Health Overview", lambda story: _overview(
        story, s, T, df, health, niche, CW))]
    if executive_summary or key_findings or risks or opportunities:
        parts.append(("Executive Summary", lambda story: _exec_summary(
            story, s, T, executive_summary, key_findings, risks,
            opportunities, CW)))
    if insights:
        parts.append((findings_title, lambda story: _findings(
            story, s, T, insights, findings_title, CW)))
    if charts:
        parts.append(("Visual Analysis", lambda story: _visuals(
            story, s, T, charts, CW)))
    if has_measures(df):
        parts.append(("Descriptive Statistics", lambda story: (
            _sec(story, s, T, "Descriptive Statistics",
                 "What a typical record holds, and how far they spread"),
            _measures_table(story, s, T, df, CW))))
    parts.append(("Column Quality Analysis", lambda story: _columns(
        story, s, T, df, CW)))
    if pairs is not None:
        parts.append(("Correlation Analysis", lambda story: _correlations(
            story, s, T, pairs, CW)))
    if actions:
        parts.append(("Recommended Actions", lambda story: _recommendations(
            story, s, T, actions, CW, title="Recommended Actions",
            insights=[SimpleNamespace(**card) for card in insights])))
    parts.append(("How This Was Measured", lambda story: _method(
        story, s, T, prepared_for(client_name, today, agency_name), fname)))

    def canvas(fn, **kw):
        return _ReportCanvas(
            fn, T=T, report_title=REPORT_TITLE, client_name=client_name,
            report_date=today, confidential=True, agency_name=agency_name,
            mark=mark, **kw)

    pages = lay_out(parts, s, T, CW, canvas, under={
        "Visual Analysis": [title for title, _ in charts]})
    return with_cover(_cover(T, df, niche, health, fname, agency_name,
                             client_name, today, mark), pages,
                      pdf_info("{} — {}".format(REPORT_TITLE, fname),
                               agency_name))


def _cover(T, df, niche, health, fname, agency_name, client_name, today,
           mark) -> bytes:
    from app.engines.domains.registry import spec_for
    missing, repeated = health["missing_pct"], health["dup_pct"]
    verdict = health.get("blocking_defect") or _state(missing, repeated)
    return build_cover(
        T, REPORT_TITLE, band=spec_for(niche).cover_label, agency=agency_name,
        finding=("GRADE {}: {}".format(health["grade"],
                                       str(health["label"]).upper()),
                 verdict),
        figures=[
            {"label": "HEALTH SCORE", "value": quality_score(health["score"]),
             "sub": "out of 100"},
            {"label": "RECORDS", "value": count(health["rows"]),
             "sub": "{} fields".format(health["cols"])},
            {"label": "MISSING", "value": "{}%".format(missing),
             "sub": "of all cells"},
            {"label": "REPEATED", "value": "{}%".format(repeated),
             "sub": "of all rows"}],
        facts=[(k, v) for k, v in (
            ("PREPARED FOR", client_name), ("PREPARED BY", agency_name),
            ("DATASET", fname), ("DATE", today)) if v],
        foot="CONFIDENTIAL · Findings derive solely from the supplied "
             "dataset and the period it covers", mark=mark)


def _state(missing: float, repeated: float) -> str:
    """The state of the file in a sentence."""
    gaps = ("Every cell is filled" if not missing else
            "{}% of the cells are empty".format(missing))
    rows = ("no row is repeated" if not repeated else
            "{}% of the rows repeat another".format(repeated))
    return "{} and {}.".format(gaps, rows)


# ══════════════════════════════════════════════════════════
#  SECTIONS
# ══════════════════════════════════════════════════════════

def _overview(story, s, T, df, health, niche, CW):
    from app.engines.domains.registry import label_for
    _sec(story, s, T, "Data Health Overview",
         "The state of the file, before anything is concluded from it")
    grade = str(health["grade"])
    tone = (T["positive"] if grade[:1] in "AB" else
            T["warning"] if grade[:1] == "C" else T["negative"])

    def share(v, limit):
        return T["positive"] if v <= limit else T["warning"]

    _kpi_row(story, s, T, [
        {"label": "HEALTH SCORE", "value": quality_score(health["score"]),
         "sub": "out of 100", "color": tone},
        {"label": "GRADE", "value": grade, "sub": health["label"],
         "color": tone},
        {"label": "MISSING", "value": "{}%".format(health["missing_pct"]),
         "sub": "of all cells", "color": share(health["missing_pct"], 1)},
        {"label": "REPEATED ROWS", "value": "{}%".format(health["dup_pct"]),
         "sub": "of all rows", "color": share(health["dup_pct"], 1)},
    ], CW)

    # When one fault caps the grade, the score and the grade disagree by
    # design: 71 of 100 beside a D. The reason stands right under them.
    blocking = health.get("blocking_defect") or ""
    if blocking:
        story.append(_panel(Paragraph(
            '<font color="{}"><b>Why this grade is capped:</b></font> {}'
            .format(T["negative"], _clean(blocking)), s["body"]),
            T["bg_light"]))
        story.append(Gap(8))

    kinds = [(name, len(cols)) for name, cols in fields_by_kind(df).items()
             if cols]
    empty, repeated = int(df.isna().sum().sum()), int(df.duplicated().sum())
    _facts(story, T, [
        ["Kind of data", sentence(label_for(niche)).rstrip(".")],
        ["Size", "{} {} in {} {}".format(
            count(len(df)), plural(len(df), "row"), df.shape[1],
            plural(df.shape[1], "column"))],
        ["Columns", ", ".join("{} {}".format(n, name)
                              for name, n in kinds)],
        ["Empty cells", "None" if not empty else
         "{}, {}% of all".format(count(empty), health["missing_pct"])],
        ["Repeated rows", "None" if not repeated else
         "{}, {}% of all".format(count(repeated), health["dup_pct"])],
        ["Columns with extreme values", "None" if not health["outlier_pct"]
         else "{}% of the numeric ones".format(health["outlier_pct"])],
    ], [CW * 0.32, CW * 0.68])


def _findings(story, s, T, insights, title, CW):
    _sec(story, s, T, title,
         "What was found, the evidence for it, and what to do")
    for i, card in enumerate(insights, 1):
        said = {k: card[k] for k in ("problem", "cause", "evidence",
                                     "impact") if card.get(k)}
        _insight_card(story, s, T, {
            "severity": card.get("severity"), "title": card.get("title"),
            "action": card.get("action"),
            **(said or {"body": str(card.get("body", "")).replace("*", "")}),
        }, CW, num=i)


def _charts(df, theme_name) -> list:
    """Business charts, and none where the file has no real measure."""
    try:
        from app.engines.chart_exporter import generate_all_charts
        return [(title, png) for title, png, *_ in generate_all_charts(
            df, theme_name=theme_name, max_charts=5) if png]
    except Exception:
        logger.warning("chart generation failed for the health report",
                       exc_info=True)
        return []


def _visuals(story, s, T, charts, CW):
    _sec(story, s, T, "Visual Analysis",
         "Drawn from the measures; identifiers and columns that never "
         "vary are left out")
    for title, png in charts:
        _figure(story, s, T, png, title, CW, toc=True,
                source="Computed from the submitted dataset.")


def _status(series, rows: int, T) -> str:
    empty = series.isna().mean() * 100
    if empty > 20:
        word, colour = "Many gaps", T["negative"]
    elif empty > 5:
        word, colour = "Some gaps", T["warning"]
    elif series.nunique() <= 1:
        word, colour = "Never varies", T["negative"]
    elif is_id_col(series.name, series):
        word, colour = "Identifier", T["text_muted"]
    else:
        word, colour = "Good", T["positive"]
    return '<font color="{}"><b>{}</b></font>'.format(colour, word)


def _columns(story, s, T, df, CW):
    _sec(story, s, T, "Column Quality Analysis",
         "One line for each column. More than 5% empty, or a value that "
         "never changes, needs attention first")
    kind = {c: name for name, cols in fields_by_kind(df).items()
            for c in cols}

    def ends(col):
        known = df[col].dropna()
        numeric = pd.api.types.is_numeric_dtype(known)
        if (known.empty or is_yes_no(known) or is_id_col(col, known)
                or not (numeric or kind.get(col) == "date")):
            return ["\u2014", "\u2014"]
        if numeric:
            return [num(known.min()), num(known.max())]
        return ["{:%d %b %Y}".format(v) if hasattr(v, "strftime")
                else _clean(truncate(str(v), 14))
                for v in (known.min(), known.max())]

    rows = []
    for col in list(df.columns)[:COLUMNS]:
        known = df[col].dropna()
        example = known.iloc[0] if len(known) else None
        rows.append([
            _clean(truncate(label(col), 34)),
            str(kind.get(col, "text")).capitalize(),
            "{:.1f}%".format(df[col].isna().mean() * 100),
            count(df[col].nunique()), *ends(col),
            "\u2014" if example is None else
            "{:%d %b %Y}".format(example) if hasattr(example, "strftime")
            else _clean(truncate(value(example), 22)),
            _status(df[col], len(df), T)])
    _gtable(story, T, ["Column", "Type", "Empty", "Distinct", "Lowest",
                       "Highest", "Example", "Status"], rows,
            [CW * x for x in (0.20, 0.10, 0.08, 0.10, 0.12, 0.12, 0.15,
                              0.13)])
    if df.shape[1] > COLUMNS:
        _note(story, s, "The first {} of {} columns.".format(
            COLUMNS, df.shape[1]))


def _pairs(df) -> Optional[list]:
    """What moves with what; None where there are no two measures."""
    measures = _measures(df)
    if len(measures) < 2:
        return None
    try:
        return [p for p in correlations(df[measures])
                if p.get("significant", True)]
    except Exception:
        logger.warning("correlations failed for the health report",
                       exc_info=True)
        return None


def _correlations(story, s, T, pairs, CW):
    _sec(story, s, T, "Correlation Analysis",
         "Which measures move together. That they do does not say that one "
         "causes the other")
    built = any(p.get("arithmetic") for p in pairs)
    pairs = [p for p in pairs if not p.get("arithmetic")]
    if not pairs:
        story.append(Paragraph(
            "The only measures that move together closely are worked out "
            "from one another, which says how the file is built and not how "
            "the business behaves." if built else
            "No two measures move together closely enough to act on. None "
            "of them can stand in for another.", s["body"]))
        return
    _gtable(story, T, ["Column", "Column", "r", "Strength",
                       "Variation shared", "They move"],
            [[label(p["col_a"]), label(p["col_b"]), signed(p["r"], 2),
              str(p["strength"]).capitalize(),
              "{:.0f}%".format(p["r"] ** 2 * 100),
              "Together" if p["r"] > 0 else "Opposite ways"]
             for p in pairs[:PAIRS]],
            [CW * x for x in (0.24, 0.24, 0.09, 0.14, 0.15, 0.14)])
    if built:
        _note(story, s, "Pairs where one column is worked out from the other "
                        "are left out: they say how the file is built.")


_METHOD = (
    ("What the score is",
     "The health score is the same figure the analysis report prints for "
     "this dataset: completeness at 60%, freedom from repeated records at "
     "30%, and the quality of each column at 10%."),
    ("What the grade is",
     "The grade is a judgement rather than an average, so it has a floor. "
     "One ruinous fault caps it whatever the score: a file that is mostly "
     "repeated rows, or one where no column varies, cannot grade well "
     "however complete it is. Where the grade has been capped, the reason "
     "is stated beside it."),
    ("What the findings rest on",
     "Group differences are tested with Kruskal-Wallis or Mann-Whitney "
     "where the distribution is not normal and with ANOVA or Welch's t-test "
     "where it is; the choice follows the data. Findings that did not "
     "survive correction for multiple testing were dropped rather than "
     "reported with a caveat."),
    ("What it does not support",
     "Everything here describes association within this dataset and the "
     "period it covers. Nothing establishes cause. A column computed from "
     "another, such as revenue from units and price, is not reported as an "
     "explanation of itself."),
    ("What would change the answer",
     "Figures describe the file as supplied. If the export was filtered, "
     "covers part of a period, or was taken before a correction, every "
     "number here inherits that."),
)


def _method(story, s, T, prepared: str, fname: str):
    _sec(story, s, T, "How This Was Measured")
    for heading, text in _METHOD:
        story.append(Paragraph("<b>{}.</b> {}".format(heading, text),
                               s["body"]))
    story.append(Gap(8))
    story.append(_panel(Paragraph(
        "<b>Basis of preparation.</b> {}. Source: {}. All figures derive "
        "solely from the supplied dataset. Recommendations assume the data "
        "is complete and accurate as supplied.".format(
            _clean(prepared), _clean(fname)), s["sm"]), T["bg_light"]))
