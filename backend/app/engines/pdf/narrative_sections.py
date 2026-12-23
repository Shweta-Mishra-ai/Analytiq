"""
engines/pdf/narrative_sections.py — the sections that make an argument.

Executive summary, top insights, data-quality note, readiness, benchmark
context and the attrition page. These read as prose; the tabular
counterparts live in data_sections.py.
"""
import logging

import pandas as pd

from reportlab.lib.units import mm
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Table, TableStyle

logger = logging.getLogger(__name__)

from app.engines.pdf.theme import _c, FONT_BOLD
from app.engines.pdf.primitives import (
    _sec, _kpi_row, _narrative_box, _gtable, _facts, _insight_card, _note,
    _panel, _clean, _exhibit, _exhibit_source, _figure, Gap, Paragraph,
)
from app.engines.industry_benchmarks import REPLACEMENT_COST_RANGE
from app.engines.present import (label as _PL, num as _PN,
                                 truncate as _PT, count, first_step, gist,
                                 in_words, opening, plain, plural,
                                 quality_score as _quality_score)
from app.engines.story_engine import urgent_ones
from app.services.dtypes import fields_by_kind, is_text_dtype

# ══════════════════════════════════════════════════════════
#  EXECUTIVE SUMMARY
# ══════════════════════════════════════════════════════════

# How much of the summary the page at the front quotes as its verdict.
VERDICT = 2


def _exec_summary(story, s, T, summary, findings, risks, opps, CW):
    _sec(story, s, T, "Executive Summary",
         "Key findings and strategic priorities")
    # The verdict just above it is the opening of this same summary, so a
    # summary with nothing more to say is not said twice.
    if summary and " ".join(plain(summary)) != opening(summary, VERDICT):
        _narrative_box(story, s, T, summary)

    # A list of risks is read, not flashed: the words stay in the ink of
    # the page and only the mark in front of them carries the colour.
    for title, items, colour in (
            ("Key Findings", list(findings or [])[:5], T["accent"]),
            ("Business Risks", list(risks or [])[:4], T["negative"]),
            ("Opportunities", list(opps or [])[:3], T["positive"])):
        if not items:
            continue
        story.append(Paragraph(title, s["h3"]))
        for item in items:
            for line in plain(item):
                story.append(Paragraph(
                    '<font color="{}"><b>\u2022</b></font>&nbsp;&nbsp;{}'.format(
                        colour, line), s["bl"]))


# ══════════════════════════════════════════════════════════
#  TOP INSIGHTS
# ══════════════════════════════════════════════════════════

def _top_insights(story, s, T, insights, CW, domain: str = "general"):
    """Findings under the headings the domain's reader expects.

    A flat "Top Insights" list is a tool's default output. A finance
    director reads position, then cost structure, then variance; an HR
    director reads workforce profile, then attrition. Grouping the same
    findings under those headings is the difference between a report that
    was written for them and one that was generated.
    """
    from app.engines.insight_guard import guard_insights, withheld_note
    from app.engines.report_blueprints import blueprint_for, group_insights

    bp = blueprint_for(domain)
    # Last check before anything is printed: a finding with no figure, a
    # future asserted as fact, or a cause the data cannot support does
    # more damage than the finding is worth.
    guarded = guard_insights(list(insights or []))
    insights = guarded.kept
    # The same heading whether or not anything is under it: the contents
    # lists it by this name before anybody knows.
    _sec(story, s, T, "{} — Findings".format(bp.label),
         "Each finding: Problem → Cause → Evidence → Action → Impact")
    if not insights:
        story.append(Paragraph(
            "No finding in this dataset met the evidence threshold for "
            "inclusion. That is a result, not an omission: the analysis "
            "ran and found nothing it could support.", s["body"]))
        note = withheld_note(guarded)
        if note:
            story.append(Paragraph(note, s["note"]))
        return

    num = 0
    for section, items in group_insights(bp, list(insights)):
        story.append(Paragraph(section.title, s["h3"]))
        story.append(Paragraph(section.purpose, s["intro"]))
        for ins in items[:6]:
            num += 1
            _insight_card(story, s, T, ins, CW, num=num)
        if num >= 10:
            break

    note = withheld_note(guarded)
    if note:
        story.append(Gap(3 * mm))
        story.append(Paragraph(note, s["note"]))


# ══════════════════════════════════════════════════════════
#  DATA QUALITY NOTE
# ══════════════════════════════════════════════════════════

def _counted(kinds: dict) -> str:
    """"5 numeric, 2 text, 1 yes or no": every field once, so that the
    parts add up to the whole that stands beside them."""
    return ", ".join("{} {}".format(len(cols), kind)
                     for kind, cols in kinds.items() if cols)


def _dq_note(story, s, T, df: pd.DataFrame, profile, CW, cleaned=None):
    """`cleaned` is the record of what was changed before the analysis."""
    _sec(story, s, T, "Data Quality & Transparency Note",
         "Must read before interpreting any finding")

    dupes     = int(getattr(profile, "duplicate_rows", 0) or 0)
    miss_pct  = getattr(profile, "missing_pct",
                        df.isna().mean().mean() * 100)
    qual      = getattr(profile, "overall_quality_score", "—")
    grade     = getattr(profile, "data_quality_grade", "")

    # The profile is of the data this report is made from, so a copy it
    # counted is a copy in every figure below. The box here used to say
    # the opposite: that all of it was computed without them.
    if dupes > 0:
        story.append(_panel(Paragraph(
            "<b>Repeated rows are included.</b> {} of the {} rows ({:.1f}%) "
            "{} an exact copy of another, and every count, total and average "
            "in this report includes {}. If {} entered twice, remove {} and "
            "build the report again.".format(
                count(dupes), count(len(df)), dupes / max(len(df), 1) * 100,
                plural(dupes, "is", "are"), plural(dupes, "it", "them"),
                plural(dupes, "it was", "they were"),
                plural(dupes, "it", "them")),
            s["body"]), T["warning_bg"]))
        story.append(Gap(3*mm))

    removed = (int((cleaned or {}).get("original_rows") or 0)
               - int((cleaned or {}).get("cleaned_rows") or 0))

    # The four figures of the page at the front stood here again, as large.
    _facts(story, T, [
        ["Quality score", "{} / 100{}".format(
            _quality_score(qual), ", grade {}".format(grade) if grade else "")],
        ["Completeness", "Every cell is filled" if not miss_pct
         else "{} of cells are empty".format(
             "Fewer than 0.1%" if miss_pct < 0.1
             else "{:.1f}%".format(miss_pct))],
        ["Fields", _counted(fields_by_kind(df))],
        *([["Rows left out", "{} of {}, before the analysis. Which, and "
                             "why, is under Data Preparation.".format(
                                 count(removed),
                                 count(cleaned["original_rows"]))]]
          if removed > 0 else []),
    ], [CW * 0.26, CW * 0.74])

    _readiness_block(story, s, T, df, CW)

    # DQ table from profile
    recs = getattr(profile, "recommendations", [])
    if recs:
        story.append(Paragraph("Data Quality Recommendations", s["h3"]))
        for rec in recs[:6]:
            story.append(Paragraph("\u2022&nbsp;&nbsp;" + str(rec), s["bl"]))


def _readiness_block(story, s, T, df: pd.DataFrame, CW):
    """State whether the data was fit to analyse before showing findings.

    A reader is entitled to know that the revenue column was text and was
    therefore in none of the numbers above it. Putting this on the same
    page as the quality note, rather than in an appendix, is the point:
    it is a precondition for the report, not a footnote to it.
    """
    try:
        from app.engines.readiness import (ALL_COLUMNS, WHOLE_FILE,
                                           assess_readiness)
        rep = in_words(assess_readiness(df), df.columns)
    except Exception:
        logger.warning("readiness assessment failed", exc_info=True)
        return

    story.append(Paragraph("Fitness for Analysis", s["h3"]))
    story.append(Paragraph(_clean(rep.summary), s["body"]))

    if rep.blockers:
        rows = [[b.column if b.column in (WHOLE_FILE, ALL_COLUMNS)
                 else _PL(b.column), b.issue, b.consequence]
                for b in rep.blockers[:6]]
        _gtable(story, T, ["Column", "Issue", "Effect on the analysis"],
                rows, [CW * x for x in [0.20, 0.25, 0.55]])
        _note(story, s,
              "Findings in this report were produced despite the above. "
              "Treat any figure that depends on an affected column as "
              "provisional until it is resolved.")
    if rep.personal_data_columns:
        _note(story, s,
              "Personal data present: {}. This report and the underlying "
              "extract should be handled and retained accordingly.".format(
                  ", ".join(_PL(c) for c in rep.personal_data_columns[:8])))


# ══════════════════════════════════════════════════════════
#  INDUSTRY BENCHMARKS (HR domain)
# ══════════════════════════════════════════════════════════

# "Published hr ranges" reads as machine output. Acronym domains keep
# their capitalisation; the rest are title-cased.
def _domain_label(domain: str) -> str:
    """Prose label for a domain. Acronym domains keep their capitalisation
    ("HR", "SaaS"); "Published hr ranges" reads as machine output."""
    from app.engines.domains.registry import label_for
    return label_for(domain)


def _has_reference_ranges(domain, df) -> bool:
    """Whether this dataset has any metric with a published range.

    Checked before the section is added to the contents page, so the
    contents never promises a section the report does not contain.
    """
    from app.engines.industry_benchmarks import (DOMAIN_BENCHMARKS,
                                                 lookup_benchmark)
    if df is None or str(domain or "").lower() not in DOMAIN_BENCHMARKS:
        return False
    return any(lookup_benchmark(str(domain).lower(), str(c)) is not None
               for c in df.columns)


def _benchmark_section(story, s, T, domain, CW, df=None):
    """Reference ranges for this domain, and only this domain.

    What was here before was three hardcoded tables citing "Salesforce
    2024", "Gartner 2024", "Klaviyo 2024" and similar against specific
    figures — precise-looking attributions to reports whose contents
    cannot be checked from inside this app. That is the single most
    damaging thing a report can contain: a reader who looks one up and
    cannot find the number stops believing the rest of the document.
    Most rows also read "—" for the client's own value, so the table was
    largely a list of other people's numbers.

    Every range now comes from services/industry_benchmarks with a named
    source, is looked up strictly within the report's own domain, and is
    only shown for metrics this dataset actually contains. An HR report
    therefore cites HR sources and nothing else.
    """
    from app.engines.industry_benchmarks import (DOMAIN_BENCHMARKS,
                                                 lookup_benchmark)

    domain = str(domain or "").lower()
    if domain not in DOMAIN_BENCHMARKS or df is None:
        return

    def _num_mean(series):
        """Mean robust to Yes/No/True/False string encodings."""
        col = series
        if is_text_dtype(col):
            mapped = col.astype(str).str.strip().str.lower().map(
                {"yes": 1, "no": 0, "true": 1, "false": 0,
                 "y": 1, "n": 0, "1": 1, "0": 0})
            col = mapped if mapped.notna().any() else pd.to_numeric(
                col, errors="coerce")
        else:
            col = pd.to_numeric(col, errors="coerce")
        col = col.dropna()
        return float(col.mean()) if len(col) else None

    rows = []
    for c in df.columns:
        bm = lookup_benchmark(domain, str(c))
        if bm is None:
            continue
        value = _num_mean(df[c])
        if value is None:
            continue
        # A rate stored as 0-1 is the same measure as one stored as 0-100.
        shown = value
        if bm.unit.startswith("/"):
            # A 1-4 answer is not a low one out of five.
            from app.engines.domains.base import infer_scale_bounds
            known = pd.to_numeric(df[c], errors="coerce").dropna()
            top = infer_scale_bounds(known.min(), known.max(), known)[1]
            if "/{:g}".format(top) != bm.unit:
                continue
        if bm.unit == "%" and 0 <= value <= 1 and bm.high > 1:
            shown = value * 100
        if bm.unit in ("%", "x") or bm.unit.startswith("/"):
            value_str = "{:,.1f}{}".format(shown, bm.unit)
            range_str = "{:g}–{:g}{}".format(bm.low, bm.high, bm.unit)
        else:
            value_str = "{:,.1f} {}".format(shown, bm.unit).strip()
            range_str = "{:g}–{:g} {}".format(bm.low, bm.high, bm.unit).strip()

        if shown < bm.low:
            position = "below the range"
        elif shown > bm.high:
            position = "above the range"
        else:
            position = "within the range"
        rows.append([_PL(c), value_str, range_str, position, bm.source])

    if not rows:
        return

    _sec(story, s, T, "Performance Against Published Ranges",
         "Published {} ranges, against the figures in this dataset".format(
             _domain_label(domain)))
    story.append(Paragraph(
        "These are general, publicly-cited ranges, not a licensed benchmark "
        "set, and they move with sector, company size and region. They "
        "answer one question — is this figure in a plausible place — and "
        "nothing more. Where a figure sits outside a range, that is a "
        "prompt to look, not a finding in itself; the comparisons against "
        "this organisation's own distribution elsewhere in this report are "
        "the stronger evidence.", s["body"]))
    story.append(Gap(2 * mm))

    _gtable(story, T,
            ["Metric", "This dataset", "Published range", "Position", "Source"],
            rows,
            [CW * x for x in [0.22, 0.14, 0.17, 0.15, 0.32]])
    _note(story, s,
          "Sources are named per row so each can be checked. No range here "
          "is attributed to a report this analysis has not drawn it from.")


# ══════════════════════════════════════════════════════════
#  ATTRITION PAGE
# ══════════════════════════════════════════════════════════

def _attrition_page(story, s, T, attrition, CW):
    if attrition is None: return
    _sec(story, s, T, "Attrition Deep Dive",
         "Employee turnover analysis — drivers, segments, cost")

    _kpi_row(story, s, T, [
        {"label": "ATTRITION RATE", "value": "{:.1f}%".format(attrition.rate),
         "sub": "{:,} left".format(attrition.n_left),
         "color": T["negative"] if attrition.rate > 15 else T["warning"]},
        {"label": "SEVERITY", "value": attrition.severity.upper(),
         "sub": "set against 10–15% a year", "color": T["negative"]},
        {"label": "FLIGHT RISK", "value": "{:,}".format(attrition.n_flight_risk),
         "sub": "{:.0f}% of remaining".format(attrition.flight_risk_pct),
         "color": T["warning"]},
        {"label": "COST RISK",
         "value": "HIGH" if attrition.n_left > 50 else "MED",
         "sub": REPLACEMENT_COST_RANGE.replace("% of annual salary",
                                               "% of salary"),
         "color": T["negative"]},
    ], CW)

    # One box: the second was a single line in a box of its own.
    _narrative_box(story, s, T, " ".join(filter(None, (
        str(getattr(attrition, "interpretation", "") or "").strip(),
        str(getattr(attrition, "cost_estimate", "") or "").strip()))))

    # Drivers
    drivers = getattr(attrition, "top_drivers", [])
    if drivers:
        story.append(Paragraph("What separates leavers from stayers", s["h3"]))
        story.append(Paragraph(
            "Ranked by how far apart the two groups actually sit, not by "
            "how large the percentage difference looks. Every row below "
            "survived a false-discovery correction across all factors "
            "tested; factors that were statistically significant but "
            "separated almost nobody are not shown.", s["intro"]))
        rows = [[_PL(d.get("factor", "")),
                 "{} ({})".format(_PN(d.get("effect", 0), decimals=2),
                                  d.get("effect_label", "—")),
                 _PT(d.get("detail", ""), 78)]
                for d in drivers[:6]]
        _gtable(story, T, ["Factor", "Separation", "What the data shows"],
                rows, [CW*x for x in [0.24, 0.20, 0.56]])
        _note(story, s,
              "Separation is Cliff's delta for a measured factor and "
              "Cramér's V for a grouped one; both run 0 to 1 and both "
              "answer the same question, so the rows can be compared with "
              "each other. A driver is an association, not a proven cause.")

    # Dept breakdown
    dept_atr = getattr(attrition, "dept_attrition", {})
    if dept_atr:
        sizes = getattr(attrition, "dept_sizes", {}) or {}
        story.append(Paragraph("Attrition by Department", s["h3"]))
        sorted_d = sorted(dept_atr.items(), key=lambda x: x[1], reverse=True)
        rows = []
        thin = False
        for dept, rate in sorted_d:
            n = sizes.get(str(dept))
            # A rate over a small head count moves several points if one
            # person leaves, so it is marked rather than graded against
            # the same threshold as a department twenty times its size.
            small = bool(n is not None and n < 50)
            thin = thin or small
            status = ("Directional" if small else
                      "CRITICAL" if rate > 25 else
                      "HIGH" if rate > 18 else "OK")
            rows.append([_PL(dept),
                         "{:,}".format(n) if n is not None else "—",
                         "{:.1f}%".format(rate), status])
        _gtable(story, T, ["Department", "People", "Rate", "Status"],
                rows, [CW*0.40, CW*0.16, CW*0.18, CW*0.26], severity_col=3)
        if thin:
            _note(story, s,
                  "Departments under 50 people are marked directional: at "
                  "that size a single leaver moves the rate by more than "
                  "the difference being graded.")


# ══════════════════════════════════════════════════════════
#  REPORT AT A GLANCE
#  The one page an executive reads before deciding whether to
#  read any of the others.
# ══════════════════════════════════════════════════════════

def _exec_dashboard(story, s, T, df, profile, top_insights,
                    executive_summary, CW, top_cluster=None,
                    driver_result=None, avg_salary_k: float = 0.0):
    """One-page summary: scale, quality, the verdict, the sharpest pocket of
    risk, and the findings that need action — with the evidence for each in
    the sections that follow."""
    _sec(story, s, T, "Report at a Glance",
         "The short version — full evidence in the sections that follow")

    # Run the same guard the Top Insights section runs. This page renders
    # insight titles and actions directly, so without it an unsupported
    # claim ("revenue will collapse next quarter") is withheld from the
    # findings section and then printed on the summary page anyway — the
    # one page most likely to be read on its own.
    from app.engines.insight_guard import guard_insights
    top_insights = guard_insights(list(top_insights or [])).kept

    qual = getattr(profile, "overall_quality_score", None)
    miss = float(df.isna().mean().mean() * 100)
    n_found, n_urgent = len(top_insights), len(urgent_ones(top_insights))
    _kpi_row(story, s, T, [
        {"label": "RECORDS ANALYSED", "value": "{:,}".format(len(df)),
         "sub": "{} columns".format(len(df.columns)), "color": T["accent"]},
        {"label": "DATA QUALITY",
         "value": _quality_score(qual) if qual is not None else "—",
         "sub": "out of 100",
         "color": T["positive"] if (qual or 0) >= 85 else
                  T["warning"] if (qual or 0) >= 60 else T["negative"]},
        {"label": "MISSING DATA", "value": "{:.1f}%".format(miss),
         "sub": "of all cells",
         "color": T["positive"] if miss < 1 else T["warning"]},
        {"label": "NEED ACTION", "value": str(n_urgent),
         "sub": "of {} {}".format(n_found, plural(n_found, "finding"))
                if n_found else "no findings",
         "color": T["negative"] if n_urgent else T["positive"]},
    ], CW)

    verdict = opening(executive_summary, VERDICT)
    if verdict:
        _narrative_box(story, s, T, "<b>Verdict:</b> " + verdict)

    # The headline decision: the specific segment, and what it is worth.
    if (top_cluster is not None and driver_result is not None
            and getattr(top_cluster, "n_events", 0) >= 10
            and driver_result.top_drivers):
        tc, dr = top_cluster, driver_result
        lift = tc.rate / tc.base_rate if tc.base_rate else 0
        avoidable = (int(round(dr.high_risk_n *
                               max(dr.high_risk_rate - dr.base_rate, 0) / 100.0))
                     if dr.high_risk_n else 0)
        money = ""
        if avoidable > 0 and avg_salary_k and avg_salary_k > 0:
            # What one replacement costs, as given: not a salary, to be
            # taken at 50-200% again.
            money = (" At the {:,.0f}K a replacement costs, as supplied for "
                     "this report, avoiding those {:,} events is worth "
                     "about <b>{:,.0f}K</b>."
                     .format(avg_salary_k, avoidable,
                             avoidable * avg_salary_k))
        elif avoidable > 0:
            # No cost was supplied, so no cost is asserted. The headcount
            # is what the analysis actually establishes; the reader can
            # multiply by a figure they trust.
            money = (" Closing the gap between this group and the base rate "
                     "is worth <b>{:,} events</b> a cycle; multiply by your "
                     "own replacement cost to value it."
                     .format(avoidable))
        _narrative_box(
            story, s, T,
            "<b>Decision headline:</b> the sharpest pocket of risk is "
            "<b>{}</b> — {:,} records at a {:.0f}% rate ({:.1f}x base), "
            "driving {:.0f}% of all events. The factor the model relies on "
            "most is <b>{}</b>.{}".format(
                tc.description, tc.n, tc.rate, lift, tc.share_of_events,
                _PL(dr.top_drivers[0][0]), money))

    if top_insights:
        story.append(Paragraph("Top Findings and Required Actions", s["h3"]))
        _gtable(story, T, ["Priority", "Finding", "First action"],
                [[str(getattr(ins, "severity", "info")).upper(),
                  gist(getattr(ins, "title", ""), 110),
                  gist(first_step(getattr(ins, "action", "")), 130)]
                 for ins in top_insights[:4]],
                [CW * 0.13, CW * 0.45, CW * 0.42], severity_col=0)

    # Severity mix as a proportional bar — readable in one glance.
    sev_counts = {}
    for ins in (top_insights or []):
        sv = getattr(ins, "severity", "info")
        sev_counts[sv] = sev_counts.get(sv, 0) + 1
    total_f = sum(sev_counts.values())
    # A proportional bar earns its place when the mix is worth seeing at
    # a glance. With two findings it renders as two flat blocks reading
    # "1 Critical" and "1 High" directly beneath a table that has just
    # said so — decoration where a summary page can least afford it.
    worth_charting = total_f >= 4 and len(
        [k for k, c in sev_counts.items() if c]) >= 2
    if total_f and worth_charting:
        story.append(Paragraph("Findings by Severity", s["h3"]))
        seg_defs = [("critical", "Critical", T["negative"]),
                    ("high", "High", T["warning"]),
                    ("warning", "Medium", T["warning"]),
                    ("info", "Low", T["info"]),
                    ("positive", "Strength", T["positive"])]
        cells, widths, styles = [], [], []
        col = 0
        for key, lbl, color in seg_defs:
            c = sev_counts.get(key, 0)
            if c == 0:
                continue
            cells.append(Paragraph(
                "<b>{} {}</b>".format(c, lbl),
                ParagraphStyle("sgv", fontName=FONT_BOLD, fontSize=8.5,
                               leading=11, alignment=TA_CENTER,
                               textColor=_c(T["on_status"]))))
            widths.append(CW * c / total_f)
            styles.append(("BACKGROUND", (col, 0), (col, 0), _c(color)))
            col += 1
        if cells:
            segbar = Table([cells], colWidths=widths, rowHeights=[7.5 * mm])
            segbar.setStyle(TableStyle(styles + [
                ("VALIGN",    (0, 0), (-1, -1), "MIDDLE"),
                ("ALIGN",     (0, 0), (-1, -1), "CENTER"),
                ("LINEAFTER", (0, 0), (-2, 0), 1.5, _c(T["paper"])),
            ]))
            story.append(segbar)
            story.append(Gap(3 * mm))

    story.append(Paragraph("Scope of Analysis", s["h3"]))
    _facts(story, T,
           [["Records examined",
              "{:,} rows across {} fields".format(len(df), len(df.columns))],
             ["Field types", _counted(fields_by_kind(df))],
             ["Methods applied",
              "Descriptive statistics, tests of distribution, correlation, "
              "and tests of the differences between groups"],
             ["Findings surfaced",
              "None that met the evidence standard" if not total_f else
              "{}, {}".format(
                  total_f, "none of them critical" if not n_urgent else
                  "to act on first" if n_urgent == total_f else
                  "{} of them to act on first".format(n_urgent))]],
           [CW * 0.26, CW * 0.74])


# ══════════════════════════════════════════════════════════
#  PREDICTIVE RISK
#  Model-based: what the data predicts, not only what it records.
# ══════════════════════════════════════════════════════════



# ══════════════════════════════════════════════════════════
#  OUTLOOK
# ══════════════════════════════════════════════════════════

def _forecast_section(story, s, T, fc, CW, chart=None):
    """What the series is projected to do, or why it is not projected.

    Both outcomes are reported. "This measure is a level with noise around
    it, and the planning figure is the current level" is a useful answer —
    more useful than a projection that no test supported.
    """
    if fc is None:
        return

    measure = _PL(fc.column)
    _sec(story, s, T, "Outlook",
         "Projection for {} — and what it was tested against".format(measure))

    if not fc.usable:
        _narrative_box(story, s, T,
                       "<b>No forecast is shown.</b> " + fc.verdict)
        story.append(Paragraph(
            "A projection is only worth printing when it beats the naive "
            "alternative — carrying the last value forward — on periods the "
            "method never saw. Most business series are a level with noise "
            "around them, and for those the current level is the honest "
            "planning number.", s["body"]))
        return

    _kpi_row(story, s, T, [
        {"label": "METHOD", "value": fc.method.split()[0],
         "sub": fc.method, "color": T["accent"]},
        {"label": "HORIZON", "value": "{} {}s".format(fc.horizon, fc.grain),
         "sub": "from {:,} {}s of history".format(fc.n_periods, fc.grain),
         "color": T["accent"]},
        {"label": "BEATS NAIVE BY", "value": "{:.0f}%".format(fc.skill * 100),
         "sub": "on held-out periods", "color": T["positive"]},
        {"label": "TYPICAL ERROR", "value": _PN(fc.model_error),
         "sub": "vs {} naive".format(_PN(fc.naive_error)),
         "color": T["text"]},
    ], CW)

    source = "Computed from the submitted dataset; interval from held-out " \
             "forecast error."
    if fc.left_out:
        source += " Not used, as the file holds only part of {}: {}.".format(
            "it" if len(fc.left_out) == 1 else "them", ", ".join(fc.left_out))
    if chart:
        _figure(story, s, T, chart,
                "{}: what was recorded and what is projected".format(measure),
                CW, source=source)
    _exhibit(story, s, T,
             "Projected {} with 95% interval".format(measure))
    _gtable(story, T, ["Period", "Projected", "Low", "High"],
            [[p.period, _PN(p.value), _PN(p.lower), _PN(p.upper)]
             for p in fc.points],
            [CW * 0.31, CW * 0.23, CW * 0.23, CW * 0.23])
    _exhibit_source(story, s, T, source)

    _narrative_box(story, s, T, fc.verdict)
    story.append(Paragraph(
        "The interval widens with distance because uncertainty compounds: "
        "a projection four periods out carries the error of every step "
        "before it. Plan against the range, not the line.", s["note"]))

    if fc.candidates:
        story.append(Paragraph("Methods Considered", s["h3"]))
        _exhibit(story, s, T, "Forecast methods and their held-out error")
        _gtable(story, T, ["Method", "Average error on held-out periods"],
                [[n + ("  (selected)" if n == fc.method else ""),
                  _PN(e)] for n, e in fc.candidates],
                [CW * 0.6, CW * 0.4])
        _exhibit_source(story, s, T,
                        "Each method fitted without the final {} periods, "
                        "then scored on them.".format(
                            max(2, min(4, fc.n_periods // 4))))
