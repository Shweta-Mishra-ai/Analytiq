"""
engines/pdf/builder.py — assembles the report.

build_pdf keeps the signature it has always had; callers are unaffected
by the package split.
"""
import logging
from datetime import datetime

import pandas as pd


logger = logging.getLogger(__name__)

from app.engines.imprint import named, pdf_info
from app.engines.insight_guard import guard_insights
from app.engines.present import in_words, label, num, plural
from app.engines.story_engine import lead_finding, urgent_ones

from app.engines.pdf.cover import build_cover, with_cover
from app.engines.pdf.document import lay_out
from app.engines.pdf.theme import (
    THEMES, _domain_theme, _styles, _ReportCanvas, SIDE, W,
)
from app.engines.pdf.primitives import _sec
from app.engines.pdf.narrative_sections import (
    _exec_summary, _top_insights, _dq_note, _benchmark_section, _attrition_page,
    _has_reference_ranges, _exec_dashboard, _forecast_section,
)
from app.engines.pdf.predictive_sections import _predictive_section
from app.engines.pdf.lineage import _data_prep_section, has_preparation
from app.engines.pdf.data_sections import (
    _dataset_overview, _estimates_block, _stats_section,
    _bi_section, _chart_page, _governance_section,
    _recommendations,
)
from app.engines.pdf.domain_sections import (
    APPENDIX_TITLE, _appendix, _domain_deep_page,
    has_deep_page,
)
from app.engines.report_blueprints import blueprint_for


# ══════════════════════════════════════════════════════════
#  MAIN PUBLIC FUNCTION  (identical signature to original)
# ══════════════════════════════════════════════════════════

def _lead_figure(df, domain, attrition, predictive):
    """The figure this file is about, for the front page: the rate of what
    happens in it, or the total of what it measures. None without either."""
    if attrition is not None and getattr(attrition, "rate", None) is not None:
        return {"label": "ATTRITION RATE",
                "value": "{:.1f}%".format(attrition.rate),
                "sub": "{:,} of {:,} left".format(attrition.n_left,
                                                  attrition.n_total)}
    rate = getattr(predictive, "base_rate", None)
    if rate:
        target = label(getattr(predictive, "target", "") or "") or "Event rate"
        return {"label": target.upper(), "value": "{:.1f}%".format(rate),
                "sub": "of all records"}
    try:
        from app.engines.domains.registry import spec_for
        from app.engines.pdf.performance_page import _primary_measure
        measure = _primary_measure(df, spec_for(domain))
        if measure is None:
            return None
        values = df[measure].dropna()
        return {"label": label(measure).upper(),
                "value": num(float(values.sum())),
                "sub": "in total"}
    except Exception:
        logger.warning("no lead figure for the cover", exc_info=True)
        return None


def _has_predictive_section(predictive) -> bool:
    """Whether the report carries a Predictive Risk section.

    True both when the model found drivers and when it found nothing:
    "we looked and found no signal" is a result the reader needs, and
    gating on `top_drivers` alone made a failed model indistinguishable
    from one that was never attempted.
    """
    if predictive is None:
        return False
    if getattr(predictive, "top_drivers", None):
        return True
    verdict = getattr(predictive, "verdict", None)
    return verdict is not None and not verdict.usable



def build_pdf(
    df: pd.DataFrame,
    config: dict,
    profile=None,
    cleaning_summary: dict = None,
    stats_report=None,
    bi_report=None,
    ml_report=None,
    chart_data: list = None,
    executive_summary: str = "",
    findings: list = None,
    risks: list = None,
    opportunities: list = None,
    recommendations: list = None,
    top_insights: list = None,
    attrition=None,
    domain: str = "general",
    predictive=None,
    forecast=None,
    top_cluster=None,
    driver_chart: bytes = None,
    risk_heatmap: bytes = None,
    avg_salary_k: float = 0.0,
    governance=None,
    integrity=None,
) -> bytes:
    """Build the report.

    The first sixteen parameters are unchanged and still positional-safe;
    everything after `domain` is optional and additive.

    `predictive` is a predictive.DriverResult and `top_cluster` a
    predictive.TopCluster. Both engines have been in the codebase all
    along, but build_pdf had no parameter to receive their output, so the
    Predictive Risk section simply did not exist and the work was thrown
    away. `driver_chart` and `risk_heatmap` are optional pre-rendered PNGs
    for that section; it falls back to a table when they are absent.
    """

    findings        = findings       or []
    risks           = risks          or []
    opportunities   = opportunities  or []
    recommendations = recommendations or []
    chart_data      = chart_data     or []
    top_insights    = top_insights   or []

    # The engines name a column the way the file does; a report names it
    # the way its reader would.
    def named_well(thing):
        return in_words(thing, df.columns)

    executive_summary, findings, risks, opportunities, recommendations = map(
        named_well, (executive_summary, findings, risks, opportunities,
                     recommendations))
    (top_insights, attrition, bi_report, predictive, top_cluster, forecast,
     governance) = map(named_well, (top_insights, attrition, bi_report,
                                    predictive, top_cluster, forecast,
                                    governance))
    chart_data = [(entry[0], entry[1], named_well(entry[2]), *entry[3:])
                  for entry in chart_data]

    # What the evidence does not carry is held back once, for the whole
    # document. The findings section withheld it, and the cover went on
    # counting it and the action plan still told the reader what to do
    # about it. That section gets all of them, to say how many it kept.
    produced = list(top_insights)
    top_insights = guard_insights(produced).kept

    # ── Theme selection ───────────────────────────────────
    theme_name = config.get("theme_name", "")
    if theme_name not in THEMES:
        auto_key  = _domain_theme(domain)
        theme_name = auto_key
    T = THEMES[theme_name]
    config["domain"]     = domain
    config["theme_name"] = theme_name

    report_title = named(config, "title") or "Data Analysis Report"
    client_name  = named(config, "client_name")
    agency_name  = named(config, "agency_name")
    report_date  = datetime.now().strftime("%B %d, %Y")

    # ── What the cover says ───────────────────────────────
    n_rows    = len(df)
    miss_pct  = df.isna().mean().mean() * 100
    qual      = getattr(profile, "overall_quality_score", "—")

    # A cover reports the business, not the file. Three of the four figures
    # used to be metadata — a quality score, a missing-data percentage, and
    # a count of the charts inside — which told a client nothing they had
    # asked to know. The figure the file is about leads instead.
    n_found, n_action = len(top_insights), len(urgent_ones(top_insights))
    # One spelling of this number for the whole document — see
    # present.quality_score.
    from app.engines.present import quality_score as _quality_score
    figures = [f for f in (_lead_figure(df, domain, attrition, predictive),) if f]
    figures += [
        {"label": "RECORDS", "value": "{:,}".format(n_rows),
         "sub": "{} fields".format(df.shape[1])},
        {"label": "NEED ACTION", "value": str(n_action),
         "sub": "of {} {}".format(n_found, plural(n_found, "finding"))}
        if n_found else
        {"label": "FINDINGS", "value": "None",
         "sub": "met the evidence standard"},
        {"label": "DATA QUALITY",
         "value": "{} / 100".format(_quality_score(qual)),
         "sub": "{:.1f}% missing".format(miss_pct) if miss_pct else
         "nothing missing"}]
    lead = lead_finding(top_insights)
    finding = (("THE FINDING THAT MATTERS MOST",
                str(getattr(lead, "title", "")))
               if lead is not None else
               ("WHAT WAS EXAMINED",
                "{:,} records and {} columns. Nothing in them met the "
                "standard of evidence this report holds a finding to.".format(
                    n_rows, df.shape[1])))

    # ── Cover page ────────────────────────────────────────
    # Off unless a model is assigned to the cover_art task, in which
    # case this returns the image plus the caption that must accompany
    # it. Never touches an exhibit — see ai/imagery.py.
    cover_art = None
    try:
        from app.ai import imagery
        cover_art = imagery.generate_cover(
            title=report_title,
            domain=str(domain or ""))
    except Exception:
        logger.warning("cover artwork step failed — using the flat cover",
                       exc_info=True)

    # The cover names the discipline this report is about, as the domain
    # calls it. Taken from the colour theme, which domains share, it headed
    # an education report WORKFORCE ANALYTICS.
    band = config.get("cover_label") or ""
    if not band:
        try:
            from app.engines.domains.registry import spec_for
            band = spec_for(domain).cover_label
        except Exception:
            logger.debug("cover label lookup failed", exc_info=True)
    confidential = bool(config.get("confidential"))
    prepared_by = named(config, "prepared_by")
    # The cover previously carried "Powered by Groq Llama 3.3 70B". Naming
    # the model on the front page of a client deliverable invites the
    # reader to discount everything behind it, and says nothing about
    # whether the analysis is sound.
    cover_bytes = build_cover(
        T, report_title, band=band or T.get("domain_label", ""),
        subtitle=named(config, "subtitle"), agency=agency_name,
        finding=finding, figures=figures,
        facts=[(k, v) for k, v in (
            ("PREPARED FOR", client_name), ("PREPARED BY", prepared_by),
            ("DATE", report_date),
            ("CLASSIFICATION", "CONFIDENTIAL" if confidential else ""))
            if v],
        mark=named(config, "mark"), art=cover_art,
        logo=config.get("logo_path", ""))

    # ── Content pages ─────────────────────────────────────
    CW  = W - 2 * SIDE

    def canvas_maker(fn, **kw):
        return _ReportCanvas(fn, T=T,
                             report_title=report_title,
                             client_name=client_name,
                             report_date=report_date,
                             confidential=bool(config.get("confidential")),
                             agency_name=agency_name,
                             subtitle=named(config, "subtitle"),
                             mark=named(config, "mark"), **kw)

    s     = _styles(T)

    def _exhibits(story):
        _sec(story, s, T, "Exhibits", "Each chart with the reading it supports")
        for i, entry in enumerate(chart_data, 1):
            title, img_bytes, narrative = entry[0], entry[1], entry[2]
            # The spec rides along when the caller has it, so the page can
            # print the figures the chart was drawn from.
            spec = entry[3] if len(entry) > 3 else None
            _chart_page(story, s, T, img_bytes, title, narrative, i, CW,
                        df=df, spec=spec)

    # Drawn once, though the story is assembled twice.
    outlook_chart = None
    if forecast is not None and getattr(forecast, "usable", False):
        try:
            from app.engines.charts.plots import make_forecast_chart
            outlook_chart = make_forecast_chart(forecast, theme_name)
        except Exception:
            logger.warning("the projection could not be drawn; its table "
                           "stands alone", exc_info=True)

    # ── What the report holds, in reading order ───────────
    # The contents page and the body are both made from this list, so
    # neither can name a section the other does not have. What was found
    # and what to do about it come first; what a reader needs in order to
    # check it stands behind them. The provenance of the file used to be
    # pages three to five, ahead of every finding.
    #
    # Nothing here starts a page. Each section used to, and so did each
    # chart, and a section of three lines left the rest of its page blank.
    # See pdf/layout.py for what keeps a heading with its table and a
    # chart whole.
    table_name = config.get("source_table") or "source_table"
    parts = [
        ("Report at a Glance", lambda story: _exec_dashboard(
            story, s, T, df, profile, top_insights, executive_summary, CW,
            top_cluster=top_cluster, driver_result=predictive,
            avg_salary_k=avg_salary_k)),
        ("Executive Summary", lambda story: _exec_summary(
            story, s, T, executive_summary, findings, risks, opportunities,
            CW)),
        ("Data Quality & Transparency Note", lambda story: _dq_note(
            story, s, T, df, profile, CW, cleaned=cleaning_summary)),
        ("{} — Findings".format(blueprint_for(domain).label),
         lambda story: _top_insights(story, s, T, produced, CW,
                                     domain=domain)),
    ]
    if attrition:
        parts.append(("Attrition Deep Dive", lambda story: _attrition_page(
            story, s, T, attrition, CW)))
    if _has_predictive_section(predictive):
        # The heading depends on which way the predicted column points,
        # so the contents entry has to be asked the same question. It
        # used to be the literal string, which meant a sales report
        # listed "Predictive Risk Analysis" in its contents and then
        # printed "Predictive Opportunity Analysis" on the page.
        from app.engines.outcome_direction import direction_for
        parts.append((
            direction_for(getattr(predictive, "target", ""),
                          domain).section_title,
            lambda story: _predictive_section(
                story, s, T, predictive, CW, avg_salary_k=avg_salary_k,
                top_cluster=top_cluster, driver_chart=driver_chart,
                risk_heatmap=risk_heatmap, domain=domain)))
    if forecast is not None:
        parts.append(("Outlook", lambda story: _forecast_section(
            story, s, T, forecast, CW, chart=outlook_chart)))
    if has_deep_page(domain):
        from app.engines.pdf.performance_page import deep_page_title
        parts.append((deep_page_title(domain), lambda story: _domain_deep_page(
            story, s, T, df, config, CW, domain, profile=profile)))
    if _has_reference_ranges(domain, df):
        parts.append(("Performance Against Published Ranges",
                      lambda story: _benchmark_section(
                          story, s, T, domain, CW, df=df)))
    parts.append(("Dataset Overview & Descriptive Statistics",
                  lambda story: (
                      _dataset_overview(story, s, T, df, profile, CW),
                      _estimates_block(story, s, T, df, CW))))
    if stats_report:
        parts.append(("Statistical Analysis", lambda story: _stats_section(
            story, s, T, stats_report, CW)))
    if bi_report:
        parts.append(("Business Intelligence", lambda story: _bi_section(
            story, s, T, bi_report, CW)))
    if chart_data:
        parts.append(("Exhibits", _exhibits))
    parts.append(("Recommendations & Action Plan",
                  lambda story: _recommendations(
                      story, s, T, recommendations, CW,
                      insights=top_insights)))
    if governance is not None:
        parts.append(("Data Governance", lambda story: _governance_section(
            story, s, T, governance, CW, integrity=integrity)))
    if has_preparation(cleaning_summary):
        parts.append(("Data Preparation", lambda story: _data_prep_section(
            story, s, T, cleaning_summary, CW, table=table_name)))
    parts.append((APPENDIX_TITLE, lambda story: _appendix(
        story, s, T, config, CW, domain=domain, df=df,
        cleaning_summary=cleaning_summary, source_table=table_name)))

    pages = lay_out(parts, s, T, CW, canvas_maker, under={
        "Exhibits": [str(entry[0]) for entry in chart_data]})
    return with_cover(cover_bytes, pages, pdf_info(
        report_title, agency_name or prepared_by))
