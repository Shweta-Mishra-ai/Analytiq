"""
A report should be structured for the function that reads it.

Every report the app produced had one skeleton — executive summary, data
quality, a flat "Top Insights" list, statistics, charts, recommendations
— whatever the data was about. A finance director reads position, then
cost structure, then variance; an HR director reads workforce profile,
then attrition. One ordering cannot serve both, and the one that served
neither read as a tool's default output rather than as a piece of work.

These tests check the structure, not the prose: that the sections a
domain's reader expects appear, in that domain's order, with findings
under the right headings, and that an HR report does not cite finance
conventions or the reverse.
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pypdf
import pytest

from app.engines.report_blueprints import (BLUEPRINTS, GENERAL,
                                           blueprint_for, group_insights)


class _Insight:
    def __init__(self, category, title="A finding worth 12%"):
        self.category = category
        self.title = title
        self.problem = "Something measurable happened."
        self.cause = "What is established, and what is not."
        self.evidence = "n=300, p=0.01"
        self.action = "1. Do the first thing  2. Then the second"
        self.impact = "What it is worth."
        self.severity = "high"
        self.confidence = "High"


# ══════════════════════════════════════════════════════════
#  Blueprints
# ══════════════════════════════════════════════════════════

def test_every_domain_has_a_blueprint():
    for domain in ("finance", "hr", "sales", "ecommerce", "general"):
        assert blueprint_for(domain).domain == domain


def test_an_unknown_domain_falls_back_to_general():
    assert blueprint_for("astrology") is GENERAL
    assert blueprint_for("") is GENERAL
    assert blueprint_for(None) is GENERAL


def test_domains_do_not_share_a_section_order():
    """If two domains produce the same headings, the blueprint is doing
    nothing."""
    orders = {
        name: tuple(s.title for s in bp.sections)
        for name, bp in BLUEPRINTS.items() if name != "general"
    }
    assert len(set(orders.values())) == len(orders), \
        "two domains produce an identical report structure"


def test_each_blueprint_opens_with_basis_and_summary():
    """Scope before findings is the convention every review deliverable
    follows, and it is what stops a figure being read out of context."""
    for name, bp in BLUEPRINTS.items():
        assert bp.sections[0].key == "basis", name
        assert bp.sections[1].key == "summary", name


def test_each_blueprint_closes_with_recommendations_then_method():
    for name, bp in BLUEPRINTS.items():
        assert bp.sections[-2].key == "recommendations", name
        assert bp.sections[-1].key == "method", name


def test_section_titles_use_the_domain_vocabulary():
    hr = [s.title for s in blueprint_for("hr").sections]
    finance = [s.title for s in blueprint_for("finance").sections]
    assert "Workforce Profile" in hr
    assert "Attrition & Retention" in hr
    assert "Financial Position" in finance
    assert "Cost Structure & Operating Leverage" in finance
    assert "Workforce Profile" not in finance


def test_every_section_states_its_purpose():
    """A heading with no statement of what it is for reads as a label."""
    for name, bp in BLUEPRINTS.items():
        for section in bp.sections:
            assert section.purpose.strip(), f"{name}/{section.key}"
            assert len(section.purpose) > 25, f"{name}/{section.key}"


# ══════════════════════════════════════════════════════════
#  Grouping findings
# ══════════════════════════════════════════════════════════

def test_findings_land_in_their_domain_section():
    bp = blueprint_for("finance")
    grouped = group_insights(bp, [
        _Insight("finance_budget"),
        _Insight("finance_margin"),
        _Insight("finance_structure"),
    ])
    titles = [section.title for section, _items in grouped]
    assert titles == ["Financial Position",
                      "Cost Structure & Operating Leverage",
                      "Budget Variance"], titles


def test_grouping_follows_the_blueprint_order_not_the_input_order():
    bp = blueprint_for("finance")
    grouped = group_insights(bp, [
        _Insight("finance_budget"),      # third section
        _Insight("finance_margin"),      # first section
    ])
    assert grouped[0][0].key == "position"


def test_an_unmatched_finding_is_never_dropped():
    """A finding the report does not print is worse than one under a
    slightly wrong heading."""
    bp = blueprint_for("finance")
    grouped = group_insights(bp, [
        _Insight("finance_margin"),
        _Insight("something_the_blueprint_never_heard_of"),
    ])
    kept = [i for _s, items in grouped for i in items]
    assert len(kept) == 2


def test_unmatched_findings_survive_even_with_no_matching_section():
    bp = blueprint_for("finance")
    grouped = group_insights(bp, [_Insight("totally_unknown")])
    kept = [i for _s, items in grouped for i in items]
    assert len(kept) == 1


def test_empty_sections_are_not_emitted():
    """A section with nothing to say is padding, and padding is what makes
    a report feel generated."""
    bp = blueprint_for("finance")
    grouped = group_insights(bp, [_Insight("finance_margin")])
    assert len(grouped) == 1


def test_no_finding_appears_twice():
    bp = blueprint_for("ecommerce")
    # "rating" is listed under two sections in the ecommerce blueprint
    grouped = group_insights(bp, [_Insight("rating")])
    kept = [i for _s, items in grouped for i in items]
    assert len(kept) == 1


def test_grouping_handles_no_findings():
    assert group_insights(blueprint_for("hr"), []) == []


# ══════════════════════════════════════════════════════════
#  It reaches the PDF
# ══════════════════════════════════════════════════════════

def _pdf_text(df, domain, insights):
    from app.engines.data_profiler import profile_dataset
    from app.engines.pdf_builder import build_pdf
    from app.engines.story_engine import generate_story

    story = generate_story(df)
    pdf = build_pdf(
        df=df,
        config={"title": "Review", "subtitle": "", "client_name": "Acme",
                "confidential": True, "theme_name": "", "logo_path": None},
        profile=profile_dataset(df), cleaning_summary=None,
        stats_report=None, bi_report=None, ml_report=None, chart_data=[],
        executive_summary=story.executive_summary, findings=story.key_findings,
        risks=story.business_risks, opportunities=story.opportunities,
        recommendations=story.recommended_actions, top_insights=insights,
        attrition=None, domain=domain,
    )
    return "\n".join((p.extract_text() or "")
                     for p in pypdf.PdfReader(io.BytesIO(pdf)).pages)


@pytest.fixture()
def small_df():
    rng = np.random.default_rng(90)
    n = 120
    return pd.DataFrame({
        "period": pd.date_range("2024-01-01", periods=n, freq="D"),
        "category": rng.choice(["A", "B", "C"], n),
        "revenue": rng.normal(10_000, 1_500, n).round(2),
        "cost": rng.normal(6_000, 900, n).round(2),
    })


def test_a_finance_report_uses_finance_headings(small_df):
    text = _pdf_text(small_df, "finance", [
        _Insight("finance_margin"), _Insight("finance_structure")])
    assert "Financial Performance Review" in text
    assert "Financial Position" in text
    assert "Cost Structure" in text
    assert "Workforce Profile" not in text


def test_an_hr_report_uses_hr_headings(small_df):
    text = _pdf_text(small_df, "hr", [
        _Insight("attrition"), _Insight("compensation")])
    assert "Workforce Analytics Review" in text
    assert "Attrition & Retention" in text
    assert "Compensation & Equity" in text
    assert "Financial Position" not in text


def test_a_finance_report_does_not_cite_hr_bodies(small_df):
    """SHRM and Gallup were in the appendix of every report regardless of
    what it was about."""
    text = _pdf_text(small_df, "finance", [_Insight("finance_margin")])
    for body in ("SHRM", "Gallup", "Mercer"):
        assert body not in text, body
    assert "IFRS" in text or "CFA" in text


def test_an_hr_report_does_not_cite_accounting_standards(small_df):
    text = _pdf_text(small_df, "hr", [_Insight("attrition")])
    assert "IFRS" not in text
    # No figure on these pages was quoted from SHRM or Gallup (there is no
    # attrition page), so neither is listed: a reference list naming bodies
    # the report never used reads as borrowed authority.
    assert "SHRM" not in text and "Gallup" not in text
    flat = " ".join(text.split())
    assert "No figure in this report comes from outside the dataset" in flat


def test_an_hr_report_lists_the_outside_figures_it_quotes():
    """With an attrition page, the report compares the rate with SHRM's
    2022 average and prices leavers at Gallup's one-half to two times
    salary: the appendix names both sources, Gallup with its address."""
    import sys, os
    sys.path.insert(0, os.path.dirname(__file__))
    from conftest import _make_hr_df
    from app.engines.data_profiler import profile_dataset
    from app.engines.domains.hr import _run_attrition
    from app.engines.pdf_builder import build_pdf
    from app.engines.story_engine import generate_story

    df = _make_hr_df()
    story = generate_story(df)
    pdf = build_pdf(
        df=df,
        config={"title": "Review", "subtitle": "", "client_name": "Acme",
                "confidential": True, "theme_name": "", "logo_path": None},
        profile=profile_dataset(df), cleaning_summary=None,
        stats_report=None, bi_report=None, ml_report=None, chart_data=[],
        executive_summary=story.executive_summary, findings=story.key_findings,
        risks=story.business_risks, opportunities=story.opportunities,
        recommendations=story.recommended_actions, top_insights=[],
        attrition=_run_attrition(df), domain="hr",
    )
    text = " ".join("\n".join((p.extract_text() or "")
                               for p in pypdf.PdfReader(io.BytesIO(pdf)).pages).split())
    appendix = text[text.rfind("Figures this report takes from outside the dataset"):]
    assert "SHRM" in appendix and "Gallup" in appendix
    assert "gallup.com/workplace/247391" in appendix.replace(" ", "")
    assert "No figure in this report comes from outside the dataset" not in text


def test_the_references_say_what_they_are_worth(small_df):
    """A reader asks "against what?" and the honest answer for most of
    these is a convention, not a licensed dataset."""
    text = _pdf_text(small_df, "hr", [_Insight("attrition")])
    assert "sector" in text.lower()
    assert "never a target" in text.lower() or "indicative" in text.lower()


def test_a_high_finding_has_its_first_step_in_the_recommendations(small_df):
    """A HIGH finding (107 lapsed customers, 15% of revenue) had its steps
    on the findings page and no row in the recommendations table."""
    hi = _Insight("ecommerce_rfm", title="Lapsed customers hold a fifth of revenue")
    low = _Insight("general", title="Something minor")
    low.severity, low.action = "info", "1. Note it  2. Move on"
    text = " ".join(_pdf_text(small_df, "general", [hi, low]).split())
    table = text[text.rfind("Recommendations"):]
    assert "Do the first thing" in table
    assert "Lapsed customers hold a fifth of revenue" in table
    assert "Then the second" not in table            # the first step only
    assert "Note it" not in table                    # LOW findings stay out


def test_a_report_with_no_findings_says_so_rather_than_going_quiet(small_df):
    text = " ".join(_pdf_text(small_df, "general", []).split())
    assert "stands out by more than chance. That is a result too:" in text
    assert "were all tested" in text


# ══════════════════════════════════════════════════════════
#  The health report follows the same naming
# ══════════════════════════════════════════════════════════

def _health_text(df, domain):
    from app.engines.health_engine import build_report_payload, compute_health
    from app.engines.health_pdf_builder import build_health_pdf

    payload = build_report_payload(df, domain)
    pdf = build_health_pdf(
        df, domain, compute_health(df), payload["insights"], "data.csv",
        agency_name="Shweta Analytics",
        executive_summary=payload["executive_summary"],
        key_findings=payload["key_findings"], risks=payload["risks"],
        opportunities=payload["opportunities"], actions=payload["actions"])
    return "\n".join((p.extract_text() or "")
                     for p in pypdf.PdfReader(io.BytesIO(pdf)).pages)


def test_the_health_report_names_its_findings_section_by_domain(small_df):
    """"Meaningful Business Insights" tells the reader nothing and reads
    as a template's default heading."""
    text = _health_text(small_df, "finance")
    assert "Financial Performance Review — Findings" in text
    assert "Meaningful Business Insights" not in text


def test_the_health_contents_page_matches_the_section_heading(small_df):
    """Both read from the same list — if they drift, the numbering on the
    contents page stops matching the sections."""
    text = _health_text(small_df, "finance")
    heading = "Financial Performance Review — Findings"
    assert text.count(heading) >= 2, \
        "the heading appears in only one of the contents page and the body"


def test_reports_embed_a_font_with_the_rupee_sign(client, uploaded_dataset_id):
    # The bundled font was never committed, so every report fell back to
    # Helvetica, which draws "₹" as a black box.
    import io
    from fontTools.ttLib import TTFont
    from pypdf import PdfReader
    from app.engines import pdf_fonts
    assert pdf_fonts.FONT_REG == "Report"
    cmap = TTFont(f"{pdf_fonts.FONT_DIR}/Carlito-Regular.ttf").getBestCmap()
    assert ord("₹") in cmap
    for kind in ("pdf", "health-pdf"):
        pdf = client.post(f"/api/reports/{uploaded_dataset_id}/{kind}", json={}).content
        fonts, helvetica_text = set(), []

        def visitor(text, cm, tm, fontdict, size):
            if fontdict and "Helvetica" in str(fontdict.get("/BaseFont")) and text.strip():
                helvetica_text.append(text)

        for page in PdfReader(io.BytesIO(pdf)).pages:
            res = page.get("/Resources") or {}
            for f in (res.get("/Font") or {}).values():
                fonts.add(str(f.get_object().get("/BaseFont")))
            page.extract_text(visitor_text=visitor)
        assert any("Carlito" in f for f in fonts), (kind, fonts)
        assert not helvetica_text, (kind, helvetica_text[:5])
