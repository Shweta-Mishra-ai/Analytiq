"""
What a reader sees when they leaf through a report.

Two hundred of six hundred pages were less than half full: every section
and every chart began a new one, and a block that did not fit left the
rest of its page empty. These build whole documents and look at the pages.
"""
import io
import re
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pdfplumber
import pytest
from pypdf import PdfReader

from app.engines import story_engine
from app.engines.pdf.cover import build_cover
from app.engines.pdf.layout import FlowDoc
from app.engines.pdf.primitives import Paragraph
from app.engines.pdf.theme import THEMES, _styles, page_template
from app.engines.statistics import far_out


def _orders(n=900):
    rng = np.random.default_rng(4)
    units = rng.integers(1, 9, n)
    price = rng.choice([12.5, 40, 99, 250], n)
    return pd.DataFrame({
        "order_date": pd.date_range("2024-01-01", periods=n, freq="17h"),
        "customer_id": rng.integers(1, 200, n).astype(str),
        "region": rng.choice(["North", "South", "East"], n),
        "product": rng.choice(["Desk", "Chair", "Pen"], n),
        "units": units, "unit_price": price,
        "revenue": (units * price * rng.uniform(.8, 1.2, n)).round(2),
    })


def _people(n=700):
    rng = np.random.default_rng(5)
    happy = rng.integers(1, 5, n)
    left = rng.random(n) < np.where(happy == 1, .45, .1)
    return pd.DataFrame({
        "Department": rng.choice(["Sales", "Research", "Finance"], n),
        "JobSatisfaction": happy, "YearsAtCompany": rng.gamma(2, 3, n).round(1),
        "MonthlyIncome": rng.normal(6500, 1500, n).round(0),
        "Attrition": np.where(left, "Yes", "No")})


def _words(n=60):
    rng = np.random.default_rng(6)
    return pd.DataFrame({"colour": rng.choice(["red", "blue"], n),
                         "shape": rng.choice(["round", "square"], n)})


def _health(df, niche):
    from app.engines.health_engine import build_report_payload, compute_health
    from app.engines.health_pdf_builder import build_health_pdf
    p = build_report_payload(df, niche)
    return build_health_pdf(
        df, niche, compute_health(df), p["insights"], "file.csv",
        agency_name="Meridian", client_name="Northwind",
        **{k: p[k] for k in ("executive_summary", "key_findings", "risks",
                             "opportunities", "actions")})


def _analysis(df, niche):
    from app.engines.chart_exporter import generate_all_charts
    from app.engines.data_profiler import profile_dataset
    from app.engines.pdf_builder import build_pdf
    story = story_engine.generate_story(df)
    return build_pdf(
        df=df, config={"title": "Review", "subtitle": "",
                       "client_name": "Northwind", "confidential": True,
                       "theme_name": "", "logo_path": None,
                       "agency_name": "Meridian"},
        profile=profile_dataset(df), domain=niche,
        chart_data=[(t, png, "One group is ahead of the others.", spec)
                    for t, png, spec in generate_all_charts(
                        df, "Corporate Light", 4) if png],
        executive_summary=story.executive_summary,
        findings=story.key_findings, risks=story.business_risks,
        opportunities=story.opportunities, top_insights=story.top_insights,
        recommendations=story.recommended_actions)


CASES = {"orders": (_orders, "ecommerce"), "people": (_people, "hr"),
         "words": (_words, "general")}


@pytest.fixture(scope="module", params=[
    (make, kind) for kind in CASES for make in (_analysis, _health)],
    ids=lambda p: "{}-{}".format(p[0].__name__[1:], p[1]))
def report(request):
    make, kind = request.param
    build, niche = CASES[kind]
    return make(build(), niche)


def _filled(page) -> float:
    """How far down its body a page is used, header and footer aside."""
    top, bottom = page.height * .09, page.height * .92
    ends = [o["bottom"] for o in page.chars + page.images + page.rects
            if o["top"] > top and o["bottom"] < bottom + 1]
    return (max(ends, default=top) - top) / (bottom - top)


def test_no_page_but_the_last_is_half_empty(report):
    with pdfplumber.open(io.BytesIO(report)) as pdf:
        used = [_filled(p) for p in pdf.pages[1:-1]]
    assert all(u > .6 for u in used), [round(u, 2) for u in used]


def test_no_heading_is_left_alone_at_the_foot_of_a_page(report):
    """A serif heading is the start of a section."""
    with pdfplumber.open(io.BytesIO(report)) as pdf:
        for page in pdf.pages[1:]:
            body = [c for c in page.chars if c["bottom"] < page.height * .92]
            last = max(body, key=lambda c: c["bottom"])
            assert not (last["size"] > 13 and "Caladea" in last["fontname"]), \
                "page {} ends on a heading".format(page.page_number)


def test_the_contents_is_right_about_every_page(report):
    pages = [p.extract_text() for p in PdfReader(io.BytesIO(report)).pages]
    with pdfplumber.open(io.BytesIO(report)) as pdf:
        first = pdf.pages[1]
        # From its own heading to the one of the first section.
        heads = sorted({round(c["top"]) for c in first.chars
                        if c["size"] > 13 and "Caladea" in c["fontname"]})
        top, end = heads[0] + 18, ([h for h in heads if h > heads[0] + 30]
                                   or [first.height * .92])[0]
        listed = []
        for left, right in ((0, first.width / 2),
                            (first.width / 2, first.width)):
            half = first.crop((left, top, right, end))
            listed += re.findall(r"^(?:\d{1,2} )?(\D.+?) (\d{1,2})$",
                                 half.extract_text() or "", re.M)
    listed = [(t, int(n)) for t, n in listed]
    assert len(listed) >= 4
    wrong = [(title, n) for title, n in listed
             if title not in " ".join(
                 pages[n].split())]
    assert not wrong


def test_a_heading_with_nothing_after_it_ends():
    """It asked for company, was placed, and asked again: ninety seconds
    for a document that closed on a long heading."""
    T = THEMES["Corporate Light"]
    doc = FlowDoc(io.BytesIO())
    doc.addPageTemplates([page_template(T)])
    seen = []
    ask = doc.handle_keepWithNext
    doc.handle_keepWithNext = lambda f: (seen.append(1), ask(f))
    heading = Paragraph("Long heading " * 40, _styles(T)["h2"])
    heading.keepWithNext = 1
    doc.build([heading])
    assert len(seen) < 10


# ══════════════════════════════════════════════════════════
#  The cover
# ══════════════════════════════════════════════════════════

def _cover_text(**kw):
    kw = {"title": "Review", "finding": ("MAIN FINDING", "Sales fell."),
          **kw}
    made = build_cover(THEMES["Corporate Light"], kw.pop("title"), **kw)
    reader = PdfReader(io.BytesIO(made))
    assert len(reader.pages) == 1
    return " ".join(reader.pages[0].extract_text().split())


def test_a_cover_cuts_no_name():
    title = ("Annual Review of Commercial Performance Across All Regions "
             "and Product Families")
    client = "The Northwind Trading and Shipping Company of Pondicherry"
    said = _cover_text(title=title, facts=[("PREPARED FOR", client)])
    assert title in said
    assert client in said


def test_a_cover_has_no_labels_without_something_under_them():
    said = _cover_text(figures=[{"label": "RECORDS", "value": "12",
                                 "sub": ""}])
    assert "PREPARED" not in said and "None" not in said


# ══════════════════════════════════════════════════════════
#  One finding to open with, one idea of what an outlier is
# ══════════════════════════════════════════════════════════

def _finding(severity, category, title="t"):
    return SimpleNamespace(severity=severity, category=category, title=title)


def test_what_cannot_wait_leads_and_then_the_business():
    file_ = _finding("info", "data_quality")
    business = _finding("info", "revenue")
    urgent = _finding("critical", "correlation")
    lead = story_engine.lead_finding
    assert lead([file_, business]) is business
    assert lead([file_, business, urgent]) is urgent
    assert lead([file_]) is file_
    assert lead([]) is None


@pytest.mark.parametrize("values, expected", [
    ([12.5] * 40 + [40] * 40 + [99] * 40 + [250] * 40, 0),   # a price list
    ([1, 2, 3, 4, 5] * 40 + [99] * 30, 30),                  # code for none
    ([0] * 190 + [1] * 10, 0),                               # a yes and a no
    ([], 0),
    (list(range(200)) + [100_000], 1),
], ids=["prices", "code", "flag", "empty", "typo"])
def test_far_out_is_a_mistake_and_not_a_choice(values, expected):
    assert int(far_out(pd.Series(values, dtype=float)).sum()) == expected


# ══════════════════════════════════════════════════════════
#  The health report says what the analysis report says
# ══════════════════════════════════════════════════════════

def test_the_best_grade_is_not_printed_as_a_warning():
    """"A+" was not in ("A", "B"), so it came out red."""
    pdf = _health(_words(400), "general")
    T = THEMES["Corporate Light"]
    red = tuple(int(T["negative"][i:i + 2], 16) / 255 for i in (1, 3, 5))
    with pdfplumber.open(io.BytesIO(pdf)) as doc:
        for c in doc.pages[1].chars:
            if c["size"] > 15 and c["text"] in "A+":
                assert c["non_stroking_color"] != pytest.approx(red, abs=.01)


def test_a_section_with_nothing_in_it_is_neither_printed_nor_listed():
    text = " ".join(p.extract_text() for p in PdfReader(
        io.BytesIO(_health(_words(), "general"))).pages)
    for name in ("Descriptive Statistics", "Correlation Analysis"):
        assert name not in text


# ══════════════════════════════════════════════════════════
#  What is worth saying, and once
# ══════════════════════════════════════════════════════════

def test_the_hour_of_the_day_is_not_averaged():
    from app.engines.chart_exporter import generate_all_charts
    from app.engines.domains.base import is_clock
    assert is_clock("Hour") and is_clock("dayOfWeek") and is_clock("Month")
    assert not is_clock("Hours Worked") and not is_clock("Monthly Income")
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"site": rng.choice(["A", "B", "C"], 400),
                       "hour": rng.integers(0, 24, 400),
                       "kwh": rng.gamma(2, 50, 400)})
    titles = [t for t, *_ in generate_all_charts(df, "Corporate Light", 6)]
    assert titles and not any("Hour" in t for t in titles), titles


def test_one_finding_under_two_spellings_is_told_once(monkeypatch):
    from app.engines.domains.base import build_insight

    def twin(name):
        return build_insight(
            "Highest {}: quantity 2.00 to 4.00 at 15.6% against 7.4%".format(
                name), "p", "c", "e",
            "1. Pull the 282 records in quantity 2.00 to 4.00 2. Name it.",
            "i", severity="warning", category="returns")
    monkeypatch.setattr(story_engine, "run_insights", lambda *a, **k: {
        "insights": [twin("returns"), twin("returned")]})
    story = story_engine.generate_story(_words())
    assert len(story.top_insights) == 1
    step = story_engine._first_step(twin("returns").action)
    assert step == "Pull the 282 records in quantity 2.00 to 4.00"


def test_the_summary_and_the_pairs_agree_on_sixty_columns():
    """All at once first, and one by one only what is worth telling."""
    from app.engines.domains.base import correlations
    rng = np.random.default_rng(2)
    base = rng.normal(size=300)
    df = pd.DataFrame({"m%d" % i: base * (i % 2) + rng.lognormal(size=300)
                       for i in range(6)})
    df.loc[::7, "m1"] = np.nan
    from scipy import stats
    told = {(p["col_a"], p["col_b"]): p["r"] for p in correlations(df)}
    for i in range(6):
        for j in range(i + 1, 6):
            pair = df[["m%d" % i, "m%d" % j]].dropna()
            r = stats.spearmanr(pair.iloc[:, 0], pair.iloc[:, 1])[0]
            if abs(r) > .26:
                assert told["m%d" % i, "m%d" % j] == pytest.approx(r, abs=.12)
            elif abs(r) < .2:
                assert ("m%d" % i, "m%d" % j) not in told
