"""
Whose name a document carries, and what a name can do to it.

"Your name on the report, not ours" is the line the first paid plan is
sold with. It changed one line of the cover. The product was still named
in the header, in the footer of every page, in the speaker notes, in the
file's properties and in its name, and the free plan's mark went away by
typing a subtitle.

And a name was put on the page as markup. `<img src="/path">` typed as a
client's name put that picture, off the server's disk, into the PDF; a
cell of the data that looked like a tag stopped the report altogether.
"""
from __future__ import annotations

import ast
import io
import os
import re
import types

import numpy as np
import pandas as pd
import pypdf
import pytest

from app.engines.health_engine import build_report_payload, compute_health
from app.engines.health_pdf_builder import build_health_pdf
from app.engines.imprint import MARK, prepared_for
from app.engines.deck_builder import build_deck
from app.engines.pdf_builder import build_pdf
from app.rag.document import report_pdf

LONG = "A Very Long Practice Name That Goes On And On Private Limited"
NAMES = {
    "blank": {},
    "named": {"agency_name": "Mishra & Co", "client_name": "Acme <Pune>",
              "prepared_by": "S. Rao"},
    "free": {"agency_name": LONG, "client_name": "Acme <Pune>",
             "mark": MARK},
}


@pytest.fixture(scope="module")
def frame():
    rng = np.random.default_rng(7)
    n = 240
    return pd.DataFrame({
        "period": pd.date_range("2024-01-01", periods=n),
        "category": rng.choice(["Ops", "Retail", "Trade"], n),
        "revenue": rng.normal(20_000, 3_000, n).round(2),
        "cost": rng.normal(12_000, 2_000, n).round(2)})


def _analysis(df, **names):
    return build_pdf(
        df=df, config={"title": "FY24 Review", "theme_name": "", **names},
        domain="finance", executive_summary="Summary.", findings=["One"],
        risks=[], opportunities=[], recommendations=["Do it"])


def _health(df, *, prepared_by="", **names):
    payload = build_report_payload(df, "finance")
    return build_health_pdf(df, "finance", compute_health(df),
                            payload["insights"], "q3.csv",
                            executive_summary="Summary.", **names)


def _set(df, **names):
    return report_pdf("# Findings\n\nRevenue rose [1].\n\n" * 20,
                      "FY24 Review", sources=[{"ref": 1, "source": "a.pdf",
                                               "locator": "page 4"}], **names)


PDFS = {"analysis": _analysis, "health": _health, "document set": _set}


@pytest.fixture(scope="module")
def pdf(frame):
    """Each kind of PDF under each set of names, built once."""
    made = {}

    def of(kind, names):
        if (kind, names) not in made:
            made[kind, names] = pypdf.PdfReader(io.BytesIO(
                PDFS[kind](frame, **NAMES[names])))
        return made[kind, names]
    return of


def _text(reader):
    return "\n".join(page.extract_text() for page in reader.pages)


# ══════════════════════════════════════════════════════════
#  Ours is not on it
# ══════════════════════════════════════════════════════════

@pytest.mark.parametrize("kind", PDFS)
@pytest.mark.parametrize("names", ["blank", "named"])
def test_a_pdf_says_nothing_of_us(pdf, kind, names):
    reader = pdf(kind, names)
    everything = _text(reader) + str(dict(reader.metadata))
    assert "analytiq" not in everything.lower()
    assert "reportlab" not in everything.lower()


@pytest.mark.parametrize("kind", PDFS)
def test_a_form_left_blank_leaves_nothing_in_its_place(pdf, kind):
    """It was "Prepared for Client", on every report whose form had not
    been filled in."""
    text = _text(pdf(kind, "blank"))
    assert not re.search(r"\bClient\b", text)
    assert not re.search(r"(?i)prepared (for|by)", text)


@pytest.mark.parametrize("kind", PDFS)
def test_their_names_are_on_it_as_they_typed_them(pdf, kind):
    reader = pdf(kind, "named")
    text = _text(reader)
    assert "Mishra & Co" in text and "Acme <Pune>" in text
    assert reader.metadata.author == "Mishra & Co"
    # At the head of the pages, not only on the first.
    assert "Mishra & Co" in reader.pages[-1].extract_text()


@pytest.mark.parametrize("kind", PDFS)
def test_the_free_plans_mark_is_at_the_foot_of_every_page(pdf, kind):
    """Including beside a name long enough to have pushed it off."""
    for number, page in enumerate(pdf(kind, "free").pages, 1):
        assert page.extract_text().count(MARK) == 1, number


def test_a_subtitle_does_not_take_the_mark_away(frame):
    pdf = pypdf.PdfReader(io.BytesIO(_analysis(
        frame, subtitle="Quarter four", mark=MARK)))
    assert MARK in pdf.pages[0].extract_text()


def test_prepared_for_says_what_is_known():
    assert prepared_for("Acme", "4 May", "S. Rao") \
        == "Prepared for Acme by S. Rao on 4 May"
    assert prepared_for("", "4 May") == "Prepared on 4 May"


# ══════════════════════════════════════════════════════════
#  The slides
# ══════════════════════════════════════════════════════════

def _deck(df, **names):
    from pptx import Presentation
    finding = types.SimpleNamespace(
        severity="high", title="Retail sits below Ops on revenue",
        evidence="Median 14,766 against 8,999 across 240 records",
        action="1. Find what separates the two groups. 2. Pilot.")
    return Presentation(io.BytesIO(build_deck(
        df, {"title": "FY24 Review", **names}, domain="finance",
        kpis=[{"label": "Revenue", "value": 5_920_000.0, "unit": ""}],
        executive_summary="Summary.", findings=["One \x0b finding"],
        top_insights=[finding], recommendations=["Do it"])))


def _said(slide):
    out = [s.text_frame.text for s in slide.shapes if s.has_text_frame]
    if slide.has_notes_slide:
        out.append(slide.notes_slide.notes_text_frame.text)
    return "\n".join(out)


@pytest.mark.parametrize("names", NAMES)
def test_the_slides_carry_the_same_names(frame, names):
    deck = _deck(frame, **NAMES[names])
    slides = [_said(s) for s in deck.slides]
    about = deck.core_properties
    said = "\n".join(slides + [about.author, about.last_modified_by,
                               about.title, about.comments, about.keywords])
    if names == "free":
        assert all(s.count(MARK) == 1 for s in slides)
    else:
        assert "analytiq" not in said.lower()
    if names == "blank":
        assert "Client" not in said and "Prepared for" not in said
        assert about.author == "", "the template's own author is a stranger"
    else:
        assert "Acme <Pune>" in slides[0]
        assert all(NAMES[names]["agency_name"][:20] in s for s in slides)


# ══════════════════════════════════════════════════════════
#  What a name can do
# ══════════════════════════════════════════════════════════

@pytest.fixture()
def picture(tmp_path):
    from PIL import Image
    path = tmp_path / "secret.png"
    Image.new("RGB", (8, 8), "blue").save(path)
    return "<img src='{}' width='8' height='8'/>".format(path)


@pytest.mark.parametrize("kind", PDFS)
def test_a_name_cannot_put_a_file_of_the_servers_in_the_report(
        frame, picture, kind):
    def pictures(**names):
        reader = pypdf.PdfReader(io.BytesIO(PDFS[kind](frame, **names)))
        return sum(len(page.images) for page in reader.pages), _text(reader)

    usual, _ = pictures()
    found, text = pictures(client_name=picture, agency_name=picture)
    assert found == usual
    assert "<img src=" in text, "it is a strange name, and it is theirs"


def test_a_column_cannot_either(frame, picture):
    df = frame.rename(columns={"cost": picture, "category": "a</para>"})
    df["a</para>"] = df["a</para>"].replace("Ops", picture)
    for build in (_analysis, _health):
        text = _text(pypdf.PdfReader(io.BytesIO(build(df))))
        assert "FY24 Review" in text or "Data Health" in text


@pytest.fixture()
def unescaped(monkeypatch):
    """Every place that hands ReportLab a value as markup. Every name and
    value in the tests below carries a "<zq…>", so whatever still holds
    one got there without passing the guard."""
    import sys

    import reportlab.platypus.paragraph as rp
    found, real = set(), rp.Paragraph.__init__

    def spy(self, text, *a, **k):
        if isinstance(text, str) and re.search("<zq|&lt;(font|b)>", text):
            frame = sys._getframe(1)
            while frame and "/app/" not in frame.f_code.co_filename:
                frame = frame.f_back
            found.add("{}:{}: {}".format(
                os.path.basename(frame.f_code.co_filename), frame.f_lineno,
                text[:80]) if frame else text[:80])
            text = re.sub("<(/?zq[^>]*)>?", r"\1", text)
        return real(self, text, *a, **k)

    monkeypatch.setattr(rp.Paragraph, "__init__", spy)
    return found


def _tagged(kind):
    rng = np.random.default_rng(3)
    n = 420
    seg = rng.choice(["<zqnone>", "R&D <zqx>", "Ops", "</zqp>"], n,
                     p=[.3, .3, .25, .15])
    high = np.where(seg == "R&D <zqx>", 1.6, 1.0)
    if kind == "hr":
        return pd.DataFrame({
            "employee_id": range(n), "department": seg,
            "job_role": rng.choice(["<zqlead>", "Eng & <zqops>"], n),
            "age": rng.integers(22, 60, n),
            "monthly_income": (rng.normal(6e4, 9e3, n) * high).round(),
            "attrition": np.where(
                rng.random(n) < np.where(seg == "Ops", .45, .12),
                "Yes", "No"),
            "overtime": rng.choice(["Yes", "No"], n),
            "Score <zqs>": pd.Series(rng.normal(5, 1, n)).mask(
                rng.random(n) < .06)})
    return pd.DataFrame({
        "Order <zqdate>": pd.date_range("2024-01-01", periods=n),
        "R&D <zqspend>": (rng.normal(2e4, 3e3, n) * high).round(2),
        "Cost <zqb>": (rng.normal(9e3, 1.5e3, n) * high).round(2),
        "Seg <zqtype>": seg})


@pytest.mark.parametrize("kind", ["hr", "general"])
def test_no_name_and_no_value_is_read_as_markup(kind, unescaped):
    """There were twenty-seven places. The two builders are driven the
    way the page drives them, so that every section is in the report."""
    from app.api.reports import (HealthPdfRequest, PdfRequest,
                                 build_analysis, build_health)
    from app.services.dataset_store import store

    ds = store.create("amy", _tagged(kind), "q3 <zqfile>.csv",
                      0.1).dataset_id
    names = {"agency_name": "A <zqa>", "client_name": "C <zqc>"}
    try:
        for built in (
                build_analysis("amy", ds, PdfRequest(
                    title="T <zqt>", subtitle="S <zqs>", confidential=True,
                    prepared_by="P <zqp>", **names)),
                build_health("amy", ds, HealthPdfRequest(**names))):
            text = _text(pypdf.PdfReader(io.BytesIO(built.data)))
            assert "C <zqc>" in text
    finally:
        store.delete("amy", ds)
    assert not unescaped, "\n".join(sorted(unescaped))


def test_every_report_goes_through_the_one_guard():
    """ReportLab's own Paragraph reads what it is given as markup. The one
    in pdf/primitives.py lets our tags work and nobody else's, so it is
    the only one a report may use."""
    app = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "app")
    elsewhere = []
    for folder, _, files in os.walk(app):
        for name in files:
            path = os.path.join(folder, name)
            # layout.py asks whether a block is one; it makes none.
            if not name.endswith(".py") or path.endswith(
                    ("pdf/primitives.py", "pdf/layout.py")):
                continue
            tree = ast.parse(open(path, encoding="utf-8").read())
            elsewhere += [
                "{}:{}".format(os.path.relpath(path, app), node.lineno)
                for node in ast.walk(tree)
                if isinstance(node, ast.ImportFrom)
                and str(node.module).startswith("reportlab")
                and any(a.name == "Paragraph" for a in node.names)]
    assert elsewhere == []


# ══════════════════════════════════════════════════════════
#  And how it is printed
# ══════════════════════════════════════════════════════════

def _fonts(reader):
    out = set()
    for page in reader.pages:
        page.extract_text(visitor_text=lambda text, cm, tm, font, size:
                          out.add((str((font or {}).get("/BaseFont", ""))
                                   .split("+")[-1], text.strip())))
    return out


@pytest.mark.parametrize("cell", ["<b>", "</b>", "</i><b>", "<br/></font>",
                                  '<font size="99">', "<para>", "&#0;"])
def test_a_value_that_is_a_tag_does_not_stop_the_report(cell):
    """One of our own, with no partner. A cell holding "</b>" ended the
    whole report with an error."""
    from app.engines.pdf.primitives import Paragraph
    paragraph = Paragraph("<b>Lab result:</b> {} seen".format(cell))
    assert paragraph.getPlainText().startswith("Lab result:")
    assert paragraph.getPlainText().endswith("seen")


def test_bold_is_bold():
    """<b> and <i> did nothing: the faces were registered one by one, and
    never as a family."""
    said = _fonts(pypdf.PdfReader(io.BytesIO(report_pdf(
        "Plain and **heavy** and *leaning* and ***both***.", "T"))))
    face = {text: font for font, text in said}
    assert "Bold" in face["heavy"] and "Italic" in face["leaning"]
    assert "BoldItalic" in face["both"].replace("-", "")
    assert "Bold" not in face["Plain and"]


def test_a_rupee_sign_is_a_rupee_sign():
    """The serif the titles are set in has none, and drew a black box."""
    from app.engines.pdf.theme import (FONT_BOLD, FONT_SERIF_BOLD, _has,
                                       in_serif, register_premium_fonts)
    register_premium_fonts()
    assert _has(FONT_BOLD, "₹")
    if not _has(FONT_SERIF_BOLD, "₹"):
        assert FONT_BOLD in in_serif("Revenue (₹)")
    text = _text(pypdf.PdfReader(io.BytesIO(report_pdf(
        "## Up ₹5 crore", "Revenue (₹)"))))
    assert "Revenue (₹)" in text and "Up ₹5 crore" in text


def test_no_line_is_shorter_than_its_letters(frame, monkeypatch):
    """ReportLab gives a style 12 points of line unless told otherwise. An
    18-point figure lost its feet on that, and a section heading that ran
    to a second line was printed over itself."""
    import app.engines.pdf.primitives as primitives
    styles, real = {}, primitives.Paragraph.__init__

    def spy(self, text, style=None, *a, **k):
        if style is not None:
            styles[style.name, style.fontSize] = style
        real(self, text, style, *a, **k)
    monkeypatch.setattr(primitives.Paragraph, "__init__", spy)
    for build in PDFS.values():
        build(frame)
    assert len(styles) > 25
    assert not {name for (name, size), style in styles.items()
                if style.leading < size * 1.1}
