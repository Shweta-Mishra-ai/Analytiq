"""
The PDF of a report made from a client's documents: its Markdown is set out
as a page, not printed as signs, whatever the model or the documents contain.
"""
from __future__ import annotations

import pypdfium2
import pytest

from app.engines.markdown_pdf import markdown_pdf
from app.engines.pdf_builder import _FIGURE_RE


def _pages(markdown: str, title: str = "Refund policy") -> list[str]:
    pdf = pypdfium2.PdfDocument(markdown_pdf(markdown, title))
    return [p.get_textpage().get_text_range().replace("\r\n", "\n") for p in pdf]


def test_markdown_signs_are_not_printed():
    page, = _pages("""# Refund policy

## Summary
Paid within **14 days**, see *gift cards* and `refund_policy_2024.docx`.
The owner_team and the finance_team decide. [The law](https://example.com/law)

> "Refunds above ₹50,000 need approval." [3]
>
> "No time limit is given." [3]

1. First
   - Inner
2. Second

---

| Region | Value |
|---|---:|
| North | ₹4.2M |
""")
    for line in ("Paid within 14 days, see gift cards and refund_policy_2024.docx. The owner_team "
                 "and the finance_team decide. The law",
                 '"Refunds above ₹50,000 need approval." [3]', "1. First", "• Inner", "2. Second",
                 "Region Value", "North ₹4.2M"):
        assert line in page.replace("decide.\nThe", "decide. The").replace("\nand the", " and the"), page
    assert "(https://example.com/law)" in page
    for sign in ("**", "`", "##", ">", "|", "---"):
        assert sign not in page


def test_the_title_opens_the_report_once():
    page, = _pages("# Leave policy\n\nText.", "Another title")
    assert page.count("Leave policy") == 1 and "Another title" not in page
    page, = _pages("Text.", "Another title")
    assert page.count("Another title") == 1


def test_later_pages_carry_the_title_and_every_page_its_number():
    pages = _pages("# Leave policy\n\n" + "A sentence about leave. " * 900)
    assert len(pages) >= 3
    for i, page in enumerate(pages, 1):
        assert "Page {} of {}".format(i, len(pages)) in page
        assert page.count("Leave policy") == 1
        assert "Confidential" in page and "Prepared for" not in page


def test_a_heading_is_not_left_at_the_foot_of_a_page():
    for lines in range(30, 60):
        pages = _pages("\n\n".join(["Line."] * lines) + "\n\n## Risks\n\nThe first risk.")
        page, = [p for p in pages if "Risks" in p]
        assert "The first risk." in page


def test_hindi_and_arabic_are_set_in_their_own_fonts():
    data = markdown_pdf("## सारांश\n\nग्राहकों को रिफंड मिलता है।\n\n- مبيعات الربع الأول", "रिपोर्ट")
    fonts = {o.get_font().get_base_name() for p in pypdfium2.PdfDocument(data)
             for o in p.get_objects() if hasattr(o, "get_font")}
    assert any("Devanagari" in f for f in fonts) and any("Arabic" in f for f in fonts)


@pytest.mark.parametrize("markdown", [
    "", " \n ", "# Only a title", "**a *b __c `d [e](f", "|a|\n|-|\n" + "|" + "word " * 9000 + "|",
    "|" + "a|" * 400 + "\n|" + "-|" * 400 + "\n|" + "1|" * 400, ">" * 400 + " deep",
    "\n".join("  " * i + "- x" for i in range(60)), "\n".join("> " * i + "- x" for i in range(60)),
    "x" * 30000, "> " + "word " * 9000, "a\x00b\x01c\x0bd\x1be\u2028f\ufffeg",
    "<b>x</b> <font size=900>y</font> <img src='/etc/passwd'/> &nbsp; &lt; <para>",
    "999999999. a\n1000000000. b", "```\n  a < b\n\tif x:\n```", "\n".join(f"## H{i}" for i in range(80)),
], ids=lambda m: repr(m[:18]))
def test_odd_text_still_makes_a_report(markdown):
    assert "Page 1 of" in _pages(markdown)[0]


def test_text_that_looks_like_markup_is_shown_as_it_is():
    page, = _pages("Is a<b and c>d? <script>alert(1)</script> R&D")
    assert "Is a<b and c>d? <script>alert(1)</script> R&D" in page


@pytest.mark.parametrize("text, figure", [
    ("1,204", True), ("-3%", True), ("+12%", True), ("₹4.2M", True), ("-$1,200", True),
    ("Rs 1.3 मिलियन", True), ("Rs. 5,000", True), ("14 days", True), ("€ 12", True), ("—", True),
    ("2024-01-31", False), ("31/01/2024", False), ("10–20", False), ("North", False), ("", False),
    ("Q1", False), ("3 of 5 regions", False),
])
def test_amounts_are_aligned_as_figures(text, figure):
    """A column of amounts in rupees was set flush left, so that sizes could
    not be compared down it."""
    assert bool(_FIGURE_RE.match(text)) is figure
