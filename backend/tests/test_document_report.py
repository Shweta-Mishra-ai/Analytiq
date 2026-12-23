"""
A report a model wrote, on paper.

Models write Markdown as it comes: bold inside italics, a "**" with no
partner, asterisks that mean "times". "***Important***" became tags that
did not match, which stopped the PDF, after the report had been charged
for and read on screen.
"""
from __future__ import annotations

import io
import re
import time

import pypdf
import pytest
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT

from app.rag.document import blocks, inline, report_pdf


def _text(data):
    return "\n".join(p.extract_text()
                     for p in pypdf.PdfReader(io.BytesIO(data)).pages)


@pytest.mark.parametrize("written, printed", [
    ("***Important***", "<b><i>Important</i></b>"),
    ("*italic **bold** more*", "<i>italic <b>bold</b> more</i>"),
    ("**bold *and italic* more**", "<b>bold <i>and italic</i> more</b>"),
    ("**A**, **B** and *C*.", "<b>A</b>, <b>B</b> and <i>C</i>."),
    ("**Revenue:**₹5,00,000 rose", "<b>Revenue:</b>₹5,00,000 rose"),
    ("snake_case_name and _under_ and __both__",
     "snake_case_name and <i>under</i> and <b>both</b>"),
    # An asterisk is also a sign for "times".
    ("price*qty and cost*qty", "price*qty and cost*qty"),
    # And for a footnote.
    ("Total*, net* and gross", "Total*, net* and gross"),
    ("**Revenue * units** = total * 2", "<b>Revenue * units</b> = total * 2"),
    ("2 * 3 * 4", "2 * 3 * 4"),
    ("2**3 = 8", "2**3 = 8"),
    ("5* (see *note)", "5* (see *note)"),
    (r"\*not italic\* 5 \* 2", "*not italic* 5 * 2"),
    # One with no partner is somebody's slip.
    ("**unclosed text", "unclosed text"),
    ("`a<b` and `**x**`", "a&lt;b and **x**"),
    ("~~gone~~", "gone"),
    # A link on paper is its words. A picture is not fetched.
    ('[the site](https://x.in/a?b=1 "t") and ![pic](a.png)',
     "the site and pic"),
    ("<img src='/etc/passwd'/> & <b>x</b>",
     "&lt;img src='/etc/passwd'/&gt; &amp; &lt;b&gt;x&lt;/b&gt;")])
def test_what_is_inside_a_line(written, printed):
    assert inline(written) == printed


@pytest.mark.parametrize("piece", ["*", "**", "***", "_", "`", "[", "~~",
                                   "*a ", "**a", "[a](", "\\*"])
def test_the_tags_match_whatever_is_written(piece):
    """And it does not take a minute to find that out."""
    started = time.perf_counter()
    for text in (piece * 7, piece * 8, "x" + piece * 9 + "y",
                 piece * 20_000, "**b** " + piece * 5 + " *i*"):
        depth = []
        for closing, tag in re.findall(r"<(/?)(b|i)>", inline(text)):
            if closing:
                assert depth.pop() == tag
            else:
                depth.append(tag)
        assert not depth
    assert time.perf_counter() - started < 5


def test_the_lines_become_what_they_are():
    made = blocks("# Title\n\nOne line\nand its second.  \nA new one.\n\n"
                  "- first\n  - inside\n1. one\n\n> quoted\n> on\n\n---\n"
                  "```\na = 1\n  b\n```\n| a | b | c |\n|:-:|--:|---|\n"
                  "| 1 | 2 | 3 |\nafter")
    assert [b[0] for b in made] == [
        "heading", "text", "item", "item", "item", "quote", "rule", "code",
        "table", "text"]
    assert inline(" ".join(made[1][1])) \
        == "One line and its second.<br/>A new one."
    assert made[3][2] == 2, "one inside another"
    assert made[7][1] == ["a = 1", "  b"]
    assert made[8][1:] == (["a", "b", "c"], [["1", "2", "3"]],
                           [TA_CENTER, TA_RIGHT, TA_LEFT])


@pytest.mark.parametrize("text", [
    "", "**", "x" * 9000, "word " * 6000, "| a |\n|---|\n| " + "z" * 6000,
    "| " + " | ".join("abcdefghijkl") + " |\n" + "|---" * 12 + "|\n"
    + "| 1 " * 12 + "|",
    "| " + " | ".join("c%d" % i for i in range(20)) + " |\n" + "|---" * 20
    + "|\n" + "| v " * 20 + "|",
    "| a | b |\n|---|---|\n| 1 |\n| 1 | 2 | 3 | 4 |",
    "\n".join("  " * i + "- item %d" % i for i in range(30)),
    "```\nnever closed", "# " + "Long heading " * 40, "\x00\x0b\ufffe",
    "| a | b |\n|---|---|\n| " + "cell text " * 900 + " | x |"],
    ids=range(13))
def test_a_page_comes_out_whatever_it_is(text):
    assert report_pdf(text, "T")[:4] == b"%PDF"


def test_nothing_in_a_table_is_left_off():
    """A row with more cells than there are headings, and a table with
    more columns than a page has room for."""
    said = _text(report_pdf("| a | b |\n|---|---|\n| 1 | two | three |",
                            "T"))
    assert "two | three" in said

    names = ["Column %d" % i for i in range(20)]
    said = " ".join(_text(report_pdf(
        "| " + " | ".join(names) + " |\n" + "|---" * 20 + "|\n| "
        + " | ".join("v%d" % i for i in range(20)) + " |", "T")).split())
    assert "Column 0 v0 · Column 1 v1" in said and "Column 19 v19" in said


def test_the_numbers_lead_to_the_documents():
    said = _text(report_pdf("Due in thirty days [1], or sixty [2].", "Terms",
                            sources=[
        {"ref": 1, "source": "contract <b>.pdf", "locator": "page 4"},
        {"ref": 2, "source": "annex.docx"}]))
    assert "[1]" in said and "contract <b>.pdf — page 4" in said
    assert "annex.docx" in said
    assert "Sources" not in _text(report_pdf("No numbers.", "Terms"))


def test_the_title_is_not_printed_twice():
    assert _text(report_pdf("# **Terms**\n\nBody.", "Terms")
                 ).count("Terms") == 2, "on the page, and in its header"
