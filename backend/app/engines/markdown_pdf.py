"""
engines/markdown_pdf.py — a report written in Markdown, as a PDF in the look
of the app's other reports.

The text is an AI model's, or quoted from a client's files, so it is read by a
CommonMark parser. Read by a few patterns, quotes printed with their ">",
tables with their bars, and column_names in italics.
"""
from __future__ import annotations

import io
import logging
from datetime import datetime

from markdown_it import MarkdownIt
from markdown_it.tree import SyntaxTreeNode
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (BaseDocTemplate, Frame, HRFlowable, PageTemplate, Paragraph,
                                Spacer)

from app.engines.pdf_builder import (_bind_headings, _c, _clean, _gtable, _Markup, _ReportCanvas,
                                     _sec, _styles)
from app.engines.pdf_fonts import FONT_BOLD, FONT_REG
from app.engines.report_theme import THEMES
from app.i18n import date_text

logger = logging.getLogger(__name__)

_MARKDOWN = MarkdownIt("commonmark", {"html": False}).enable("table")
_THEME = THEMES["Corporate"]
_STYLES = _styles(_THEME)
_MARGIN = 18 * mm
_WIDTH = A4[0] - 2 * _MARGIN
# A table with more columns than fit a page, or a page of text in one cell,
# is set as lines of text.
_MAX_COLUMNS, _MAX_CELL = 8, 500


class _Quote(Paragraph):
    """A paragraph with a rule down its left side. Unlike a table cell, it
    can run on to the next page."""

    def draw(self):
        super().draw()
        self.canv.saveState()
        self.canv.setStrokeColor(_c(_THEME["accent"]))
        self.canv.setLineWidth(1.6)
        x = self.style.leftIndent - 3 * mm
        self.canv.line(x, 1, x, self.height - 1)
        self.canv.restoreState()


def _inline(node) -> str:
    """A run of text in ReportLab's own markup."""
    out = []
    for c in node.children:
        if c.type == "softbreak":
            out.append(" ")
        elif c.type == "hardbreak":
            out.append("<br/>")
        elif c.type == "strong":
            out.append(f"<b>{_inline(c)}</b>")
        elif c.type == "em":
            out.append(f"<i>{_inline(c)}</i>")
        elif c.type == "link":
            address = str(c.attrs.get("href", ""))
            out.append(_inline(c))
            if address and address not in _plain(c):
                out.append(_clean(f" ({address})"))
        elif c.children:                                # a picture: its description
            out.append(_inline(c))
        else:
            out.append(_clean(c.content))
    return "".join(out)


def _plain(node) -> str:
    if not node.children:
        return " " if node.type == "softbreak" else node.content
    return "".join(_plain(c) for c in node.children)


def _table(node) -> list:
    rows = [[_Markup(_inline(cell), _plain(cell)) for cell in row.children]
            for part in node.children for row in part.children]
    longest = [max(len(r[i].plain) for r in rows) for i in range(len(rows[0]))]
    if len(longest) > _MAX_COLUMNS or max(longest) > _MAX_CELL:
        return [Paragraph(" · ".join(r), _STYLES["body"]) for r in rows]
    shares = [min(n, 42) + 4 for n in longest]
    out: list = []
    _gtable(out, _THEME, rows[0], rows[1:], [_WIDTH * n / sum(shares) for n in shares])
    return out


def _blocks(nodes, indent: float = 0, quoted: bool = False) -> list:
    """The flowables for these nodes; lists and quotes nest."""
    kind = _Quote if quoted else Paragraph
    body = ParagraphStyle("text", parent=_STYLES["body"], leftIndent=indent)
    out: list = []
    for n in nodes:
        if n.type == "heading" and n.tag in ("h1", "h2"):
            _sec(out, _STYLES, _THEME, _plain(n))
        elif n.type == "heading":
            out.append(Paragraph(_inline(n), _STYLES["h3"]))
        elif n.type == "paragraph":
            out.append(kind(_inline(n), body))
        elif n.type in ("bullet_list", "ordered_list"):
            first = int(n.attrs.get("start", 1))
            step = (4.5 if n.type == "bullet_list" else 7) * mm
            for i, item in enumerate(n.children, first):
                parts = list(item.children)
                text = _inline(parts.pop(0)) if parts and parts[0].type == "paragraph" else ""
                out.append(kind(text, ParagraphStyle(
                    "item", parent=body, leftIndent=indent + step, bulletIndent=indent,
                    bulletFontName=FONT_REG, bulletFontSize=body.fontSize),
                    bulletText="•" if n.type == "bullet_list" else f"{i}."))
                out += _blocks(parts, indent + step, quoted)
        elif n.type == "blockquote":
            out += _blocks(n.children, indent + 5 * mm, quoted=True)
        elif n.type == "table":
            out += _table(n)
        elif n.type == "hr":
            out.append(HRFlowable(width="100%", thickness=0.6, color=_c(_THEME["border"]),
                                  spaceBefore=4, spaceAfter=6))
        elif n.children:
            out += _blocks(n.children, indent, quoted)
        else:                                           # code, line by line
            out.append(kind("<br/>".join(_clean(line).replace("  ", "&nbsp; ")
                                         for line in n.content.rstrip("\n").split("\n")), body))
    return out


def markdown_pdf(markdown: str, title: str) -> bytes:
    """The report as a PDF. `title` is used unless the text opens with its own."""
    nodes = list(SyntaxTreeNode(_MARKDOWN.parse(markdown)).children)
    if nodes and nodes[0].type == "heading" and nodes[0].tag == "h1":
        title = _plain(nodes.pop(0)).strip() or title
    today = date_text(datetime.now())
    story = [
        Paragraph("DOCUMENT ANALYSIS", ParagraphStyle(
            "label", fontName=FONT_BOLD, fontSize=8.5, leading=12,
            textColor=_c(_THEME["accent"]))),
        Paragraph(_clean(title), ParagraphStyle(
            "title", fontName=FONT_BOLD, fontSize=22, leading=27, spaceBefore=2, spaceAfter=3,
            textColor=_c(_THEME["primary"]))),
        Paragraph(today, _STYLES["sub"]),
        HRFlowable(width=40 * mm, thickness=1.2, color=_c(_THEME["accent"]), hAlign="LEFT",
                   spaceBefore=4, spaceAfter=8),
        *_bind_headings(_blocks(nodes)),
        Spacer(1, 1),
    ]
    out = io.BytesIO()
    doc = BaseDocTemplate(out, pagesize=A4, title=title)
    doc.addPageTemplates([PageTemplate(id="main", frames=[
        Frame(_MARGIN, _MARGIN, _WIDTH, A4[1] - 40 * mm,
              leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)])])
    doc.build(story, canvasmaker=lambda fn, **kw: _ReportCanvas(
        fn, T=_THEME, report_title=title, report_date=today, opens_with_title=True, **kw))
    return out.getvalue()
