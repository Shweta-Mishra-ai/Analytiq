"""
rag/document.py — a document-set report on paper.

What arrives is Markdown, and a model wrote it: tables, bold inside
italics, asterisks that mean "times", code fences, a stray "**" with no
partner. The page has to come out whatever it chose. It used to turn
"***Important***" into tags that did not match, which stopped the PDF
altogether; tables, quotes and rules were printed as the characters they
are typed with; and the rupee sign was a black box.

Same pages as the other reports: same faces, same header, and the names
of whoever prepared it, for whom.
"""
from __future__ import annotations

import io
import logging
import re
from datetime import datetime
from typing import Sequence

from reportlab.lib.colors import HexColor, white
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (BaseDocTemplate, Frame, HRFlowable,
                                PageTemplate, Spacer, Table, TableStyle)

from app.engines.imprint import prepared_for
from app.engines.pdf.primitives import Paragraph, _escape
from app.engines.pdf.theme import (FONT_BODY, FONT_BOLD, FONT_SERIF_BOLD,
                                   THEMES, _domain_theme, _ReportCanvas,
                                   in_serif)

logger = logging.getLogger(__name__)

# ══════════════════════════════════════════════════════════
#  MARKDOWN, INSIDE A LINE
# ══════════════════════════════════════════════════════════

# Emphasis longer than this is an asterisk that happened to have a
# partner. The bound is also what keeps a line of ten thousand asterisks
# from being searched ten thousand times over.
_SPAN = "{1,400}?"

_INLINE = re.compile(
    r"`(?P<code>[^`]" + _SPAN + r")`"
    r"|!?\[(?P<link>[^\]]" + _SPAN + r")\]\([^()\s]{1,2000}"
    r"(?:\s\"[^\"]{0,300}\")?\)"
    r"|(?<!\*)\*\*\*(?=[^\s*])(?P<both>." + _SPAN + r")(?<=[^\s*])\*\*\*(?!\*)"
    r"|(?<!\*)\*\*(?=[^\s*]|\*[^\s*])(?P<bold>." + _SPAN + r")(?<=\S)\*\*(?!\*)"
    r"|(?<![\w*])\*(?=[^\s*]|\*\*[^\s*])(?P<it>." + _SPAN + r")"
    r"(?:(?<=[^\s*])|(?<=[^\s*]\*\*))\*(?![\w*])"
    r"|(?<!\w)__(?=[^\s_])(?P<bold2>." + _SPAN + r")(?<=[^\s_])__(?!\w)"
    r"|(?<!\w)_(?=[^\s_])(?P<it2>." + _SPAN + r")(?<=[^\s_])_(?!\w)"
    r"|~~(?=\S)(?P<cut>." + _SPAN + r")(?<=\S)~~")

_TAGS = {"both": ("<b><i>", "</i></b>"), "bold": ("<b>", "</b>"),
         "bold2": ("<b>", "</b>"), "it": ("<i>", "</i>"),
         "it2": ("<i>", "</i>")}

# "\*" is an asterisk. It is moved out of the way of everything above and
# put back at the end.
_BACKSLASHED = re.compile(r"\\([\\`*_{}\[\]()#+\-.!|>~])")
_ASIDE = 0xE000


def _set_aside(text: str) -> str:
    return _BACKSLASHED.sub(lambda m: chr(_ASIDE + ord(m[1])), text)


def _put_back(text: str) -> str:
    return re.sub("[\ue000-\ue07f]", lambda m: chr(ord(m[0]) - _ASIDE), text)


def _literal(text: str) -> str:
    """Text with no emphasis left in it. A "**" that opens or closes a
    word and found no partner is dropped; one between figures stays."""
    text = re.sub(r"(?<![\w*])\*\*(?=\w)|(?<=[\w.,:;%)!?])\*\*(?![\w*])", "",
                  text)
    return _escape(_put_back(text))


def _marked(text: str) -> str:
    out, at = [], 0
    for m in _INLINE.finditer(text):
        out.append(_literal(text[at:m.start()]))
        at = m.end()
        kind = m.lastgroup
        inside = m[kind]
        if kind == "code":
            out.append(_escape(_put_back(inside)))
        elif kind in _TAGS:
            before, after = _TAGS[kind]
            out.append(before + _marked(inside) + after)
        else:
            out.append(_marked(inside))
    out.append(_literal(text[at:]))
    return "".join(out)


# Where the writer asked for a new line inside a paragraph.
_BREAK = "\u2028"


def inline(text: str) -> str:
    """One paragraph of Markdown as markup whose tags always match: each
    pair is written together, around what was inside it."""
    return (_marked(_set_aside(text)).replace(_BREAK + " ", "<br/>")
            .replace(_BREAK, ""))


# ══════════════════════════════════════════════════════════
#  MARKDOWN, LINE BY LINE
# ══════════════════════════════════════════════════════════

_HEADING = re.compile(r"\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$")
_RULE = re.compile(r"\s{0,3}([-*_])(?:\s*\1){2,}\s*$")
_FENCE = re.compile(r"\s{0,3}(```+|~~~+)")
_ITEM = re.compile(r"(\s*)([-*+•]|\d{1,3}[.)])\s+(.*)$")
_QUOTE = re.compile(r"\s{0,3}>\s?(.*)$")
_TABLE_RULE = re.compile(r"\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$")


def _line(text: str) -> str:
    """One line of a paragraph. Two spaces or a backslash at the end of it
    are Markdown for "start a new one here"."""
    ends = text.endswith("  ") or text.endswith("\\")
    return text.strip().removesuffix("\\") + (_BREAK if ends else "")


def _aligned(cell: str) -> int:
    return (TA_LEFT if not cell.endswith(":")
            else TA_CENTER if cell.startswith(":") else TA_RIGHT)


def _cells(line: str) -> list:
    return [c.strip() for c in
            _set_aside(line).strip().removeprefix("|").removesuffix("|")
            .split("|")]


def blocks(markdown: str) -> list:
    """The report as (kind, …) pieces, in order."""
    lines = markdown.expandtabs(4).splitlines()
    out: list = []
    open_text = None        # the list the next plain line continues

    i = 0
    while i < len(lines):
        line = lines[i]
        i += 1
        if not line.strip():
            open_text = None
            continue
        if m := _FENCE.match(line):
            inside = []
            while i < len(lines) and not lines[i].strip().startswith(m[1]):
                inside.append(lines[i])
                i += 1
            i += 1
            out.append(("code", inside))
            open_text = None
        elif ("|" in line and i < len(lines) and "|" in lines[i]
              and _TABLE_RULE.match(lines[i])):
            head, rows = _cells(line), []
            sides = [_aligned(c) for c in _cells(lines[i])]
            i += 1
            while i < len(lines) and "|" in lines[i]:
                rows.append(_cells(lines[i]))
                i += 1
            out.append(("table", head, rows, sides))
            open_text = None
        elif m := _HEADING.match(line):
            out.append(("heading", len(m[1]), m[2]))
            open_text = None
        elif _RULE.match(line):
            out.append(("rule",))
            open_text = None
        elif m := _QUOTE.match(line):
            if out and out[-1][0] == "quote" and open_text is out[-1][1]:
                open_text.append(_line(m[1]))
            else:
                open_text = [_line(m[1])]
                out.append(("quote", open_text))
        elif m := _ITEM.match(line):
            open_text = [_line(m[3])]
            out.append(("item", open_text, len(m[1]), m[2]))
        elif open_text is not None:
            open_text.append(_line(line))
        else:
            open_text = [_line(line)]
            out.append(("text", open_text))
    return out


# ══════════════════════════════════════════════════════════
#  ON THE PAGE
# ══════════════════════════════════════════════════════════

def _styles(T: dict) -> dict:
    ink, muted = HexColor(T["text"]), HexColor(T["text_muted"])

    def style(name, **kw):
        return ParagraphStyle(name, **{
            "fontName": FONT_BODY, "fontSize": 10, "leading": 15,
            "textColor": ink, "spaceAfter": 5, **kw})
    return {
        "title": style("title", fontName=FONT_SERIF_BOLD, fontSize=22,
                       leading=27, spaceAfter=4),
        "meta": style("meta", fontSize=8.5, leading=12, textColor=muted,
                      spaceAfter=6),
        1: style("h1", fontName=FONT_SERIF_BOLD, fontSize=16, leading=20,
                 spaceBefore=10, spaceAfter=5, keepWithNext=1),
        2: style("h2", fontName=FONT_SERIF_BOLD, fontSize=13.5, leading=17,
                 spaceBefore=10, spaceAfter=4, keepWithNext=1),
        3: style("h3", fontName=FONT_BOLD, fontSize=10.5, leading=14,
                 spaceBefore=6, spaceAfter=3, keepWithNext=1,
                 textColor=HexColor(T["accent"])),
        "body": style("body"),
        "quote": style("quote", leftIndent=10, textColor=muted,
                       borderPadding=(2, 4, 2, 8)),
        "code": style("code", fontSize=8.5, leading=12, spaceAfter=0),
        "head": style("head", fontName=FONT_BOLD, fontSize=8.5, leading=11,
                      textColor=white, spaceAfter=0),
        "cell": style("cell", fontSize=8.5, leading=11.5, spaceAfter=0),
        "source": style("source", fontSize=8.5, leading=12, spaceAfter=0),
    }


def _table(head: list, rows: list, sides: list, s: dict, T: dict,
           width: float) -> list:
    n = len(head)
    if n > 12:
        # Narrower than its own padding is not a table.
        return [Paragraph(" &nbsp;·&nbsp; ".join(
            "<b>{}</b> {}".format(_marked(h), _marked(c))
            for h, c in zip(head, row)), s["body"]) for row in rows]
    rows = [(row + [""] * n)[:n - 1] + [" | ".join(row[n - 1:])]
            for row in rows]
    # Room by how much each column has to say, within reason.
    need = [min(max([len(h)] + [len(r[i]) for r in rows] + [4]), 40)
            for i, h in enumerate(head)]
    share = [max(x, sum(need) * 0.35 / n) for x in need]
    sides = (sides + [TA_LEFT] * n)[:n]

    def across(row, base):
        return [Paragraph(_marked(c), ParagraphStyle(
            base.name, parent=base, alignment=side))
            for c, side in zip(row, sides)]
    table = Table(
        [across(head, s["head"])] + [across(r, s["cell"]) for r in rows],
        colWidths=[width * x / sum(share) for x in share],
        repeatRows=1, splitInRow=1, hAlign="LEFT")
    pad = 6 if n <= 6 else 3
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), HexColor(T["header_bg"])),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [white, HexColor(T["bg_light"])]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), pad),
        ("RIGHTPADDING", (0, 0), (-1, -1), pad),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("BOX", (0, 0), (-1, -1), 0.5, HexColor(T["border"])),
        ("INNERGRID", (0, 0), (-1, -1), 0.3, HexColor(T["border"])),
    ]))
    return [table, Spacer(1, 3 * mm)]


def _flowables(markdown: str, title: str, s: dict, T: dict,
               width: float) -> list:
    story: list = []
    same = " ".join(title.split()).casefold()
    for block in blocks(markdown):
        kind = block[0]
        if kind == "heading":
            _, level, text = block
            # The title is on the page already.
            if not story and " ".join(
                    re.sub(r"[*_`]", "", text).split()).casefold() == same:
                continue
            style = s[min(level, 3)]
            markup = inline(text)
            story.append(Paragraph(
                in_serif(markup) if level < 3 else markup, style))
        elif kind == "rule":
            story.append(HRFlowable(width="100%", thickness=0.6,
                                    color=HexColor(T["border"]),
                                    spaceBefore=4, spaceAfter=8))
        elif kind == "table":
            story += _table(*block[1:], s, T, width)
        elif kind == "code":
            for line in block[1]:
                body = line.lstrip(" ")
                story.append(Paragraph(
                    "&nbsp;" * (len(line) - len(body) + 2)
                    + _escape(body), s["code"]))
            story.append(Spacer(1, 2 * mm))
        elif kind == "quote":
            story.append(Paragraph(inline(" ".join(block[1])), s["quote"]))
        elif kind == "item":
            _, lines, indent, marker = block
            depth = min(indent // 2, 4)
            left = 14 + 12 * depth
            story.append(Paragraph(
                inline(" ".join(lines)),
                ParagraphStyle("item", parent=s["body"], leftIndent=left + 6,
                               bulletIndent=left - 8, spaceAfter=3,
                               bulletFontName=FONT_BODY,
                               bulletFontSize=s["body"].fontSize),
                bulletText="•" if marker in "-*+•" else marker))
        else:
            story.append(Paragraph(inline(" ".join(block[1])), s["body"]))
    return story


def report_pdf(markdown: str, title: str, *, sources: Sequence[dict] = (),
               agency_name: str = "", client_name: str = "",
               prepared_by: str = "", confidential: bool = False,
               mark: str = "") -> bytes:
    """The report as a PDF, with the list its [1], [2]… refer to."""
    title = " ".join(title.split()) or "Report"
    T = THEMES[_domain_theme("general")]
    s = _styles(T)
    today = datetime.now().strftime("%B %d, %Y")
    margin = 18 * mm
    width, height = A4[0] - 2 * margin, A4[1] - 47 * mm

    def canvas(fn, **kw):
        return _ReportCanvas(
            fn, T=T, report_title=title, client_name=client_name,
            report_date=today, confidential=confidential,
            agency_name=agency_name, mark=mark, **kw)

    buf = io.BytesIO()
    doc = BaseDocTemplate(
        buf, pagesize=A4, title=title, author=agency_name or prepared_by,
        creator="", producer="")
    doc.addPageTemplates([PageTemplate(id="page", frames=[Frame(
        margin, 17 * mm, width, height, leftPadding=0, rightPadding=0,
        topPadding=0, bottomPadding=0)])])

    story = [
        Paragraph(in_serif(_escape(title)), s["title"]),
        Paragraph(_escape(prepared_for(client_name, today,
                                       prepared_by or agency_name)),
                  s["meta"]),
        HRFlowable(width="100%", thickness=1.5, color=HexColor(T["accent"]),
                   spaceAfter=8),
    ]
    story += _flowables(markdown, title, s, T, width)
    if sources:
        story.append(Paragraph("Sources", s[2]))
        table = Table(
            [[Paragraph("[{}]".format(x.get("ref", "")), s["source"]),
              Paragraph(_escape(" — ".join(
                  str(x[k]) for k in ("source", "locator") if x.get(k))),
                  s["source"])] for x in sources],
            colWidths=[12 * mm, width - 12 * mm], hAlign="LEFT",
            splitInRow=1)
        table.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 0),
            ("TOPPADDING", (0, 0), (-1, -1), 1.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
        ]))
        story.append(table)
    doc.build(story, canvasmaker=canvas)
    return buf.getvalue()
