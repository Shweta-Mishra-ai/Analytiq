"""
engines/pdf/primitives.py — the building blocks every section is made of.

Section headings, KPI strips, narrative boxes, tables, insight cards and
the contents page. A section module should compose these rather than
emit raw flowables, so spacing and colour stay consistent across the
report.
"""
import logging
import re

from reportlab.lib.units import mm
from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.platypus import (
    Flowable, Paragraph as _RLParagraph, Table, TableStyle,
)

logger = logging.getLogger(__name__)

from app.engines.pdf.layout import (  # noqa: F401
    Card, Exhibit, FlowTable, Gap, KeepWholeIfItFits, Panel, Picture,
    SectionRule,
)
from app.engines.pdf.theme import (
    _c, FONT_BODY, FONT_BOLD, FONT_ITALIC, in_serif,
)

# Shared with the health report builder so both describe the same columns.
from app.engines.pdf_primitives import is_id_col, truncate_label  # noqa: F401
from app.engines.present import plain, printable, steps


# ══════════════════════════════════════════════════════════
#  TEXT
# ══════════════════════════════════════════════════════════

# The markup the reports write themselves. Anything else in angle
# brackets came out of somebody's file.
_OURS = (r"</?[bi]>|<br/>|</font>"
         r"|<font(?: (?:color|name|face)=\"[#\w-]+\"| size=\d{1,2})+>")
_ENTITY = r"&(?:amp|lt|gt|quot|nbsp|#\d{1,7});"
_MARKUP = re.compile("({}|{})".format(_OURS, _ENTITY))


def _escape(text: str) -> str:
    return (text.replace("&", "&amp;")
                .replace("<", "&lt;").replace(">", "&gt;"))


def _ours_only(text: str) -> str:
    """`text` with our own markup left to work and the rest made literal."""
    parts = _MARKUP.split(printable(text))
    # split() on one group: what is between the matches, then the match.
    return "".join(part if i % 2 else _escape(part)
                   for i, part in enumerate(parts))


class Paragraph(_RLParagraph):
    """A paragraph whose text cannot stop the report or do anything else.

    ReportLab reads text as markup, and the text here is made of column
    names, cells, file names and what people typed into a form. A lab
    result of "<LOD" vanished from the page, a cell holding "</b>" ended
    the whole report with an error, and "<img src=…>" typed as a client's
    name put a picture off this machine's own disk into the document.

    Every report module takes this one instead of ReportLab's, so that a
    line which forgets to escape a name costs nothing.
    """

    def __init__(self, text, style=None, *args, **kw):
        # ReportLab makes a new one with no text when it splits a
        # paragraph over two pages.
        if not isinstance(text, str):
            super().__init__(text, style, *args, **kw)
            return
        try:
            super().__init__(_ours_only(text), style, *args, **kw)
        except Exception:
            # A value that is one of our own tags, and has no partner.
            logger.info("printed a paragraph without its markup",
                        exc_info=True)
            super().__init__(_escape(re.sub(_OURS, "", printable(text))),
                             style, *args, **kw)


# ══════════════════════════════════════════════════════════
#  REUSABLE COMPONENT HELPERS
# ══════════════════════════════════════════════════════════

def _sec_flowables(s: dict, T: dict, title: str, sub: str = "") -> list:
    """The section header as a list, for callers that need to keep it with
    the content beneath it."""
    head = Paragraph(in_serif(title), s["h2"])
    # Tagged so the document can record which page it landed on. Without
    # this the contents could only number the sections 1..n, which tells
    # the reader the order of a document they are already holding and not
    # the one thing a contents page exists to tell them.
    head._toc_title = str(title)
    out = [SectionRule(T["accent"], T["border"], before=9*mm, after=5), head]
    if sub:
        out.append(Paragraph(sub, s["intro"]))
    return out


def _sec(story: list, s: dict, T: dict, title: str, sub: str = ""):
    story.extend(_sec_flowables(s, T, title, sub))


def _to_fit(text: str, font: str, size: float, room: float,
            smallest: float) -> float:
    """The largest size up to `size` at which `text` stays on one line."""
    while size > smallest and stringWidth(text, font, size) > room:
        size -= 0.5
    return size


def _kpi_row(story: list, s: dict, T: dict, kpis: list, CW: float):
    """Up to four figures, each on a card of its own."""
    shown = kpis[:4]
    if not shown:
        return
    space, pad = 2.5*mm, 9
    wide = (CW - space * (len(shown) - 1)) / len(shown)
    cells, widths, cards = [], [], []
    for i, k in enumerate(shown):
        if i:
            cells.append("")
            widths.append(space)
        value = str(k.get("value", ""))
        size = _to_fit(re.sub("<[^>]+>", "", value), FONT_BOLD, 20,
                       wide - 2 * pad - 2, 10)
        cells.append([
            Paragraph(str(k.get("label", "")), ParagraphStyle(
                "kl", fontName=FONT_BOLD, fontSize=7, leading=9,
                textColor=_c(T["text_muted"]))),
            Paragraph("<b>{}</b>".format(value), ParagraphStyle(
                "kv", fontName=FONT_BOLD, fontSize=size, leading=size + 5,
                textColor=HexColor(k.get("color") or T["accent"]))),
            Paragraph(str(k.get("sub", "")), ParagraphStyle(
                "ks", fontName=FONT_BODY, fontSize=7.5, leading=9.5,
                textColor=_c(T["text_muted"]))),
        ])
        cards.append(("BACKGROUND", (len(widths), 0), (len(widths), 0),
                      _c(T["bg_light"])))
        widths.append(wide)
    row = Table([cells], colWidths=widths)
    row.setStyle(TableStyle([
        ("FONTNAME",      (0,0), (-1,-1), FONT_BODY),
        ("VALIGN",        (0,0), (-1,-1), "TOP"),
        ("TOPPADDING",    (0,0), (-1,-1), 8),
        ("BOTTOMPADDING", (0,0), (-1,-1), 8),
        ("LEFTPADDING",   (0,0), (-1,-1), pad),
        ("RIGHTPADDING",  (0,0), (-1,-1), pad),
    ] + cards))
    story.append(row)
    story.append(Gap(3*mm))


def _panel(content, fill: str) -> Panel:
    """A tinted box round some prose."""
    box = Panel([[content]], colWidths=["100%"])
    box.setStyle(TableStyle([
        ("FONTNAME",      (0,0), (-1,-1), FONT_BODY),
        ("BACKGROUND",    (0,0), (-1,-1), _c(fill)),
        ("VALIGN",        (0,0), (-1,-1), "TOP"),
        ("TOPPADDING",    (0,0), (-1,-1), 7),
        ("BOTTOMPADDING", (0,0), (-1,-1), 9),
        ("LEFTPADDING",   (0,0), (-1,-1), 11),
        ("RIGHTPADDING",  (0,0), (-1,-1), 11),
    ]))
    return box


def _narrative_box(story: list, s: dict, T: dict, text: str,
                   fill: str = ""):
    """Prose worth setting apart: a verdict, or what a chart shows."""
    paragraphs = plain(text)
    if not paragraphs:
        return
    story.append(_panel([Paragraph(p, s["body"]) for p in paragraphs],
                        fill or T["bg_light"]))
    story.append(Gap(3*mm))


def _under(story: list, line) -> None:
    """Put a line under whatever stands last.

    Under a table it becomes part of the table's end, wherever the page
    breaks: as a block of its own it could be the first thing on the next
    page, a source or a note with nothing above it.
    """
    at = len(story) - 1
    if at > 0 and isinstance(story[at], Gap):
        at -= 1
    if at >= 0 and isinstance(story[at], FlowTable):
        story[at].foot.append(line)
    else:
        story.append(line)


def _note(story: list, s: dict, text: str) -> None:
    """A remark on what stands above it."""
    if str(text or "").strip():
        _under(story, Paragraph(text, s["note"]))


def next_exhibit(s: dict) -> int:
    """The next exhibit number for this report."""
    counter = s.setdefault("_exhibit", {"n": 0})
    counter["n"] += 1
    return counter["n"]


def _numbered(T: dict, n: int, title: str):
    return Paragraph(
        '<font color="{}"><b>Exhibit {}</b></font>&nbsp;&nbsp;{}'.format(
            T["accent"], n, title),
        ParagraphStyle("exh", fontName=FONT_BOLD, fontSize=9.5, leading=13,
                       textColor=_c(T["text"]), spaceBefore=4, spaceAfter=2,
                       keepWithNext=1))


def _exhibit_label(s: dict, T: dict, title: str, toc: bool = False):
    """"Exhibit 3  Revenue by product", numbered from the report's count."""
    n = next_exhibit(s)
    line = _numbered(T, n, title)
    if toc:
        line._toc_title = str(title)
    return n, line


def _source_line(T: dict, source: str, keep: int = 0):
    return Paragraph(
        "Source: {}".format(source),
        ParagraphStyle("exhsrc", fontName=FONT_ITALIC, fontSize=7,
                       leading=9.5, textColor=_c(T["text_muted"]),
                       spaceBefore=2, spaceAfter=4, keepWithNext=keep))


def _exhibit(story: list, s: dict, T: dict, title: str,
             source: str = "") -> int:
    """Label the next table or figure, and say where its numbers came from.

    Both halves matter. The number lets the narrative refer to a specific
    exhibit rather than "the table above", which stops being true as soon
    as a page break moves it. The source line is what separates a figure
    computed from the client's own data from one carried in from
    somewhere else — a distinction a reader is entitled to make without
    asking.
    """
    n, line = _exhibit_label(s, T, title)
    story.append(line)
    if source:
        story.append(_source_line(T, source, keep=1))
    return n


def _exhibit_source(story: list, s: dict, T: dict, source: str):
    """A source line under an exhibit that was numbered earlier."""
    _under(story, _source_line(T, source))


def _figure(story: list, s: dict, T: dict, png: bytes, title: str, CW: float,
            source: str = "", after=(), toc: bool = False) -> int:
    """A chart as a numbered exhibit: what it is, what it says, the chart,
    where its numbers came from, and then whatever is said about it.

    The finding is printed as text above the chart. It used to be part of
    the picture, in another typeface, under a line of the same words.
    """
    picture = Picture(png, CW, most_high=118*mm)
    n, line = _exhibit_label(s, T, title, toc=toc)
    before = [line]
    if picture.said:
        before.append(Paragraph(picture.said, s["said"]))
    under = [_source_line(T, source)] if source else []
    story.append(Exhibit(picture, before=before, under=under, after=after))
    story.append(Gap(4*mm))
    return n


# ══════════════════════════════════════════════════════════
#  TABLES
# ══════════════════════════════════════════════════════════

# A figure the way the reports print one: a sign, a currency, digits, and
# a unit after them.
_FIGURE = re.compile(
    r"^[+\-\u2212~\u2248<>\u2264\u2265]? ?[^\w\s<&]{0,2}\d[\d,]*(?:\.\d+)?"
    r"(?: ?(?:%|pp|x|\u00d7|bn|m|k|K|M|B))?$")
_NOTHING = ("", "\u2014", "-", "n/a", "N/A")
_TAG = re.compile(r"<[^>]+>")


def _figures_only(cells) -> bool:
    """Whether a column holds numbers, and belongs against its right edge."""
    said = [_TAG.sub("", str(c)).strip() for c in cells
            if not isinstance(c, Flowable)]
    said = [c for c in said if c not in _NOTHING]
    return bool(said) and all(_FIGURE.match(c) for c in said)


def _severity_colour(T: dict, word: str) -> str:
    """The status a word like HIGH or IMMEDIATE is printed in."""
    said = str(word).upper()
    for words, colour in (
            (("CRITICAL", "IMMEDIATE"), T["negative"]),
            (("HIGH", "SHORT TERM", "SERIOUS"), T["warning"]),
            (("MEDIUM", "WARNING", "LONG TERM", "MODERATE"), T["accent"]),
            (("LOW", "NONE", "GOOD", "OK"), T["positive"])):
        if any(w in said for w in words):
            return colour
    return T["text"]


def _table(T: dict, headers: list, rows: list, widths: list,
           severity_col: int = -1, size: float = 8.5) -> FlowTable:
    """The one table of the reports.

    A tinted header in the ink of the page, hairlines between the rows,
    words against the left edge and numbers against the right. The header
    used to be white on navy, except where a caller made its own cells:
    those came out in the page's muted grey on the same navy, and six
    tables in every report had a header nobody could read.
    """
    lead = size + 3.5
    right = [_figures_only(r[i] for r in rows if i < len(r))
             for i in range(len(widths))]

    def ps(name, **kw):
        kw = {"fontName": FONT_BODY, "fontSize": size, "leading": lead,
              "textColor": _c(T["text"]), "alignment": TA_LEFT, **kw}
        return ParagraphStyle(name, **kw)

    side = [TA_RIGHT if r else TA_LEFT for r in right]
    heads = [ps("th", fontName=FONT_BOLD, alignment=a) for a in side]
    cells = [ps("td", alignment=a) for a in side]

    def cell(value, i):
        if isinstance(value, Flowable):
            return value
        if i == severity_col:
            value = '<font color="{}"><b>{}</b></font>'.format(
                _severity_colour(T, value), value)
        return Paragraph(str(value), cells[i])

    titled = any(str(h or "").strip() for h in headers or [])
    data = ([[Paragraph(str(h), heads[i]) for i, h in enumerate(headers)]]
            if titled else [])
    data += [[cell(v, i) for i, v in enumerate(row)] for row in rows]
    table = FlowTable(data, colWidths=widths, repeatRows=1 if titled else 0)
    look = [
        # ReportLab's TableStyle default is Helvetica, which it declares in
        # the page's font resources even when every cell is a Paragraph
        # carrying its own face. Setting it keeps the document to one
        # family.
        ("FONTNAME",      (0,0), (-1,-1), FONT_BODY),
        ("VALIGN",        (0,0), (-1,-1), "TOP"),
        ("TOPPADDING",    (0,0), (-1,-1), 4),
        ("BOTTOMPADDING", (0,0), (-1,-1), 5),
        ("LEFTPADDING",   (0,0), (-1,-1), 6),
        ("RIGHTPADDING",  (0,0), (-1,-1), 6),
        ("LINEBELOW",     (0,0), (-1,-1), 0.4, _c(T["border"])),
    ]
    if titled:
        look += [
            ("VALIGN",     (0,0), (-1,0), "BOTTOM"),
            ("BACKGROUND", (0,0), (-1,0), _c(T["bg_light"])),
            ("LINEBELOW",  (0,0), (-1,0), 0.9, _c(T["accent"])),
        ]
    else:
        look.append(("LINEABOVE", (0,0), (-1,0), 0.4, _c(T["border"])))
    table.setStyle(TableStyle(look))
    return table


def _gtable(story: list, T: dict, headers: list,
            rows_data: list, col_widths: list,
            severity_col: int = -1):
    """Generic styled table."""
    story.append(_table(T, headers, rows_data, col_widths,
                        severity_col=severity_col))
    story.append(Gap(3*mm))


def _facts(story: list, T: dict, rows: list, widths: list):
    """What something is, line by line: a name, and what belongs to it."""
    named = [['<font color="{}"><b>{}</b></font>'.format(
        T["text_muted"], row[0]), *row[1:]] for row in rows]
    story.append(_table(T, [], named, widths))
    story.append(Gap(3*mm))


def _insight_card(story: list, s: dict, T: dict, ins, CW: float, num=None):
    """One finding: its severity and title, and the argument under them.

    One table, with the title as its header: where a page ends inside it
    the title is printed again over the rest. Kept whole whatever it was,
    a finding of a third of a page left that third empty on the page it
    did not fit on.

    Works with both:
      - Dataclass objects (has .severity, .title, .problem …)
      - Plain dicts (keys: severity, title, problem …)
    """
    def _get(obj, key, default=""):
        found = (obj.get(key, default) if isinstance(obj, dict)
                 else getattr(obj, key, default))
        return str(found if found is not None else "")

    sev = _get(ins, "severity", "info").lower()
    col = {"critical": T["negative"], "high": T["warning"],
           "warning":  T["info"]}.get(sev, T["neutral"])

    bs = ParagraphStyle("bi_badge", fontName=FONT_BOLD, fontSize=7.5,
                        leading=10, textColor=_c(T["on_status"]),
                        alignment=TA_CENTER)
    ts = ParagraphStyle("bi_title", fontName=FONT_BOLD, fontSize=10,
                        leading=13, textColor=_c(T["text"]))
    rl = ParagraphStyle("bi_lbl",   fontName=FONT_BOLD, fontSize=7.5,
                        leading=13, textColor=_c(T["text_muted"]))
    rv = ParagraphStyle("bi_val",   fontName=FONT_BODY, fontSize=9,
                        leading=13, textColor=_c(T["text"]))

    def said(key):
        """What to do is a list, and reads as one."""
        text = _get(ins, key).strip()
        listed = steps(text) if key == "action" else []
        if len(listed) < 2:
            return Paragraph(text, rv) if text else None
        return [Paragraph("{}. {}".format(i, step), ParagraphStyle(
            "bi_step", parent=rv, leftIndent=11, firstLineIndent=-11,
            spaceAfter=1)) for i, step in enumerate(listed, 1)]

    rows = [[Paragraph(name, rl), said(key)]
            for name, key in [("FINDING", "body"), ("PROBLEM", "problem"),
                              ("CAUSE",  "cause"), ("EVIDENCE","evidence"),("ACTION", "action"),
                              ("IMPACT",  "impact")]]
    rows = [row for row in rows if row[1]]
    if not rows:
        rows = [[Paragraph("DETAIL", rl), Paragraph(str(ins)[:200], rv)]]
    title = Paragraph("{}{}".format("{}. ".format(num) if num else "",
                                    _get(ins, "title")), ts)

    card = Card([[Paragraph((sev or "info").upper(), bs), title]] + rows,
                colWidths=[22*mm, CW - 22*mm], repeatRows=1)
    card.setStyle(TableStyle([
        ("FONTNAME",      (0,0), (-1,-1), FONT_BODY),
        ("LEFTPADDING",   (0,0), (-1,-1), 8),
        ("RIGHTPADDING",  (0,0), (-1,-1), 8),
        ("BACKGROUND",    (0,0), (0,0), HexColor(col)),
        ("BACKGROUND",    (1,0), (1,0), _c(T["bg_light"])),
        ("VALIGN",        (0,0), (-1,0), "MIDDLE"),
        ("TOPPADDING",    (0,0), (-1,0), 6),
        ("BOTTOMPADDING", (0,0), (-1,0), 7),
        ("VALIGN",        (0,1), (-1,-1), "TOP"),
        ("TOPPADDING",    (0,1), (-1,-1), 4),
        ("BOTTOMPADDING", (0,1), (-1,-1), 6),
        ("LINEBELOW",     (0,1), (-1,-1), 0.4, _c(T["border"])),
    ]))
    story.extend([card, Gap(4.5*mm)])


# ══════════════════════════════════════════════════════════
#  CONTENTS
# ══════════════════════════════════════════════════════════

def _toc(story, s, T, entries, CW, pages=None):
    """Contents with page numbers, in two columns.

    Sub-entries are indented under their parent, so a chart does not sit
    in the list as a peer of the executive summary. One column of twenty
    lines took a page by itself and left a third of it, or two, empty.
    """
    pages = pages or {}
    if not entries:
        return
    _sec(story, s, T, "Contents")
    num_style = ParagraphStyle(
        "tn", fontName=FONT_BOLD, fontSize=9, leading=12,
        textColor=_c(T["accent"]))
    page_style = ParagraphStyle(
        "tp", fontName=FONT_BODY, fontSize=9, leading=12,
        textColor=_c(T["text_muted"]), alignment=TA_RIGHT)
    top_style = ParagraphStyle("tt", parent=s["toc"], fontSize=9, leading=12,
                               spaceAfter=0)
    sub_style = ParagraphStyle("ts", parent=top_style, leftIndent=3*mm,
                               fontSize=8.5, textColor=_c(T["text_muted"]))

    def line(entry):
        num, title = entry[0], str(entry[1])
        level = entry[2] if len(entry) > 2 else 0
        page = pages.get(title)
        return [Paragraph("" if level else str(num), num_style),
                Paragraph(title, sub_style if level else top_style),
                Paragraph(str(page) if page else "", page_style)]

    lines = [line(e) for e in entries]
    half = (len(lines) + 1) // 2
    blank = [Paragraph("", top_style)] * 3
    rows = [lines[i] + [""] + (lines[half + i] if half + i < len(lines)
                               else blank)
            for i in range(half)]
    gutter = 8*mm
    wide = (CW - gutter) / 2
    column = [8*mm, wide - 17*mm, 9*mm]
    table = FlowTable(rows, colWidths=column + [gutter] + column)
    table.setStyle(TableStyle([
        ("FONTNAME",      (0,0), (-1,-1), FONT_BODY),
        ("VALIGN",        (0,0), (-1,-1), "TOP"),
        ("LINEBELOW",     (0,0), (2,-1),  0.4, _c(T["border"])),
        ("LINEBELOW",     (4,0), (6,(len(lines) - half) - 1), 0.4,
                                          _c(T["border"])),
        ("TOPPADDING",    (0,0), (-1,-1), 3),
        ("BOTTOMPADDING", (0,0), (-1,-1), 4),
        ("LEFTPADDING",   (0,0), (-1,-1), 0),
        ("RIGHTPADDING",  (0,0), (-1,-1), 0),
    ]))
    story.append(table)


def _clean(text: str) -> str:
    """Make engine- or model-authored text safe for a ReportLab Paragraph.

    The escaping is the obvious half: a column named `cost<>margin`, or
    an ampersand anywhere, is markup to ReportLab's mini-HTML parser,
    which either raises or silently swallows the rest of the paragraph.

    The other half is markdown. Nothing in the engines emits **bold**,
    but the narrative boxes and the executive summary carry model-
    authored prose, and a model asked for a paragraph very often
    returns one with emphasis in it — which this printed as literal
    asterisks in the client's report. The health report had a cleaner
    that stripped them and the main pipeline had one that did not; this
    is the health report's, which is the correct one. U+2028 goes the
    same way: ReportLab does not treat it as a line break, it treats it
    as a glyph it has no font for.
    """
    return _escape(str(text or "").replace("**", "")
                   .replace("\u2028", " ")).strip()
