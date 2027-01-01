"""
engines/pdf_builder.py — the main client report.

    build_pdf(df, config, profile, cleaning_summary, stats_report,
              bi_report, ml_report, chart_data, executive_summary,
              findings, risks, opportunities, recommendations,
              top_insights, attrition, domain) -> bytes

Layout rules, because each was broken before:
- Sections flow on from one another and start a new page only when too
  little room is left; a heading always travels with what follows it. A
  page break after every section left most pages two-thirds empty, and a
  findings heading alone on its own page.
- The contents page lists real page numbers.
- One palette per report (engines/report_theme), shared with its charts;
  status colours are used for status only.
- Charts keep their own proportions and carry the caption computed from
  their data.
"""

import logging
import io
import os
import re
from datetime import datetime

import numpy as np
import pandas as pd

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib.colors import HexColor, white, black
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_RIGHT, TA_JUSTIFY
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (
    BaseDocTemplate, Frame, PageTemplate,
    Paragraph, Spacer, Table, TableStyle,
    Image, HRFlowable, PageBreak, KeepTogether, CondPageBreak,
)
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen import canvas as CV
from app.engines.report_blueprints import blueprint_for
from app.services.blanks import missing_pct
from app.services.columns import event_date
from app.services.dtypes import is_text_dtype, text_columns

from app.i18n import (
    date_text, month_year, numbered_steps, tr, with_stops, without_stops)
from app.engines.pdf_fonts import (FONT_BOLD, FONT_ITALIC, FONT_REG, draw_mixed,
                                    mixed_width, script_markup)
logger = logging.getLogger(__name__)

from app.services.stat_guards import HEADLINE_P, p_eq  # noqa: E402

W, H = A4
CW_DEFAULT = W - 36 * mm   # content width (18mm each side)


# Colours are shared with the charts so a report reads as one document.
from app.engines.report_theme import DOMAIN_THEMES, THEMES  # noqa: E402,F401

# ══════════════════════════════════════════════════════════
#  COLOUR HELPERS
# ══════════════════════════════════════════════════════════

def _c(hex_str: str) -> HexColor:
    return HexColor(hex_str)


# ══════════════════════════════════════════════════════════
#  STYLES
# ══════════════════════════════════════════════════════════

def _styles(T: dict) -> dict:
    def ps(name, **kw):
        return ParagraphStyle(name, **kw)

    bullet = stringWidth("\u2022 ", FONT_REG, 9)        # the lines below start under the first
    return {
        "h1":    ps("h1",   fontName=FONT_BOLD, fontSize=17,
                    textColor=_c(T["primary"]),    spaceAfter=4),
        # Headings travel with what follows them, so none is left at the
        # foot of a page with its content overleaf.
        "h2":    ps("h2",   fontName=FONT_BOLD, fontSize=15, leading=19,
                    textColor=_c(T["primary"]),    spaceBefore=16, spaceAfter=2,
                    keepWithNext=1),
        "h3":    ps("h3",   fontName=FONT_BOLD, fontSize=10.5, leading=14,
                    textColor=_c(T["primary"]),    spaceBefore=8, spaceAfter=3,
                    keepWithNext=1),
        "sub":   ps("sub",  fontName=FONT_REG,      fontSize=8.5, leading=12,
                    textColor=_c(T["text_muted"]), spaceAfter=2, keepWithNext=1),
        "body":  ps("body", fontName=FONT_REG,      fontSize=9.5,
                    textColor=_c(T["text"]),       leading=14,  spaceAfter=4,
                    alignment=TA_LEFT),
        "caption": ps("caption", fontName=FONT_REG, fontSize=8.8,
                    textColor=_c(T["text"]),       leading=13, spaceBefore=2,
                    spaceAfter=2),
        "sm":    ps("sm",   fontName=FONT_REG,      fontSize=7.5,
                    textColor=_c(T["text_muted"]), leading=11,  spaceAfter=2),
        "bl":    ps("bl",   fontName=FONT_REG,      fontSize=9,
                    textColor=_c(T["text"]),       leading=13,  spaceAfter=3,
                    leftIndent=bullet, firstLineIndent=-bullet),
        "toc":   ps("toc",  fontName=FONT_REG,      fontSize=10,
                    textColor=_c(T["text"]),       leading=16,  spaceAfter=3),
        "wh":    ps("wh",   fontName=FONT_REG,      fontSize=9,
                    textColor=HexColor("#FFFFFF"),  leading=13),
        "wbh":   ps("wbh",  fontName=FONT_BOLD, fontSize=10,
                    textColor=HexColor("#FFFFFF")),
        "note":  ps("note", fontName=FONT_ITALIC, fontSize=7.5,
                    textColor=_c(T["text_muted"]), spaceAfter=3),
        "detail": ps("detail", fontName=FONT_REG, fontSize=8.6, leading=12.5,
                    textColor=_c(T["text"]), spaceAfter=1),
        "exhibit_no": ps("exhibit_no", fontName=FONT_BOLD, fontSize=7.5, leading=10,
                    textColor=_c(T["accent"]), spaceBefore=6, keepWithNext=1),
        "source": ps("source", fontName=FONT_REG, fontSize=7, leading=9,
                    textColor=_c(T["text_muted"]), spaceBefore=1),
        "warn":  ps("warn", fontName=FONT_REG,      fontSize=8.5,
                    textColor=_c(T["text"]),       leading=13,
                    backColor=_c(T["warning_bg"])),
        # Insight card row styles
        "rl":    ps("rl",   fontName=FONT_BOLD, fontSize=8,
                    textColor=HexColor("#FFFFFF"),  alignment=TA_CENTER),
        "rv":    ps("rv",   fontName=FONT_REG,      fontSize=8.5,
                    textColor=_c(T["text"]),       leading=12.5),
    }


# ══════════════════════════════════════════════════════════
#  RUNNING HEADER / FOOTER  (PageCanvas)
# ══════════════════════════════════════════════════════════

class _ReportCanvas(CV.Canvas):
    """Draws the header and footer on every content page. The first page of a
    report without a cover opens with the title, so it has no header."""

    def __init__(self, fn, T, report_title="", client_name="", report_date="",
                 opens_with_title=False, **kw):
        super().__init__(fn, **kw)
        self._sp          = []
        self.T            = T
        self.report_title = report_title[:60]
        self.client_name  = client_name
        self.report_date  = report_date
        self.opens_with_title = opens_with_title

    def showPage(self):
        self._sp.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        tot = len(self._sp)
        for st in self._sp:
            self.__dict__.update(st)
            self._draw(tot)
            super().showPage()
        super().save()

    def _draw(self, tot):
        # A thin rule and small type: the old full-width coloured bars on
        # every page outweighed the content between them.
        T = self.T
        self.setStrokeColor(_c(T["border"]))
        self.setLineWidth(0.6)
        if self._pageNumber > 1 or not self.opens_with_title:
            self.line(18*mm, H - 16*mm, W - 18*mm, H - 16*mm)
            self.setFillColor(_c(T["primary"]))
            draw_mixed(self, 18*mm, H - 13*mm, self.report_title, FONT_BOLD, 8)
            self.setFillColor(_c(T["text_muted"]))
            draw_mixed(self, W - 18*mm, H - 13*mm,
                       " · ".join(x for x in (self.client_name, self.report_date) if x),
                       FONT_REG, 7.5, align="right")
        self.setFillColor(_c(T["text_muted"]))
        self.line(18*mm, 13*mm, W - 18*mm, 13*mm)
        draw_mixed(self, 18*mm, 9*mm,
                   tr("Confidential · Prepared for {client}", client=self.client_name)
                   if self.client_name else tr("Confidential"), FONT_REG, 7.5)
        draw_mixed(self, W - 18*mm, 9*mm,
                   tr("Page {page} of {pages}", page=self._pageNumber, pages=tot),
                   FONT_REG, 7.5, align="right")


# ══════════════════════════════════════════════════════════
#  COVER PAGE  (drawn on separate canvas, merged via pypdf)
# ══════════════════════════════════════════════════════════

def _build_cover(T: dict, config: dict, kpis_preview: list) -> bytes:
    """A white cover with one band of the report's colour: the title, who
    it is for, and a few facts about the data. The decorative circles,
    stripes and multi-coloured tiles it replaced competed with the title."""
    buf = io.BytesIO()
    cv  = CV.Canvas(buf, pagesize=A4)
    title       = tr(config.get("title", "Data Analysis Report"))
    client_name = tr(config.get("client_name", "Client"))
    report_date = date_text(datetime.now())
    domain_lbl  = tr(T.get("domain_label", "BUSINESS ANALYTICS"))
    x0 = 30*mm

    cv.setFillColor(_c(T["primary"]))
    cv.rect(0, 0, 14*mm, H, fill=1, stroke=0)
    cv.setFillColor(_c(T["accent"]))
    cv.rect(14*mm, 0, 1.2*mm, H, fill=1, stroke=0)

    # The firm delivering the report signs the cover; the tool does not.
    brand = (config.get("prepared_by") or "").strip()
    if brand:
        cv.setFillColor(_c(T["primary"]))
        draw_mixed(cv, x0, H - 30*mm, brand[:60], FONT_BOLD, 12)

    logo_path = config.get("logo_path", "")
    if logo_path and os.path.exists(logo_path):
        try:
            cv.drawImage(logo_path, W - 68*mm, H - 40*mm, width=48*mm, height=20*mm,
                         preserveAspectRatio=True, mask="auto")
        except Exception:
            logger.debug("cover logo could not be drawn", exc_info=True)

    cv.setFillColor(_c(T["accent"]))
    cv.setFont(FONT_BOLD, 8.5)
    draw_mixed(cv, x0, H * 0.62 + 24*mm, domain_lbl, FONT_BOLD, 8.5)

    # Title, wrapped to the cover's width by measured text width.
    size = 30 if len(title) <= 40 else 24
    max_w = W - x0 - 22*mm
    words, lines, line = title.split(), [], ""
    for w in words:
        test = (line + " " + w).strip()
        if mixed_width(test, FONT_BOLD, size) <= max_w:
            line = test
        else:
            if line:
                lines.append(line)
            line = w
    if line:
        lines.append(line)
    cv.setFillColor(_c(T["primary"]))
    y = H * 0.62 + 12*mm
    for ln in lines[:3]:
        draw_mixed(cv, x0, y, ln, FONT_BOLD, size)
        y -= size * 1.2
    subtitle = config.get("subtitle", "")
    if subtitle:
        cv.setFillColor(_c(T["text_muted"]))
        draw_mixed(cv, x0, y - 2*mm, subtitle[:90], FONT_REG, 11)
        y -= 8*mm
    cv.setStrokeColor(_c(T["accent"]))
    cv.setLineWidth(1.2)
    cv.line(x0, y - 4*mm, x0 + 40*mm, y - 4*mm)

    # A few facts about the data, in one colour.
    kpis = kpis_preview[:4]
    if kpis:
        bw = (W - x0 - 22*mm) / len(kpis)
        ky = H * 0.30
        for i, kpi in enumerate(kpis):
            kx = x0 + i * bw
            value = str(kpi.get("value", ""))
            vsize = 18
            while vsize > 10 and mixed_width(value, FONT_BOLD, vsize) > bw - 4*mm:
                vsize -= 1
            cv.setFillColor(_c(T["primary"]))
            # Drawn in the Latin font alone, "जन 2023 – दिस 2023" lost its months.
            draw_mixed(cv, kx, ky, value, FONT_BOLD, vsize)
            cv.setFillColor(_c(T["text_muted"]))
            draw_mixed(cv, kx, ky - 6*mm, tr(str(kpi.get("label", "")))[:24], FONT_REG, 8)
        cv.setStrokeColor(_c(T["border"]))
        cv.setLineWidth(0.6)
        cv.line(x0, ky + 10*mm, W - 22*mm, ky + 10*mm)

    meta = [(tr("Prepared for"), client_name), (tr("Date"), report_date),
            (tr("Classification"), tr("Confidential"))]
    mw = (W - x0 - 22*mm) / 3
    for i, (k, v) in enumerate(meta):
        mx = x0 + i * mw
        cv.setFillColor(_c(T["text_muted"]))
        draw_mixed(cv, mx, 30*mm, k, FONT_REG, 8)
        cv.setFillColor(_c(T["text"]))
        draw_mixed(cv, mx, 24*mm, v[:30], FONT_BOLD, 10)
    cv.save()
    buf.seek(0)
    return buf.read()


# ══════════════════════════════════════════════════════════
#  REUSABLE COMPONENT HELPERS
# ══════════════════════════════════════════════════════════

def _sec(story: list, s: dict, T: dict, title: str, sub: str = ""):
    """A section heading; it is listed on the contents page and kept on
    the same page as the start of its section."""
    story.append(CondPageBreak(50*mm))
    story.append(Paragraph(_clean(title), s["h2"]))
    if sub:
        story.append(Paragraph(_clean(sub), s["sub"]))
    rule = HRFlowable(width="100%", thickness=0.8, color=_c(T["accent"]),
                      spaceBefore=2, spaceAfter=6)
    rule.keepWithNext = 1
    story.append(rule)


def _kpi_row(story: list, s: dict, T: dict, kpis: list, CW: float):
    # Each style needs its own leading: on ReportLab's default of 12 points
    # the 17-point figures stood on the line drawn under them.
    cols = min(4, len(kpis))
    cw   = CW / cols
    vals = [Paragraph(
                "<b>{}</b>".format(_clean(k.get("value", ""))),
                ParagraphStyle("kv", fontName=FONT_BOLD, fontSize=17, leading=21,
                               textColor=HexColor(k.get("color", T["primary"])),
                               alignment=TA_CENTER))
            for k in kpis[:cols]]
    lbls = [Paragraph(
                _clean(k.get("label", "")),
                ParagraphStyle("kl", fontName=FONT_BOLD, fontSize=7.5, leading=10,
                               textColor=_c(T["text_muted"]), alignment=TA_CENTER))
            for k in kpis[:cols]]
    subs = [Paragraph(
                _clean(k.get("sub", "")),
                ParagraphStyle("ks", fontName=FONT_REG, fontSize=7, leading=9,
                               textColor=_c(T["text_muted"]), alignment=TA_CENTER))
            for k in kpis[:cols]]
    t = Table([vals, lbls, subs], colWidths=[cw]*cols)
    t.setStyle(TableStyle([
        ("BACKGROUND",    (0,0), (-1,-1), _c(T["bg_card"])),
        ("ALIGN",         (0,0), (-1,-1), "CENTER"),
        ("VALIGN",        (0,0), (-1,-1), "TOP"),
        ("TOPPADDING",    (0,0), (-1,-1), 1),
        ("BOTTOMPADDING", (0,0), (-1,-1), 1),
        ("TOPPADDING",    (0,0), (-1,0),  7),
        ("BOTTOMPADDING", (0,-1), (-1,-1), 8),
        ("BOX",           (0,0), (-1,-1), 0.5, _c(T["border"])),
        ("LINEAFTER",     (0,0), (-2,-1), 0.3, _c(T["border"])),
    ]))
    story.append(t)
    story.append(Spacer(1, 3*mm))


def _narrative_box(story: list, s: dict, T: dict, text: str):
    if not text: return
    # Engine text quotes data values ("'R&D <i>' rates 0.65 below …"), so
    # it is escaped here, where it is drawn, and nowhere earlier.
    t = Table([[Paragraph(_clean(text), s["body"])]], colWidths=["100%"])
    t.setStyle(TableStyle([
        ("BACKGROUND",    (0,0), (-1,-1), _c(T["bg_light"])),
        ("LINEBEFORE",    (0,0), (0,-1),  4, _c(T["accent"])),
        ("TOPPADDING",    (0,0), (-1,-1), 8),
        ("BOTTOMPADDING", (0,0), (-1,-1), 8),
        ("LEFTPADDING",   (0,0), (-1,-1), 10),
        ("RIGHTPADDING",  (0,0), (-1,-1), 8),
    ]))
    story.append(t)
    story.append(Spacer(1, 2*mm))


import re as _re  # noqa: E402
# "1,204", "-3%", "₹4.2M", "Rs 1.3 मिलियन", "14 days"; not a date or a range.
_FIGURE_RE = _re.compile(
    r"^[-+−]?(?:[₹$€£¥]|Rs\.?)?\s?[-+−]?\d[\d.,]*\s?(?:[^\s\d/:–-]{1,10})?$|^—$")


class _Markup(str):
    """A table cell already written as ReportLab markup (a coloured figure);
    `plain` is its text, used to decide alignment."""
    def __new__(cls, markup: str, plain: str):
        obj = super().__new__(cls, markup)
        obj.plain = plain
        return obj


def _coloured(text: str, colour: str, bold: bool = False) -> "_Markup":
    inner = "<b>{}</b>".format(_clean(text)) if bold else _clean(text)
    return _Markup('<font color="{}">{}</font>'.format(colour, inner), text)


def _gtable(story: list, T: dict, headers: list,
            rows_data: list, col_widths: list,
            severity_col: int = -1):
    """Generic styled table."""
    # Figures right-aligned, text left: centring both made columns of
    # numbers impossible to compare.
    def _is_figure(v) -> bool:
        return bool(_FIGURE_RE.match(str(getattr(v, "plain", v)).strip()))

    def _cell(v, header=False, right=False):
        text = str(v) if isinstance(v, _Markup) else _clean(str(v))
        return Paragraph(text, ParagraphStyle(
            "th" if header else "td",
            fontName=FONT_BOLD if header else FONT_REG, fontSize=8.2,
            leading=11, textColor=HexColor("#FFFFFF") if header else _c(T["text"]),
            alignment=TA_RIGHT if right else TA_LEFT))

    numeric_cols = [i for i in range(len(headers))
                    if i > 0 and rows_data and all(_is_figure(r[i]) for r in rows_data)]
    hrow = [_cell(h, header=True, right=i in numeric_cols) for i, h in enumerate(headers)]
    body = [[_cell(c, right=i in numeric_cols) for i, c in enumerate(row)]
            for row in rows_data]
    tbl = Table([hrow] + body, colWidths=col_widths, repeatRows=1)
    sty = [
        ("BACKGROUND",    (0,0), (-1,0),  _c(T["primary"])),
        ("ROWBACKGROUNDS",(0,1), (-1,-1), [HexColor("#FFFFFF"), _c(T["bg_card"])]),
        ("VALIGN",        (0,0), (-1,-1), "MIDDLE"),
        ("TOPPADDING",    (0,0), (-1,-1), 4),
        ("BOTTOMPADDING", (0,0), (-1,-1), 4),
        ("LEFTPADDING",   (0,0), (-1,-1), 6),
        ("RIGHTPADDING",  (0,0), (-1,-1), 6),
        ("LINEBELOW",     (0,0), (-1,-1), 0.3, _c(T["border"])),
    ]
    if severity_col >= 0:
        # Status shown as a tinted cell with coloured text, not a solid
        # block of orange in the middle of a table.
        _sev = {"CRITICAL": ("negative", "critical_bg"), "HIGH": ("warning", "warning_bg"),
                "ABOVE": ("warning", "warning_bg"), "OK": ("positive", "positive_bg"),
                "WITHIN": ("positive", "positive_bg"), "BELOW": ("info", "info_bg")}
        for i, row in enumerate(rows_data, 1):
            val = str(row[severity_col]).upper()
            for k, (fg, bg) in _sev.items():
                if k in val:
                    body[i - 1][severity_col] = Paragraph(
                        "<b>{}</b>".format(_clean(row[severity_col])), ParagraphStyle(
                            "sev", fontName=FONT_BOLD, fontSize=8, leading=11,
                            textColor=_c(T[fg])))
                    sty.append(("BACKGROUND", (severity_col, i), (severity_col, i),
                                _c(T[bg])))
                    break
        tbl = Table([hrow] + body, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(TableStyle(sty))
    story.append(tbl)
    story.append(Spacer(1, 2*mm))


def _insight_card(story: list, s: dict, T: dict, ins, CW: float, num=None):
    """
    Works with both:
      - Dataclass objects (has .severity, .title, .problem …)
      - Plain dicts (keys: severity, title, problem …)
    """
    def _get(obj, key, default=""):
        if isinstance(obj, dict): return obj.get(key, default)
        return getattr(obj, key, default)

    sev    = _get(ins, "severity", "info").lower()
    sev_c  = {"critical": T["negative"], "high": T["warning"],
              "warning":  T["info"],     "info": T["text_muted"]}
    sev_bg = {"critical": T["critical_bg"], "high": T["warning_bg"],
              "warning":  T["info_bg"],     "info": T["bg_card"]}
    col = sev_c.get(sev, T["accent"])
    bg  = sev_bg.get(sev, T["bg_card"])

    bs = ParagraphStyle("bi_badge", fontName=FONT_BOLD, fontSize=7.5,
                        textColor=HexColor("#FFFFFF"), alignment=TA_CENTER)
    ts = ParagraphStyle("bi_title", fontName=FONT_BOLD, fontSize=9.5,
                        textColor=_c(T["text"]))
    rl = ParagraphStyle("bi_lbl",   fontName=FONT_BOLD, fontSize=7.5,
                        textColor=_c(T["primary"]), alignment=TA_LEFT)
    rv = ParagraphStyle("bi_val",   fontName=FONT_REG,      fontSize=8.5,
                        textColor=_c(T["text"]),  leading=12.5)

    num_str = "{}. ".format(num) if num else ""
    bs = ParagraphStyle("bi_badge", fontName=FONT_BOLD, fontSize=7.5,
                        textColor=HexColor(col), alignment=TA_CENTER)
    hdr = Table([[
        Paragraph(_get(ins, "severity", "INFO").upper(), bs),
        Paragraph("{}{}".format(num_str, _clean(_get(ins, "title", ""))), ts),
    ]], colWidths=[20*mm, CW - 20*mm])
    hdr.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (0,0), HexColor(bg)),
        ("BACKGROUND", (1,0), (1,0), _c(T["bg_card"])),
        ("VALIGN",     (0,0), (-1,-1), "MIDDLE"),
        ("ALIGN",      (0,0), (0,0),  "CENTER"),
        ("TOPPADDING", (0,0), (-1,-1), 7),
        ("BOTTOMPADDING",(0,0),(-1,-1),7),
        ("LEFTPADDING",(0,0), (-1,-1), 8),
        ("RIGHTPADDING",(0,0),(-1,-1), 8),
        ("BOX",        (0,0), (-1,-1), 0.5, _c(T["border"])),
    ]))

    lw, vw = 22*mm, CW - 22*mm
    rows = [
        [Paragraph(k, rl), Paragraph(_steps(_get(ins, fk, "")), rv)]
        for k, fk in [("Finding", "problem"), ("Why",  "cause"),
                      ("Evidence","evidence"),("Next step", "action"),
                      ("Impact",  "impact")]
        if _get(ins, fk, "").strip()
    ]
    if not rows:
        rows = [[Paragraph("DETAIL", rl),
                 Paragraph(_clean(str(ins)[:200]), rv)]]

    body = Table(rows, colWidths=[lw, vw])
    body.setStyle(TableStyle([
        ("BACKGROUND",  (0,0), (0,-1), _c(T["bg_light"])),
        ("VALIGN",  (0,0), (-1,-1), "TOP"),
        ("TOPPADDING",    (0,0), (-1,-1), 6),
        ("BOTTOMPADDING", (0,0), (-1,-1), 6),
        ("LEFTPADDING",   (0,0), (-1,-1), 8),
        ("RIGHTPADDING",  (0,0), (-1,-1), 8),
        ("BOX",       (0,0), (-1,-1), 0.5, _c(T["border"])),
        ("INNERGRID", (0,0), (-1,-1), 0.3, _c(T["border"])),
    ]))
    story.append(KeepTogether([hdr, body, Spacer(1, 4*mm)]))


# ══════════════════════════════════════════════════════════
#  TOC PAGE
# ══════════════════════════════════════════════════════════

def _toc(story, s, T, CW):
    """Contents with the page each section starts on. The old list had
    no page numbers at all."""
    story.append(Paragraph("Contents", ParagraphStyle(
        "toc_title", parent=s["h2"], keepWithNext=0)))
    story.append(HRFlowable(width="100%", thickness=0.8, color=_c(T["accent"]),
                            spaceBefore=2, spaceAfter=8))
    story.append(_Contents(T, CW))


from reportlab.platypus.doctemplate import IndexingFlowable  # noqa: E402


class _Contents(IndexingFlowable):
    """The contents page, as a table of ordinary paragraphs.

    ReportLab's TableOfContents draws each title with plain canvas text, so
    Hindi headings came out unshaped (conjuncts broken apart). Here every
    title is a Paragraph, shaped like the rest of the report. multiBuild
    reruns the layout until the page numbers stop changing."""

    def __init__(self, T, width):
        super().__init__()
        self.T, self.width = T, width
        self._entries, self._last = [], []
        self._table = None

    def beforeBuild(self):
        self._last, self._entries = self._entries, []

    def isSatisfied(self):
        return self._entries == self._last

    def notify(self, kind, stuff):
        if kind == "TOCEntry":
            self._entries.append((stuff[1], stuff[2]))

    def _build(self):
        style = ParagraphStyle("toc0", fontName=FONT_REG, fontSize=10.5, leading=14,
                               textColor=_c(self.T["text"]))
        num = ParagraphStyle("toc0n", parent=style, alignment=TA_RIGHT)
        rows = [[Paragraph(title, style), Paragraph(str(page), num)]
                for title, page in (self._last or [("", "")])]
        t = Table(rows, colWidths=[self.width - 14 * mm, 14 * mm])
        t.setStyle(TableStyle([
            ("LINEBELOW", (0, 0), (-1, -1), 0.4, _c(self.T["border"])),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("LEFTPADDING", (0, 0), (-1, -1), 0),
            ("RIGHTPADDING", (0, 0), (-1, -1), 0),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ]))
        return t

    def wrap(self, aw, ah):
        self._table = self._build()
        return self._table.wrap(aw, ah)

    def split(self, aw, ah):
        self._table = self._build()
        return self._table.split(aw, ah)

    def drawOn(self, canvas, x, y, _sW=0):
        self._table.drawOn(canvas, x, y, _sW)


def _basis_box(story, s, T, config):
    """The basis of preparation, under the contents. As the last item of the
    appendix it was pushed onto a page of its own whenever the appendix ran
    a few lines long."""
    story.append(Spacer(1, 10*mm))
    # Each sentence is translated on its own, with the names passed as
    # values. Left to the paragraph translator, the text was cut into
    # sentences at every full stop, so "Prepared by S. Mishra, who …" was
    # split at the initial and came out half in English.
    sentences = [
        tr("Prepared for {client:t} on {date}.",
           client=config.get("client_name") or "Client", date=date_text(datetime.now())),
        tr("All figures derive solely from the dataset supplied for this engagement "
           "and describe the period it covers."),
        tr("Statistical association is reported where present; it does not "
           "establish causation."),
        tr("Any external reference range cited is indicative and should be validated "
           "against the organisation's own sector and prior periods before it informs "
           "a decision."),
        tr("Recommendations assume the data is complete and accurate as supplied."),
    ]
    who = _prepared_by(config)
    if who:
        sentences.append(tr("Prepared by {who}, who is responsible for the analysis "
                            "and the conclusions drawn from it.", who=who))
    disc = Table([[Paragraph(
        "<b>{}</b><br/>{}{}".format(
            _clean(tr("Basis of preparation")), _clean(" ".join(sentences)),
            # Each note on a line of its own: a separate run, so it is
            # translated as the sentence it is rather than as a fragment
            # of the paragraph around it.
            "".join("<br/>" + _clean(n) for n in config.get("data_notes") or [])),
        s["body"])]],
        colWidths=["100%"])
    disc.setStyle(TableStyle([
        ("BACKGROUND",    (0,0), (-1,-1), _c(T["bg_light"])),
        ("TOPPADDING",    (0,0), (-1,-1), 10),
        ("BOTTOMPADDING", (0,0), (-1,-1), 10),
        ("LEFTPADDING",   (0,0), (-1,-1), 12),
        ("RIGHTPADDING",  (0,0), (-1,-1), 12),
        ("LINEBEFORE",    (0,0), (0,-1), 2.5, _c(T["accent"])),
    ]))
    story.append(disc)
    _omitted_box(story, s, T, config.get("omitted") or [])


def _omitted_box(story, s, T, omitted):
    """Name every part of the analysis that could not be produced, where the
    reader looks first. A report that silently comes out shorter reads as
    "nothing to say" when the truth is "this part failed"."""
    if not omitted:
        return
    story.append(Spacer(1, 4*mm))
    box = Table([[Paragraph("<b>{}</b><br/>".format(_clean(tr("Not in this report")))
                            + "<br/>".join("• " + _clean(tr(x)) for x in omitted),
                            s["body"])]], colWidths=["100%"])
    box.setStyle(TableStyle([
        ("BACKGROUND",    (0,0), (-1,-1), _c(T["bg_light"])),
        ("TOPPADDING",    (0,0), (-1,-1), 10),
        ("BOTTOMPADDING", (0,0), (-1,-1), 10),
        ("LEFTPADDING",   (0,0), (-1,-1), 12),
        ("RIGHTPADDING",  (0,0), (-1,-1), 12),
        ("LINEBEFORE",    (0,0), (0,-1), 2.5, _c(T["warning"])),
    ]))
    story.append(box)


def _together(flowables: list) -> KeepTogether:
    """These on one page. ReportLab gives a KeepTogether inside another a
    height of 16 million points, so the outer one never fitted: the findings
    always took a new page, below the half page left empty before them."""
    flat: list = []
    for f in flowables:
        flat += _together(f._content)._content if isinstance(f, KeepTogether) else [f]
    return (_Exhibit if any(isinstance(f, _Exhibit) for f in flowables) else KeepTogether)(flat)


class _Exhibit(KeepTogether):
    """An exhibit whose picture gives up to a fifth of its size rather than
    leave the rest of a page empty: a few millimetres too many took it to the
    next one."""

    GIVES = 0.2

    def wrap(self, aW, aH):
        picture = next((f for f in self._content if isinstance(f, Image)), None)
        if picture is not None:              # a report is laid out twice
            self._full = getattr(self, "_full", (picture.drawWidth, picture.drawHeight))
            picture.drawWidth, picture.drawHeight = self._full
        self._picture = picture
        return super().wrap(aW, aH)

    def split(self, aW, aH):
        self.wrap(aW, aH)
        below = self._content[-1].height if isinstance(self._content[-1], Spacer) else 0
        over = self._H - below - aH + 1      # the space below it is for what follows
        if self._picture is None or self._H <= aH or over > self.GIVES * self._full[1]:
            return super().split(aW, aH)
        scale = 1 - max(over, 0) / self._full[1]
        self._picture.drawWidth, self._picture.drawHeight = (x * scale for x in self._full)
        return self._content[:-1] if below else self._content[:]


def _bind_headings(story: list) -> list:
    """Join each run of headings to the block that follows it.

    ReportLab keeps a heading (keepWithNext) with the next flowable only if
    that flowable is not itself a KeepTogether — and every finding card and
    chart is one. The heading was kept with nothing, so "Findings" could sit
    alone at the foot or top of a page with all its cards overleaf.
    """
    out, run = [], []
    for f in story:
        if getattr(f, "keepWithNext", 0) or (
                isinstance(f, Paragraph) and getattr(f.style, "keepWithNext", 0)):
            run.append(f)
            continue
        out.append(_together(run + [f]) if run else f)
        run = []
    out.extend(run)
    return out


class _ReportDoc(BaseDocTemplate):
    """Registers every section heading on the contents page."""

    def afterFlowable(self, flowable):
        # A heading with Devanagari in it is set in a copy of the style
        # named "h2-shaped" (pdf_fonts). Matching only "h2" left a Hindi
        # report's contents page empty but for ReportLab's placeholder.
        if isinstance(flowable, Paragraph) and \
                flowable.style.name.split("-shaped")[0] == "h2":
            # getPlainText drops the <font> that sets Hindi in a face that
            # has it; put it back or the contents line prints as boxes.
            src = getattr(flowable, "source_markup", None)
            self.notify("TOCEntry", (0, src if isinstance(src, str)
                                     else _clean(flowable.getPlainText()), self.page))


# ══════════════════════════════════════════════════════════
#  EXECUTIVE SUMMARY
# ══════════════════════════════════════════════════════════

# Below this many rows the summary carries a small-sample caveat.
SMALL_SAMPLE = 100

# Findings about the shape of a column's values: useful to an analyst, not
# what a reader of the summary acts on. They crowded the summary's five
# lines while the main business finding sat on a later page.
_SHAPE_WORDS = ("skewed", "top 10% of rows", "extreme values", "report median",
                "median rather than the mean")


def _business_first(findings):
    """Business findings in their order, then distribution-shape notes."""
    shape = [f for f in findings if any(w in str(f).lower() for w in _SHAPE_WORDS)]
    return [f for f in findings if f not in shape] + shape


def _summary_cards(insights, msgs) -> list:
    """The findings a summary cannot leave out: the most serious ones, or the
    first to act on where no key message calls for anything. A campaign
    report's one key message was "Revenue was flat"; that one channel pays
    2.7 times as much for a conversion stood on the next page."""
    from app.engines.insight_guard import guard_insights
    taken = {t for m in msgs for t in _STEP_TOPICS if t in m.title.lower()}
    kept = [i for i in guard_insights(list(insights or [])).kept
            if not any(t in str(i.title).lower() for t in taken)]
    serious = [i for i in kept if str(i.severity).lower() in ("critical", "high")][:2]
    if serious or any(m.kind in ("negative", "warning") for m in msgs):
        return serious
    return [i for i in kept if str(i.severity).lower() in ("warning", "medium")][:1]


def _exec_summary(story, s, T, summary, findings, risks, opps, CW, scorecard=None,
                  n_rows=None, insights=None, totals=None):
    """Key messages first, then the scorecard, then the supporting findings.

    A consulting summary states the size and direction of the business and
    the three or four things the reader must take away, each with its
    figure; the statistical findings support them. Without a revenue-like
    measure there is no scorecard and the summary is the analysis's own."""
    _sec(story, s, T, "Executive Summary")
    if totals:
        # Eighteen months of totals are no sample of eighteen records.
        story.append(Paragraph(_clean(tr(
            "{} of totals: they show where the figures went, not why.".format(totals))), s["note"]))
    elif n_rows is not None and n_rows < SMALL_SAMPLE:
        # Forty rows cannot carry the comparisons a report makes between
        # periods and groups; the reader is told before the first figure.
        story.append(Paragraph(_clean(tr(
            "Based on {n} records: differences between periods or groups of this size "
            "are mostly within chance, so read the figures as a description of these "
            "records rather than as trends.", n="{:,}".format(n_rows))), s["note"]))
    msgs = list(getattr(scorecard, "messages", []) or [])
    if msgs:
        cards = _summary_cards(insights, msgs)
        # Told above, so not again as a risk.
        risks = [r for r in risks if not any(str(r).startswith(str(c.title)) for c in cards)]
        texts = [(tr(m.title), tr(m.detail)) for m in msgs[:4]]
        # After the message that says where the business stands.
        at = 1 if msgs[0].lead else 0
        texts[at:at] = [(tr(c.title), " ".join(tr(p) for p in (c.problem, c.impact) if p))
                        for c in cards]
        story.append(Paragraph(_clean(tr("Key messages")), s["h3"]))
        for i, (title, detail) in enumerate(texts[:5], 1):
            block = Table([[
                Paragraph("<b>{}</b>".format(i), ParagraphStyle(
                    "kmn", fontName=FONT_BOLD, fontSize=13, leading=16, textColor=_c(T["accent"]),
                    alignment=TA_CENTER)),
                [Paragraph("<b>{}</b>".format(_clean(title)), s["body"]),
                 Paragraph(_clean(detail), s["detail"])],
            ]], colWidths=[CW * 0.07, CW * 0.93])
            block.setStyle(TableStyle([
                ("VALIGN",        (0,0), (-1,-1), "TOP"),
                ("LINEBELOW",     (0,0), (-1,-1), 0.4, _c(T["border"])),
                ("TOPPADDING",    (0,0), (-1,-1), 5),
                ("BOTTOMPADDING", (0,0), (-1,-1), 6),
                ("LEFTPADDING",   (0,0), (-1,-1), 2),
            ]))
            story.append(KeepTogether([block]))
        story.append(Spacer(1, 4*mm))
    elif summary:
        _narrative_box(story, s, T, summary)
        findings = [f for f in findings or [] if str(f) not in str(summary)]
    if getattr(scorecard, "metrics", None):
        _scorecard_table(story, s, T, scorecard, CW)
    if findings:
        story.append(Paragraph("Further findings" if msgs else "Key Findings", s["h3"]))
        for f in _business_first(findings)[:4 if msgs else 5]:
            story.append(Paragraph("• " + _clean(str(f)), s["bl"]))
        story.append(Spacer(1, 2*mm))
    if risks:
        story.append(Paragraph("Risks", s["h3"]))
        for r in risks[:4]:
            story.append(Paragraph(
                '<font color="{}">•</font> {}'.format(T["negative"], _clean(str(r))),
                s["bl"]))
        story.append(Spacer(1, 2*mm))
    if opps:
        story.append(Paragraph("Opportunities", s["h3"]))
        for o in opps[:3]:
            story.append(Paragraph(
                '<font color="{}">•</font> {}'.format(T["positive"], _clean(str(o))),
                s["bl"]))


def _scorecard_table(story, s, T, sc, CW):
    """Headline measures, this period against the last, as one table."""
    from app.engines.scorecard import fmt_change, fmt_value
    from app.engines.chart_exporter import fmt_pair
    story.append(Paragraph(_clean(tr("Performance scorecard")), s["h3"]))
    if sc.has_comparison:
        headers = ["Measure"] + [p[:1].upper() + p[1:] for p in (
            tr(sc.period), tr(sc.prior_period))] + ["Change"]
        rows = []
        for m in sc.metrics:
            now, prior = fmt_value(m), "—"
            if m.prior is not None and m.kind == "pct":
                prior = "{:.1f}%".format(m.prior * 100)
            elif m.prior is not None:
                now, prior = fmt_pair(m.value, m.prior)
            ch = m.change
            colour = T["text_muted"]
            way = m.way
            if ch is not None and abs(ch) >= 0.05 and way:
                colour = T["positive"] if (ch > 0) == (way > 0) else T["negative"]
            rows.append([tr(m.label), now, prior,
                         _coloured(fmt_change(m), colour)])
        _gtable(story, T, headers, rows, [CW*0.34, CW*0.22, CW*0.22, CW*0.22])
        rates = any(m.kind == "pct" for m in sc.metrics)
        if sc.date_col:
            story.append(Paragraph(_clean(tr(
                "Whole calendar months; the change for a percentage is in percentage points."
                if rates else "Whole calendar months.")), s["note"]))
        elif rates:
            story.append(Paragraph(_clean(tr(
                "The change for a percentage is in percentage points.")), s["note"]))
    else:
        _gtable(story, T, ["Measure", "Value"],
                [[tr(m.label), fmt_value(m)] for m in sc.metrics], [CW*0.6, CW*0.4])
    defs = getattr(sc, "definitions", []) or []
    if defs:
        # One sentence per measure, each translated on its own: a column
        # name with a full stop in it would split the joined text wrongly.
        story.append(Paragraph(_clean(" ".join(tr(d) for d in defs)), s["note"]))
    for note in getattr(sc, "notes", []) or []:
        story.append(Paragraph(_clean(tr(note)), s["note"]))
    story.append(Spacer(1, 4*mm))


# ══════════════════════════════════════════════════════════
#  TOP INSIGHTS
# ══════════════════════════════════════════════════════════

def _top_insights(story, s, T, insights, CW, domain: str = "general", key_messages: bool = False,
                  groups_differ: bool = False):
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
    if not insights:
        _sec(story, s, T, "Findings",
             "What the data shows, why it matters, and what to check next")
        # Under a key message that a region loses money it said that nothing
        # had met the threshold.
        # `groups_differ`: under "nothing stands out" stood, two pages on, that
        # one branch sells 2.8 times as much as another, "larger than chance".
        story.append(Paragraph(
            ("Beyond the key messages of the executive summary, only the differences between "
             "groups stand out by more than chance. They are listed under Business Intelligence. "
             if key_messages else
             "Only the differences between groups stand out by more than chance. They are listed "
             "under Business Intelligence. ") + "The trends and the links between measures were "
            "tested as well." if groups_differ else
            ("Beyond the key messages of the executive summary, nothing here stands out "
             "by more than chance. " if key_messages else
             "Nothing in this dataset stands out by more than chance. ") +
            "That is a result too: the trends, the differences between groups and the "
            "links between measures were all tested.", s["body"]))
        note = withheld_note(guarded)
        if note:
            story.append(Paragraph(_clean(note), s["note"]))
        return

    grouped = group_insights(bp, list(insights))
    _sec(story, s, T, "{} — Findings".format(bp.label),
         "What the data shows, why it matters, and what to check next")

    num = 0
    for section, items in grouped:
        # The heading travels with its first finding. Left to flow, a
        # section title lands at the foot of a page with its content
        # overleaf, which is the kind of thing a reader registers as
        # sloppy without being able to say why.
        head = [Spacer(1, 2 * mm),
                Paragraph(section.title, s["h3"]),
                Paragraph(section.purpose, s["sm"])]
        first: list = []
        _insight_card(first, s, T, items[0], CW, num=num + 1)
        story.append(_together(head + first))
        num += 1

        for ins in items[1:6]:
            num += 1
            _insight_card(story, s, T, ins, CW, num=num)
        if num >= 10:
            break

    note = withheld_note(guarded)
    if note:
        story.append(Spacer(1, 3 * mm))
        story.append(Paragraph(_clean(note), s["note"]))


# ══════════════════════════════════════════════════════════
#  DATA QUALITY NOTE
# ══════════════════════════════════════════════════════════

def _dq_note(story, s, T, df: pd.DataFrame, profile, CW):
    _sec(story, s, T, "Data Quality & Transparency Note",
         "Must read before interpreting any finding")

    raw_rows  = getattr(profile, "total_rows",     len(df))
    dupes     = getattr(profile, "duplicate_rows", 0)
    miss_pct  = getattr(profile, "missing_pct", None)
    miss_pct  = missing_pct(df) if miss_pct is None else miss_pct
    qual      = getattr(profile, "overall_quality_score", "—")
    grade     = getattr(profile, "data_quality_grade", "")

    if dupes > 0:
        dup_pct = dupes / max(raw_rows, 1) * 100
        # The profile is of the data this report analyses, so duplicates it
        # counts are still in it. This used to say the analysis "uses the
        # deduplicated dataset" whether or not anything had been removed.
        warn_t = Table([[Paragraph(
            "<b>Duplicate rows:</b> " + (
                "1 row ({:.1f}%) repeats another row in every column and is "
                "included in the figures that follow.".format(dup_pct) if dupes == 1 else
                "{:,} rows ({:.1f}%) repeat another row in every column and are "
                "included in the figures that follow.".format(dupes, dup_pct)) +
            " In order-line data a repeat can be genuine (the same item keyed "
            "twice on one order) or an export fault; the source system decides "
            "which. " + ("Removing it (Data Quality, Clean) would change totals by "
                         "its share." if dupes == 1 else
                         "Removing them (Data Quality, Clean) would change totals by "
                         "their share."),
            s["warn"])]],
            colWidths=["100%"])
        warn_t.setStyle(TableStyle([
            ("LEFTPADDING",  (0,0), (-1,-1), 10),
            ("RIGHTPADDING", (0,0), (-1,-1), 10),
            ("TOPPADDING",   (0,0), (-1,-1), 8),
            ("BOTTOMPADDING",(0,0), (-1,-1), 8),
            ("BOX",          (0,0), (-1,-1), 1, _c(T["warning"])),
        ]))
        story.append(warn_t)
        story.append(Spacer(1, 3*mm))

    # KPI strip
    _kpi_row(story, s, T, [
        {"label": "TOTAL ROWS",    "value": "{:,}".format(len(df)),
         "sub": ("As analysed" if dupes or getattr(profile, "alike_rows", 0)
                 else "No repeated rows"),
         "color": T["accent"]},
        {"label": "COLUMNS",       "value": str(df.shape[1]),
         "sub": "{} num · {} cat".format(
             len(df.select_dtypes(include="number").columns),
             len(text_columns(df))),
         "color": T["accent"]},
        {"label": "MISSING DATA",  "value": "{:.1f}%".format(miss_pct),
         "sub": "0% = perfect",
         "color": T["positive"] if miss_pct == 0 else T["warning"]},
        {"label": "QUALITY SCORE", "value": str(qual),
         "sub": "Grade {}".format(grade) if grade else "/ 100",
         "color": T["positive"]},
    ], CW)

    _readiness_block(story, s, T, df, CW)

    # DQ table from profile
    recs = getattr(profile, "recommendations", [])
    if recs:
        story.append(Paragraph("Data Quality Recommendations", s["h3"]))
        for rec in recs[:6]:
            sty = "bl"
            story.append(Paragraph("• " + _clean(str(rec)), s[sty]))


def _readiness_block(story, s, T, df: pd.DataFrame, CW):
    """State whether the data was fit to analyse before showing findings.

    A reader is entitled to know that the revenue column was text and was
    therefore in none of the numbers above it. Putting this on the same
    page as the quality note, rather than in an appendix, is the point:
    it is a precondition for the report, not a footnote to it.
    """
    try:
        from app.engines.readiness import assess_readiness
        rep = assess_readiness(df)
    except Exception:
        logger.warning("readiness assessment failed", exc_info=True)
        return

    story.append(Spacer(1, 3 * mm))
    story.append(Paragraph("Fitness for Analysis", s["h3"]))
    story.append(Paragraph(_clean(rep.summary), s["body"]))

    if rep.blockers:
        rows = [[b.column, b.issue, b.consequence] for b in rep.blockers[:6]]
        _gtable(story, T, ["Column", "Issue", "Effect on the analysis"],
                rows, [CW * x for x in [0.20, 0.25, 0.55]])
        story.append(Paragraph(
            "Findings in this report were produced despite the above. Treat "
            "any figure that depends on an affected column as provisional "
            "until it is resolved.", s["note"]))
    if rep.personal_data_columns:
        story.append(Paragraph(
            "Personal data present: {}. This report and the underlying "
            "extract should be handled and retained accordingly.".format(
                _clean(", ".join(map(str, rep.personal_data_columns[:8])))),
            s["note"]))


def _clean(text: str) -> str:
    """Escape for ReportLab's mini-HTML parser, and set any Hindi, Arabic
    or CJK run in a font that has it."""
    return script_markup(str(text).replace("&", "&amp;")
                         .replace("<", "&lt;").replace(">", "&gt;"))


def _steps(text: str) -> str:
    """Escaped text with "1. …  2. …" steps on lines of their own; written
    inline they ran together into one sentence."""
    out = _clean(str(text).strip())
    return _re.sub(r"\s{2,}(?=\d+\.\s)", "<br/>", out)


# ══════════════════════════════════════════════════════════
#  DATA PREPARATION  (what was changed, and the SQL for it)
# ══════════════════════════════════════════════════════════

def _data_prep_section(story, s, T, cleaning_summary, CW, table="source_table"):
    """Every transformation applied before analysis, with its SQL.

    A reader who cannot see what was changed between the file they sent
    and the numbers they are reading has to take the whole report on
    trust. Listing each step — and the statement that reproduces it in
    their own warehouse — is what makes the rest checkable.
    """
    if not cleaning_summary:
        return
    actions = cleaning_summary.get("actions")
    if not actions:
        # Older cached summaries carry only the display groups. Flattening
        # them loses execution order, so the SQL block is suppressed rather
        # than printed in an order that would not reproduce the table.
        groups = cleaning_summary.get("groups") or {}
        actions = [a for g in groups.values() for a in g]
        ordered = False
    else:
        ordered = True
    if not actions:
        return

    _sec(story, s, T, "Data Preparation",
         "Every change made to the source data before any figure was computed")

    story.append(Paragraph(
        "The source file contained {:,} rows across {} columns. After the "
        "steps below, {:,} rows and {} columns were carried into the "
        "analysis. Nothing else was altered.".format(
            cleaning_summary.get("original_rows", 0),
            cleaning_summary.get("original_cols", 0),
            cleaning_summary.get("cleaned_rows", 0),
            cleaning_summary.get("cleaned_cols", 0)),
        s["body"]))
    story.append(Spacer(1, 2*mm))

    rows = []
    for a in actions[:18]:
        rows.append([
            getattr(a, "column", ""),
            getattr(a, "issue", ""),
            getattr(a, "action", ""),
            "{:,}".format(getattr(a, "rows_affected", 0) or 0),
        ])
    _gtable(story, T, ["Column", "Observed", "Treatment", "Rows"],
            rows, [CW*x for x in [0.18, 0.30, 0.42, 0.10]])
    if len(actions) > 18:
        story.append(Paragraph(
            "{} further steps of the same kinds are listed in the "
            "accompanying SQL script.".format(len(actions) - 18), s["note"]))

    # ── The same steps as SQL ──────────────────────────────
    sql_actions = [a for a in actions if getattr(a, "sql", "")] if ordered else []
    if not sql_actions:
        return
    story.append(Spacer(1, 3*mm))
    story.append(Paragraph("Equivalent SQL", s["h3"]))
    story.append(Paragraph(
        "The analysis itself was performed in pandas. These statements "
        "express the same treatment against <b>{}</b> so your data team can "
        "verify each step, or apply it upstream and stop the issue "
        "recurring. Order matters: deduplicating after imputing does not "
        "give the same table. None of it has been executed.".format(_clean(table)),
        s["body"]))
    story.append(Spacer(1, 1.5*mm))

    mono = ParagraphStyle(
        "sqlmono", fontName="Courier", fontSize=7.2, leading=9.6,
        textColor=_c(T["text"]), leftIndent=4, spaceAfter=0)
    lines = []
    for a in sql_actions[:14]:
        stmt = a.sql.replace("{table}", '"{}"'.format(table))
        for raw in stmt.splitlines():
            lines.extend(_wrap_sql_line(raw))
        lines.append("")
    block = [[Paragraph(_sql_escape(ln) or "&nbsp;", mono)] for ln in lines[:70]]
    tbl = Table(block, colWidths=[CW])
    tbl.setStyle(TableStyle([
        ("BACKGROUND",   (0,0), (-1,-1), _c(T["bg_light"])),
        ("BOX",          (0,0), (-1,-1), 0.5, _c(T["border"])),
        ("LEFTPADDING",  (0,0), (-1,-1), 6),
        ("RIGHTPADDING", (0,0), (-1,-1), 6),
        ("TOPPADDING",   (0,0), (-1,-1), 0),
        ("BOTTOMPADDING",(0,0), (-1,-1), 0),
    ]))
    story.append(tbl)
    if len(lines) > 70:
        story.append(Paragraph(
            "Truncated for length — the full script is available from the "
            "Data Quality screen.", s["note"]))


_SQL_COLS = 96   # fits Courier 7.2pt across the content frame


def _wrap_sql_line(line: str) -> list:
    """Break one SQL line to the page width, at a space where possible.

    A `GROUP BY` over thirty columns is a single line in the script. Left
    to itself the Paragraph cannot break it (every space is
    non-breaking), so it runs off the page and the reader loses the tail
    of the statement without any sign that it happened. Continuations are
    indented so the break is visibly a wrap, not a new statement.
    """
    line = line.rstrip()
    if len(line) <= _SQL_COLS:
        return [line]
    indent = len(line) - len(line.lstrip())
    out, rest = [], line
    while len(rest) > _SQL_COLS:
        cut = rest.rfind(" ", indent + 1, _SQL_COLS)
        if cut <= indent:
            cut = _SQL_COLS
        out.append(rest[:cut].rstrip())
        rest = " " * (indent + 4) + rest[cut:].lstrip()
    out.append(rest)
    return out


def _sql_escape(text: str) -> str:
    """Escape SQL for ReportLab's mini-HTML parser.

    `WHERE "x" < 108 OR "x" > 877` is a legal comparison and an illegal
    tag; unescaped, ReportLab swallows the rest of the line. Spaces become
    non-breaking so indentation survives — the wrapping is done by
    `_wrap_sql_line` beforehand, where the break points can be chosen.
    """
    return (str(text).replace("&", "&amp;")
            .replace("<", "&lt;").replace(">", "&gt;")
            .replace(" ", "&nbsp;") if text else "")


# ══════════════════════════════════════════════════════════
#  INDUSTRY BENCHMARKS (HR domain)
# ══════════════════════════════════════════════════════════

# "Published hr ranges" reads as machine output. Acronym domains keep
# their capitalisation; the rest are title-cased.
_DOMAIN_LABELS = {
    "hr": "HR", "saas": "SaaS", "ecommerce": "e-commerce",
    "finance": "finance", "sales": "sales", "marketing": "marketing",
    "operations": "operations", "healthcare": "healthcare",
}


def _has_reference_ranges(domain, df) -> bool:
    """Whether this dataset has any metric with a published range.

    Checked before the section is added to the contents page, so the
    contents never promises a section the report does not contain.
    """
    from app.engines.industry_benchmarks import (DOMAIN_BENCHMARKS,
                                                 lookup_benchmark)
    if df is None or str(domain or "").lower() not in DOMAIN_BENCHMARKS:
        return False
    return any(lookup_benchmark(str(domain).lower(), str(c), published_only=True,
                                series=df[c]) is not None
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
        bm = lookup_benchmark(domain, str(c), published_only=True, series=df[c])
        if bm is None:
            continue
        value = _num_mean(df[c])
        if value is None:
            continue
        # A rate stored as 0-1 is the same measure as one stored as 0-100.
        shown = value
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
        rows.append([str(c), value_str, range_str, position, bm.source])

    if not rows:
        return

    _sec(story, s, T, "Performance Against Published Ranges",
         "Published {} ranges, against the figures in this dataset".format(
             _DOMAIN_LABELS.get(domain, domain.title())))
    story.append(Paragraph(
        "These are general, publicly-cited ranges, not a licensed benchmark "
        "set, and they move with sector, company size and region. They "
        "answer one question — is this figure in a plausible place — and "
        "nothing more. Where a figure sits outside a range, that is a "
        "prompt to look, not a finding in itself; the comparisons against "
        "this organisation's own distribution elsewhere in this report are "
        "the stronger evidence.", s["body"]))
    story.append(Spacer(1, 3 * mm))

    _gtable(story, T,
            ["Metric", "This dataset", "Published range", "Position", "Source"],
            rows,
            [CW * x for x in [0.22, 0.14, 0.17, 0.15, 0.32]])
    story.append(Paragraph(
        "Sources are named per row so each can be checked. No range here is "
        "attributed to a report this analysis has not drawn it from.",
        s["note"]))


# ══════════════════════════════════════════════════════════
#  ATTRITION PAGE
# ══════════════════════════════════════════════════════════

def _attrition_page(story, s, T, attrition, CW):
    if attrition is None: return
    _sec(story, s, T, "Attrition", "Who left, from where, and what it costs")

    dept = getattr(attrition, "dept_attrition", {}) or {}
    dept_p = getattr(attrition, "dept_p", None)
    dept_differs = dept_p is not None and dept_p < HEADLINE_P
    # A "highest department" is only worth a headline figure when the
    # departments really differ; otherwise it is whichever one chance put on top.
    top_dept = max(dept.items(), key=lambda kv: kv[1]) if dept and dept_differs else None
    # SHRM's 2022 all-industry average, the comparison the attrition findings
    # use; a "10–15% planning band" was printed here that no current SHRM
    # figure supports.
    from app.engines.domains.hr import SHRM_TOTAL, SHRM_VOLUNTARY
    kpis = [
        {"label": "ATTRITION RATE", "value": "{:.1f}%".format(attrition.rate),
         "sub": "{:,} of {:,} left".format(attrition.n_left, attrition.n_total),
         "color": T["negative"] if attrition.rate > SHRM_TOTAL else T["primary"]},
        {"label": "SHRM 2022 AVERAGE", "value": "{:.0f}%".format(SHRM_TOTAL),
         "sub": "US, all industries; {:.0f}% voluntary".format(SHRM_VOLUNTARY)},
    ]
    if getattr(attrition, "satisfaction_col", None):
        # Shown only when there is a satisfaction column: without one the
        # count is 0 by construction, and printed as a figure it read as
        # "nobody is dissatisfied".
        kpis.append({"label": "LOW SATISFACTION",
                     "value": "{:,}".format(attrition.n_low_satisfaction),
                     "sub": "{:.0f}% of those remaining".format(attrition.low_satisfaction_pct)})
    if top_dept:
        kpis.append({"label": "HIGHEST DEPARTMENT", "value": "{:.1f}%".format(top_dept[1]),
                     "sub": str(top_dept[0])[:24]})
    _kpi_row(story, s, T, kpis, CW)

    _narrative_box(story, s, T,
                   getattr(attrition, "interpretation", ""))
    _narrative_box(story, s, T,
                   getattr(attrition, "cost_estimate", ""))

    # Drivers
    drivers = getattr(attrition, "top_drivers", [])
    if drivers:
        story.append(Paragraph("Attrition Drivers", s["h3"]))
        rows = [[d["factor"], d["detail"][:1].upper() + d["detail"][1:],
                 p_eq(d["q_value"]).lstrip("=")] for d in drivers[:6]]
        _gtable(story, T, ["Factor", "Finding", "Adjusted p"],
                rows, [CW*x for x in [0.26, 0.57, 0.17]])
        story.append(Paragraph(
            ("Strongest first, with p adjusted for the number of factors tested. " if all(
                d["q_value"] < HEADLINE_P for d in drivers[:6]) else
             "Strongest first, with p adjusted for the number of factors tested; where it is "
             "0.01 or more, the difference could still be chance. ") +
            "A factor that goes with leaving is where to look, not proof of its cause.",
            s["note"]))

    # Dept breakdown
    dept_atr = getattr(attrition, "dept_attrition", {})
    if dept_atr:
        story.append(Paragraph("Attrition by Department", s["h3"]))
        sorted_d = sorted(dept_atr.items(), key=lambda x: x[1], reverse=True)
        # Each department against this organisation's own rate: the
        # comparison the chi-square test below is about.
        overall = float(attrition.rate)
        rows = [[str(dept), "{:.1f}%".format(rate),
                 "{:+.1f} pts".format(rate - overall) if abs(rate - overall) >= 0.05
                 else "at the company rate"]
                for dept, rate in sorted_d]
        _gtable(story, T, ["Department", "Rate",
                           "Against the company rate ({:.1f}%)".format(overall)],
                rows, [CW*0.50, CW*0.20, CW*0.30])
        if dept_p is not None:
            story.append(Paragraph(
                "Departments differ in attrition by more than chance (chi-square "
                "p{}).".format(p_eq(dept_p)) if dept_differs else
                "The differences between departments could still be chance (chi-square "
                "p{}); the ranking should not be relied on.".format(p_eq(dept_p))
                if dept_p < 0.05 else
                "The differences between departments are within what chance alone "
                "produces (chi-square p={:.2f}); the ranking should not be relied "
                "on.".format(dept_p), s["note"]))


# ══════════════════════════════════════════════════════════
#  DATASET OVERVIEW
# ══════════════════════════════════════════════════════════

def _dataset_overview(story, s, T, df, profile, CW, figures: bool = True):
    _sec(story, s, T, "The Data", "What the dataset contains")

    # Identifiers get their own row and stay out of the statistics: the mean
    # of employee_id is not a figure anyone should read.
    # So does a year written as a number, whose average is no figure either.
    from app.engines.domains.base import is_calendar_number, is_id_column
    id_cols  = [c for c in df.columns if is_id_column(c, df[c])]
    calendar = [c for c in df.columns if is_calendar_number(c, df[c])]
    num_cols = [c for c in df.select_dtypes(include="number").columns
                if c not in id_cols and c not in calendar]
    cat_cols = [c for c in text_columns(df) if c not in id_cols]
    dt_cols  = df.select_dtypes(include="datetime").columns.tolist() + calendar

    rows = [[kind, len(cols), ", ".join(map(str, cols[:8]))]
            for kind, cols in (("Measures", num_cols), ("Categories", cat_cols),
                               ("Dates", dt_cols), ("Identifiers", id_cols)) if cols]
    _gtable(story, T, ["Kind", "Columns", "Names"], rows,
            [CW*0.20, CW*0.12, CW*0.68])

    if num_cols and figures:
        # One row per measure, figures formatted as a reader writes them;
        # the old table printed 59333.386 and cut headers to 10 letters.
        from app.engines.chart_exporter import fmt
        story.append(Paragraph("Descriptive statistics", s["h3"]))
        rows = []
        for c in num_cols[:10]:
            v = pd.to_numeric(df[c], errors="coerce").dropna()
            if v.empty:
                continue
            q = v.quantile([0.25, 0.5, 0.75])
            rows.append([str(c), fmt(len(v)), fmt(v.mean()), fmt(q[0.5]),
                         fmt(v.min()), fmt(q[0.25]), fmt(q[0.75]), fmt(v.max())])
        _gtable(story, T, ["Measure", "Count", "Mean", "Median", "Min", "25th pct",
                           "75th pct", "Max"], rows,
                [CW * x for x in (0.24, 0.10, 0.11, 0.11, 0.11, 0.11, 0.11, 0.11)])
        # A scale or a set of levels is left out: a discount column's
        # median is 0, which describes no typical record at all.
        from app.engines.domains.totals import held_totals
        from app.engines.outliers import HEAVY_SKEW, is_discrete
        skewed = [str(c) for c in num_cols[:10]
                  if not held_totals(df) and not is_discrete(df[c])
                  and abs(float(pd.to_numeric(df[c], errors="coerce").skew() or 0)) > HEAVY_SKEW]
        if skewed:
            story.append(Paragraph(
                "{} {} skewed, so the median describes a typical record better "
                "than the mean.".format(", ".join(_clean(c) for c in skewed),
                                        "is" if len(skewed) == 1 else "are"),
                s["note"]))


# ══════════════════════════════════════════════════════════
#  STATISTICAL ANALYSIS
# ══════════════════════════════════════════════════════════

def _stats_section(story, s, T, stats_report, CW):
    if stats_report is None: return
    _sec(story, s, T, "Statistical Analysis",
         "How each measure is distributed, and which move together")

    col_stats = getattr(stats_report, "column_stats", {})
    rows = []
    for col, cs in list(col_stats.items())[:10]:
        if getattr(cs, "mean", None) is None:
            continue
        rows.append([str(col),
                     "Normal" if getattr(cs, "is_normal", False) else "Not normal",
                     (getattr(cs, "skew_label", "") or "—").capitalize(),
                     str(getattr(cs, "outlier_count_iqr", 0))])
    if rows:
        _gtable(story, T, ["Measure", "Distribution", "Shape", "Unusual values"],
                rows, [CW * x for x in (0.30, 0.20, 0.32, 0.18)])
        story.append(Paragraph(
            "Unusual values lie outside Tukey's fences adjusted for skew (Appendix A); "
            "a value many records share, such as a discount level, is not counted.",
            s["note"]))

    # Correlations: the rank coefficient, as the exhibit plots it, with
    # its p adjusted for the number of pairs tested.
    from app.engines.story_engine import is_obvious_pair
    sig = [c for c in getattr(stats_report, "correlations", [])
           if c.is_significant and abs(c.r) >= 0.15 and not is_obvious_pair(c.col_a, c.col_b)]
    if sig:
        story.append(Spacer(1, 2*mm))
        story.append(Paragraph("Measures that move together", s["h3"]))

        def _strength(r):
            r = abs(r)
            return "Strong" if r >= 0.7 else "Moderate" if r >= 0.4 else "Weak"
        rows = [[str(c.col_a), str(c.col_b), "{:.2f}".format(c.r),
                 p_eq(c.p_value).lstrip("="), _strength(c.r)]
                for c in sig[:6]]
        _gtable(story, T,
                ["Measure", "With", "Rank r", "Adjusted p", "Strength"],
                rows, [CW*x for x in [0.28, 0.28, 0.13, 0.15, 0.16]])
        step = getattr(sig[0], "step", "")
        story.append(Paragraph(
            ("Spearman rank correlation of the changes from one {} to the next, with p "
             "adjusted for the number of pairs tested. ".format(step) if step else
             "Spearman rank correlation, the measure the exhibits use, with p adjusted "
             "for the number of pairs tested. ") +
            "Two measures that move together are associated; that does not show that one "
            "drives the other.", s["note"]))


# ══════════════════════════════════════════════════════════
#  BUSINESS INTELLIGENCE
# ══════════════════════════════════════════════════════════

def _bi_section(story, s, T, bi_report, CW):
    if bi_report is None: return
    _sec(story, s, T, "Business Intelligence",
         "Spread, segments and what separates the best from the rest")

    # The first insight leads the section, unless it is one of the
    # comparisons listed in full below.
    ki = list(getattr(bi_report, "key_insights", []) or [])
    kinds = list(getattr(bi_report, "key_insight_kinds", []) or [])
    kinds += [""] * (len(ki) - len(kinds))
    brief = getattr(bi_report, "executive_brief", "") if kinds[:1] != ["cohort"] else ""
    if brief:
        _narrative_box(story, s, T, brief)

    # Benchmarks
    bms = getattr(bi_report, "benchmarks", [])
    if bms:
        from app.engines.chart_exporter import fmt
        story.append(Paragraph("How spread out each measure is", s["h3"]))
        rows = [[str(bm.column), fmt(bm.mean), fmt(bm.median),
                 fmt(bm.top_10_pct), fmt(bm.bottom_10_pct),
                 bm.benchmark_label.split("—")[0].strip()[:24]]
                for bm in bms[:6]]
        _gtable(story, T,
                ["Metric","Mean","Median","Top 10%","Bottom 10%","Variation"],
                rows, [CW*x for x in [0.22,0.12,0.12,0.12,0.13,0.29]])

    # Cohorts
    sig_c = [c for c in getattr(bi_report, "cohorts", []) if c.matters]
    if sig_c:
        story.append(Paragraph("Segments that differ", s["h3"]))
        for c in sig_c[:3]:
            story.append(Paragraph("• " + _clean(c.interpretation), s["bl"]))

    # Key insights not already on the page: the first is the brief above,
    # and the cohort ones restate "Segments that differ" in other words.
    shown = {" ".join(str(brief).split())} if brief else set()
    rest = [ins for ins, kind in zip(ki, kinds)
            if " ".join(str(ins).split()) not in shown
            and not (kind == "cohort" and sig_c)]
    if rest:
        story.append(Spacer(1, 2*mm))
        story.append(Paragraph("Observations", s["h3"]))
        for ins in rest[:5]:
            story.append(Paragraph("• " + _clean(str(ins)), s["bl"]))


def _ml_section(story, s, T, ml_report, CW):
    """The model the user last trained on this dataset.

    The Reports page has always offered "ML results (if trained)"; the
    report was passed in and never written, so the box did nothing.
    """
    best = getattr(ml_report, "best_model", None)
    if best is None:
        return
    target = ml_report.target_col
    _sec(story, s, T, "Predictive Model",
         "What the best model trained on '{}' can and cannot tell you".format(target))

    if ml_report.task == "regression" and best.rmse is not None:
        score = tr("R² {score} on held-out rows · typical error ±{error}",
                   score="{:.2f}".format(best.test_score), error="{:,.2f}".format(best.rmse))
    elif ml_report.task == "regression":
        score = tr("R² {score} on held-out rows", score="{:.2f}".format(best.test_score))
    else:
        score = tr("{score}% accuracy on held-out rows",
                   score="{:.1f}".format(best.test_score * 100))
    _narrative_box(story, s, T, tr(
        "{model:t} predicting '{target}' from {n} column, {rows} rows: {score}."
        if ml_report.n_features == 1 else
        "{model:t} predicting '{target}' from {n} columns, {rows} rows: {score}.",
        model=best.name, target=target, n=ml_report.n_features,
        rows="{:,}".format(ml_report.n_rows_used), score=score))

    note = getattr(ml_report, "no_signal", "")
    # A model with no signal has nothing else worth reporting; its verdict
    # is printed once, below.
    for line in ([] if note else ml_report.insights[:4]):
        story.append(Paragraph("• " + _clean(str(line)), s["bl"]))

    imps = ml_report.feature_importance[:6]
    if imps and not note:
        story.append(Spacer(1, 2*mm))
        story.append(Paragraph("What the model relies on", s["h3"]))
        _gtable(story, T, ["Column", "Share of the model", "Direction"],
                [[str(f.feature), "{:.0f}%".format(f.importance * 100), f.direction]
                 for f in imps],
                [CW * x for x in (0.50, 0.25, 0.25)])
        story.append(Paragraph(
            "Reliance is an association the model found, not proof that "
            "changing a column would change '{}'.".format(_clean(target)), s["bl"]))
    elif note:
        # No ranking: it would only order noise.
        story.append(Spacer(1, 2*mm))
        _narrative_box(story, s, T, note)

    # The task description ("Continuous numeric target (497 unique values)")
    # is an internal detail, not a caveat for the reader.
    reason = getattr(ml_report, "task_reason", None)
    for w in [w for w in ml_report.warnings if w and w != reason][:3]:
        story.append(Paragraph("<b>Note:</b> " + _clean(str(w)), s["bl"]))


# ══════════════════════════════════════════════════════════
#  CHART PAGE
# ══════════════════════════════════════════════════════════

def _split_caption(caption: str):
    """(first sentence, rest) of a caption; the first sentence states the
    exhibit's finding and becomes its title."""
    # chr(0x964) is the Devanagari full stop that ends a Hindi sentence.
    # Nor does it end at "Pvt." in a customer's name: the title was "Revenue
    # by customer: highest in ABC Pvt."
    m = _re.match(r"(.+?[.!?" + chr(0x964) + r"])(\s+|$)(.*)", without_stops(caption or ""), _re.S)
    if not m:
        return caption or "", ""
    return with_stops(m.group(1).strip()), with_stops(m.group(3).strip())


def _charts_section(story, s, T, chart_data, CW, source: str = ""):
    """Numbered exhibits: each titled by what it shows, at its true
    proportions, with the rest of its computed caption and its source.
    A descriptive title ("Total profit by region") left the reader to find
    the point; the caption's first sentence states it."""
    if not chart_data:
        return
    _sec(story, s, T, "Exhibits", "Each title states what the exhibit shows; the figures "
                                  "are computed from the data plotted")
    n = 0
    for title, img_bytes, caption in chart_data:
        if not img_bytes:
            continue
        try:
            from PIL import Image as _PIL
            w, h = _PIL.open(io.BytesIO(img_bytes)).size
            width = CW
            height = CW * h / w
            if height > 100 * mm:            # keep tall charts on the page
                height = 100 * mm
                width = height * w / h
            img = Image(io.BytesIO(img_bytes), width=width, height=height)
            img.hAlign = "LEFT"
        except Exception:
            logger.warning("chart image could not be placed", exc_info=True)
            continue
        n += 1
        # Split in English, then translate each part: splitting the
        # translated caption left halves no catalog entry matches.
        # Captions are written in the report's language when the charts are
        # drawn; only an English remainder is translated here.
        from app.i18n import is_done, mark_done
        headline, rest = _split_caption(caption) if caption else (title, "")
        if caption and is_done(caption):
            mark_done(headline, rest)
        headline, rest = [x if (not x or is_done(x)) else tr(x) for x in (headline, rest)]
        block = [
            Paragraph(_clean(tr("Exhibit {n}", n=n)), s["exhibit_no"]),
            Paragraph(_clean(headline), s["h3"]),
            Paragraph(_clean(tr(title)), s["note"]),
            img,
        ]
        if rest:
            block.append(Paragraph(_clean(rest), s["caption"]))
        if source:
            block.append(Paragraph(_clean(source), s["source"]))
        block.append(Spacer(1, 5 * mm))
        story.append(_Exhibit(block))


# ══════════════════════════════════════════════════════════
#  RECOMMENDATIONS
# ══════════════════════════════════════════════════════════

# Topics a key message and a finding can both be about; the key message's
# step already covers the topic.
_STEP_TOPICS = ("discount", "return", "margin")


def _first_step(action: str) -> str:
    """The first of "1. Export …  2. Contact …", or the whole action."""
    steps = numbered_steps(str(action or ""))
    return steps[0] if steps else ""


def _share_priority(share: float) -> str:
    return "High" if share >= 0.20 else "Medium" if share >= 0.05 else "Low"


def _recommendations(story, s, T, actions, CW, scorecard=None, insights=None):
    """One table: what to do, the finding it rests on, and its priority.

    Priority is set by the share of revenue a finding concerns (High at
    20% or more, Medium at 5%); a step from a finding without a revenue
    figure keeps that finding's rating, and one with no finding behind it
    is marked "Assess" rather than given a rank it has not earned."""
    from app.engines.insight_guard import guard_insights
    from app.engines.scorecard import priority
    _sec(story, s, T, "Recommendations")
    rows = []
    msgs = list(getattr(scorecard, "messages", []) or [])
    total = getattr(scorecard, "total_revenue", 0.0)
    for m in msgs:
        rows.append((tr(m.action), tr(m.title), priority(m, total)))
    seen = {r[0] for r in rows}
    # The first step of each finding rated Medium or above. A HIGH finding
    # (107 lapsed customers, 15% of revenue) had its steps on page 4 and no
    # row here, so a reader working from this table never saw it.
    taken = {t for m in msgs for t in _STEP_TOPICS if t in m.title.lower()}
    for ins in guard_insights(list(insights or [])).kept:
        sev = str(getattr(ins, "severity", "")).lower()
        if sev not in ("critical", "high", "warning", "medium"):
            continue
        title = str(getattr(ins, "title", ""))
        if any(t in title.lower() for t in taken):
            continue
        step = _first_step(getattr(ins, "action", ""))
        if not step or step in seen:
            continue
        share = getattr(ins, "revenue_share", None)
        pri = (_share_priority(share) if share is not None
               else "High" if sev in ("critical", "high") else "Medium")
        rows.append((step, title, pri))
        seen.add(step)
    for a in actions[:9]:
        text = str(a)
        for tag in ("[CRITICAL] ", "[SHORT TERM] ", "[LONG TERM] "):
            text = text.replace(tag, "")
        text = text.strip()
        if text and text not in seen:
            rows.append((text, "", "Assess"))
            seen.add(text)
    if not rows:
        _narrative_box(story, s, T,
                       "The data did not point to a specific action beyond the findings "
                       "above. Columns such as targets, owners or categories allow more "
                       "specific recommendations.")
        return
    order = {"High": 0, "Medium": 1, "Low": 2, "Assess": 3}
    rows.sort(key=lambda r: order[r[2]])
    colour = {"High": T["negative"], "Medium": T["warning"], "Low": T["info"],
              "Assess": T["text_muted"]}
    table = [["#", "Recommendation", "Basis", "Priority"]]
    for i, (act, basis, pri) in enumerate(rows[:9], 1):
        table.append([str(i), act, basis or tr("Finding in this report"),
                      _coloured(tr(pri), colour[pri], bold=True)])
    _gtable(story, T, table[0], table[1:], [CW*0.06, CW*0.46, CW*0.34, CW*0.14])
    story.append(Spacer(1, 2*mm))
    story.append(Paragraph(
        "Priority reflects the share of revenue each finding concerns (for a change "
        "between periods, the share of the earlier period's revenue): High at 20% or "
        "more, Medium at 5% or more; a step from a finding with no revenue figure keeps "
        "that finding's rating. Each step follows from this dataset alone; check "
        "it against what the data cannot show before acting on it.", s["note"]))


# ══════════════════════════════════════════════════════════
#  APPENDIX
# ══════════════════════════════════════════════════════════

def _prepared_by(config: dict) -> str:
    """Who prepared the report, for the basis of preparation ("" for no one).

    A review deliverable is signed by the person or firm accountable for
    it. What produced the document is not the reader's concern and is
    named nowhere — the analyst's or consultancy's name is what belongs
    here, and it is the client's or freelancer's to set.
    """
    return " ".join(str(config.get("prepared_by") or "").split())


def _appendix(story, s, T, config, CW, domain: str = "general", df=None,
              attrition=None):
    _sec(story, s, T, "Appendix: Method and Sources")

    # This section is what a reviewing analyst reads to decide whether to
    # trust the rest. It states the tests actually applied and why each was
    # chosen — it does not describe the tooling that rendered the document,
    # which tells the reader nothing about validity.
    story.append(Paragraph("A. Analytical Method", s["h3"]))
    story.append(Paragraph(
        "Every figure in this report is computed directly from the supplied "
        "dataset. No values are estimated, imputed into the findings, or "
        "carried over from other engagements.",
        s["body"]))
    story.append(Paragraph(
        "<b>Distributional testing.</b> Normality is assessed with Shapiro-Wilk "
        "(n≤5,000) and D'Agostino-Pearson, rather than assumed. The outcome "
        "determines which downstream test is used, so a non-normal column is "
        "never summarised with a statistic that presumes normality.",
        s["body"]))
    story.append(Paragraph(
        # What the tables and exhibits print: Spearman, always. This said
        # Pearson was used for normal data, which no table did.
        "<b>Association.</b> Correlation is measured with Spearman's rank "
        "coefficient throughout: it assumes no particular distribution and "
        "is not driven by a few extreme values. Each coefficient is reported "
        "with its p-value adjusted for the number of pairs tested. "
        "Pairs that are mechanically related (a rate against its own "
        "numerator, a duplicated column) are excluded rather than presented "
        "as findings.",
        s["body"]))
    story.append(Paragraph(
        "<b>Group differences.</b> Findings compare groups with rank-based "
        "tests, which assume no particular distribution: Mann-Whitney U for "
        "two groups and Kruskal-Wallis for three or more. "
        "Where several comparisons are made, their "
        "p-values are adjusted for the number made. Categorical association "
        "uses Chi-square with an expected-frequency check.",
        s["body"]))
    story.append(Paragraph(
        "<b>Outliers.</b> Flagged outside Tukey's 1.5×IQR fences, with the fence "
        "on the long-tail side widened for skew using the medcouple (Hubert "
        "&amp; Vandervieren, 2008), so the long tail of an amount is not "
        "mistaken for errors. A value that many records share, such as a "
        "discount level, is never flagged. Outliers are reported, never silently "
        "removed — an extreme value is frequently the finding rather than an error.",
        s["body"]))
    story.append(Paragraph(
        "<b>Missing and duplicate records.</b> Completeness is measured per "
        "column and reported before any analysis. Records are not dropped "
        "to improve a result; where a test required complete cases, the "
        "excluded count is stated alongside it.",
        s["body"]))
    story.append(Paragraph(
        "<b>Judgement applied.</b> Where more than one treatment was "
        "defensible, the more conservative was taken: findings that did not "
        "survive correction for multiple testing were dropped rather than "
        "reported with a caveat, effect sizes below the level that would "
        "change a decision were left out, and no figure was carried into a "
        "conclusion that the underlying column could not support. Candidate "
        "findings withheld on that basis are counted in the findings "
        "section rather than removed silently.",
        s["body"]))
    story.append(Paragraph(
        "<b>Limitations.</b> Findings describe association within this "
        "dataset and the period it covers. They do not establish causation, "
        "and do not extrapolate beyond the observed range of each variable. "
        "Segment-level results with small denominators are marked as "
        "directional. Where a question could not be answered from the data "
        "supplied, this report says so rather than answering it from "
        "general expectation.",
        s["body"]))

    story.append(Paragraph("B. Quality Score Formula", s["h3"]))
    _gtable(story, T,
            ["Component", "Weight", "Description"],
            [["Completeness",  "60%", "% of non-missing cells"],
             ["Deduplication", "30%", "% of unique rows"],
             ["Column Health", "10%", "Avg per-column quality score"]],
            [CW*0.25, CW*0.15, CW*0.60])

    # Reference ranges are listed per detected domain. This list was
    # previously hardcoded to HR sources, so a finance or e-commerce report
    # cited SHRM attrition benchmarks and Gallup engagement data — an
    # immediate credibility failure for any reader who checks.
    # Sources come from the domain blueprint so a finance report cites
    # finance conventions and an HR report cites HR bodies — the previous
    # single list put SHRM and Gallup in the footer of every report
    # regardless of what it was about.
    # A source is listed only when the report quotes a figure from it, under
    # the publication the figure comes from. Every HR report used to list
    # SHRM, Gallup and Mercer, and every e-commerce report Baymard, whether
    # or not any of their figures appeared.
    _bp = blueprint_for(domain)
    cited = _cited_sources(domain, df, attrition)
    story.append(Paragraph("C. Reference Ranges & Sources", s["h3"]))
    if cited:
        story.append(Paragraph(
            "Figures this report takes from outside the dataset:", s["body"]))
        for src in cited:
            story.append(Paragraph("• " + _clean(src), s["bl"]))
    conventions = [r for r in _bp.references
                   if not r.startswith("All comparisons in this report are internal")]
    if conventions:
        story.append(Paragraph("Conventions applied:", s["body"]))
        for src in conventions:
            story.append(Paragraph("• " + src, s["bl"]))
    story.append(Paragraph(
        "Every other comparison in this report is internal: each figure is measured "
        "against this dataset's own records and periods." if cited else
        "No figure in this report comes from outside the dataset: every comparison "
        "is internal, each figure measured against this dataset's own records and "
        "periods.", s["body"]))
    if cited and _bp.reference_note:
        story.append(Paragraph(_bp.reference_note, s["note"]))


def _cited_sources(domain, df, attrition) -> list:
    """One line for each outside publication the report quotes a figure
    from, saying what the figure was used for: the attrition page's
    comparisons and the published ranges shown against this dataset's
    columns. A source quoted twice is listed once, for its first use."""
    lines, seen = [], set()
    if attrition is not None:
        from app.engines.domains.hr import SHRM_TOTAL, SHRM_VOLUNTARY
        seen.add("SHRM Benchmarking: Human Capital Report, 2022")
        lines.append(
            "SHRM Benchmarking: Human Capital Report, 2022 — average annual turnover "
            "across US industries ({:.0f}% in all, {:.0f}% voluntary), against which "
            "the attrition rate is compared.".format(SHRM_TOTAL, SHRM_VOLUNTARY))
        if "Gallup" in (getattr(attrition, "cost_estimate", "") or ""):
            # Cited by address: the article's title ("...Costs U.S.
            # Businesses...") would be split at "U.S." as two sentences.
            lines.append(
                "Gallup, on the cost of replacing an employee (one-half to two times "
                "annual salary), used for the cost of attrition: {}.".format(_GALLUP_TURNOVER))
    if df is not None and _has_reference_ranges(domain, df):
        from app.engines.industry_benchmarks import lookup_benchmark
        for c in df.columns:
            bm = lookup_benchmark(str(domain).lower(), str(c), published_only=True,
                                  series=df[c])
            if bm is not None and bm.source not in seen:
                seen.add(bm.source)
                lines.append("{} — the published range shown for '{}'.".format(bm.source, c))
    return lines


_GALLUP_TURNOVER = ("https://www.gallup.com/workplace/247391/"
                    "fixable-problem-costs-businesses-trillion.aspx")



# ══════════════════════════════════════════════════════════
#  MAIN PUBLIC FUNCTION  (identical signature to original)
# ══════════════════════════════════════════════════════════

def _source_line(df: pd.DataFrame, config: dict) -> str:
    """Where an exhibit's figures come from: the file, its size and period,
    as one translated sentence."""
    name = (config.get("source_file") or "").strip() or tr("the supplied dataset")
    n = "{:,}".format(len(df))
    col = event_date(df, at_least=1)
    if col is not None:
        lo, hi = df[col].min(), df[col].max()
        if pd.notna(lo) and pd.notna(hi):
            return tr("Source: {file}; {n} records, {start} to {end}", file=name, n=n,
                      start=lo.strftime("%b %Y"), end=hi.strftime("%b %Y"))
    from app.engines.domains.totals import held_totals
    if held_totals(df):
        return tr("Source: {file}; {n} rows", file=name, n=n)
    return tr("Source: {file}; {n} records", file=name, n=n)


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
    scorecard=None,
) -> bytes:
    """
    Build complete senior-analyst PDF report.
    Identical public API to original pdf_builder.py — drop-in replacement.
    """
    from pypdf import PdfWriter, PdfReader

    findings        = findings       or []
    risks           = risks          or []
    opportunities   = opportunities  or []
    recommendations = recommendations or []
    chart_data      = chart_data     or []
    top_insights    = top_insights   or []

    # ── Theme selection ───────────────────────────────────
    from app.engines import report_theme
    theme_name = report_theme.resolve(config.get("theme_name", ""), domain)
    T = report_theme.get(theme_name, domain)
    config = dict(config)
    config["domain"]     = domain
    config["theme_name"] = theme_name

    report_title = tr(config.get("title", "Data Analysis Report"))
    client_name  = tr(config.get("client_name", "Client"))
    report_date  = date_text(datetime.now())

    # ── Facts about the data for the cover ────────────────
    complete = 100 - missing_pct(df)
    from app.engines.domains.totals import held_totals, statement_lines
    held = held_totals(df)
    # The mean of revenue, rent and profit describes nothing.
    lines = statement_lines(df) is not None
    kpis_cover = [
        {"label": "Rows" if held else "Records", "value": "{:,}".format(len(df))},
        {"label": "Columns", "value": str(df.shape[1])},
        {"label": "Cells filled", "value": "{:.1f}%".format(complete)},
    ]
    # The date things happened on: a file's dates of birth are no period.
    col = event_date(df, at_least=1)
    if col is not None:
        lo, hi = df[col].min(), df[col].max()
        if pd.notna(lo) and pd.notna(hi):
            kpis_cover.append({"label": "Period covered",
                               "value": "{} – {}".format(month_year(lo), month_year(hi))
                               if lo.year != hi.year or lo.month != hi.month
                               else month_year(lo)})

    cover_bytes = _build_cover(T, config, kpis_cover)

    # ── Content pages ─────────────────────────────────────
    content_buf = io.BytesIO()
    M   = 18 * mm
    CW  = W - 2 * M

    def canvas_maker(fn, **kw):
        return _ReportCanvas(fn, T=T,
                             report_title=report_title,
                             client_name=client_name,
                             report_date=report_date, **kw)

    doc = _ReportDoc(
        content_buf, pagesize=A4,
        leftMargin=M, rightMargin=M,
        topMargin=22*mm, bottomMargin=18*mm,
        title=report_title, author=client_name,
    )
    frame = Frame(M, 18*mm, CW, H - 40*mm,
                  leftPadding=0, rightPadding=0,
                  topPadding=0,  bottomPadding=0)
    tpl   = PageTemplate(id="main", frames=[frame], onPage=lambda c,d: None)
    doc.addPageTemplates([tpl])

    s     = _styles(T)
    story = []

    # ── Assemble: sections flow; each starts a new page only when too
    # little room is left (see _sec). ─────────────────────
    _toc(story, s, T, CW)
    _basis_box(story, s, T, config)
    story.append(PageBreak())

    _exec_summary(story, s, T, executive_summary,
                  findings, risks, opportunities, CW, scorecard=scorecard,
                  n_rows=len(df), insights=top_insights, totals=held)
    _dq_note(story, s, T, df, profile, CW)
    # Findings come straight after the summary and the data-quality note; the
    # step-by-step preparation and its SQL are reference material and sit at
    # the back (they pushed the findings to page 6 of a ten-page report).
    _top_insights(story, s, T, top_insights, CW, domain=domain,
                  key_messages=bool(getattr(scorecard, "messages", None)),
                  groups_differ=not lines and any(
                      c.matters for c in getattr(bi_report, "cohorts", None) or []))
    if attrition:
        _attrition_page(story, s, T, attrition, CW)
    _charts_section(story, s, T, chart_data, CW, source=_source_line(df, config))
    if _has_reference_ranges(domain, df):
        _benchmark_section(story, s, T, domain, CW, df=df)
    _dataset_overview(story, s, T, df, profile, CW, figures=not lines)
    if stats_report and not lines:
        _stats_section(story, s, T, stats_report, CW)
    if bi_report and not lines:
        _bi_section(story, s, T, bi_report, CW)
    if getattr(ml_report, "best_model", None) is not None:
        _ml_section(story, s, T, ml_report, CW)
    _recommendations(story, s, T, recommendations, CW, scorecard=scorecard,
                     insights=top_insights)
    if cleaning_summary:
        _data_prep_section(story, s, T, cleaning_summary, CW,
                           table=config.get("source_table") or "source_table")
    # No forced break: a short "Next Steps" was left alone on its page.
    _appendix(story, s, T, config, CW, domain=domain, df=df, attrition=attrition)

    # ── Build PDF ─────────────────────────────────────────
    # Two passes: the first finds where each section starts, the second
    # prints those page numbers on the contents page.
    doc.multiBuild(_bind_headings(story), canvasmaker=canvas_maker)
    content_buf.seek(0)

    # ── Merge cover + content ─────────────────────────────
    writer = PdfWriter()
    for pg in PdfReader(io.BytesIO(cover_bytes)).pages:
        writer.add_page(pg)
    for pg in PdfReader(content_buf).pages:
        writer.add_page(pg)

    out = io.BytesIO()
    writer.write(out)
    out.seek(0)
    return out.read()
