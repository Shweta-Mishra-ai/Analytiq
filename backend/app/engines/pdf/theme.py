"""
engines/pdf/theme.py — palette, paragraph styles, page furniture, cover.

Everything that decides how the report *looks*: the theme table, the
derived ParagraphStyles, the canvas that draws the running header and
footer. The cover has a module of its own.
"""
import logging
import os

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen import canvas as CV

logger = logging.getLogger(__name__)

W, H = A4
CW_DEFAULT = W - 36 * mm   # content width (18mm each side)

# ── Typography ────────────────────────────────────────────
# ReportLab's built-in Helvetica renders correctly but reads as a
# PDF-library default rather than a designed document, which is the wrong
# first impression for a report a client is paying for. Carlito and
# Caladea are metric-compatible with Calibri and Cambria — the faces most
# consulting templates are actually built on — and ship with the app.
#
# The health report already registered Carlito, but no font files were
# ever committed, so it logged a warning and silently fell back. Both
# reports now find them.
FONT_BODY = "Helvetica"
FONT_BOLD = "Helvetica-Bold"
FONT_ITALIC = "Helvetica-Oblique"
FONT_SERIF = "Times-Roman"
FONT_SERIF_BOLD = "Times-Bold"

# theme.py sits at backend/app/engines/pdf/, so the backend root is four
# levels up: pdf -> engines -> app -> backend.
_BACKEND_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
_FONT_DIR = os.path.join(_BACKEND_ROOT, "assets", "fonts")


def register_premium_fonts() -> bool:
    """Register the shipped typefaces. Idempotent, and safe to fail.

    Returns True when the sans family registered. A missing font must
    degrade to Helvetica rather than break the report, so every failure
    here is a warning and not an exception.
    """
    global FONT_BODY, FONT_BOLD, FONT_ITALIC, FONT_SERIF, FONT_SERIF_BOLD
    from reportlab.pdfbase import pdfmetrics as _pm
    from reportlab.pdfbase.ttfonts import TTFont as _TTF

    wanted = [
        ("AQ-Sans", "Carlito-Regular.ttf"),
        ("AQ-Sans-Bold", "Carlito-Bold.ttf"),
        ("AQ-Sans-Italic", "Carlito-Italic.ttf"),
        ("AQ-Sans-BoldItalic", "Carlito-BoldItalic.ttf"),
        ("AQ-Serif", "Caladea-Regular.ttf"),
        ("AQ-Serif-Bold", "Caladea-Bold.ttf"),
    ]
    done = set(_pm.getRegisteredFontNames())
    for alias, fname in wanted:
        if alias in done:
            continue
        path = os.path.join(_FONT_DIR, fname)
        if not os.path.exists(path):
            logger.warning("report font missing at %s — falling back to "
                           "Helvetica", path)
            continue
        try:
            _pm.registerFont(_TTF(alias, path))
            done.add(alias)
        except Exception:
            logger.warning("could not register %s", alias, exc_info=True)

    if "AQ-Sans" in done:
        FONT_BODY = "AQ-Sans"
    if "AQ-Sans-Bold" in done:
        FONT_BOLD = "AQ-Sans-Bold"
    if "AQ-Sans-Italic" in done:
        FONT_ITALIC = "AQ-Sans-Italic"
    if "AQ-Serif" in done:
        FONT_SERIF = "AQ-Serif"
    if "AQ-Serif-Bold" in done:
        FONT_SERIF_BOLD = "AQ-Serif-Bold"

    # Which face <b> and <i> mean. Without this both are ignored: every
    # "<b>Verdict:</b>" and every bold column name in a list printed in
    # the same weight as the sentence around it.
    faces = ("AQ-Sans", "AQ-Sans-Bold", "AQ-Sans-Italic",
             "AQ-Sans-BoldItalic")
    if done.issuperset(faces):
        _pm.registerFontFamily("AQ-Sans", *faces)
    return FONT_BODY != "Helvetica"


register_premium_fonts()


def _has(font: str, ch: str) -> bool:
    from reportlab.pdfbase import pdfmetrics
    glyphs = getattr(pdfmetrics.getFont(font).face, "charToGlyph", None)
    return True if glyphs is None else ord(ch) in glyphs


def in_serif(markup: str) -> str:
    """A heading, with any character the serif lacks set in the sans.

    It has no rupee sign, so "Revenue (₹) by Region" was a heading with a
    box in it.
    """
    return "".join(
        ch if ch.isascii() or _has(FONT_SERIF_BOLD, ch)
        else '<font name="{}">{}</font>'.format(FONT_BOLD, ch)
        for ch in str(markup or ""))


# ══════════════════════════════════════════════════════════
#  DOMAIN COLOUR THEMES  (matches your existing THEMES keys)
# ══════════════════════════════════════════════════════════

# One product, one look. These five entries used to be five different
# liveries: navy-and-blue for HR, a deep orange cover for e-commerce, a
# green one for sales. A client who received two Analytiq reports
# received what looked like reports from two companies, and the green
# and orange were never checked against the blue chart palette they had
# to sit beside — which is where the mismatched greens came from.
#
# The keys stay, because domains, decks and the report engine address
# themes by name. What changes is that every light theme now resolves to
# the same checked palette; the only thing a domain still contributes is
# the words on the cover badge. "Dark Tech" remains genuinely different
# because a dark surface is a different surface, not a different brand,
# and its steps are the dark half of the same six hues.
from app.engines.palette import (CATEGORICAL_DARK, PRINT, SCREEN,
                                 STATUS_DARK, STATUS_LIGHT)


def _light_theme(domain_label: str) -> dict:
    """The house style, with only the cover badge wording varying."""
    return {
        "cover_bg":    PRINT["ground"],   "cover_accent": PRINT["accent"],
        "header_bg":   PRINT["ground"],   "header_text":  PRINT["ground_text"],
        "accent":      PRINT["accent"],   "accent2":      PRINT["accent_soft"],
        "text":        PRINT["ink"],      "text_muted":   PRINT["ink_soft"],
        "bg_light":    PRINT["surface_tint"], "bg_card":  PRINT["surface_alt"],
        "border":      PRINT["rule"],
        "positive":    STATUS_LIGHT["good"],    "negative": STATUS_LIGHT["critical"],
        "warning":     STATUS_LIGHT["warning"], "info":     PRINT["accent"],
        # Tints for callout backgrounds, mixed from the status hues
        # towards white so a card never fights the text on it.
        "critical_bg": "#FBF0EF", "warning_bg":  "#FBF5E8",
        "positive_bg": "#ECF6F2", "info_bg":     PRINT["surface_tint"],
        # What a page is printed on, a finding that is only information,
        # and the words on a block of status colour.
        "paper":       PRINT["surface"],
        "neutral":     STATUS_LIGHT["neutral"],
        "on_status":   PRINT["surface"],
        "domain_label": domain_label,
        "domain_badge": PRINT["accent"],
    }


THEMES = {
    "Corporate Light":  _light_theme("BUSINESS ANALYTICS"),
    "HR Blue":          _light_theme("WORKFORCE ANALYTICS"),
    "Ecommerce Orange": _light_theme("COMMERCE ANALYTICS"),
    "Sales Green":      _light_theme("REVENUE ANALYTICS"),
    "Dark Tech": {
        # Same roles as the light themes, read from the same place, so
        # the matplotlib figure and the reportlab page it lands on
        # cannot drift apart.
        "cover_bg":    SCREEN["ground"], "cover_accent": SCREEN["accent"],
        "header_bg":   SCREEN["ground"], "header_text":  SCREEN["ground_text"],
        "accent":      SCREEN["accent"], "accent2":      SCREEN["accent_soft"],
        "text":        SCREEN["ink"],    "text_muted":   SCREEN["ink_soft"],
        "bg_light":    SCREEN["surface_tint"], "bg_card": SCREEN["surface_alt"],
        "border":      SCREEN["rule"],
        "positive":    STATUS_DARK["good"],    "negative": STATUS_DARK["critical"],
        "warning":     STATUS_DARK["warning"], "info":     CATEGORICAL_DARK[0],
        "critical_bg": "#1E1312", "warning_bg":   "#1D1808",
        "positive_bg": "#0E1A16", "info_bg":      "#101922",
        "paper":       SCREEN["surface"],
        "neutral":     STATUS_DARK["neutral"],
        "on_status":   SCREEN["surface"],
        "domain_label":"TECHNICAL ANALYTICS",
        "domain_badge": CATEGORICAL_DARK[0],
    },
}

# Auto-select theme by domain. Derived from the domain registry so a
# newly registered domain gets its theme automatically instead of
# silently falling back to Corporate Light.
def _domain_theme(domain: str) -> str:
    from app.engines.domains.registry import theme_for
    return theme_for(domain)

# SHRM/Gallup/Mercer benchmarks for HR domain
HR_BENCHMARKS = [
    ["Attrition Rate",         "—",    "10–15%",      "<10%",          "SHRM 2024"],
    ["Employee Satisfaction",  "—",    "0.70 (70%+)", "0.80+",         "Gallup/Mercer"],
    ["Replacement Cost/EE",    "—",    "50–200% sal", "6–9 mo salary", "SHRM/Gallup"],
    ["Mgr-Driven Satisfaction","—",    "70%",         "Manager train", "Gallup 2024"],
    ["Preventable Exits",      "—",    "52%",         "Proactive 1:1", "Gallup 2024"],
]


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
        # Default to the registered body face so a style declared without
        # one cannot silently reintroduce Helvetica into an otherwise
        # consistently-set document.
        kw.setdefault("fontName", FONT_BODY)
        # No line of a paragraph alone at the foot or the head of a page.
        kw.setdefault("allowWidows", 0)
        kw.setdefault("allowOrphans", 0)
        return ParagraphStyle(name, **kw)

    return {
        # Exhibit counter. Consulting reports number every table and figure
        # so the text can refer to "Exhibit 4" instead of "the table above",
        # which stops meaning anything once a page break moves it. Carried
        # on the style dict because that is already threaded through every
        # section function; one counter per build_pdf call.
        "_exhibit": {"n": 0},
        # Without a leading of their own these had ReportLab's 12 points:
        # a heading that ran to a second line was printed over itself.
        # Every heading stays with what it introduces: see layout.Lead.
        "h1":    ps("h1",   fontName=FONT_SERIF_BOLD, fontSize=17,
                    textColor=_c(T["accent"]),     leading=21, spaceAfter=4,
                    keepWithNext=1),
        "h2":    ps("h2",   fontName=FONT_SERIF_BOLD, fontSize=15,
                    textColor=_c(T["text"]),       leading=19,
                    spaceAfter=2,  keepWithNext=1),
        "h3":    ps("h3",   fontName=FONT_BOLD, fontSize=10.5,
                    textColor=_c(T["accent"]),     leading=13.5,
                    spaceBefore=9, spaceAfter=4,   keepWithNext=1),
        "body":  ps("body", fontName=FONT_BODY,      fontSize=9.5,
                    textColor=_c(T["text"]),       leading=14,  spaceAfter=4,
                    alignment=TA_JUSTIFY),
        "sm":    ps("sm",   fontName=FONT_BODY,      fontSize=8,
                    textColor=_c(T["text_muted"]), leading=11,  spaceAfter=2),
        # What stands between a heading and the table it is about.
        "intro": ps("intro", fontName=FONT_BODY,     fontSize=8.5,
                    textColor=_c(T["text_muted"]), leading=12,  spaceAfter=6,
                    keepWithNext=1),
        # What a chart says, above the chart.
        "said":  ps("said", fontName=FONT_BODY,      fontSize=9,
                    textColor=_c(T["text"]),       leading=12.5, spaceAfter=3,
                    keepWithNext=1),
        "bl":    ps("bl",   fontName=FONT_BODY,      fontSize=9.5,
                    textColor=_c(T["text"]),       leading=14,  spaceAfter=3,
                    leftIndent=11, firstLineIndent=-11),
        "toc":   ps("toc",  fontName=FONT_BODY,      fontSize=10,
                    textColor=_c(T["text"]),       leading=16,  spaceAfter=3),
        "wh":    ps("wh",   fontName=FONT_BODY,      fontSize=9,
                    textColor=HexColor("#FFFFFF"),  leading=13),
        "wbh":   ps("wbh",  fontName=FONT_BOLD, fontSize=10,
                    textColor=HexColor("#FFFFFF")),
        "note":  ps("note", fontName=FONT_ITALIC, fontSize=8,
                    textColor=_c(T["text_muted"]), leading=11, spaceAfter=4),
        "warn":  ps("warn", fontName=FONT_BODY,      fontSize=8.5,
                    textColor=_c(T["text"]),       leading=13,
                    backColor=_c(T["warning_bg"])),
        # Insight card row styles
        "rl":    ps("rl",   fontName=FONT_BOLD, fontSize=8,
                    textColor=HexColor("#FFFFFF"),  alignment=TA_CENTER),
        "rv":    ps("rv",   fontName=FONT_BODY,      fontSize=8.5,
                    textColor=_c(T["text"]),       leading=12.5),
    }


# ══════════════════════════════════════════════════════════
#  THE PAGE
# ══════════════════════════════════════════════════════════

# Where the running header and footer end and a report's own words begin.
# They used to be two solid bands of navy that took 39 of a page's 297
# millimetres, on every page.
TOP, BOTTOM, SIDE = 23 * mm, 19 * mm, 18 * mm


def page_template(T: dict):
    """The one page every report is set on, painted first where the paper
    is not white: the dark theme printed near-white text on it."""
    from reportlab.platypus import Frame, PageTemplate

    def paper(cv, doc):
        if T["paper"].upper() != "#FFFFFF":
            cv.saveState()
            cv.setFillColor(_c(T["paper"]))
            cv.rect(0, 0, W, H, fill=1, stroke=0)
            cv.restoreState()

    return PageTemplate(id="main", onPage=paper, frames=[Frame(
        SIDE, BOTTOM, W - 2 * SIDE, H - TOP - BOTTOM,
        leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)])


# ══════════════════════════════════════════════════════════
#  RUNNING HEADER / FOOTER  (PageCanvas)
# ══════════════════════════════════════════════════════════

def _fit_text(text, limit: int) -> str:
    """Shorten on a word boundary, with a mark, never mid-word."""
    from app.engines.present import truncate
    return truncate(text or "", limit)


def _draw_fitted(cv, x: float, y: float, text: str, max_width: float,
                 font: str, size: float, min_size: float = 5.5) -> None:
    """Draw `text` at `x, y`, shrinking the font until it fits `max_width`.

    Only if it still will not fit at the smallest readable size does it
    get shortened — and then on a word boundary. Names on a cover page
    are worth a point of type size.
    """
    s = str(text or "")
    while size > min_size and cv.stringWidth(s, font, size) > max_width:
        size -= 0.25
    if cv.stringWidth(s, font, size) > max_width:
        # Binary-search the longest word-boundary form that fits.
        lo, hi = 4, len(s)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if cv.stringWidth(_fit_text(s, mid), font, size) <= max_width:
                lo = mid
            else:
                hi = mid - 1
        s = _fit_text(s, lo)
    cv.setFont(font, size)
    cv.drawString(x, y, s)


def _draw_fitted_right(cv, right: float, y: float, text: str,
                       max_width: float, font: str, size: float,
                       min_size: float = 6.0) -> None:
    """_draw_fitted against a right edge."""
    s = str(text or "")
    while size > min_size and cv.stringWidth(s, font, size) > max_width:
        size -= 0.25
    while len(s) > 4 and cv.stringWidth(s, font, size) > max_width:
        s = _fit_text(s, len(s) - 1)
    cv.setFont(font, size)
    cv.drawRightString(right, y, s)


class _ReportCanvas(CV.Canvas):
    """Draws the running header and footer on every content page."""

    def __init__(self, fn, T, report_title="", client_name="",
                 report_date="", confidential=False, agency_name="",
                 subtitle="", mark="", **kw):
        super().__init__(fn, **kw)
        self._sp          = []
        self.T            = T
        # Truncated on a word boundary with a mark, not sliced: a title
        # cut mid-word reads as a bug on every page of the document.
        self.report_title = _fit_text(report_title, 60)
        self.client_name  = client_name
        self.report_date  = report_date
        # Stamping CONFIDENTIAL on a report nobody marked confidential
        # devalues the marking on the ones that are.
        self.confidential = bool(confidential)
        self.agency_name  = agency_name
        self.subtitle     = subtitle
        self.mark         = mark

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
        T = self.T
        left, right, half = SIDE, W - SIDE, (W - 2 * SIDE) / 2 - 4*mm

        def rule(y):
            self.setStrokeColor(_c(T["border"]))
            self.setLineWidth(0.6)
            self.line(left, y, right, y)

        # ── Header ────────────────────────────────────────
        # Whose report it is, and which report it is. With no name to put
        # there the title moves up into its place.
        first, second = ((self.agency_name, self.report_title)
                         if self.agency_name
                         else (self.report_title, self.subtitle))
        self.setFillColor(_c(T["text"]))
        _draw_fitted(self, left, H - 13*mm, first, half, FONT_BOLD, 8.5,
                     min_size=6.5)
        self.setFillColor(_c(T["text_muted"]))
        _draw_fitted_right(self, right, H - 13*mm, second, half,
                           FONT_BODY, 8.5, min_size=6.5)
        rule(H - 15.5*mm)
        self.setStrokeColor(_c(T["accent"]))
        self.setLineWidth(1.6)
        self.line(left, H - 15.5*mm, left + 12*mm, H - 15.5*mm)
        # ── Footer ────────────────────────────────────────
        # The footer previously named a fixed set of HR benchmark bodies
        # (SHRM · Gallup · Mercer · Deloitte) on EVERY page of EVERY report,
        # so a finance or e-commerce deliverable cited HR attrition sources
        # 15 times over. Sources belong in the appendix, keyed to the
        # detected domain; the footer carries the client and confidentiality
        # marking, which is what a footer is for.
        rule(13*mm)
        parts = ["CONFIDENTIAL" if self.confidential else "",
                 "Prepared for {}".format(self.client_name)
                 if self.client_name else "",
                 self.report_date]
        self.setFillColor(_c(T["text_muted"]))
        _draw_fitted(self, left, 9*mm, " · ".join(p for p in parts if p),
                     half + 14*mm, FONT_BODY, 7.5, min_size=6)
        # Beside the page number, not after the names: long ones are cut
        # to fit, and the mark would be the first thing to go.
        page = "Page {} of {}".format(self._pageNumber, tot)
        self.setFont(FONT_BODY, 7.5)
        self.drawRightString(right, 9*mm, " · ".join(
            p for p in (self.mark, page) if p))
