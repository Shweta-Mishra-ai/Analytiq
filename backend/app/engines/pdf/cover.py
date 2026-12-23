"""
engines/pdf/cover.py — the first page of a report.

Drawn by itself, to the edges of the paper, and put in front of the pages
that follow. It says three things and holds nothing that does not say one:
whose report this is, what it found, and the figures it rests on.

It used to be two circles, two stripes and a side panel, with the title in
the middle of them and half of the page empty.
"""
from __future__ import annotations

import io
import logging
import os
from typing import Optional, Sequence, Tuple

from reportlab.lib.colors import HexColor
from reportlab.lib.units import mm
from reportlab.lib.utils import simpleSplit
from reportlab.pdfgen import canvas as CV

from app.engines.pdf.theme import (
    FONT_BODY, FONT_BOLD, FONT_SERIF, FONT_SERIF_BOLD, H, W, _c,
    _draw_fitted, _draw_fitted_right, _fit_text, _has,
)

logger = logging.getLogger(__name__)

LEFT = 22 * mm
WIDE = W - 2 * LEFT
# The lower part of the page, a shade lighter: the figures, and for whom
# and by whom.
BAND = 94 * mm
# Where the title starts under the name of whoever made the report, where
# it starts without one, and how far up a long one may push that.
TITLE_AT, TITLE_ALONE, TITLE_HIGHEST = H - 80*mm, H - 68*mm, H - 46*mm


def _lighter(colour: str, share: float) -> HexColor:
    c = HexColor(colour)
    return type(c)(*(v + (1 - v) * share
                     for v in (c.red, c.green, c.blue)))


def _face(text: str, wanted: str, instead: str) -> str:
    """The face for all of it: the serif has no rupee sign, and a title in
    two faces looked like a mistake."""
    return wanted if all(_has(wanted, ch) for ch in text
                         if not ch.isspace()) else instead


class _Words:
    """A text broken into lines at the largest of the sizes it fits in."""

    def __init__(self, text: str, font: str, sizes: Sequence[float],
                 width: float, most: int, spacing: float):
        self.font, self.width = font, width
        for self.size in sizes:
            self.lines = simpleSplit(text, font, self.size, width)
            if len(self.lines) <= most and all(
                    CV.pdfmetrics.stringWidth(line, font, self.size) <= width
                    for line in self.lines):
                break
        if len(self.lines) > most:
            kept = " ".join(self.lines[most - 1:])
            self.lines = self.lines[:most - 1] + [
                _fit_text(kept, max(len(line) for line in self.lines))]
        self.lead = self.size * spacing
        self.high = len(self.lines) * self.lead

    def draw(self, cv, top: float, colour, x: float = LEFT) -> float:
        """From `top` down; returns where it ended."""
        cv.setFillColor(colour)
        for n, line in enumerate(self.lines):
            _draw_fitted(cv, x, top - n * self.lead - self.size * 0.78,
                         line, self.width, self.font, self.size,
                         min_size=min(9, self.size))
        return top - self.high


def _artwork(cv, art: Optional[dict]) -> None:
    """Paint the artwork, then the caption that says what it is.

    Both, always, in one function: the caption is the whole defence of
    this feature, so it is not possible to draw the image without it.
    Failure is swallowed to the flat colour; a background is never worth
    losing a report over.
    """
    if not art or not art.get("image"):
        return
    try:
        from reportlab.lib.utils import ImageReader
        cv.saveState()
        # Dimmed hard: this sits behind the title block, and cover text
        # staying readable matters more than the picture does.
        cv.setFillAlpha(0.30)
        cv.drawImage(ImageReader(io.BytesIO(art["image"])), 0, 0, width=W,
                     height=H, preserveAspectRatio=True, anchor="c",
                     mask="auto")
        cv.restoreState()
    except Exception:
        logger.warning("cover artwork could not be drawn — using the flat "
                       "cover colour", exc_info=True)
        art.pop("caption", None)


def _logo(cv, path: str) -> None:
    if not path or not os.path.exists(path):
        return
    try:
        cv.drawImage(path, W - LEFT - 48 * mm, H - 40 * mm, width=48 * mm,
                     height=18 * mm, preserveAspectRatio=True, anchor="ne",
                     mask="auto")
    except Exception:
        logger.warning("the logo could not be drawn", exc_info=True)


def _columns(cv, cells: Sequence[Sequence[Tuple[str, str, float, object]]],
             tops: Sequence[float]) -> None:
    """Short texts side by side, each row of them in one size."""
    room = WIDE / max(len(cells), 1)
    fits = room - 6 * mm
    for row, top in enumerate(tops):
        said = [c[row] for c in cells if len(c) > row]
        size = min((_that_fits(text, font, most, fits)
                    for text, font, most, _ in said), default=0)
        for n, cell in enumerate(cells):
            if len(cell) <= row or not cell[row][0]:
                continue
            text, font, _, colour = cell[row]
            cv.setFillColor(colour)
            _draw_fitted(cv, LEFT + n * room, top, text, fits, font, size,
                         min_size=6)


def _facts(cv, facts: Sequence[Tuple[str, str]], top: float, soft,
           white) -> None:
    """Who, for whom and when, each name whole on as many lines as it
    takes. "Northwind Manufacturing" became "Northwind Manufacturin" on
    the cover of a client deliverable: the client's own name, misspelled,
    in the first thing they read."""
    if not facts:
        return
    room = WIDE / len(facts)
    said = [_Words(value, FONT_BOLD, (10.5, 9.5, 8.5), room - 6 * mm, 3, 1.25)
            for _, value in facts]
    size = min(words.size for words in said)
    for n, (name, value) in enumerate(facts):
        cv.setFillColor(soft)
        cv.setFont(FONT_BODY, 8)
        cv.drawString(LEFT + n * room, top, name)
        _Words(value, FONT_BOLD, (size,), room - 6 * mm, 3, 1.25).draw(
            cv, top - 2.4 * mm, white, LEFT + n * room)


def _that_fits(text: str, font: str, size: float, room: float) -> float:
    wide = CV.pdfmetrics.stringWidth(text, font, size)
    # A name half as long again as its column is cut, not whispered.
    return size if wide <= room else max(size * room / wide, size * 0.62)


def build_cover(T: dict, title: str, *, band: str = "", subtitle: str = "",
                agency: str = "", finding: Tuple[str, str] = ("", ""),
                figures: Sequence[dict] = (),
                facts: Sequence[Tuple[str, str]] = (), foot: str = "",
                mark: str = "", art: Optional[dict] = None,
                logo: str = "") -> bytes:
    """One page.

    `band` is the discipline, `finding` a label and the sentence that
    matters most, `figures` up to four {"value", "label", "sub"} and
    `facts` what is known of the document: for whom, by whom, when.
    """
    white, soft = HexColor("#FFFFFF"), _c(T["accent2"])
    buf = io.BytesIO()
    cv = CV.Canvas(buf, pagesize=(W, H))
    cv.setFillColor(_c(T["cover_bg"]))
    cv.rect(0, 0, W, H, fill=1, stroke=0)
    art = dict(art or {})
    _artwork(cv, art)
    cv.setFillColor(_lighter(T["cover_bg"], 0.07))
    cv.rect(0, 0, W, BAND, fill=1, stroke=0)

    # Whose report it is. Nothing else goes here: this is the first line a
    # client reads, and it used to be the name of the software.
    _logo(cv, logo)
    if agency:
        cv.setFillColor(white)
        _draw_fitted(cv, LEFT, H - 27 * mm, agency,
                     WIDE - (52 * mm if logo else 0), FONT_BOLD, 14,
                     min_size=9)

    # Everything is measured first: a long title moves up, and what was
    # found stays right over the figures it is about.
    head = _Words(title, _face(title, FONT_SERIF_BOLD, FONT_BOLD),
                  (40, 36, 32, 28, 24, 20), WIDE, 4, 1.12)
    under = _Words(subtitle, FONT_BODY, (13, 11.5), WIDE, 2, 1.3)
    label, sentence = finding
    said = _Words(sentence, _face(sentence, FONT_SERIF, FONT_BODY),
                  (19, 17, 15, 13.5), WIDE * 0.92, 5, 1.34)
    from_figures = BAND + 13 * mm + said.high
    needed = (9 * mm + head.high + (3 * mm + under.high if subtitle else 0)
              + (14 * mm if sentence else 0))
    top = min(TITLE_HIGHEST, max(TITLE_AT if agency or logo else TITLE_ALONE,
                                 from_figures + needed))

    if band:
        cv.setFillColor(soft)
        cv.setFont(FONT_BOLD, 9.5)
        cv.drawString(LEFT, top, _fit_text(band, 48), charSpace=0.6)
    end = head.draw(cv, top - 6 * mm, white)
    if subtitle:
        under.draw(cv, end - 3 * mm, soft)
    if sentence:
        said.draw(cv, from_figures, white)
        cv.setFillColor(soft)
        cv.setFont(FONT_BOLD, 9)
        cv.drawString(LEFT, from_figures + 4 * mm, label)

    _columns(cv, [((str(f.get("value", "")), FONT_BOLD, 27, white),
                   (str(f.get("label", "")), FONT_BOLD, 8.5, soft),
                   (str(f.get("sub", "")), FONT_BODY, 8.5, soft))
                  for f in list(figures)[:4]],
             (BAND - 25 * mm, BAND - 32 * mm, BAND - 36.5 * mm))

    cv.setStrokeColor(_lighter(T["cover_bg"], 0.22))
    cv.setLineWidth(0.7)
    cv.line(LEFT, BAND - 47 * mm, W - LEFT, BAND - 47 * mm)
    _facts(cv, list(facts)[:4], BAND - 55 * mm, soft, white)

    cv.setFillColor(soft)
    left = [t for t in (foot, art.get("caption") or "") if t]
    for n, text in enumerate(reversed(left)):
        _draw_fitted(cv, LEFT, 10 * mm + n * 3.6 * mm, text,
                     WIDE * (0.72 if mark else 1), FONT_BODY, 7, min_size=5.5)
    if mark:
        _draw_fitted_right(cv, W - LEFT, 10 * mm, mark, WIDE * 0.26,
                           FONT_BODY, 7.5)
    cv.save()
    return buf.getvalue()


def with_cover(cover: bytes, pages: bytes, info: dict) -> bytes:
    """The cover in front of the pages it belongs to, as one document."""
    from pypdf import PdfReader, PdfWriter
    writer = PdfWriter()
    for part in (cover, pages):
        for page in PdfReader(io.BytesIO(part)).pages:
            writer.add_page(page)
    writer.add_metadata(info)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()
