"""
engines/deck_builder.py — the report as a deck.

In the consulting world Analytiq is benchmarked against, the deck is the
deliverable. A PDF report gets read once by whoever commissioned it; a
slide gets presented to the people who decide. Everything here is already
computed for the PDF — the KPIs, the findings, the decision bands, the
charts as PNG bytes — so this is a second rendering of the same analysis,
not a second analysis.

Typography deliberately mirrors the PDF: that report is set in Carlito
and Caladea, which are metric-compatible with Calibri and Cambria. Using
those here means a deck and a report from the same run look like two
parts of one document rather than two tools' output.
"""
from __future__ import annotations

import io
import logging
import math
import re
from datetime import datetime, timezone
from typing import Dict, Optional, Sequence, Tuple

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

from app.engines.imprint import named
from app.engines.present import (
    gist, in_words, label, num, plain, printable, sentence, steps,
    truncate as _fit,
)

logger = logging.getLogger(__name__)

# 16:9 at the size PowerPoint opens by default.
SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)
MARGIN = Inches(0.75)
CONTENT_W = SLIDE_W - 2 * MARGIN
# Where content ends, above the line that signs the slide.
FLOOR = SLIDE_H - Inches(0.68)

FONT_HEAD = "Cambria"     # metric-compatible with the report's Caladea
FONT_BODY = "Calibri"     # metric-compatible with the report's Carlito


def _rgb(hex_str: str) -> RGBColor:
    h = str(hex_str or "#000000").lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    try:
        return RGBColor.from_string(h.upper()[:6])
    except Exception:
        logger.debug("bad colour %r — using black", hex_str)
        return RGBColor(0, 0, 0)


class DeckTheme:
    """Colours pulled from the same theme the PDF used, so the two match."""

    def __init__(self, t: Dict):
        self.ink = _rgb(t.get("text", "#1A1F28"))
        self.muted = _rgb(t.get("text_muted", "#6B7585"))
        self.accent = _rgb(t.get("accent", "#14555F"))
        self.dark = _rgb(t.get("cover_bg", "#0E1B2A"))
        self.light = _rgb("#FFFFFF")
        self.panel = _rgb(t.get("bg_light", "#F1F4F8"))
        self.positive = _rgb(t.get("positive", "#256B47"))
        self.warning = _rgb(t.get("warning", "#8A5B0E"))
        self.negative = _rgb(t.get("negative", "#A32C1C"))
        self.border = _rgb(t.get("border", "#D9DEE6"))

    def severity(self, sev: str) -> RGBColor:
        return {
            "critical": self.negative, "high": self.warning,
            "warning": self.warning, "medium": self.warning,
            "positive": self.positive,
        }.get(str(sev).lower(), self.accent)


# ══════════════════════════════════════════════════════════
#  PRIMITIVES
# ══════════════════════════════════════════════════════════

def _blank(prs: Presentation):
    """A slide with no placeholders — every element is positioned here, so
    an inherited layout cannot move something underneath us."""
    return prs.slides.add_slide(prs.slide_layouts[6])


def _fill(slide, colour: RGBColor):
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = colour


def _text(slide, left, top, width, height, runs, *, align=PP_ALIGN.LEFT,
          anchor=MSO_ANCHOR.TOP, spacing=None):
    """A text box built from (text, size, bold, colour, font) runs.

    Built run by run rather than through `text_frame.text`, which collapses
    a paragraph to one unstyled run and loses every distinction inside it.
    """
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = 0
    tf.margin_top = tf.margin_bottom = 0
    first = True
    for text, size, bold, colour, font in runs:
        para = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        para.alignment = align
        if spacing is not None:
            para.space_after = spacing
        run = para.add_run()
        run.text = printable(text)
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = colour
        run.font.name = font
    return box


def _card(slide, left, top, width, height, theme: DeckTheme,
          fill: Optional[RGBColor] = None):
    """A tinted block. Deliberately no edge stripe — an accent bar down one
    side of a card is the most recognisable tell of generated slides."""
    from pptx.enum.shapes import MSO_SHAPE
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill or theme.panel
    shape.line.fill.background()
    shape.shadow.inherit = False
    try:
        shape.adjustments[0] = 0.04
    except Exception:
        logger.debug("could not set corner radius", exc_info=True)
    return shape


def _slide_title(slide, theme: DeckTheme, title: str, kicker: str = "",
                 on_dark: bool = False):
    ink = theme.light if on_dark else theme.ink
    top = MARGIN
    if kicker:
        _text(slide, MARGIN, top, CONTENT_W, Inches(0.3),
              [(kicker.upper(), 11, True, theme.accent if not on_dark
                else theme.light, FONT_BODY)])
        top = top + Inches(0.34)
    _text(slide, MARGIN, top, CONTENT_W, Inches(0.8),
          [(title, 34, True, ink, FONT_HEAD)])
    return top + Inches(0.95)


def _sign(prs, theme: DeckTheme, agency: str, mark: str) -> None:
    """Whose deck it is, at the foot of every slide after the title, and
    the free plan's mark at the foot of all of them."""
    slides = list(prs.slides)
    top = SLIDE_H - Inches(0.48)
    for i, slide in enumerate(slides):
        # The title and the last slide are on the dark ground.
        colour = theme.light if i in (0, len(slides) - 1) else theme.muted
        if agency and i:
            _text(slide, MARGIN, top, int(CONTENT_W * 0.6), Inches(0.25),
                  [(_fit(agency, 80), 9, False, colour, FONT_BODY)])
        if mark:
            _text(slide, MARGIN + int(CONTENT_W * 0.6), top,
                  int(CONTENT_W * 0.4), Inches(0.25),
                  [(mark, 9, False, colour, FONT_BODY)],
                  align=PP_ALIGN.RIGHT)


# ══════════════════════════════════════════════════════════
#  SLIDES
# ══════════════════════════════════════════════════════════

def _title_slide(prs, theme, config, domain_label, n_rows, n_cols, lead=""):
    title = named(config, "title") or "Data Analysis Report"
    agency = named(config, "agency_name")
    subtitle = named(config, "subtitle")
    client = named(config, "client_name")
    slide = _blank(prs)
    _fill(slide, theme.dark)
    if agency:
        _text(slide, MARGIN, MARGIN, CONTENT_W, Inches(0.4),
              [(_fit(agency, 90), 16, True, theme.light, FONT_BODY)])
    _text(slide, MARGIN, Inches(1.6), CONTENT_W, Inches(0.4),
          [(domain_label.upper(), 12, True, theme.light, FONT_BODY)])
    # A slide cannot grow, so a long title is set smaller, not over the
    # line beneath it.
    _text(slide, MARGIN, Inches(2.05), CONTENT_W, Inches(1.6),
          [(title, 48 if len(title) <= 60 else 36 if len(title) <= 90
            else 30, True, theme.light, FONT_HEAD)])
    if subtitle:
        _text(slide, MARGIN, Inches(3.65), CONTENT_W, Inches(0.5),
              [(subtitle, 16, False, theme.light, FONT_BODY)])
    if lead:
        _text(slide, MARGIN, Inches(4.45), int(CONTENT_W * 0.85), Inches(1.2),
              [("MAIN FINDING", 11, True, theme.light, FONT_BODY),
               (gist(lead, 170), 20, False, theme.light, FONT_HEAD)],
              spacing=Pt(4))
    lines = [("Prepared for {}".format(client), 14, True, theme.light,
              FONT_BODY)] if client else []
    lines.append(("{}  ·  {:,} records × {} fields".format(
        datetime.now().strftime("%d %B %Y"), n_rows, n_cols),
        11, False, theme.light, FONT_BODY))
    _text(slide, MARGIN, Inches(5.95), CONTENT_W, Inches(0.9), lines,
          spacing=Pt(4))
    slide.notes_slide.notes_text_frame.text = (
        "Every figure in this deck is computed from the submitted dataset.")
    return slide


def _opening_slide(prs, theme, kpis: Sequence, domain_label: str,
                   summary: str, findings: Sequence[str]):
    """The numbers a reader looks for first, and the argument under them.

    They were two slides, each with its lower half empty.
    """
    slide = _blank(prs)
    _fill(slide, theme.light)
    cards = list(kpis)[:4]
    top = _slide_title(slide, theme,
                       "At a glance" if cards else "Executive summary",
                       domain_label)
    if cards:
        _tiles(slide, theme, top, Inches(1.75), [
            (k.get("label", ""), _shown(k),
             k.get("benchmark") or k.get("note") or "") for k in cards])
        top += Inches(2.05)

    said = [gist(f, 135) for f in list(findings)][:4 if cards else 6]
    room = FLOOR - top
    wide = int(CONTENT_W * 0.44) if said else CONTENT_W
    runs = ([("Executive summary", 20, True, theme.ink, FONT_HEAD)]
            if cards else [])
    # The sentence that points at "the sections below" has none here.
    told = [p for p in _paragraphs(summary) if p] or ["Analysis completed."]
    size = 15 if cards else 18
    runs += [(p, size, False, theme.ink, FONT_BODY)
             for p in _that_fit(told, wide, room - Inches(0.5), size)]
    _text(slide, MARGIN, top, wide, room, runs, spacing=Pt(7))
    if said:
        left = MARGIN + wide + Inches(0.4)
        width = CONTENT_W - wide - Inches(0.4)
        _card(slide, left, top, width, room, theme)
        pad = Inches(0.3)
        size = 13 if cards else 16
        inner = width - 2 * pad
        _text(slide, left + pad, top + Inches(0.22), inner,
              room - Inches(0.4),
              [("KEY FINDINGS", 11, True, theme.muted, FONT_BODY)]
              + [(f, size, False, theme.ink, FONT_BODY) for f in
                 _that_fit(said, inner, room - Inches(0.75), size)],
              spacing=Pt(6))
    return slide


def _paragraphs(text: str) -> list:
    """A summary as sentences for a slide, without the one that points at
    pages a deck does not have."""
    return [" ".join(line for line in re.split(r"(?<=[.!?])\s+", p)
                     if "sections below" not in line)
            for p in plain(text)]


def _lines(text: str, width: int, size: float) -> int:
    """About how many lines a text takes. Calibri runs at half its size."""
    return max(1, math.ceil(len(str(text)) * size * 0.5 /
                            (width / Pt(1)) * 1.06))


def _within(text: str, width: int, size: float, lines: int) -> str:
    """As much of a text as this many lines take."""
    return gist(text, int(lines * (width / Pt(1)) / (size * 0.53)))


def _that_fit(texts, width: int, height: int, size: float) -> list:
    """The first of these that a box of this size holds, each whole."""
    kept, room = [], height / Pt(1)
    for text in texts:
        need = _lines(text, width, size) * size * 1.22 + 7
        if need > room:
            if not kept:
                kept.append(_within(text, width, size,
                                    max(1, int(room / (size * 1.22)))))
            break
        kept.append(text)
        room -= need
    return kept


def _shown(k) -> str:
    value, unit = k.get("value"), k.get("unit") or ""
    if value is None:
        return "—"
    return ("{:,.0f}{}" if abs(value) >= 100 else "{:,.2f}{}").format(
        value, unit)


def _tiles(slide, theme, top, height, cards):
    """Large figures in a row, sized so they read from the back of a room."""
    gap, pad = Inches(0.28), Inches(0.28)
    width = int((CONTENT_W - gap * (len(cards) - 1)) / len(cards))
    for i, (name, value, note) in enumerate(cards):
        left = MARGIN + i * (width + gap)
        _card(slide, left, top, width, height, theme)
        _text(slide, left + pad, top + Inches(0.2), width - 2 * pad,
              Inches(0.28),
              [(str(name).upper(), 11, True, theme.muted, FONT_BODY)])
        size = 36 if len(str(value)) <= 11 else 28
        _text(slide, left + pad, top + Inches(0.5), width - 2 * pad,
              Inches(0.66), [(value, size, True, theme.accent, FONT_HEAD)])
        if note:
            _text(slide, left + pad, top + Inches(1.2), width - 2 * pad,
                  height - Inches(1.28),
                  [(gist(note, int(width / Pt(1) / 5 * 2)), 10, False,
                    theme.muted, FONT_BODY)])


def _spread(n: int) -> list:
    """How many findings each slide takes, so that none holds one alone."""
    return {0: [], 4: [2, 2], 5: [3, 2], 6: [3, 3]}.get(n, [n])


def _findings_slides(prs, theme, insights: Sequence):
    """Two or three findings to a slide, each with its severity, what was
    found and what to do. A single one has the slide to itself, in full."""
    made, items = [], list(insights)[:6]
    for many in _spread(len(items)):
        chunk, items = items[:many], items[many:]
        slide = _blank(prs)
        _fill(slide, theme.light)
        top = _slide_title(slide, theme, "What the data shows" +
                           (" (continued)" if made else ""))
        gap, pad = Inches(0.25), Inches(0.35)
        high = int((FLOOR - top - gap * (many - 1)) / many)
        wide = CONTENT_W - 2 * pad
        size = {1: 18, 2: 16}.get(many, 13)
        for j, ins in enumerate(chunk):
            at = top + j * (high + gap)
            sev = str(getattr(ins, "severity", "info"))
            card = _card(slide, MARGIN, at, CONTENT_W, high, theme)
            title = _fit(getattr(ins, "title", ""), 110)
            _text(slide, MARGIN + pad, at + Inches(0.16), Inches(2),
                  Inches(0.24),
                  [(sev.upper(), 10, True, theme.severity(sev), FONT_BODY)])
            _text(slide, MARGIN + pad, at + Inches(0.42), wide, Inches(0.42),
                  [(title, 20 if len(title) <= 80 else 16, True, theme.ink,
                    FONT_HEAD)])
            todo = steps(getattr(ins, "action", ""))
            told = [str(getattr(ins, k, "") or "") for k in
                    ("problem", "evidence")]
            # The evidence is often the finding with its test beside it.
            told = [t for t in told if t][:2 if many < 3 else 1]
            if many == 1:
                acts = ["Do next: " + todo[0]] + todo[1:] if todo else []
            else:
                acts = ["Do next: " + todo[0]] if todo else []
            room = high - Inches(0.98)
            least = sum(_lines(a, wide, size) * size * 1.22 + 7
                        for a in acts[:1])
            kept = _that_fit(told, wide, room - int(Pt(least)), size)
            used = sum(_lines(k, wide, size) * size * 1.22 + 7 for k in kept)
            doing = _that_fit(acts, wide, room - int(Pt(used)), size)
            _text(slide, MARGIN + pad, at + Inches(0.9), wide, room,
                  [(t, size, False, theme.muted, FONT_BODY) for t in kept]
                  + [(a, size, True, theme.ink, FONT_BODY) for a in doing],
                  spacing=Pt(5))
            if many == 1 and card is not None:
                # One finding needs no box as tall as the slide.
                used += sum(_lines(a, wide, size) * size * 1.22 + 7
                            for a in doing)
                card.height = min(high, Inches(1.2) + int(Pt(used)))
        made.append(slide)
    return made


def _decision_slide(prs, theme, bands: Sequence, target: str):
    """The slide that turns a model into a decision."""
    slide = _blank(prs)
    _fill(slide, theme.light)
    top = _slide_title(slide, theme, "Where to act",
                       "predicting {}".format(label(target)))
    rows = list(bands)[:4]
    if not rows:
        return slide
    headers = ["If you act on", "Records", "Events reached", "Hit rate",
               "Share of events", "vs random"]
    table_h = Inches(0.55) * (len(rows) + 1)
    shape = slide.shapes.add_table(
        len(rows) + 1, len(headers), MARGIN, top, CONTENT_W, table_h)
    table = shape.table
    for c, head in enumerate(headers):
        cell = table.cell(0, c)
        cell.text_frame.paragraphs[0].add_run().text = head
        run = cell.text_frame.paragraphs[0].runs[0]
        run.font.size, run.font.bold = Pt(13), True
        run.font.color.rgb = theme.light
        run.font.name = FONT_BODY
        cell.fill.solid()
        cell.fill.fore_color.rgb = theme.accent
    for r, b in enumerate(rows, 1):
        values = [
            "top {}%".format(b.budget_pct),
            "{:,}".format(b.n_targeted),
            "{:,} of {:,}".format(b.n_events_caught, b.total_events),
            "{:.0f}%".format(b.precision),
            "{:.0f}%".format(b.recall),
            "{:.1f}x".format(b.lift),
        ]
        for c, value in enumerate(values):
            cell = table.cell(r, c)
            cell.text_frame.paragraphs[0].add_run().text = value
            run = cell.text_frame.paragraphs[0].runs[0]
            run.font.size = Pt(15)
            run.font.bold = (c == 5)
            run.font.color.rgb = theme.ink
            run.font.name = FONT_BODY
            cell.fill.solid()
            cell.fill.fore_color.rgb = (
                theme.panel if r % 2 else theme.light)
    best = max(rows, key=lambda b: b.lift)
    _text(slide, MARGIN, top + table_h + Inches(0.4), CONTENT_W, Inches(1.0),
          [("Targeting the top {}% reaches {:,} of {:,} events, and {:.0f}% "
            "of those contacted record it — {:.1f} times better than "
            "choosing at random.".format(
                best.budget_pct, best.n_events_caught, best.total_events,
                best.precision, best.lift), 18, False, theme.ink, FONT_BODY),
           ("Which row to choose is a budget decision, not a modelling one.",
            15, True, theme.ink, FONT_BODY)], spacing=Pt(8))
    return slide


def _drawn(png: bytes, width: int, height: int):
    """A chart for a box: the picture, and its size on the slide.

    Drawn again to the height of the box where it can be. Scaled to fit
    instead, a row of four bars took a quarter of the slide it was on.
    """
    from PIL import Image as _PILImage

    def shape(data):
        with _PILImage.open(io.BytesIO(data)) as im:
            dpi = (im.info.get("dpi") or (0, 0))[0]
            return im.size, float(dpi or 0), str(im.info.get("Title") or "")

    (px_w, px_h), dpi, said = shape(png)
    if hasattr(png, "at") and dpi > 80:
        printed = px_w / dpi
        again = png.at(height / width * printed)
        if again:
            png = again
            (px_w, px_h), dpi, _ = shape(png)
    ratio = px_h / px_w if px_w else 0.6
    wide = min(width, int(height / ratio))
    return png, wide, int(wide * ratio), said


def _chart_slide(prs, theme, kicker: str, png: bytes, narrative: str,
                 headline: str = "", tiles=()):
    """One chart across the slide: what it says as the title, and the
    reading of it underneath. A tall one has the reading beside it."""
    slide = _blank(prs)
    _fill(slide, theme.light)
    told = _paragraphs(narrative)
    # The title takes the first two lines whatever it says, so the chart
    # starts at the same height on every slide.
    top = MARGIN + Inches(1.4)
    if tiles:
        _tiles(slide, theme, top, Inches(1.3), tiles)
        top += Inches(1.5)
    below = Inches(1.05) if told else 0
    room = int(FLOOR - top - below)
    pic, wide, high, said = _drawn(png, int(CONTENT_W), room)
    beside = wide < CONTENT_W * 0.72 and not tiles
    if beside:
        pic, wide, high, said = _drawn(png, int(CONTENT_W * 0.62),
                                       int(FLOOR - top))
    title = (headline or said or kicker).rstrip(".")
    _text(slide, MARGIN, MARGIN, CONTENT_W, Inches(0.3),
          [(kicker.upper(), 11, True, theme.accent, FONT_BODY)])
    _text(slide, MARGIN, MARGIN + Inches(0.32), CONTENT_W, Inches(1.0),
          [(_fit(title, 170), 26 if len(title) <= 85 else 22, True,
            theme.ink, FONT_HEAD)])
    slide.shapes.add_picture(io.BytesIO(pic), MARGIN, top, width=wide,
                             height=high)
    if not told:
        return slide
    if beside:
        left = MARGIN + int(CONTENT_W * 0.62) + Inches(0.45)
        width, height, at, size = (SLIDE_W - MARGIN - left, FLOOR - top,
                                   top, 16)
    else:
        left, width, height, at, size = (MARGIN, CONTENT_W, below,
                                         top + high + Inches(0.12), 14)
        height = FLOOR - at
    _text(slide, left, at, width, height,
          [("WHAT THIS SHOWS", 10, True, theme.muted, FONT_BODY)]
          + [(p, size, False, theme.ink, FONT_BODY) for p in _that_fit(
              told, width, height - Inches(0.25), size)], spacing=Pt(4))
    return slide


def _chart_slides(prs, theme, chart_data: Sequence[Tuple]):
    made = []
    for entry in list(chart_data)[:6]:
        # Entries may carry a ChartSpec after the narrative;
        # the deck does not need it, but must not choke on it.
        title, img_bytes, narrative = entry[0], entry[1], entry[2]
        if not img_bytes:
            continue
        try:
            made.append(_chart_slide(prs, theme, str(title), img_bytes,
                                     narrative))
        except Exception:
            logger.warning("could not place chart %r", title, exc_info=True)
    return made


def _outlook_slide(prs, theme, fc, theme_name: str):
    """Where the measure is heading, or why no projection is shown.

    Both are worth a slide. "This is a level with noise around it" stops a
    room arguing about a trend that is not there; it is shown over the
    series it is said about.
    """
    measure = label(fc.column)
    if fc.usable:
        from app.engines.charts.plots import make_forecast_chart
        png = None
        try:
            png = make_forecast_chart(fc, theme_name)
        except Exception:
            logger.warning("the projection could not be drawn", exc_info=True)
        tiles = [(p.period, num(p.value), "{} to {}".format(
            num(p.lower), num(p.upper))) for p in list(fc.points)[:4]]
        note = ("The interval widens with distance because uncertainty "
                "compounds. Plan against the range, not the line.")
        if png:
            return _chart_slide(prs, theme, "Outlook: " + measure, png, note,
                                headline=gist(fc.verdict, 165), tiles=tiles)
        slide = _blank(prs)
        _fill(slide, theme.light)
        top = _slide_title(slide, theme, "Outlook", measure)
        _tiles(slide, theme, top, Inches(1.75), tiles)
        _text(slide, MARGIN, top + Inches(2.1), CONTENT_W,
              FLOOR - top - Inches(2.1),
              [(fc.verdict, 18, False, theme.ink, FONT_BODY),
               (note, 16, True, theme.ink, FONT_BODY)], spacing=Pt(10))
        return slide

    history = [(str(n), float(v)) for n, v in fc.history[-36:]]
    slide = _blank(prs)
    _fill(slide, theme.light)
    top = _slide_title(slide, theme, "Outlook: no forecast shown", measure)
    text_at = top
    if len(history) >= 3:
        text_at = FLOOR - Inches(1.45)
        _line(slide, theme, measure, history, top, text_at - top
              - Inches(0.15))
    size = 16 if text_at > top else 20
    _text(slide, MARGIN, text_at, CONTENT_W, FLOOR - text_at,
          [(p, size, False, theme.ink, FONT_BODY) for p in _that_fit(
              plain(fc.verdict), CONTENT_W, FLOOR - text_at, size)],
          spacing=Pt(8))
    return slide


def _line(slide, theme, name: str, points, top, height):
    """One series over time, as a chart PowerPoint can edit."""
    from pptx.chart.data import CategoryChartData
    from pptx.enum.chart import XL_CHART_TYPE, XL_TICK_LABEL_POSITION
    data = CategoryChartData()
    data.categories = [n for n, _ in points]
    data.add_series(name, [v for _, v in points])
    chart = slide.shapes.add_chart(XL_CHART_TYPE.LINE, MARGIN, top,
                                   CONTENT_W, int(height), data).chart
    chart.has_legend = chart.has_title = False
    chart.font.size, chart.font.name = Pt(12), FONT_BODY
    chart.font.color.rgb = theme.muted
    line = chart.plots[0].series[0]
    line.smooth = False
    line.format.line.width = Pt(2.25)
    line.format.line.color.rgb = theme.accent
    up, along = chart.value_axis, chart.category_axis
    up.major_gridlines.format.line.color.rgb = theme.border
    up.format.line.fill.background()
    up.tick_labels.number_format = "#,##0" if max(
        abs(v) for _, v in points) >= 10 else "#,##0.00"
    up.tick_labels.number_format_is_linked = False
    along.format.line.color.rgb = theme.border
    along.tick_label_position = XL_TICK_LABEL_POSITION.LOW


def _actions_slide(prs, theme, actions: Sequence[str], insights: Sequence):
    """The report's own plan: what to do, and the finding it answers."""
    from app.engines.pdf.data_sections import plan_of_action
    plan, practice = plan_of_action(list(actions or []), list(insights or []))
    rows = (plan + [("GOOD PRACTICE", text, why)
                    for _, text, why in practice])[:5]
    slide = _blank(prs)
    _fill(slide, theme.light)
    top = _slide_title(slide, theme, "Recommended actions")
    if not rows:
        _text(slide, MARGIN, top, CONTENT_W, Inches(1.6),
              [("No action met the evidence threshold for inclusion. The "
                "analysis ran, and found nothing it could recommend on this "
                "data alone.", 20, False, theme.ink, FONT_BODY)])
        return slide
    gap = Inches(0.17)
    high = min(Inches(1.45),
               int((FLOOR - top - gap * (len(rows) - 1)) / len(rows)))
    size = 18 if len(rows) <= 3 else 15
    tones = {"CRITICAL": theme.negative, "SHORT TERM": theme.warning}
    for i, (when, action, why) in enumerate(rows):
        at = top + i * (high + gap)
        _card(slide, MARGIN, at, CONTENT_W, high, theme)
        _text(slide, MARGIN + Inches(0.3), at, Inches(1.7), high,
              [(when, 11, True, tones.get(when, theme.muted), FONT_BODY)],
              anchor=MSO_ANCHOR.MIDDLE)
        wide = CONTENT_W - Inches(2.4)
        room = high / Pt(1) - 4 - ((size - 3) * 1.22 + 2 if why else 0)
        lines = max(1, min(2, int(room / (size * 1.22))))
        _text(slide, MARGIN + Inches(2.1), at, wide, high,
              [(sentence(_within(action, wide, size, lines)),
                size, True, theme.ink, FONT_BODY)]
              + ([("Because: " + _within(why, wide - Inches(0.8), size - 3,
                                         1), size - 3, False,
                   theme.muted, FONT_BODY)] if why else []),
              anchor=MSO_ANCHOR.MIDDLE, spacing=Pt(2))
    return slide


def _method_slide(prs, theme, limitations: Sequence[str]):
    slide = _blank(prs)
    _fill(slide, theme.dark)
    _text(slide, MARGIN, Inches(1.0), CONTENT_W, Inches(0.9),
          [("How to read this", 34, True, theme.light, FONT_HEAD)])
    _text(slide, MARGIN, Inches(2.1), int(CONTENT_W * 0.88), Inches(4.5),
          [(str(line), 18, False, theme.light, FONT_BODY)
           for line in limitations], spacing=Pt(14))
    return slide


# ══════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════

def build_deck(
    df,
    config: dict,
    *,
    domain: str = "general",
    kpis: Sequence = (),
    executive_summary: str = "",
    findings: Sequence[str] = (),
    top_insights: Sequence = (),
    recommendations: Sequence[str] = (),
    chart_data: Sequence[Tuple] = (),
    predictive=None,
    forecast=None,
) -> bytes:
    """The same analysis as the PDF, as a deck.

    Takes what the report already computed rather than recomputing it, so
    a deck and a report generated from one dataset cannot disagree.
    """
    from app.engines.pdf.theme import THEMES
    from app.engines.pdf_builder import _domain_label, _domain_theme

    theme_name = config.get("theme_name")
    if theme_name not in THEMES:
        theme_name = _domain_theme(domain)
    theme = DeckTheme(THEMES[theme_name])
    domain_label = _domain_label(domain)

    prs = Presentation()
    prs.slide_width, prs.slide_height = SLIDE_W, SLIDE_H

    n_rows = len(df) if df is not None else 0
    n_cols = len(df.columns) if df is not None else 0

    def words(thing):
        return in_words(thing, df.columns) if df is not None else thing

    from app.engines.story_engine import lead_finding
    executive_summary = words(executive_summary)
    findings, recommendations = (words(list(findings or [])),
                                 words(list(recommendations or [])))
    top_insights = words(list(top_insights or []))
    lead = lead_finding(top_insights)
    lead = (getattr(lead, "problem", "") or getattr(lead, "title", "")
            if lead is not None else "")

    _title_slide(prs, theme, config, domain_label, n_rows, n_cols, lead)
    _opening_slide(prs, theme, kpis, domain_label, executive_summary,
                   findings)
    if top_insights:
        _findings_slides(prs, theme, top_insights)

    bands = list(getattr(predictive, "decision_bands", None) or [])
    if bands:
        _decision_slide(prs, theme, bands, getattr(predictive, "target", ""))

    if forecast is not None:
        _outlook_slide(prs, theme, forecast, theme_name)

    if chart_data:
        _chart_slides(prs, theme, [
            (words(entry[0]), entry[1], words(entry[2]))
            for entry in chart_data])

    _actions_slide(prs, theme, recommendations, top_insights)

    limits = [
        "Every figure is computed from the submitted dataset. Nothing is "
        "estimated from outside it.",
        "Where a published range is cited it is general industry guidance, "
        "not a licensed benchmark, and it moves with sector and region.",
        "Findings shown here cleared both statistical significance and a "
        "minimum effect size — a difference too small to act on is not "
        "reported however certain it is.",
    ]
    if predictive is not None and getattr(predictive, "model_choice", None):
        choice = predictive.model_choice
        limits.append(
            "The model was selected from {} candidates on cross-validated "
            "ranking quality; its operating threshold is {:.2f}, chosen "
            "rather than assumed.".format(
                len(choice.candidates or []), choice.threshold))
    _method_slide(prs, theme, limits)

    agency = named(config, "agency_name")
    _sign(prs, theme, agency, named(config, "mark"))
    # A blank template names its own author, and a client who opened the
    # file's properties read that person's name.
    about = prs.core_properties
    about.title = named(config, "title") or "Data Analysis Report"
    about.author = about.last_modified_by = (
        agency or named(config, "prepared_by"))
    about.subject = domain_label
    about.created = about.modified = datetime.now(timezone.utc).replace(
        tzinfo=None)

    out = io.BytesIO()
    prs.save(out)
    out.seek(0)
    return out.read()
