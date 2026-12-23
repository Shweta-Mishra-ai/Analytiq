"""
engines/pdf/layout.py — how a report fills its pages.

Every section used to open on a page of its own, and every chart to take
one, whatever was in them. Of 607 pages built from thirty kinds of data,
210 were less than half full.

Nothing in here starts a page. Blocks follow one another, and one moves on
only when it cannot begin where it is. What makes that look intended:

    Gap        space between two blocks, and none at the top of a page
    Lead       a heading stays with the start of what it introduces
    FlowTable  a table is cut between rows, under its header, never so that
               one row is left by itself; its notes go where it ends, and
               its name goes with it to the next page
    Card       a finding: a table that carries its title over the cut
    Panel      a tinted box of prose is cut like prose
    Picture    a chart keeps the proportions it was drawn in
    Exhibit    a chart gives up some of its height before it gives up the
               page
    FlowDoc    the document that applies the second of these by itself, and
               knows on which page each heading came to rest
"""
from __future__ import annotations

import io
import logging

from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (
    ActionFlowable, BaseDocTemplate, Flowable, Image, KeepTogether,
    Paragraph as _RLParagraph, Spacer, Table,
)

logger = logging.getLogger(__name__)

# Any height at all: what a block is asked to wrap in when the question is
# how tall it would like to be.
_ANY = 0xfffffff
_FUZZ = 1e-6


# ══════════════════════════════════════════════════════════
#  MEASURING
# ══════════════════════════════════════════════════════════

def _height(item, canv, width: float) -> float:
    """How tall a block is with all the room it wants."""
    if isinstance(item, KeepTogether):
        return stack(item._content, canv, width)
    return item.wrapOn(canv, width, _ANY)[1]


def stack(items, canv, width: float) -> float:
    """The height of blocks one under the other, the way a frame sets them:
    the space between two is the larger of what each asked for."""
    total, after, first = 0.0, 0.0, True
    for item in items:
        if hasattr(item, "frameAction") or getattr(item, "locChanger", 0):
            continue
        h = _height(item, canv, width)
        if h <= _FUZZ:
            continue
        total += h
        if not first:
            total += max(item.getSpaceBefore() - after, 0)
        first = False
        after = item.getSpaceAfter()
        total += after
    return total - after


def least(item, canv, width: float, page: float) -> float:
    """The least room a block can begin in, on a page this tall."""
    own = getattr(item, "least", None)
    if callable(own):
        return own(canv, width, page)
    whole = _height(item, canv, width)
    if isinstance(item, KeepTogether):
        if whole <= page or len(item._content) < 2:
            return whole
        head, body = item._content[0], item._content[1]
        return (_height(head, canv, width)
                + least(body, canv, width, page))
    if isinstance(item, _RLParagraph):
        # Three lines are not cut: that would leave one of them alone.
        lead = item.style.leading
        return whole if whole <= 3 * lead + _FUZZ else 2 * lead
    return whole


def _set(items, canv, width: float, top: float):
    """Draw blocks one under the other from `top` down, spaced as `stack`
    measures them."""
    after, first = 0.0, True
    for item in items:
        h = item.wrapOn(canv, width, _ANY)[1]
        if h <= _FUZZ:
            continue
        if not first:
            top -= max(item.getSpaceBefore() - after, 0)
        first = False
        top -= h
        item.drawOn(canv, 0, top)
        after = item.getSpaceAfter()
        top -= after


def _page_of(block) -> float:
    """How tall the frame is that this block is being set in."""
    frame = getattr(block, "_frame", None)
    return float(getattr(frame, "_height", 0) or 0)


def _at_top(block) -> bool:
    return bool(getattr(getattr(block, "_frame", None), "_atTop", False))


# ══════════════════════════════════════════════════════════
#  SPACE AND RULES
# ══════════════════════════════════════════════════════════

def said(items) -> str:
    """Every word in these blocks, whatever they are nested in."""
    out = []
    for item in items:
        if isinstance(item, str):
            out.append(item)
        elif getattr(item, "text", None):
            out.append(str(item.text))
        elif isinstance(item, Table):
            for row in item._cellvalues:
                for cell in row:
                    out.append(said(cell if isinstance(cell, (list, tuple))
                                    else [cell]))
        elif getattr(item, "_content", None):
            out.append(said(item._content))
    return " ".join(out)


class Gap(Spacer):
    """Space between two blocks.

    A Spacer is a block like any other: pushed over the end of a page it
    lands at the top of the next, and that page starts lower than its
    neighbour. This one is nothing there, and takes what is left when the
    page has less than it wants.
    """

    def __init__(self, height: float):
        super().__init__(1, height)

    def wrap(self, aW, aH):
        if _at_top(self):
            return self.width, 0
        return self.width, max(min(self.height, aH), 0)


class SectionRule(Flowable):
    """The line a section opens with: a hairline, and a short stroke of the
    accent where the eye starts."""

    keepWithNext = 1

    def __init__(self, accent: str, line: str, before: float = 0,
                 after: float = 6, stroke: float = 52):
        super().__init__()
        self._accent, self._line = HexColor(accent), HexColor(line)
        self.spaceBefore, self.spaceAfter = before, after
        self._stroke = stroke

    def wrap(self, aW, aH):
        self.width, self.height = aW, 2
        return aW, 2

    def draw(self):
        c = self.canv
        c.saveState()
        c.setStrokeColor(self._line)
        c.setLineWidth(0.6)
        c.line(0, 1, self.width, 1)
        c.setStrokeColor(self._accent)
        c.setLineWidth(2)
        c.line(0, 1, min(self._stroke, self.width), 1)
        c.restoreState()


# ══════════════════════════════════════════════════════════
#  BLOCKS THAT HOLD TOGETHER
# ══════════════════════════════════════════════════════════

class KeepWholeIfItFits(KeepTogether):
    """Keep a block whole — unless it is taller than the page.

    `KeepTogether` is unconditional: when its content cannot fit in the
    space that is left it moves the whole block to a fresh page, and when
    the content cannot fit on a *page* it still moves it, then overflows.
    That is what stranded a section heading. `Workforce Analytics Review
    — Findings` was kept together with the first finding card; the card
    ran longer than one page, so it jumped to the next page as an
    indivisible unit while the heading and its subtitle — small enough to
    fit — stayed behind. The reader turned to a page carrying a title and
    nothing else, and the report looked like it had failed to generate.

    A block that cannot fit on any page has no business being atomic, so
    this dissolves it and lets the tables inside split by row. Everything
    that does fit keeps the original behaviour exactly.
    """

    def split(self, aW, aH):
        if getattr(self, "_wrapInfo", None) != (aW, aH):
            self.wrap(aW, aH)
        frame = getattr(self, "_frame", None)
        page = getattr(frame, "_height", None)
        if page and self._H > page:
            return self._content[:]
        return super().split(aW, aH)


class _Block(KeepTogether):
    """Blocks that are placed one by one, after one decision about all of
    them: here, or on the next page."""

    def wrap(self, aW, aH):
        self._H = stack(self._content, self.canv, aW)
        self._H0 = 0
        self._wrapInfo = aW, aH
        # Never drawn as one, so that each piece is seen by the document
        # as it lands: that is where the contents page gets its numbers.
        return aW, 0xffffff

    def _placed(self, here: bool) -> list:
        opening = (self.NullActionFlowable if here or _at_top(self)
                   else self.FrameBreak)
        return [opening()] + self._content[:]


class Lead(_Block):
    """A heading, and the start of what it introduces.

    Kept whole with it, a table of twenty rows went to the next page and
    took the heading along, and the page before stayed as empty as the
    table was long. A heading needs company, not all of it: two lines, a
    few rows, or a chart.
    """

    def least(self, canv, width, page):
        *head, body = self._content
        if not head:
            return least(body, canv, width, page)
        gap = max(body.getSpaceBefore(), head[-1].getSpaceAfter())
        return (stack(head, canv, width) + gap
                + least(body, canv, width, page))

    def split(self, aW, aH):
        self.wrap(aW, aH)
        page = _page_of(self) or aH
        return self._placed(
            self._H <= aH + _FUZZ
            or self.least(self.canv, aW, page) <= aH + _FUZZ)


# ══════════════════════════════════════════════════════════
#  PICTURES
# ══════════════════════════════════════════════════════════

class Picture(Image):
    """A chart at the proportions it was drawn in, and no larger.

    Charts were printed into a box of one shape whatever theirs was, so a
    ranking of fifteen shops came out squashed and a heatmap stretched.
    The size in inches comes from the file, so that ten-point type in the
    chart is ten points on the page.
    """

    # What a picture that cannot be drawn again may lose before the words
    # in it stop being readable.
    SMALLEST = 0.8

    def __init__(self, png: bytes, width: float, most_high: float = 0):
        self._png, self._wide = png, width
        self._show(png)
        self._shown = png
        if most_high and self.drawHeight > most_high:
            self._scale_to(most_high)
        self._full = (self.drawWidth, self.drawHeight)
        again = float(getattr(png, "least", 0) or 0) * 72 * self._ratio
        self.least_high = min(self._full[1],
                              again or self._full[1] * self.SMALLEST)

    def _show(self, png: bytes):
        super().__init__(io.BytesIO(png))
        from PIL import Image as _PILImage
        with _PILImage.open(io.BytesIO(png)) as im:
            wide, high = im.size
            dpi = im.info.get("dpi") or (0, 0)
            self.said = str(im.info.get("Title") or "")
        natural = (wide / float(dpi[0]) * 72 if dpi[0] and dpi[0] > 80
                   else self._wide)
        self._ratio = min(1.0, self._wide / max(natural, 1))
        self.drawWidth = natural * self._ratio
        self.drawHeight = self.drawWidth * high / max(wide, 1)
        # Against the edge the words start from, like everything else.
        self.hAlign = "LEFT"

    def _scale_to(self, height: float):
        self.drawWidth *= height / self.drawHeight
        self.drawHeight = height

    def fit(self, height: float = 0):
        """Make it as tall as this, or as tall as it likes to be.

        A chart that knows how is drawn again: the bars get thinner and
        the words stay the size they were. Scaled down, its type shrank
        with it, and it stood narrower than its neighbours.
        """
        if self._shown is not self._png:
            self._shown = self._png
            self._show(self._png)
        self.drawWidth, self.drawHeight = self._full
        if not height or height >= self.drawHeight - 0.5:
            return
        again = getattr(self._png, "at", None)
        shorter = again(height / 72 / self._ratio) if again else None
        if shorter:
            self._shown = shorter
            self._show(shorter)
        if self.drawHeight > height:
            self._scale_to(height)


class Exhibit(_Block):
    """A chart and what is said about it.

    In the room that is left it is set, in this order of preference: as it
    is; a little shorter, so that all of it stays together; with its
    reading running on to the next page; shorter still. Only then does it
    move on, and the page it leaves is short by less than the shortest
    chart.
    """

    COMFORTABLE = 0.8

    def __init__(self, picture: Picture, before=(), under=(), after=()):
        self._picture = picture
        self._core = [*before, picture, *under]
        super().__init__([*self._core, *after])

    def least(self, canv, width, page):
        self._picture.fit()
        core = stack(self._core, canv, width)
        return core - self._picture.drawHeight + self._picture.least_high

    def split(self, aW, aH):
        picture = self._picture
        picture.fit()
        self.wrap(aW, aH)
        whole = self._H
        core = stack(self._core, self.canv, aW)
        high, least_high = picture.drawHeight, picture.least_high
        for smallest in (max(self.COMFORTABLE * high, least_high),
                         least_high):
            for needed in (whole, core):
                room = high - (needed - aH)
                if room >= smallest:
                    # A hair under, so that rounding cannot push the last
                    # line of it over the edge.
                    if needed > aH:
                        picture.fit(room - 0.5)
                    return self._placed(True)
        return self._placed(False)


# ══════════════════════════════════════════════════════════
#  TABLES
# ══════════════════════════════════════════════════════════

class FlowTable(Table):
    """A table that can be cut, but not anywhere.

    Between rows, and with its header again on the next page. Not so that
    one row is left to itself on either side, and not for the sake of a
    few rows: a table that would begin in the last strip of a page begins
    on the next one, and what it leaves is no larger than that strip.

    What is said under a table belongs to its end. Set as a block of its
    own, a source or a note turned up alone at the top of the next page.
    What it is called stands over it by itself, except where it starts a
    page: there it is said again, or a page opened with rows of numbers
    and nothing to say of what.
    """

    # The part of a page that may stay empty rather than cut a table, and
    # rather than cut one short enough to be read as one thing.
    STRIP = 0.16
    SHORT, STRIP_FOR_SHORT = 8, 0.25
    # Between the last row and what is said under it.
    UNDER = 3.0

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.foot: list = []
        self._foot_high = 0.0
        # Its name, for the pages it starts: this one if it lands at the
        # top, and the next if it is cut.
        self.overleaf = None
        self.called = None
        self._name_high = 0.0

    def call(self, heading, cut_only: bool = True):
        """Give it a name to carry: the text and the look of `heading`."""
        style = ParagraphStyle("overleaf", parent=heading.style, fontSize=8.5,
                               leading=11, spaceBefore=0, spaceAfter=4,
                               keepWithNext=0)
        again = type(heading)
        self.called = again(heading.text + ", continued", style)
        if not cut_only:
            self.overleaf = again(heading.text, style)

    def _head(self) -> int:
        rows = self.repeatRows
        return rows if isinstance(rows, int) else len(rows)

    def wrap(self, aW, aH):
        wide, high = super().wrap(aW, aH)
        self._foot_high = (self.UNDER + stack(self.foot, self.canv, wide)
                           if self.foot else 0.0)
        self._rows_high = high
        self._name_high = 0.0
        if self.overleaf is not None and _at_top(self):
            self._name_high = (_height(self.overleaf, self.canv, wide)
                               + self.overleaf.getSpaceAfter())
        return wide, high + self._foot_high + self._name_high

    def draw(self):
        canv = self.canv
        if self._name_high:
            _set([self.overleaf], canv, self._width,
                 self._foot_high + self._rows_high + self._name_high)
        canv.saveState()
        canv.translate(0, self._foot_high)
        super().draw()
        canv.restoreState()
        if self.foot:
            _set(self.foot, canv, self._width, self._foot_high - self.UNDER)

    def least(self, canv, width, page):
        whole = self.wrapOn(canv, width, _ANY)[1]
        heights, head = self._rowHeights, self._head()
        begun = sum(heights[:head + 2])
        if whole <= page and len(heights) - head <= 3:
            return whole
        # Rows taller than a page are cut inside, so any room will do.
        if begun > page:
            return 0.0
        short = whole <= page and len(heights) - head <= self.SHORT
        strip = max(self.STRIP, self.STRIP_FOR_SHORT if short else 0)
        return min(whole, max(begun, strip * page))

    def _rows_here(self, room: float) -> int:
        """How many rows go into this much room, if the table is cut."""
        heights, head = self._rowHeights, self._head()
        body = len(heights) - head
        here, used = 0, sum(heights[:head])
        while here < body and used + heights[head + here] <= room + _FUZZ:
            used += heights[head + here]
            here += 1
        # Every row can fit and what is said under them not. The last two
        # rows go with it.
        if here > 2 and body - here < 2:
            here = max(2, body - 2)
        return min(here, body - 1)

    def split(self, aW, aH):
        top, page, canv = _at_top(self), _page_of(self) or aH, self.canv
        if not top and self.least(canv, aW, page) > aH + _FUZZ:
            return []
        self.canv = canv
        self.wrap(aW, aH)
        aH -= self._name_high
        here = self._rows_here(aH)
        # Inside a row only when a whole page is not enough for it.
        self.splitInRow = 1 if top and here < 1 else 0
        if here < 1 and not top:
            return []
        room = (aH if here < 1 else
                sum(self._rowHeights[:self._head() + here]) + _FUZZ)
        parts = super().split(aW, room)
        if len(parts) == 2:
            parts[0].overleaf = self.overleaf
            parts[1].foot = self.foot
            parts[1].overleaf = parts[1].called = self.called
        return parts


class Card(FlowTable):
    """A finding. Its title goes with it to the next page, and it is cut
    only where moving all of it would leave a fifth of a page empty."""

    STRIP = STRIP_FOR_SHORT = 0.22


class Panel(Table):
    """A tinted box holding prose, cut like prose when the page ends and
    not for the sake of a few lines."""

    STRIP = 0.12

    def least(self, canv, width, page):
        _, whole = self.wrapOn(canv, width, _ANY)
        cell = self._cellvalues[0][0]
        first = cell[0] if isinstance(cell, (list, tuple)) else cell
        style = self._cellStyles[0][0]
        lines = (3 * first.style.leading + style.topPadding
                 + style.bottomPadding)
        return min(whole, max(lines, self.STRIP * page))

    def split(self, aW, aH):
        page, canv = _page_of(self) or aH, self.canv
        if not _at_top(self) and self.least(canv, aW, page) > aH + _FUZZ:
            return []
        self.canv = canv
        self.splitInRow = 1
        return super().split(aW, aH)


# ══════════════════════════════════════════════════════════
#  THE DOCUMENT
# ══════════════════════════════════════════════════════════

class FlowDoc(BaseDocTemplate):
    """The document the reports are set in.

    ReportLab only knows where a block landed once it has laid it out,
    which is why a contents with page numbers takes two passes: one to
    find out, one to print it. The pass is cheap next to the analysis, and
    the alternative is a contents that numbers the sections instead of
    locating them.
    """

    # The styles a table's name can be set in.
    HEADINGS = ("h2", "h3", "exh")
    # A last page with less on it than this looks like one that went wrong.
    TOO_LITTLE = 0.25

    def __init__(self, *args, snug: float = 1.0, **kw):
        """`snug` is how much of the space between blocks to keep."""
        super().__init__(*args, **kw)
        self.section_pages: dict = {}
        self.pages, self.used = 0, 0.0
        self._snug = snug

    def build(self, flowables, **kw):
        if self._snug != 1.0:
            for item in flowables:
                if isinstance(item, Gap):
                    item.height *= self._snug
                elif isinstance(item, SectionRule):
                    item.spaceBefore *= self._snug
        super().build(flowables, **kw)

    def afterFlowable(self, flowable):
        title = getattr(flowable, "_toc_title", None)
        if title and str(title) not in self.section_pages:
            self.section_pages[str(title)] = self.page
        if isinstance(flowable, ActionFlowable):
            return
        # How far down the page this left it, for the last of them.
        frame = self.frame
        self.pages = self.page
        self.used = 1 - (frame._y - frame._y1p) / max(frame._aH, 1)

    @property
    def ends_badly(self) -> bool:
        return self.pages > 2 and self.used < self.TOO_LITTLE

    def handle_keepWithNext(self, flowables):
        """Headings, and the block under them, as one Lead.

        ReportLab's own version stops at anything that is itself a group,
        so a heading above a finding or a chart was kept with nothing.
        """
        def introduces(item, after_heading):
            return (bool(item.getKeepWithNext())
                    or (after_heading and isinstance(item, Spacer)
                        and not getattr(item, "locChanger", 0)))

        n = 0
        while (n < len(flowables) and flowables[n] is not None
               and introduces(flowables[n], n > 0)):
            n += 1
        if not n:
            return
        if (n < len(flowables) and flowables[n] is not None
                and not isinstance(flowables[n], ActionFlowable)
                and not getattr(flowables[n], "locChanger", 0)):
            n += 1
        run = flowables[:n]
        # The last one too, when it is a heading with nothing after it:
        # placed, it asked for company again, thousands of times over.
        for item in run if introduces(run[-1], False) else run[:-1]:
            item.keepWithNext = 0
        table = run[-1]
        if type(table) is FlowTable and table.called is None:
            heading = next((item for item in reversed(run[:-1])
                            if isinstance(item, _RLParagraph)
                            and item.style.name in self.HEADINGS), None)
            if heading is not None:
                table.call(heading)
        flowables[:n] = [Lead(run)]
