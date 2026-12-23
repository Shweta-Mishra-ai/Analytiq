"""
engines/pdf/document.py — from a list of sections to numbered pages.

The contents page and the body are made from the same list, so neither can
name a section the other does not have.
"""
from __future__ import annotations

import io
import logging
from typing import Callable, Dict, List, Sequence, Tuple

from reportlab.lib.pagesizes import A4
from reportlab.platypus import PageBreak

from app.engines.pdf.layout import FlowDoc
from app.engines.pdf.primitives import _toc
from app.engines.pdf.theme import page_template

logger = logging.getLogger(__name__)

# A heading, and what writes the section under it, heading included.
Part = Tuple[str, Callable[[list], object]]


def lay_out(parts: Sequence[Part], s: dict, T: dict, CW: float, canvasmaker,
            under: Dict[str, List[str]] | None = None) -> bytes:
    """The pages behind the cover, contents first.

    `under` lists what the contents indents beneath a section: its charts.
    Listed flat, each sat there as a peer of the executive summary.
    """
    under = under or {}

    def contents(page_index=None):
        """An entry is exactly the heading on its page, which is what its
        number is looked up by. One that printed nothing after all has no
        page, and is left out rather than listed without one."""
        entries = []
        for title, _ in parts:
            entries.append((title, 0))
            entries.extend((str(name), 1) for name in under.get(title, ()))
        if page_index:
            missing = [t for t, _ in entries if t not in page_index]
            if missing:
                logger.warning("listed in the contents and not in the "
                               "report: %s", ", ".join(missing))
            entries = [e for e in entries if e[0] in page_index]
        out, number = [], 0
        for title, level in entries:
            number += not level
            out.append((None if level else number, title, level))
        return out

    def assemble(toc, page_index, last_apart=False):
        # Exhibit numbers are handed out during assembly, and the story is
        # assembled more than once. Without this the second pass carried on
        # from where the first left off and opened at "Exhibit 7".
        s["_exhibit"] = {"n": 0}
        story: list = []
        _toc(story, s, T, toc, CW, pages=page_index)
        for i, (_, draw) in enumerate(parts):
            if last_apart and i and i == len(parts) - 1:
                story.append(PageBreak())
            draw(story)
        return story

    def document(buffer, snug=1.0):
        doc = FlowDoc(buffer, pagesize=A4, snug=snug)
        doc.addPageTemplates([page_template(T)])
        return doc

    def tried(toc, snug=1.0, last_apart=False):
        probe = document(io.BytesIO(), snug)
        probe.build(assemble(toc, {}, last_apart))
        return probe

    # The first pass finds out where each heading lands and is thrown away.
    # A contents row is as high with a page number as without one, so the
    # last pass breaks its pages where the first did.
    toc, page_index, snug, last_apart = contents(), {}, 1.0, False
    try:
        for _ in range(2):
            probe = tried(toc)
            page_index = probe.section_pages
            found = contents(page_index)
            if len(found) == len(toc):
                break
            # A shorter contents can move what follows it up a page, so
            # the pages are looked up again.
            toc = found
        # Three reports in ten ended on a page with one note on it. The
        # blocks move closer together where that is enough to do without.
        for closer in (0.75, 0.5) if probe.ends_badly else ():
            shorter = tried(toc, closer)
            if shorter.pages < probe.pages:
                page_index, snug = shorter.section_pages, closer
                break
        else:
            # Where it is not, the last section goes over as one piece:
            # half a page with a heading ends a report, three lines do not.
            if probe.ends_badly and len(parts) > 1:
                apart = tried(toc, last_apart=True)
                if apart.pages == probe.pages:
                    page_index, last_apart = apart.section_pages, True
    except Exception:
        # A contents without page numbers still lists the sections; a
        # failed report does not.
        logger.warning("could not resolve contents page numbers",
                       exc_info=True)

    out = io.BytesIO()
    document(out, snug).build(assemble(toc, page_index, last_apart),
                              canvasmaker=canvasmaker)
    return out.getvalue()
