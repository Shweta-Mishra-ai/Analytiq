"""
engines/imprint.py — whose name a document carries.

A report goes out under the name of whoever prepared it, and that is
theirs to say. Where they have said nothing, nothing stands in its
place: ours used to, on the cover, on every page, in the footer, in the
speaker notes and in the file's own name, and the plan that sold "your
name on the report, not ours" changed one line of it.

What the free plan carries is said here once, so that a builder either
prints it or does not. The builders are told; they never ask what plan
anybody is on.
"""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

# At the foot of every page of a document made on the free plan.
MARK = "Made with Analytiq"


def named(config: dict, key: str) -> str:
    """A name out of the report's settings, on one line, or ""."""
    return " ".join(str(config.get(key) or "").split())


def prepared_for(client: str, when: str = "", by: str = "") -> str:
    """"Prepared for Acme by S. Mishra on 4 May", with whatever of that
    is known. "Prepared for Client" is a form nobody filled in."""
    said = "Prepared"
    if client:
        said += " for {}".format(client)
    if by:
        said += " by {}".format(by)
    if when:
        said += " on {}".format(when)
    return said


def pdf_info(title: str, author: str) -> dict:
    """What a PDF says about itself in a reader's title bar and in its
    properties, where a client looks to see who made it."""
    return {"/Title": title, "/Author": author}
