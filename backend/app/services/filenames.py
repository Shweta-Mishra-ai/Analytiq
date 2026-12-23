"""
services/filenames.py — what a downloaded file is called.

A name says whose the file is and what is in it, because it sits in a
client's inbox next to everybody else's. They were all called
"analytiq_report.pdf": every client got the same name, and it was ours.

Names people type are in any script and may hold anything, and a
response header holds neither: it is Latin-1, and a quote in the name
ends it early. So the header carries both a plain spelling for anything
old and the real one (RFC 6266).
"""
from __future__ import annotations

import logging
import os
import re
import unicodedata
from datetime import datetime
from urllib.parse import quote

logger = logging.getLogger(__name__)

# What Windows refuses in a name, and control characters. A file made
# here is opened somewhere else.
_REFUSED = re.compile(r'[\\/:*?"<>|\x00-\x1f\x7f\u2028\u2029]+')
_RESERVED = re.compile(r"(?i)^(con|prn|aux|nul|com\d|lpt\d)$")
MAX_STEM = 110


def safe_stem(text: str) -> str:
    """`text` as the part of a file name before the dot, or ""."""
    stem = " ".join(_REFUSED.sub(" ", str(text or "")).split())
    stem = stem[:MAX_STEM].strip(" .")
    return "_" + stem if _RESERVED.match(stem) else stem


def named(*parts: str, ext: str, dated: bool = True) -> str:
    """"Acme - FY24 Review - 2026-05-04.pdf", from whichever of `parts`
    there are."""
    said = []
    for part in parts:
        stem = safe_stem(part)
        if stem and stem.casefold() not in (s.casefold() for s in said):
            said.append(stem)
    day = datetime.now().strftime("%Y-%m-%d")
    room = MAX_STEM - (len(day) + 3 if dated else 0)
    stem = " - ".join(said)[:room].strip(" .-") or "Report"
    return "{}.{}".format(" - ".join([stem] + [day] * dated), ext)


def without_extension(filename: str) -> str:
    return os.path.splitext(os.path.basename(str(filename or "")))[0]


def disposition(filename: str, inline: bool = False) -> str:
    """The Content-Disposition for a file called `filename`."""
    stem, ext = os.path.splitext(filename)
    # "Café" is "Cafe" to a browser that reads only the first name; a
    # name with nothing left in it at all is worse than a plain word.
    plain = unicodedata.normalize("NFKD", stem).encode(
        "ascii", "ignore").decode()
    plain = " ".join(re.sub(r"[^A-Za-z0-9 ._()&+,-]", " ", plain).split())
    if not re.search(r"[A-Za-z]", plain):
        plain = "report"
    plain_ext = re.sub(r"[^A-Za-z0-9.]", "", ext)
    return "{}; filename=\"{}{}\"; filename*=UTF-8''{}".format(
        "inline" if inline else "attachment", plain, plain_ext,
        quote(filename, safe=""))
