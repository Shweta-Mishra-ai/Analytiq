"""
services/text.py — text in a form every part of the app can hold.

Two characters break things far from where they came in: NUL, which Postgres
refuses, and half of a surrogate pair (an emoji cut in two), which cannot be
written as UTF-8, so no file, database or answer can hold it. Requests that
carry them are refused at the door (services/incoming.py); files that do are
cleaned as they are read.

Files also come in more than one encoding. Read with the wrong one, a file
does not fail: it loads as other characters.
"""
from __future__ import annotations

import codecs
import logging
import os
import re
from typing import Any, Optional

logger = logging.getLogger(__name__)

UNUSABLE = re.compile("[\x00\ud800-\udfff]")
# What JSON must contain to hold such a character: its escaped form, or a
# surrogate written out as if it were a character of its own.
IN_JSON = re.compile(rb"\\u(?:0000|[dD][89a-fA-F])|\xed[\xa0-\xbf]")
_CONTROL = re.compile("[\x00-\x1f\x7f\ud800-\udfff]")
_MAX_NAME = 200


def usable(s: str) -> str:
    """`s` with every character nothing can store shown as "\ufffd"."""
    return UNUSABLE.sub("\ufffd", s)


def cleaned(value: Any) -> Any:
    """`usable` applied to every string in lists and dicts, keys included."""
    if isinstance(value, str):
        return usable(value)
    if isinstance(value, list):
        return [cleaned(v) for v in value]
    if isinstance(value, dict):
        return {cleaned(k): cleaned(v) for k, v in value.items()}
    return value


def file_name(name: Optional[str], default: str) -> str:
    """The name of an uploaded file, fit to store, to show and to put in a
    header: the last part of a path, without control characters, and not
    longer than a file system allows (the extension is kept)."""
    name = (name or "").replace("\\", "/").rsplit("/", 1)[-1]
    name = _CONTROL.sub("", name).strip()
    if len(name) > _MAX_NAME:
        stem, ext = os.path.splitext(name)
        ext = ext[:20]
        name = stem[:_MAX_NAME - len(ext)] + ext
    return name or default


def marked_encoding(data: bytes) -> Optional[str]:
    """The Unicode encoding a file's byte-order mark names, if it has one.
    Excel's "Unicode Text", the usual way to export Hindi from it, is
    UTF-16 with a mark."""
    if data.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
        return "utf-32"
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return "utf-16"
    if data.startswith(codecs.BOM_UTF8):
        return "utf-8-sig"
    return None


def decode(data: bytes) -> tuple[str, str]:
    """A text file's content and the encoding it was read in: the one its
    mark names, else UTF-8 if it is valid UTF-8, else the Windows encoding
    older programs save in."""
    marked = marked_encoding(data)
    if marked:
        return data.decode(marked, "replace"), marked
    for encoding in ("utf-8", "cp1252"):
        try:
            return data.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1"), "latin-1"       # any bytes at all
