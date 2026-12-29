"""
rag/pdf_text.py — the text of a PDF, read in a process of its own.

PDFium, which does the reading, may only be used by one thread at a time,
and it is a large program in C++ working on files made by strangers. Called
inside the server, two PDFs uploaded at the same moment ended the whole
server for every client (a segmentation fault). In its own process a PDF can
at worst fail by itself, and one that never finishes can be stopped. The
process is given none of the server's settings, which hold its keys.

Run as a program, it reads a PDF from standard input and writes the text of
its pages to standard output as JSON.
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import sys

logger = logging.getLogger(__name__)

TIMEOUT_SEC = 120
_MEMORY_BYTES = 3 * 2 ** 30
# What a program needs to start; nothing of the app's own settings.
_ENVIRONMENT = ("PATH", "LD_LIBRARY_PATH", "SYSTEMROOT", "HOME", "LANG", "TMPDIR", "PYTHONPATH")

DAMAGED = "This PDF is damaged and cannot be opened."
PROTECTED = ("This PDF is protected with a password. Save a copy without the password and "
             "upload that.")


def pages_of(data: bytes) -> list[str]:
    """The text on each page. ValueError says why a PDF cannot be read, in
    words for the person who uploaded it."""
    env = {k: os.environ[k] for k in _ENVIRONMENT if k in os.environ}
    try:
        # The program is this file, run by this same Python: nothing in the
        # command comes from the upload.
        done = subprocess.run([sys.executable, os.path.abspath(__file__)], input=data,
                              capture_output=True, timeout=TIMEOUT_SEC, env=env)
    except subprocess.TimeoutExpired:
        logger.warning("a PDF of %d bytes was not read in %d s", len(data), TIMEOUT_SEC)
        raise ValueError("This PDF takes too long to read. Split it into smaller files and "
                         "upload those.")
    if done.returncode:
        # A crash, or out of memory: the file, not the server.
        logger.warning("reading a PDF of %d bytes ended with %s: %s", len(data),
                       done.returncode, done.stderr[-500:].decode("utf-8", "replace"))
        raise ValueError(DAMAGED)
    answer = json.loads(done.stdout)
    if "error" in answer:
        raise ValueError(answer["error"])
    return answer["pages"]


def _limit_memory() -> None:
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (_MEMORY_BYTES, _MEMORY_BYTES))
    except (ImportError, ValueError, OSError):
        logger.debug("no memory limit on this system", exc_info=True)


def _read(data: bytes) -> dict:
    import pypdfium2 as pdfium
    import pypdfium2.raw as raw
    try:
        doc = pdfium.PdfDocument(data)
    except pdfium.PdfiumError as e:
        locked = e.err_code in (raw.FPDF_ERR_PASSWORD, raw.FPDF_ERR_SECURITY)
        return {"error": PROTECTED if locked else DAMAGED}
    pages = []
    for i in range(len(doc)):
        try:
            page = doc[i]
            content = page.get_textpage()
            pages.append((content.get_text_bounded() or "").strip())
            content.close()
            page.close()
        except pdfium.PdfiumError:
            logger.debug("page %d cannot be read", i + 1, exc_info=True)
            pages.append("")
    return {"pages": pages}


if __name__ == "__main__":
    _limit_memory()
    # Half of an emoji comes out of some PDFs; it cannot be written as UTF-8.
    sys.stdout.write(json.dumps(_read(sys.stdin.buffer.read())))
