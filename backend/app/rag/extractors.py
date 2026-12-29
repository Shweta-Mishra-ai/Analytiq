"""
rag/extractors.py — turn any supported file into text passages.

Text-ish files are parsed locally. Images and video go through Gemini
(vision + File API) and come back as rich analyst descriptions, so they
become searchable text like everything else.

Every extractor returns a list of passages:
    {"text": str, "source": filename, "locator": "page 3" / "0:45–1:30" / ...}
"""
from __future__ import annotations

import io
import logging
import os
from typing import List, Optional

from app.ai.replies import NoModelAvailable, provider_failed
from app.config import config
from app.services.text import decode, usable

logger = logging.getLogger(__name__)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}
VIDEO_EXTS = {".mp4", ".mov", ".webm", ".avi", ".mkv"}
TEXT_EXTS = {".txt", ".md", ".log"}
TABLE_EXTS = {".csv", ".tsv", ".xlsx", ".xls", ".json"}

IMAGE_PROMPT = """You are a senior data analyst. Analyze this image thoroughly:
1. Describe what the image shows.
2. Transcribe ALL visible text, numbers, labels and table contents exactly.
3. If it contains a chart/graph: name the chart type, axes, series, and read
   out the approximate data values and the trend they show.
4. State 2-3 analytical takeaways.
Be factual — never invent values that are not visible."""

VIDEO_PROMPT = """You are a senior data analyst. Analyze this video:
1. Summarize what happens, segment by segment, with timestamps.
2. Transcribe any spoken narration or on-screen text/numbers.
3. If charts, dashboards or data appear: read out the metrics and values shown.
4. State the key analytical takeaways.
Be factual — never invent values that are not shown or said."""


def extract(filename: str, data: bytes, notes: Optional[List[str]] = None) -> List[dict]:
    """The passages in a file. ValueError says why it cannot be read, in
    words for the person who uploaded it. What was left out of a file that
    could be read is added to `notes`."""
    notes = [] if notes is None else notes
    ext = os.path.splitext(filename.lower())[1]
    if ext == ".pdf":
        return _pdf(filename, data, notes)
    if ext == ".docx":
        return _docx(filename, data)
    if ext in TEXT_EXTS:
        return _plain(filename, data)
    if ext in TABLE_EXTS:
        return _table(filename, data, notes)
    if ext in IMAGE_EXTS:
        return _image(filename, data)
    if ext in VIDEO_EXTS:
        return _video(filename, data, ext)
    raise ValueError("Files of this type{} cannot be read here. Upload a PDF, Word (.docx), "
                     "text, CSV, Excel, picture or video file.".format(f" ({ext})" if ext else ""))


# ── documents ────────────────────────────────────────────

def _pdf(name: str, data: bytes, notes: List[str]) -> List[dict]:
    from app.rag.pdf_text import pages_of
    pages = pages_of(data)
    out = [{"text": usable(text), "source": name, "locator": f"page {i}"}
           for i, text in enumerate(pages, 1) if text]
    blank = len(pages) - len(out)
    if not out:
        raise ValueError(
            "This PDF holds no text: its pages are pictures, as from a scanner. Run text "
            "recognition (OCR) on it first" + (
                ", or upload its pages as pictures." if config.gemini_api_key else "."))
    if blank:
        notes.append("{} of {} pages hold no text (they are blank, or pictures as from a "
                     "scanner) and cannot be searched.".format(blank, len(pages)))
    return out


def _docx(name: str, data: bytes) -> List[dict]:
    import docx
    from docx.table import Table
    try:
        blocks = list(docx.Document(io.BytesIO(data)).iter_inner_content())
    except Exception as e:
        logger.info("a Word file could not be opened: %s", e)
        raise ValueError("This Word document is damaged and cannot be opened.")
    parts = []
    # In the order of the document: a table belongs with the text above it.
    for block in blocks:
        if isinstance(block, Table):
            for row in block.rows:
                cells, seen = [], set()
                for c in row.cells:                  # a merged cell comes once per column
                    if c._tc not in seen:
                        seen.add(c._tc)
                        cells.append(c.text.strip())
                parts.append(" | ".join(cells))
        elif block.text.strip():
            parts.append(block.text)
    text = usable("\n".join(parts))
    return [{"text": text, "source": name, "locator": "document"}] if text.strip() else []


def _plain(name: str, data: bytes) -> List[dict]:
    text = usable(decode(data)[0])
    return [{"text": text, "source": name, "locator": "file"}] if text.strip() else []


# ── tables ────────────────────────────────────────────────

_MAX_TABLE_CHARS = 300_000
_MAX_SHEETS = 20


def _table(name: str, data: bytes, notes: List[str]) -> List[dict]:
    """A table, read as the dataset upload reads it: its encoding and
    separator are found, and every sheet of a workbook is included."""
    from app.engines.data_loader import load_file
    from app.services.uploads import FileShim
    first = load_file(FileShim(name, data))
    if not first.success:
        raise ValueError(first.error)
    sheets = first.sheet_names[:_MAX_SHEETS]
    if len(first.sheet_names) > len(sheets):
        notes.append("Only the first {} of {} sheets were read.".format(
            len(sheets), len(first.sheet_names)))
    if len(sheets) < 2:
        return [_table_passage(name, name, first.df, "table", notes)]
    out = []
    for i, sheet in enumerate(sheets):
        got = first if i == 0 else load_file(FileShim(name, data), sheet_name=i)
        if got.success:                               # an empty sheet has nothing to say
            out.append(_table_passage(name, f"{name}, sheet {sheet}", got.df,
                                      f"sheet {sheet}", notes))
    return out


def _table_passage(source: str, title: str, df, locator: str, notes: List[str]) -> dict:
    """What a table holds, in words. Every row names its columns: a passage
    taken from the middle of a printed table was numbers with nothing to say
    what they are."""
    parts = ["Table {}: {:,} rows, columns: {}".format(title, len(df),
                                                       ", ".join(map(str, df.columns)))]
    numbers = df.select_dtypes(include="number")
    if not numbers.empty:
        parts.append("Numeric summary:\n" + numbers.describe().round(2).to_string())
    rows, size = [], 0
    for i, row in enumerate(df.itertuples(index=False), 1):
        line = f"Row {i}: " + "; ".join(
            f"{c} = {v}" for c, v in zip(df.columns, row) if str(v) not in ("", "nan", "NaT", "None"))
        size += len(line)
        if size > _MAX_TABLE_CHARS:
            notes.append("{}: the first {:,} of {:,} rows can be searched. To analyse all of "
                         "them, upload the file as a dataset.".format(title, len(rows), len(df)))
            break
        rows.append(line)
    parts.append("\n".join(rows))
    return {"text": usable("\n\n".join(parts)), "source": source, "locator": locator}


# ── media via Gemini ─────────────────────────────────────

_NOT_NOW = ("The AI model that reads {what}s did not answer. Please try again in a few minutes. "
            "If it keeps happening, the {what} may be damaged or of a kind it cannot read.")


def _require_gemini() -> None:
    if not config.gemini_api_key:
        logger.info("a picture or video was refused: GEMINI_API_KEY is not set")
        raise NoModelAvailable("Reading pictures and videos is not switched on for this "
                               "workspace.")


def _image(name: str, data: bytes) -> List[dict]:
    _require_gemini()
    from app.ai import gemini_client
    picture = gemini_client.photo(data)
    try:
        text = gemini_client.generate_text([IMAGE_PROMPT, picture], max_output_tokens=8192,
                                           timeout_sec=120).strip()
    except Exception as e:
        provider_failed("Gemini", e)
        raise NoModelAvailable(_NOT_NOW.format(what="picture"))
    if not text:
        raise ValueError("Nothing could be read in this picture.")
    return [{"text": usable(f"[Image analysis of {name}]\n{text}"),
             "source": name, "locator": "image"}]


def _video(name: str, data: bytes, ext: str) -> List[dict]:
    """Native video understanding via the Gemini File API
    (covers visuals, on-screen text and audio narration)."""
    _require_gemini()
    from app.ai import gemini_client
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        tmp.write(data)
        path = tmp.name
    try:
        vfile = gemini_client.upload_file(path, timeout_sec=300)
        try:
            text = gemini_client.generate_text([VIDEO_PROMPT, vfile], max_output_tokens=8192,
                                               timeout_sec=180).strip()
        finally:
            gemini_client.delete_file(vfile.name)
    except Exception as e:
        provider_failed("Gemini", e)
        raise NoModelAvailable(_NOT_NOW.format(what="video"))
    finally:
        os.unlink(path)
    if not text:
        raise ValueError("Nothing could be made out in this video.")
    return [{"text": usable(f"[Video analysis of {name}]\n{text}"),
             "source": name, "locator": "video"}]
