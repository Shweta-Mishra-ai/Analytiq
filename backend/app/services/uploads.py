"""
services/uploads.py — taking a file in, the same way for every route.

A file used to be read into memory as soon as it had arrived, and only then
wait its turn, so every waiting upload held its file in memory and the limit
on heavy jobs limited nothing. Now it stays on disk, where the framework put
it, until its turn comes:

    file = received(upload, "upload.csv", config.max_file_mb)    # name, size
    check_storage(owner, file.size)                              # quota, disk
    with heavy_job("upload", owner):
        store_table(owner, file.name, file.read())
"""
from __future__ import annotations

import io
import logging
from contextlib import contextmanager

import pandas as pd
from fastapi import HTTPException, Request, UploadFile

from app.ai import writer
from app.ai.replies import NoModelAvailable
from app.services.incoming import MB, too_large
from app.services.text import file_name

logger = logging.getLogger(__name__)


class Received:
    """An uploaded file, not yet in memory."""

    def __init__(self, name: str, size: int, file):
        self.name = name
        self.size = size
        self._file = file

    def read(self) -> bytes:
        self._file.seek(0)
        return self._file.read()


def received(upload: UploadFile, default_name: str, limit_mb: int) -> Received:
    f = upload.file
    size = f.seek(0, io.SEEK_END)
    if size is None:                 # SpooledTemporaryFile before Python 3.11
        size = f.tell()
    if size > limit_mb * MB:
        raise HTTPException(413, too_large(limit_mb))
    return Received(file_name(upload.filename, default_name), size, f)


class FileShim:
    """A file's bytes as the object load_file expects: .name, .size, .read,
    .seek."""

    def __init__(self, filename: str, data: bytes):
        self.name = filename
        self.size = len(data)
        self._buf = io.BytesIO(data)

    def read(self, *a):
        return self._buf.read(*a)

    def seek(self, *a):
        return self._buf.seek(*a)

    def __getattr__(self, item):
        return getattr(self._buf, item)


def guard_upload(filename: str, data: bytes) -> None:
    """Refuse a file whose bytes are not what its name says, that carries
    macros or a compression bomb, or that the virus scanner flags."""
    from app.services.upload_guard import UploadRejected, check
    try:
        check(filename, data)
    except UploadRejected as e:
        raise HTTPException(e.status, str(e))


def store_table(owner: str, name: str, data: bytes, sheet="0"):
    """Check, parse and store a data file: (its details, the table). Holds
    several times the file's size in memory: call it in a heavy-job slot."""
    from app.engines.data_loader import load_file
    from app.engines.data_validator import validate_dataframe, validate_file_size
    from app.services.dataset_store import store
    ok, msg = validate_file_size(len(data))
    if not ok:
        raise HTTPException(413, msg)
    guard_upload(name, data)
    result = load_file(FileShim(name, data), sheet_name=int(sheet) if sheet.isdigit() else sheet)
    if not result.success or result.df is None:
        raise HTTPException(422, result.error or "Could not parse file.")
    validation = validate_dataframe(result.df)
    if not validation.is_valid:
        raise HTTPException(422, "; ".join(validation.errors))
    meta = store.create(
        owner, result.df, name, size_mb=len(data) / MB,
        sheet_names=result.sheet_names or [],
        warnings=(result.warnings or []) + (validation.warnings or []))
    return meta, result.df


def store_extracted(owner: str, name: str, size: int, df: pd.DataFrame, source: str,
                    warnings: list[str]):
    """The same for a table an AI model read from a picture or a video."""
    from app.engines.data_validator import validate_dataframe
    from app.engines.sheet_layout import without_totals
    from app.services.dataset_store import store
    from app.services.table_extractor import ExtractionError
    # A photographed bill or register ends in a total as a rule.
    warnings = list(warnings)
    df = without_totals(df, warnings)[0]
    validation = validate_dataframe(df)
    if not validation.is_valid:
        raise ExtractionError("Extracted table is not usable: " + "; ".join(validation.errors))
    meta = store.create(
        owner, df, f"{name} (extracted)", size_mb=size / MB,
        warnings=[f"Values were transcribed from {source} by AI — "
                  "spot-check critical numbers against the original."]
        + warnings + (validation.warnings or []))
    return meta, df


@contextmanager
def read_by_ai(request: Request, owner: str):
    """Around a picture or video that an AI model reads: it costs credits,
    unless nothing came of it. A ValueError says the file is the problem.
    Asked first whether there is such a model, or a client without credits
    would be told to buy some for nothing."""
    from app.services.auth import is_admin
    from app.services.credits import charging
    try:
        writer.need_picture_reader()
        with charging(owner, "ai_reading", is_admin(request)) as paid:
            try:
                yield
            except ValueError:
                paid.no_answer()
                raise
    except NoModelAvailable as e:
        raise HTTPException(503, str(e))
