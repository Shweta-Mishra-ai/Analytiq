"""
api/datasets.py — upload, preview, profile, clean, quality.
Mirrors pages 1 (Upload) and 2 (Data Quality) of the Streamlit app.
Every dataset is scoped to the authenticated client (`owner`).
"""
from __future__ import annotations

import io
import logging
import os
from typing import Literal

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from app.engines.data_cleaner import (DIALECTS, CleaningPolicy,
                                     auto_clean, get_cleaning_summary,
                                      table_name_from_filename)
from app.engines.data_loader import load_file
from app.engines.data_profiler import profile_dataset
from app.engines.dates import convert
from app.engines.readiness import assess_readiness, readiness_payload
from app.engines.data_validator import validate_dataframe, validate_file_size
from app.services import quota, retention
from app.services.auth import current_owner
from app.services.dataset_store import store
from app.services.integrity import bytes_digest
from app.services.load_control import Busy, Turns, admit, limited, one_at_a_time
from app.services.serialize import df_records, to_jsonable
from app.services.upload_limits import MB, receive

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/datasets", tags=["datasets"])

# Two files sent together would each find the last place on the plan free.
_adding = Turns()


def _add_dataset(owner: str, df, name: str, *, size_mb: float,
                 warnings: list, unusable: str = "", **about):
    """Every dataset an account gets starts here, wherever it came from.

    A photograph, a video and a database query used to be stored without
    asking what the plan allows, so the limits held for whoever uploaded
    a file and for nobody else.
    """
    # A database hands over text dates too. A file has been through this
    # already, and what it assumed is on the frame.
    told: list = []
    assumed = df.attrs.pop("dates_assumed", None) or convert(df, told)
    warnings = warnings + told
    validation = validate_dataframe(df)
    if not validation.is_valid:
        raise HTTPException(422, unusable + "; ".join(validation.errors))
    with _adding(owner):
        quota.check_new_dataset(owner, rows=len(df))
        return store.create(
            owner, df, name, size_mb=size_mb,
            warnings=warnings + (validation.warnings or []),
            date_order=assumed, **about)


class _UploadShim:
    """Adapts FastAPI UploadFile to the file-like object load_file expects
    (Streamlit's UploadedFile: .name, .size, .read, .seek)."""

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


def _process_upload(owner: str, filename: str, data: bytes, sheet: str) -> dict:
    """Heavy parsing/validation — runs in the threadpool, off the event loop."""
    # Asked again once the rows are counted. Asking first as well saves
    # somebody with no room from waiting for the whole file to be read.
    quota.check_new_dataset(owner)
    ok, msg = validate_file_size(len(data))
    if not ok:
        raise HTTPException(413, msg)

    shim = _UploadShim(filename, data)
    sheet_arg = int(sheet) if sheet.isdigit() else sheet
    result = load_file(shim, sheet_name=sheet_arg)
    if not result.success or result.df is None:
        raise HTTPException(422, result.error or "Could not parse file.")

    # Hashed from the bytes as received, before parsing — so the record
    # is of the file the client actually sent, not of our reading of it.
    meta = _add_dataset(
        owner, result.df, filename, size_mb=len(data) / MB,
        warnings=list(result.warnings or []),
        sheet_names=getattr(result, "sheet_names", None) or [],
        source_bytes=len(data), source_sha256=bytes_digest(data))
    return {"meta": to_jsonable(meta), "preview": df_records(result.df, 100)}


@router.post("/upload",
             dependencies=[Depends(admit("upload"), scope="function")])
async def upload_dataset(file: UploadFile = File(...), sheet: str = Query("0"),
                          owner: str = Depends(current_owner)):
    data = await receive(file, owner)
    return await run_in_threadpool(
        _process_upload, owner, file.filename or "upload.csv", data, sheet)


def _process_extract(owner: str, filename: str, data: bytes,
                     source: str) -> dict:
    """The table in a photo or a video, as a dataset like any other."""
    from app.services import table_extractor as tables

    ext = os.path.splitext(filename.lower())[1]
    if source == "video" and ext not in _VIDEO_EXTS:
        raise HTTPException(422, f"Unsupported video type '{ext}'. "
                             f"Use one of: {', '.join(sorted(_VIDEO_EXTS))}")

    # Before a model is asked, not after: a refusal must not cost the
    # account the request it took to reach it.
    quota.check_new_dataset(owner)
    with quota.tab(owner, "ai_requests") as bill:
        try:
            df, extraction_warnings = (
                tables.extract_table_from_video(filename, data, ext, bill)
                if source == "video" else
                tables.extract_table_from_image(filename, data, bill))
        except (tables.NothingCanReadIt, Busy) as e:
            raise HTTPException(503, str(e))
        except tables.ExtractionError as e:
            raise HTTPException(422, str(e))

        meta = _add_dataset(
            owner, df, f"{filename} (extracted)", size_mb=len(data) / MB,
            warnings=[f"Values were transcribed from {_A_SOURCE[source]} by "
                      "AI — spot-check critical numbers against the "
                      "original."] + extraction_warnings,
            unusable="Extracted table is not usable: ",
            source_bytes=len(data), source_sha256=bytes_digest(data))
    return {"meta": to_jsonable(meta), "preview": df_records(df, 100)}


_A_SOURCE = {"image": "an image", "video": "a video"}

_VIDEO_EXTS = {".mp4", ".mov", ".webm", ".avi", ".mkv"}


@router.post("/extract-from-image",
             dependencies=[Depends(limited("upload"))])
async def extract_from_image(file: UploadFile = File(...),
                              owner: str = Depends(current_owner)):
    """Photo/screenshot of a table → real dataset (full pipeline works)."""
    data = await receive(file, owner, media=True)
    return await run_in_threadpool(
        _process_extract, owner, file.filename or "image.png", data, "image")


@router.post("/extract-from-video",
             dependencies=[Depends(limited("upload"))])
async def extract_from_video(file: UploadFile = File(...),
                              owner: str = Depends(current_owner)):
    """Video showing a table/spreadsheet/dashboard → real dataset.
    Slower than image extraction: several stills are read, one after
    another, so this route can take up to a few minutes."""
    data = await receive(file, owner, media=True)
    return await run_in_threadpool(
        _process_extract, owner, file.filename or "video.mp4", data, "video")


@router.get("")
def list_datasets(owner: str = Depends(current_owner)):
    metas = store.list_meta(owner)
    due = retention.datasets_due(owner, metas)
    # When each one is deleted, 0 for one that is kept. Nothing said so,
    # and the first a customer knew of it was that their data had gone.
    return {"datasets": [{**to_jsonable(m), "removed_at": due[m.dataset_id]}
                         for m in metas]}


@router.get("/{ds_id}")
def get_dataset(ds_id: str, owner: str = Depends(current_owner)):
    meta = store.get_meta(owner, ds_id)
    if not meta:
        raise HTTPException(404, "Dataset not found")
    return {"meta": to_jsonable(meta)}


@router.delete("/{ds_id}")
def delete_dataset(ds_id: str, owner: str = Depends(current_owner)):
    if not store.delete(owner, ds_id):
        raise HTTPException(404, "Dataset not found")
    # A schedule on it could only fail from now on, and would hold one of
    # the places the plan has for them.
    from app.services.schedules import store as schedules
    return {"deleted": ds_id,
            "schedules_removed": schedules.delete_all(owner, ds_id)}


@router.get("/{ds_id}/preview")
def preview(ds_id: str, rows: int = Query(100, le=1000),
            owner: str = Depends(current_owner)):
    df = store.get_df(owner, ds_id)
    if df is None:
        raise HTTPException(404, "Dataset not found")
    return df_records(df, rows)


@router.get("/{ds_id}/profile")
def profile(ds_id: str, owner: str = Depends(current_owner)):
    df = store.get_df(owner, ds_id)
    if df is None:
        raise HTTPException(404, "Dataset not found")
    cached = store.cache_get(owner, ds_id, "profile")
    if cached is None:
        cached = profile_dataset(df)
        store.cache_set(owner, ds_id, "profile", cached)
    return to_jsonable(cached)


@router.get("/{ds_id}/governance")
def governance(ds_id: str, owner: str = Depends(current_owner)):
    """What the data is, where it came from, and who it could identify.

    The record a client's data owner asks for — usually after the
    analysis has been circulated. Includes k-anonymity over the
    quasi-identifiers, which is the number that decides whether the file
    can be shared: removing the name column does not anonymise a dataset
    where a postcode, an age and a job title single someone out.
    """
    df = store.get_df(owner, ds_id)
    if df is None:
        raise HTTPException(404, "Dataset not found")
    from app.engines.governance import build_governance
    meta = store.get_meta(owner, ds_id)
    record = build_governance(
        df, meta=meta,
        cleaning_summary=store.cache_get(owner, ds_id, "clean_report"),
        **retention.described(owner, meta))
    return to_jsonable(record)


@router.get("/{ds_id}/integrity")
def integrity_record(ds_id: str, owner: str = Depends(current_owner)):
    """Is this still the data that was uploaded, and can every change to
    it be accounted for?

    Governance says what the data is; this says whether it can be
    trusted. The verdict is recomputed from the stored frames on every
    call rather than read from a stored claim — a cached verdict is a
    verdict about the past, and an integrity check that trusts its own
    record is not a check.
    """
    result = store.integrity(owner, ds_id)
    if result is None:
        raise HTTPException(404, "Dataset not found")
    return to_jsonable(result)


@router.get("/{ds_id}/readiness")
def readiness(ds_id: str, owner: str = Depends(current_owner)):
    """Is this dataset fit to analyse, and if not, what has to happen first."""
    df = store.get_df(owner, ds_id)
    if df is None:
        raise HTTPException(404, "Dataset not found")
    cached = store.cache_get(owner, ds_id, "readiness")
    if cached is None:
        cached = to_jsonable(readiness_payload(assess_readiness(df)))
        store.cache_set(owner, ds_id, "readiness", cached)
    return cached


@router.post("/{ds_id}/clean", dependencies=[Depends(limited("clean"))])
def clean(ds_id: str, aggressive: bool = False,
          owner: str = Depends(current_owner)):
    """Clean the dataset.

    Non-destructive by default: whitespace, types and ordinary missing
    values are corrected, while anything whose removal would be a
    judgement call — duplicate rows, very sparse columns, constant
    columns — is reported with the SQL to act on it, and kept. Blanket
    deduplication of a transactional table deletes real turnover, and a
    mostly-empty column can carry the strongest signal in the data.

    `aggressive=true` restores the older behaviour of removing them.
    """
    df = store.get_df(owner, ds_id)
    if df is None:
        raise HTTPException(404, "Dataset not found")
    policy = CleaningPolicy.aggressive() if aggressive else CleaningPolicy()
    cleaned, report = auto_clean(df, policy)
    summary = get_cleaning_summary(report)
    store.update_active(
        owner, ds_id, cleaned, event="clean",
        detail={"mode": "aggressive" if aggressive else "non-destructive",
                "steps": summary.get("actions", summary.get("steps", []))[:20]})
    store.cache_set(owner, ds_id, "clean_report", summary)

    # The equivalent SQL, so a client's data team can audit each step and
    # apply the same cleaning upstream rather than trusting the output.
    meta = store.get_meta(owner, ds_id)
    table = table_name_from_filename(meta.filename if meta else "")
    scripts = {d: report.sql_script(table, d) for d in DIALECTS}
    store.cache_set(owner, ds_id, "clean_sql", scripts["ansi"])
    store.cache_set(owner, ds_id, "clean_sql_all", scripts)

    return {"summary": to_jsonable(summary),
            "actions": to_jsonable(report.actions),
            "sql": scripts["ansi"],
            "sql_by_dialect": scripts,
            "dialects": list(DIALECTS),
            "sql_table": table,
            "preview": df_records(cleaned, 100)}


@router.get("/{ds_id}/clean/sql")
def clean_sql(ds_id: str, dialect: str = "ansi",
              owner: str = Depends(current_owner)):
    """The SQL for the last cleaning pass, in the requested dialect."""
    scripts = store.cache_get(owner, ds_id, "clean_sql_all")
    if scripts is None:
        sql = store.cache_get(owner, ds_id, "clean_sql")
        if sql is None:
            raise HTTPException(404, "Run cleaning first")
        return {"sql": sql, "dialect": "ansi", "dialects": list(DIALECTS)}
    key = str(dialect or "ansi").lower()
    if key not in scripts:
        raise HTTPException(
            400, "Unknown dialect {!r}. Available: {}".format(
                dialect, ", ".join(DIALECTS)))
    return {"sql": scripts[key], "dialect": key, "dialects": list(DIALECTS)}


class DateOrder(BaseModel):
    order: Literal["day", "month"]


@router.post("/{ds_id}/dates", dependencies=[Depends(limited("clean"))])
def date_order(ds_id: str, body: DateOrder,
               owner: str = Depends(current_owner)):
    """04/05 is the 4th of May or April 5th, and a file whose dates all
    fall before the 13th does not say. We assume; its owner knows."""
    meta = store.turn_dates(owner, ds_id, body.order)
    if meta is None:
        raise HTTPException(404, "Dataset not found")
    return {"meta": to_jsonable(meta),
            "preview": df_records(store.get_df(owner, ds_id), 100)}


@router.post("/{ds_id}/reset")
def reset(ds_id: str, owner: str = Depends(current_owner)):
    df = store.reset_active(owner, ds_id)
    if df is None:
        raise HTTPException(404, "Dataset not found")
    return {"preview": df_records(df, 100), "meta": to_jsonable(store.get_meta(owner, ds_id))}


# ══════════════════════════════════════════════════════════
#  Warehouse sources
#
#  A CSV export is the weakest link in an analysis: a stale
#  point-in-time copy with no lineage and no types. These routes let a
#  dataset come straight from the client's database instead, and the
#  result lands in exactly the same store, with the same integrity
#  record and audit trail an upload gets — the trail records the query
#  it came from, so the figures trace back to a statement rather than to
#  a file someone emailed.
#
#  Credentials are never stored. The URL is supplied per request, used,
#  and redacted before anything is returned or written down.
# ══════════════════════════════════════════════════════════

class WarehouseConnection(BaseModel):
    url: str


class WarehouseQuery(BaseModel):
    url: str
    sql: str = ""
    table: str = ""
    schema_name: str = ""
    limit: int = 200_000
    name: str = ""


def one_query(owner: str = Depends(current_owner),
              _=Depends(limited("database"))):
    """A database may take minutes to answer, or never do it."""
    with one_at_a_time(owner, "Your last question to a database is still "
                              "being answered. Try again when it is done."):
        yield


@router.get("/warehouse/backends")
def warehouse_backends():
    """Which databases this deployment can actually reach.

    Computed by importing each driver rather than declared, so the UI
    offers what will work and names the package to install for what
    will not.
    """
    from app.services import warehouse
    return {"sqlalchemy": warehouse.sqlalchemy_available(),
            "backends": warehouse.backends()}


@router.post("/warehouse/test", dependencies=[Depends(one_query, scope="function")])
def warehouse_test(body: WarehouseConnection,
                   owner: str = Depends(current_owner)):
    """Connect and disconnect, reporting what happened in terms the
    person typing the URL can act on.

    Authenticated like every other route here — this one makes an
    outbound connection to a host the caller names, so it is not
    something to leave open even behind a middleware that already gates
    the prefix.
    """
    from app.services import warehouse
    return warehouse.test_connection(body.url)


@router.post("/warehouse/tables", dependencies=[Depends(one_query, scope="function")])
def warehouse_tables(body: WarehouseConnection,
                     owner: str = Depends(current_owner)):
    from app.services import warehouse
    try:
        tables = warehouse.list_tables(body.url)
    except warehouse.WarehouseError as e:
        raise HTTPException(422, str(e))
    return {"source": warehouse.redact(body.url),
            "tables": [{"schema": t.schema, "name": t.name,
                        "qualified": t.qualified} for t in tables]}


@router.post("/warehouse/preview", dependencies=[Depends(one_query, scope="function")])
def warehouse_preview(body: WarehouseQuery,
                      owner: str = Depends(current_owner)):
    """Run the query but keep nothing — so a user can check they wrote
    what they meant before pulling two hundred thousand rows."""
    from app.services import warehouse
    try:
        result = (warehouse.preview_table(body.url, body.table,
                                          body.schema_name, limit=100)
                  if body.table else
                  warehouse.run_query(body.url, body.sql, limit=100))
    except warehouse.WarehouseError as e:
        raise HTTPException(422, str(e))
    return {"source": result.source, "sql": result.sql,
            "rows": len(result.df), "columns": list(result.df.columns),
            "preview": df_records(result.df, 100),
            "warnings": result.warnings}


@router.post("/warehouse/import", dependencies=[Depends(one_query, scope="function")])
def warehouse_import(body: WarehouseQuery, owner: str = Depends(current_owner)):
    """Pull the result of a query in as a dataset.

    Everything downstream — profiling, cleaning, EDA, ML, the report —
    then works exactly as it does for an upload, because this creates
    the same kind of dataset. The difference is what the audit trail
    says: the source is a query against a named database, not a file.
    """
    from app.services import warehouse

    # The database is asked for what the plan can hold and no more. It
    # can say where to stop; a file cannot, which is why one that is too
    # long is refused instead.
    quota.check_new_dataset(owner)
    plan = quota.plan_for(owner)
    room = plan.rows_per_dataset
    limit = body.limit if room is None else min(body.limit or room, room)
    try:
        result = (warehouse.preview_table(body.url, body.table,
                                          body.schema_name, limit=limit)
                  if body.table else
                  warehouse.run_query(body.url, body.sql, limit=limit))
    except warehouse.WarehouseError as e:
        raise HTTPException(422, str(e))
    if result.truncated and limit < body.limit:
        result.warnings.append(
            "The {} plan analyses up to {:,} rows in one dataset, which is "
            "why it stopped there.".format(plan.label, room))

    label = body.name.strip() or _warehouse_label(body, result)
    meta = _add_dataset(
        owner, result.df, label,
        size_mb=float(result.df.memory_usage(deep=True).sum()) / MB,
        warnings=result.warnings,
        # There is no uploaded file to hash. The digest of the query text
        # takes its place: it identifies the statement that produced this
        # data, which is the closest thing a warehouse pull has to a
        # source file, and it is what someone re-running the analysis
        # would need to match.
        source_sha256=bytes_digest(result.sql.encode("utf-8")),
    )
    store.record_event(owner, meta.dataset_id, "ingest", {
        "source": result.source,
        "sql": result.sql[:500],
        "truncated": result.truncated,
        "row_limit": result.limit,
    })
    return {"meta": to_jsonable(meta),
            "preview": df_records(result.df, 100),
            "source": result.source,
            "sql": result.sql,
            "warnings": result.warnings}


def _warehouse_label(body: WarehouseQuery, result) -> str:
    """A dataset needs a name a person recognises in a list a week
    later. "query result" is not that."""
    if body.table:
        return f"{body.table} ({result.source})"
    return f"query on {result.source}"
