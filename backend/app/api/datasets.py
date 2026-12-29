"""
api/datasets.py — upload, preview, profile, clean, quality.
Mirrors pages 1 (Upload) and 2 (Data Quality) of the Streamlit app.
Every dataset is scoped to the authenticated client (`owner`).
"""
from __future__ import annotations
import logging

import os
from typing import Dict

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile

from pydantic import BaseModel

from app.config import config
from app.engines.data_cleaner import (auto_clean, get_cleaning_summary,
                                      table_name_from_filename)
from app.engines.data_profiler import profile_dataset
from app.engines.readiness import assess_readiness, readiness_payload
from app.services.auth import current_owner
from app.services.dataset_store import store
from app.services.limits import check_storage, heavy_job, media_job
from app.services.serialize import df_records, to_jsonable
from app.services.uploads import (FileShim, Received, guard_upload, read_by_ai, received,
                                  store_extracted, store_table)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/datasets", tags=["datasets"])


# Kept under its earlier name for the tests that load files directly.
_UploadShim = FileShim


@router.post("/upload")
def upload_dataset(file: UploadFile = File(...), sheet: str = Query("0"),
                   owner: str = Depends(current_owner)):
    incoming = received(file, "upload.csv", config.max_file_mb)
    check_storage(owner, incoming.size)
    with heavy_job("upload", owner):
        return _created(*store_table(owner, incoming.name, incoming.read(), sheet))


def _created(meta, df) -> dict:
    return {"meta": _with_expiry(meta), "preview": df_records(df, 100)}


def _extract(request: Request, owner: str, incoming: Received, read_table, source: str) -> dict:
    """A table read from a picture or a video by an AI model, stored as a
    dataset like any other. `read_table(name, data)` does the reading."""
    from app.services.table_extractor import ExtractionError
    check_storage(owner, incoming.size)
    with media_job("file", owner):
        data = incoming.read()
        guard_upload(incoming.name, data)
        try:
            with read_by_ai(request, owner):
                df, notes = read_table(incoming.name, data)
                return _created(*store_extracted(owner, incoming.name, incoming.size, df, source,
                                                 notes))
        except ExtractionError as e:
            raise HTTPException(422, str(e))


@router.post("/extract-from-image")
def extract_from_image(request: Request, file: UploadFile = File(...),
                       owner: str = Depends(current_owner)):
    """Photo/screenshot of a table → real dataset (full pipeline works)."""
    from app.services.table_extractor import extract_table_from_image
    return _extract(request, owner, received(file, "image.png", config.max_media_mb),
                    extract_table_from_image, "an image")


_VIDEO_EXTS = {".mp4", ".mov", ".webm", ".avi", ".mkv"}


@router.post("/extract-from-video")
def extract_from_video(request: Request, file: UploadFile = File(...),
                       owner: str = Depends(current_owner)):
    """Video showing a table/spreadsheet/dashboard → real dataset.
    Slower than image extraction (each distinct view is read by itself),
    so this route can take up to a few minutes for longer clips."""
    from app.services.table_extractor import extract_table_from_video
    incoming = received(file, "video.mp4", config.max_media_mb)
    ext = os.path.splitext(incoming.name.lower())[1]
    if ext not in _VIDEO_EXTS:
        raise HTTPException(422, f"Unsupported video type '{ext}'. "
                             f"Use one of: {', '.join(sorted(_VIDEO_EXTS))}")
    return _extract(request, owner, incoming,
                    lambda name, data: extract_table_from_video(name, data, ext), "a video")


def _with_expiry(meta) -> dict:
    """Dataset details plus when it will be deleted (None when data is
    kept indefinitely). Clients used to find a dataset gone after
    DATA_TTL_DAYS with nothing in the app having said so."""
    out = to_jsonable(meta)
    out["expires_at"] = (meta.uploaded_at + config.data_ttl_days * 86400
                         if config.data_ttl_days > 0 else None)
    return out


@router.get("")
def list_datasets(owner: str = Depends(current_owner)):
    return {"datasets": [_with_expiry(m) for m in store.list_meta(owner)]}


@router.get("/{ds_id}")
def get_dataset(ds_id: str, owner: str = Depends(current_owner)):
    meta = store.get_meta(owner, ds_id)
    if not meta:
        raise HTTPException(404, "Dataset not found")
    return {"meta": _with_expiry(meta)}


@router.delete("/{ds_id}")
def delete_dataset(ds_id: str, owner: str = Depends(current_owner)):
    if not store.delete(owner, ds_id):
        raise HTTPException(404, "Dataset not found")
    return {"deleted": ds_id}


@router.get("/{ds_id}/preview")
def preview(ds_id: str, rows: int = Query(100, ge=1, le=1000),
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


@router.get("/{ds_id}/readiness")
def readiness(ds_id: str, owner: str = Depends(current_owner)):
    """Is this dataset fit to analyse, and if not, what has to happen first."""
    df = store.get_df(owner, ds_id)
    if df is None:
        raise HTTPException(404, "Dataset not found")
    return to_jsonable(readiness_payload(assess_readiness(df)))


@router.post("/{ds_id}/clean")
def clean(ds_id: str, owner: str = Depends(current_owner)):
    df = store.get_df(owner, ds_id)
    if df is None:
        raise HTTPException(404, "Dataset not found")
    cleaned, report = auto_clean(df)
    store.update_active(owner, ds_id, cleaned)
    summary = get_cleaning_summary(report)
    store.cache_set(owner, ds_id, "clean_report", summary)

    # The equivalent SQL, so a client's data team can audit each step and
    # apply the same cleaning upstream rather than trusting the output.
    meta = store.get_meta(owner, ds_id)
    table = table_name_from_filename(meta.filename if meta else "")
    sql = report.sql_script(table)
    store.cache_set(owner, ds_id, "clean_sql", sql)

    return {"summary": to_jsonable(summary),
            "actions": to_jsonable(report.actions),
            "sql": sql,
            "sql_table": table,
            "preview": df_records(cleaned, 100)}


@router.get("/{ds_id}/clean/sql")
def clean_sql(ds_id: str, owner: str = Depends(current_owner)):
    """The SQL for the last cleaning pass on this dataset."""
    sql = store.cache_get(owner, ds_id, "clean_sql")
    if sql is None:
        raise HTTPException(404, "Run cleaning first")
    return {"sql": sql}


@router.post("/{ds_id}/reset")
def reset(ds_id: str, owner: str = Depends(current_owner)):
    df = store.reset_active(owner, ds_id)
    if df is None:
        raise HTTPException(404, "Dataset not found")
    return {"preview": df_records(df, 100), "meta": to_jsonable(store.get_meta(owner, ds_id))}


# ── column roles ──────────────────────────────────────────

class ColumnRole(BaseModel):
    role: str
    direction: int = 0


class ColumnRolesRequest(BaseModel):
    columns: Dict[str, ColumnRole]


def _examples(s, n: int = 3) -> list:
    vals = s.dropna().astype(str).str.strip()
    return [v[:40] for v in vals[vals.ne("")].unique()[:n]]


@router.get("/{ds_id}/columns")
def get_columns(ds_id: str, owner: str = Depends(current_owner)):
    """What each column is taken to be, and whether the user confirmed it."""
    from app.services import column_roles
    df = store.get_df(owner, ds_id)
    if df is None:
        raise HTTPException(404, "Dataset not found")
    confirmed = column_roles.confirmed(df)
    detected = column_roles.detect(df)
    rows = []
    for col in df.columns:
        name = str(col)
        spec = confirmed.get(name) or detected[name]
        s = df[col]
        rows.append({
            "name": name,
            "role": spec["role"],
            "direction": int(spec.get("direction") or 0),
            "confirmed": name in confirmed,
            "dtype": str(s.dtype),
            "unique": int(s.nunique(dropna=True)),
            "missing_pct": round(float(s.isna().mean()) * 100, 1),
            "examples": _examples(s),
        })
    return {"columns": rows, "confirmed": bool(confirmed),
            "roles": list(column_roles.ROLES)}


@router.post("/{ds_id}/columns")
def set_columns(ds_id: str, req: ColumnRolesRequest,
                owner: str = Depends(current_owner)):
    """Confirm the role of each column; every analysis uses them from now on."""
    from app.services.column_roles import DIRECTIONS, ROLES, RoleError
    df = store.get_df(owner, ds_id)
    if df is None:
        raise HTTPException(404, "Dataset not found")
    names = {str(c) for c in df.columns}
    unknown = sorted(set(req.columns) - names)
    if unknown:
        raise HTTPException(422, "No column named {} in this dataset.".format(
            ", ".join("'{}'".format(u) for u in unknown[:5])))
    for name, spec in req.columns.items():
        if spec.role not in ROLES:
            raise HTTPException(422, "'{}' is not a role. Choose one of: {}.".format(
                spec.role, ", ".join(ROLES)))
        if spec.direction not in DIRECTIONS:
            raise HTTPException(422, "Direction for '{}' must be 1, -1 or 0.".format(name))
    try:
        notes = store.set_column_roles(
            owner, ds_id, {k: v.model_dump() for k, v in req.columns.items()})
    except RoleError as e:
        raise HTTPException(422, str(e))
    return {"saved": len(req.columns), "notes": notes}
