"""
api/rag.py — knowledge bases: multimodal ingestion (docs, tables,
images, video), Q&A with citations, and report generation.
Every knowledge base is scoped to the authenticated client (`owner`).
"""
from __future__ import annotations
import logging

import time

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field

from app.api.reports import Name
from app.config import config
from app.rag import document, service
from app.rag.vector_store import rag_store
from app.services import filenames, quota, retention
from app.services.auth import current_owner
from app.services.load_control import limited
from app.services.serialize import to_jsonable
from app.services.upload_limits import receive

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/rag", tags=["rag"])


class KbCreate(BaseModel):
    name: str


class QueryRequest(BaseModel):
    question: str
    k: int = 6


class ReportRequest(BaseModel):
    title: str = Field("Knowledge Base Report", max_length=300)
    focus: str = Field("", max_length=1000)


class ReportPdfRequest(ReportRequest):
    # The report as it was read on screen. Without it the PDF was written
    # afresh: a different text from the one just approved, and a second
    # report off the month's allowance.
    markdown: str = Field("", max_length=200_000)
    # Whose report it is and who for, as on the other reports.
    agency_name: Name = ""
    client_name: Name = ""
    prepared_by: Name = ""
    confidential: bool = False


def _kb_or_404(owner: str, kb_id: str):
    kb = rag_store.get(owner, kb_id)
    if kb is None:
        raise HTTPException(404, "Knowledge base not found")
    return kb


@router.post("/kb", dependencies=[Depends(limited("upload"))])
def create_kb(body: KbCreate, owner: str = Depends(current_owner)):
    existing = len(rag_store.list(owner))
    if existing >= config.rag_max_kbs_per_owner:
        raise HTTPException(
            409, f"You already have {existing} knowledge bases (limit "
                 f"{config.rag_max_kbs_per_owner}). Delete one to create "
                 f"another.")
    kb = rag_store.create(owner, body.name.strip() or "Untitled KB")
    return {"kb_id": kb.kb_id, "name": kb.name}


@router.get("/kb")
def list_kbs(owner: str = Depends(current_owner)):
    return {"knowledge_bases": to_jsonable([
        {**kb, "removed_at": retention.removed_at(owner, kb["used_at"])}
        for kb in rag_store.list(owner)])}


@router.get("/kb/{kb_id}")
def get_kb(kb_id: str, owner: str = Depends(current_owner)):
    kb = _kb_or_404(owner, kb_id)
    return {"kb_id": kb.kb_id, "name": kb.name, "embedder": kb.embedder,
            "chunks": len(kb.chunks), "files": to_jsonable(kb.files),
            "report": to_jsonable(kb.report)}


@router.delete("/kb/{kb_id}")
def delete_kb(kb_id: str, owner: str = Depends(current_owner)):
    if not rag_store.delete(owner, kb_id):
        raise HTTPException(404, "Knowledge base not found")
    return {"deleted": kb_id}


def _process_kb_upload(owner: str, kb, name: str, data: bytes) -> dict:
    """Heavy extraction/embedding — runs in the threadpool."""
    with quota.tab(owner, "ai_requests") as bill:
        try:
            result = service.ingest_file(kb, name, data, bill)
        except service.KbLimitError as e:
            raise HTTPException(413, str(e))
        except ValueError as e:
            raise HTTPException(422, str(e))
        except RuntimeError as e:
            # Nothing here can read a picture or a video. The message
            # says which, and it is not always one vendor's key.
            raise HTTPException(503, str(e))
    return to_jsonable(result)


@router.post("/kb/{kb_id}/files", dependencies=[Depends(limited("upload"))])
async def upload_file(kb_id: str, file: UploadFile = File(...),
                       owner: str = Depends(current_owner)):
    from starlette.concurrency import run_in_threadpool
    kb = _kb_or_404(owner, kb_id)
    data = await receive(file, owner, media=True)
    name = file.filename or f"upload-{int(time.time())}"
    return await run_in_threadpool(_process_kb_upload, owner, kb, name, data)


@router.post("/kb/{kb_id}/query", dependencies=[Depends(limited("chat"))])
def query(kb_id: str, req: QueryRequest, owner: str = Depends(current_owner)):
    kb = _kb_or_404(owner, kb_id)
    with quota.tab(owner, "ai_requests") as bill:
        return to_jsonable(
            service.answer_question(kb, req.question, req.k, bill))


def _write_report(owner: str, kb_id: str, req: ReportRequest) -> dict:
    """A report like any other, and counted as one."""
    kb = _kb_or_404(owner, kb_id)
    with quota.tab(owner, "reports", 1):
        try:
            written = service.generate_report(kb, req.title, req.focus)
        except ValueError as e:
            raise HTTPException(422, str(e))
        except RuntimeError as e:
            raise HTTPException(503, str(e))
    try:
        return kb.keep_report(req.title, req.focus, written)
    except OSError:
        logger.error("a report was written but could not be kept",
                     exc_info=True)
        return written


@router.post("/kb/{kb_id}/report", dependencies=[Depends(limited("report"))])
def report(kb_id: str, req: ReportRequest, owner: str = Depends(current_owner)):
    return to_jsonable(_write_report(owner, kb_id, req))


@router.post("/kb/{kb_id}/report/pdf",
             dependencies=[Depends(limited("report"))])
def report_as_pdf(kb_id: str, req: ReportPdfRequest,
                  owner: str = Depends(current_owner)):
    kb = _kb_or_404(owner, kb_id)
    text = req.markdown.strip()
    if not text:
        text = _write_report(owner, kb_id, req)["markdown"].strip()
    # The list its [1], [2]… refer to, which only the text that was
    # written with it can have.
    kept = kb.report or {}
    sources = (kept.get("sources", [])
               if kept.get("markdown", "").strip() == text else [])
    pdf = document.report_pdf(
        text, req.title, sources=sources, agency_name=req.agency_name,
        client_name=req.client_name, prepared_by=req.prepared_by,
        confidential=req.confidential, mark=quota.mark_for(owner))
    return Response(pdf, media_type="application/pdf", headers={
        "Content-Disposition": filenames.disposition(
            filenames.named(req.client_name, req.title, ext="pdf"))})
