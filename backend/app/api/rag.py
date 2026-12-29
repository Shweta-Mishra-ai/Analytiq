"""
api/rag.py — knowledge bases: multimodal ingestion (docs, tables,
images, video), Q&A with citations, and report generation.
Every knowledge base is scoped to the authenticated client (`owner`).
"""
from __future__ import annotations
import logging

import io
import time
from contextlib import nullcontext

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.ai import writer
from app.config import config
from app.engines.markdown_pdf import markdown_pdf
from app.rag import service
from app.rag.vector_store import rag_store
from app.services.credits import charging
from app.services.auth import current_owner, is_admin
from app.services.limits import check_storage, media_job
from app.services.serialize import to_jsonable
from app.services.uploads import guard_upload, read_by_ai, received

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/rag", tags=["rag"])


class KbCreate(BaseModel):
    name: str = Field(max_length=200)


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    k: int = Field(6, ge=1, le=50)


class ReportRequest(BaseModel):
    title: str = Field("Knowledge Base Report", min_length=1, max_length=300)
    focus: str = Field("", max_length=500)


class ReportPdfRequest(ReportRequest):
    # The report as it stands on the page. The PDF used to be written anew by
    # the model: another text than the one just read, and paid for again.
    # Without it, a report is written first.
    markdown: str = Field("", max_length=100_000)


def _kb_or_404(owner: str, kb_id: str):
    kb = rag_store.get(owner, kb_id)
    if kb is None:
        raise HTTPException(404, "Knowledge base not found")
    return kb


@router.post("/kb")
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
    return {"knowledge_bases": to_jsonable(rag_store.list(owner))}


@router.get("/kb/{kb_id}")
def get_kb(kb_id: str, owner: str = Depends(current_owner)):
    kb = _kb_or_404(owner, kb_id)
    return {"kb_id": kb.kb_id, "name": kb.name, "embedder": kb.embedder,
            "chunks": len(kb.chunks), "files": to_jsonable(kb.files)}


@router.delete("/kb/{kb_id}")
def delete_kb(kb_id: str, owner: str = Depends(current_owner)):
    if not rag_store.delete(owner, kb_id):
        raise HTTPException(404, "Knowledge base not found")
    return {"deleted": kb_id}


@router.post("/kb/{kb_id}/files")
def upload_file(kb_id: str, request: Request, file: UploadFile = File(...),
                owner: str = Depends(current_owner)):
    incoming = received(file, f"upload-{int(time.time())}", config.max_media_mb)
    kb = _kb_or_404(owner, kb_id)
    check_storage(owner, incoming.size, dataset=False)
    with media_job("file", owner):
        data = incoming.read()
        guard_upload(incoming.name, data)
        media = service.file_kind(incoming.name) in ("image", "video")
        try:
            with read_by_ai(request, owner) if media else nullcontext():
                return to_jsonable(service.ingest_file(kb, incoming.name, data))
        except service.KbLimitError as e:
            raise HTTPException(413, str(e))
        except ValueError as e:
            raise HTTPException(422, str(e))


@router.delete("/kb/{kb_id}/files")
def remove_file(kb_id: str, name: str, owner: str = Depends(current_owner)):
    """Take one file out. The limit message has always said "delete a file";
    there was no way to, short of deleting the whole knowledge base."""
    kb = _kb_or_404(owner, kb_id)
    if not kb.remove_file(name):
        raise HTTPException(404, "No file with that name in this knowledge base")
    return {"removed": name, "chunks": len(kb.chunks), "files": to_jsonable(kb.files)}


def _charged(request: Request, owner: str, action: str, work):
    """`work()`'s result, paid for when an AI model wrote it. Passages quoted
    from the client's documents cost nobody anything."""
    if not writer.available():
        return work()
    with charging(owner, action, is_admin(request)) as paid:
        out = work()
        if not out["written"]:
            paid.give_back()
        return out


@router.post("/kb/{kb_id}/query")
def query(kb_id: str, req: QueryRequest, request: Request, owner: str = Depends(current_owner)):
    kb = _kb_or_404(owner, kb_id)
    return to_jsonable(_charged(request, owner, "kb_answer",
                                lambda: service.answer_question(kb, req.question, req.k)))


@router.post("/kb/{kb_id}/report")
def report(kb_id: str, req: ReportRequest, request: Request,
           owner: str = Depends(current_owner)):
    kb = _kb_or_404(owner, kb_id)
    try:
        return to_jsonable(_charged(request, owner, "kb_report",
                                    lambda: service.generate_report(kb, req.title, req.focus)))
    except ValueError as e:
        raise HTTPException(422, str(e))


@router.post("/kb/{kb_id}/report/pdf")
def report_as_pdf(kb_id: str, req: ReportPdfRequest, request: Request,
                  owner: str = Depends(current_owner)):
    markdown = req.markdown.strip() or report(kb_id, req, request, owner)["markdown"]
    return StreamingResponse(
        io.BytesIO(markdown_pdf(markdown, req.title)), media_type="application/pdf",
        headers={"Content-Disposition": "attachment; filename=document_report.pdf"})
