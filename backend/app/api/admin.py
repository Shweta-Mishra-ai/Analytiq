"""
api/admin.py — the operator's side: client accounts, server status, backups.
Payments and credits are in api/billing.py. Every route needs the admin key
(or an account marked as an administrator).
"""
from __future__ import annotations

import logging
import os
import time

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from starlette.background import BackgroundTask

from app.config import config
from app.services.accounts import close_account, open_account
from app.services.auth import require_admin
from app.services.user_store import user_store

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/admin", tags=["admin"], dependencies=[Depends(require_admin)])


class CreateUserRequest(BaseModel):
    username: str
    password: str


@router.post("/users")
def create_client_user(req: CreateUserRequest):
    """Onboard a new client account."""
    try:
        user = open_account(req.username, req.password)
    except ValueError as e:
        raise HTTPException(422, str(e))
    return {"username": user.username, "created_at": user.created_at}


@router.get("/users")
def list_client_users(find: str = Query("", max_length=200), limit: int = Query(50, ge=1, le=200),
                      offset: int = Query(0, ge=0)):
    """Client accounts, newest first, a page at a time; `find` is part of a
    name or an email address."""
    from app.services.credits import credit_store
    from app.services.limits import usage_of
    users, total = user_store.page(find, limit, offset)
    usage, credits = usage_of([u.username for u in users]), credit_store.balances(users)
    return {"total": total, "users": [
        {"username": u.username, "created_at": u.created_at, "is_admin": u.is_admin,
         "email": u.email, "email_verified": u.email_verified,
         "terms_accepted_at": u.terms_accepted_at or None,
         "usage": usage[u.username], "credits": credits[u.username]} for u in users]}


class ResetPasswordRequest(BaseModel):
    password: str


@router.post("/users/{username}/password")
def reset_client_password(username: str, req: ResetPasswordRequest):
    """Set a new password for a client who has lost theirs. Their existing
    sessions are signed out."""
    if not user_store.exists(username):
        raise HTTPException(404, "No such user")
    try:
        user_store.set_password(username, req.password)
    except ValueError as e:
        raise HTTPException(422, str(e))
    logger.info("password reset by admin for %s", username.strip().lower())
    return {"username": username.strip().lower(), "password_reset": True}


@router.delete("/users/{username}")
def delete_client_user(username: str):
    """Offboard a client: removes their account and every dataset and
    knowledge base they own — a full data wipe, not just access revocation."""
    try:
        return close_account(username)
    except ValueError as e:
        raise HTTPException(404, str(e))


@router.get("/status")
def admin_status(request: Request):
    """What the server is doing, how much room it has and what is wrong,
    and what address it takes the caller to be at: when that is a proxy's,
    every visitor counts as one."""
    from app.services.callers import client_ip, proxy_problem
    from app.services.status import overview
    ip = client_ip(request)
    return {**overview(), "your_address": {"ip": ip, "problem": proxy_problem(ip)}}


@router.get("/backup")
def admin_backup():
    """Everything the server stores (accounts, the signing key, every
    client's data) as one .tar.gz, to keep somewhere other than this
    server. How to restore it is in docs/OPERATIONS.md."""
    from app.services.backups import NoRoom, full_backup
    try:
        path = full_backup()
    except NoRoom as e:
        raise HTTPException(507, f"Not enough free disk space to make the backup: {e}.")
    name = "analytiq-backup-{}.tar.gz".format(time.strftime("%Y%m%d-%H%M"))
    return FileResponse(path, media_type="application/gzip", filename=name,
                        background=BackgroundTask(os.unlink, path))


@router.post("/backups")
def admin_take_backup():
    """Take a snapshot now, kept with the scheduled ones."""
    from app.services.backups import take_backup
    made = take_backup()
    if made is None:
        raise HTTPException(507, "Not enough free disk space for a snapshot.")
    return made


@router.get("/backups/{name}")
def admin_get_backup(name: str):
    from app.services.backups import open_backup
    found = open_backup(name)
    if found is None:
        raise HTTPException(404, "No such backup")
    size, content = found
    return StreamingResponse(content, media_type="application/gzip", headers={
        "Content-Length": str(size), "Content-Disposition": f'attachment; filename="{name}"'})


@router.post("/cleanup")
def run_cleanup():
    """Manually trigger the storage-lifecycle sweep across every client's
    data (also runs automatically every CLEANUP_INTERVAL_HOURS)."""
    from app.services.cleanup import sweep_expired
    result = sweep_expired()
    return {
        "datasets_deleted": result.datasets_deleted,
        "kbs_deleted": result.kbs_deleted,
        "leftovers_deleted": result.leftovers_deleted,
        "errors": result.errors,
        "ttl_days": config.data_ttl_days,
    }
