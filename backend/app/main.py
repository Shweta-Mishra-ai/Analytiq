"""
Analytiq — FastAPI backend.
Serves the API and (in production) the built React frontend.
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import BackgroundTasks, FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request

from pydantic import BaseModel

from app.config import config
from app.api import (admin, advanced_analytics, analytics, billing, charts, chat, datasets, ml,
                     reports)
from app.services import links
from app.services.auth import (AuthMiddleware, current_owner, is_admin, password_was_right,
                               start_password_check)
from app.services.callers import address_key, caller_key, client_ip, network_of
from app.services.dataset_store import DatasetGone
from app.services.incoming import IncomingMiddleware, invalid_request
from app.services.limits import window_limiter
from app.services.user_store import user_store

logger = logging.getLogger(__name__)

logging.basicConfig(level=logging.INFO)


@asynccontextmanager
async def lifespan(app: FastAPI):
    from app.services import jobs, status
    # A database or bucket that does not answer is logged, not waited for:
    # the server starts, and serves again as soon as they are back.
    tasks = [asyncio.create_task(asyncio.to_thread(status.log_problems)), *jobs.start()]
    try:
        async with _mcp_mount.running() if _mcp_mount is not None else contextlib.nullcontext():
            yield
    finally:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


# Analytiq's tools for Claude (Model Context Protocol) at /mcp; see
# app/mcp_server.py. Optional: the web app runs without the mcp package.
try:
    from app.mcp_server import mount as _mcp_mount
except ImportError:                       # pragma: no cover - mcp not installed
    _mcp_mount = None
    logging.getLogger(__name__).warning("mcp package not installed; /mcp is disabled")

app = FastAPI(title=config.app_name, version=config.app_version, lifespan=lifespan)


_SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
    # The app's own scripts and styles only. Plotly sets inline styles.
    "Content-Security-Policy": (
        # checkout.razorpay.com: Razorpay's payment window (cards, UPI),
        # which loads its script and opens in a frame on api.razorpay.com.
        # challenges.cloudflare.com: the Turnstile robot check on sign-up.
        "default-src 'self'; script-src 'self' https://checkout.razorpay.com "
        "https://challenges.cloudflare.com; "
        "style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data: blob: https://*.razorpay.com; font-src 'self' data:; "
        "connect-src 'self' https://*.razorpay.com; "
        "frame-src https://api.razorpay.com https://checkout.razorpay.com "
        "https://challenges.cloudflare.com; "
        "frame-ancestors 'none'; base-uri 'self'; form-action 'self'"),
}


_caller_key = caller_key


class GuardMiddleware(BaseHTTPMiddleware):
    """Around every request: a reference id, a request rate, a safe answer
    for any unhandled error, and the security headers.

    An unhandled error used to reach the client as a bare "Internal Server
    Error" with nothing to quote and nothing in the log to find it by. It
    is now logged with a reference the client is shown, so a report of
    "it broke" can be traced to its traceback.
    """

    async def dispatch(self, request: Request, call_next):
        rid = uuid.uuid4().hex[:12]
        request.state.request_id = rid
        path = request.url.path
        is_api = path.startswith("/api") or path.startswith("/mcp")
        started = time.time()
        from app.services.dataset_store import begin_request, end_request
        if is_api and path != "/api/health" and request.method != "OPTIONS":
            from app.services.limits import rate_limiter
            if getattr(rate_limiter, "shared", False):
                # Database round trips: off the event loop.
                wait = await run_in_threadpool(
                    lambda: rate_limiter.allow(_caller_key(request)))
            else:
                wait = rate_limiter.allow(_caller_key(request))
            if wait:
                response = JSONResponse(
                    {"detail": f"Too many requests. Try again in {wait} s."},
                    status_code=429, headers={"Retry-After": str(wait)})
                response.headers["X-Request-ID"] = rid
                return response
        # Which version of each dataset this request works from (see
        # services/dataset_store.py).
        reads = begin_request()
        try:
            response = await call_next(request)
        except Exception as e:
            user = getattr(request.state, "username", "-")
            logger.exception("unhandled error ref=%s %s %s user=%s", rid, request.method,
                             path, user)
            from app.services.alerts import record_error
            from app.services.status import is_outage
            record_error(rid, request.method, path, user, e)
            contact = f" at {config.support_email}" if config.support_email else ""
            if is_outage(e):
                response = JSONResponse(
                    {"detail": "The service is briefly unavailable. Please try again in a "
                               f"minute; if it lasts, contact support{contact} and quote "
                               f"reference {rid}.",
                     "reference": rid}, status_code=503, headers={"Retry-After": "30"})
            else:
                response = JSONResponse(
                    {"detail": "Something went wrong on our side. Please try again; if it "
                               f"keeps happening, contact support{contact} and quote "
                               f"reference {rid}.",
                     "reference": rid}, status_code=500)
        finally:
            end_request(reads)
        took = time.time() - started
        if is_api and (response.status_code >= 500 or took > 30):
            logger.warning("ref=%s %s %s -> %s in %.1fs user=%s", rid, request.method, path,
                           response.status_code, took,
                           getattr(request.state, "username", "-"))
        response.headers["X-Request-ID"] = rid
        for k, v in _SECURITY_HEADERS.items():
            response.headers.setdefault(k, v)
        if links.scheme_of(request.headers, request.url.scheme) == "https":
            response.headers.setdefault("Strict-Transport-Security",
                                        "max-age=31536000; includeSubDomains")
        return response


# Innermost first: what a request may hold, then auth around it (no body is
# read for somebody who is not signed in), then the guard, then CORS
# outermost so its headers are on every answer, errors included.
app.add_middleware(IncomingMiddleware)
app.add_middleware(AuthMiddleware)
app.add_middleware(GuardMiddleware)
origins = [o.strip() for o in config.cors_origins.split(",") if o.strip()]
if origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )


app.add_exception_handler(RequestValidationError, invalid_request)


@app.exception_handler(DatasetGone)
async def _dataset_gone(_request: Request, _exc: DatasetGone):
    """Deleted while the request was working on it."""
    return JSONResponse({"detail": "Dataset not found"}, status_code=404)


class LoginRequest(BaseModel):
    username: str
    password: str


@app.post("/api/auth/login")
def login(req: LoginRequest, request: Request):
    """Exchange a client's username/password for their scoped bearer
    token. In single-user open mode (no admin key set, no accounts
    created yet) auth is bypassed entirely and this endpoint is unused
    by the frontend.

    Deliberately a sync route: PBKDF2 at 200k iterations is tens of
    milliseconds of CPU, and in an async route it ran on the event loop,
    stalling every other request for the duration — a login flood was a
    cheap way to freeze the server."""
    from fastapi import HTTPException
    from app.services.auth import setup_required
    from app.services.tokens import issue_token
    if setup_required():
        raise HTTPException(
            503, "This server is not set up yet: its administrator must set "
                 "APP_ADMIN_KEY and create your account.")
    start_password_check(req.username, request)
    user = user_store.verify(req.username, req.password)
    if not user:
        raise HTTPException(401, "Wrong username or password")
    password_was_right(req.username, request)
    return {"token": issue_token(user.username), "username": user.username,
            "is_admin": user.is_admin}



class SignupRequest(BaseModel):
    username: str
    password: str
    email: str = ""
    captcha: str = ""
    accept_terms: bool = False


# New accounts from one address an hour. Each comes with free daily credits,
# so unlimited sign-ups were unlimited free reports.
signup_limiter = window_limiter(5, 3600, "signup:")


@app.post("/api/auth/signup")
def signup(req: SignupRequest, request: Request):
    """Create an account and sign in. Every account gets the free daily
    credits; nothing else is shared between accounts."""
    from fastapi import HTTPException
    from app.services.auth import setup_required
    from app.services.tokens import issue_token
    if not config.signup_enabled:
        raise HTTPException(403, "New accounts are created by the administrator. "
                                 "Please contact support.")
    if setup_required():
        raise HTTPException(503, "This server is not set up yet: its administrator "
                                 "must set APP_ADMIN_KEY.")
    if not req.accept_terms:
        raise HTTPException(422, "Please accept the Terms and the Privacy Policy to create "
                                 "an account.")
    from app.services import emails
    verify = emails.verification_required()
    email = req.email.strip()
    if email or verify:
        email = emails.check_address(email)
    from app.services import captcha
    from app.services.accounts import open_account
    ip = client_ip(request)
    captcha.check(req.captcha, ip)
    if not signup_limiter.allow(address_key(request)):
        raise HTTPException(429, "Too many new accounts from this address. "
                                 "Try again in an hour.", headers={"Retry-After": "3600"})
    try:
        user = open_account(req.username, req.password, network=network_of(ip), email=email,
                            email_verified=False if verify else None,
                            terms_accepted_at=time.time())
    except ValueError as e:
        raise HTTPException(422, str(e))
    logger.info("account created by sign-up: %s", user.username)
    sent = False
    if verify:
        try:
            _send_verification(request, user.username, email)
            sent = True
        except HTTPException:
            pass   # the account stands; the page offers to send it again
    return {"token": issue_token(user.username), "username": user.username,
            "is_admin": False, "verification_sent": sent}


def _send_verification(request: Request, username: str, email: str) -> None:
    from app.services import emails
    from app.services.tokens import issue_purpose_token
    base = links.for_email(request.headers, request.url.scheme)
    tok = issue_purpose_token("verify", username, 48 * 3600, e=email)
    emails.send_verification(email, username, f"{base}/verify-email?token={tok}")


@app.post("/api/auth/resend-verification")
def resend_verification(request: Request):
    from fastapi import HTTPException
    username = current_owner(request)
    user = user_store.get(username)
    if user is None or not user.email:
        raise HTTPException(400, "This account has no email address to confirm.")
    if user.email_verified:
        return {"already": True}
    if not signup_limiter.allow("verify:" + username):
        raise HTTPException(429, "Several emails were already sent; check your inbox and "
                                 "spam folder, or try again in an hour.")
    _send_verification(request, username, user.email)
    return {"sent": True}


class TokenRequest(BaseModel):
    token: str


@app.post("/api/auth/verify-email")
def verify_email(req: TokenRequest):
    from fastapi import HTTPException
    from app.services.tokens import verify_purpose_token
    change = verify_purpose_token(req.token, "email")
    if change:
        return _use_new_address(change)
    claims = verify_purpose_token(req.token, "verify")
    user = user_store.get(claims["u"]) if claims else None
    # The link names the address it was sent to: after a change of address
    # an old link does not confirm the new one.
    if user is None or claims.get("e") != user.email:
        raise HTTPException(400, "This link is invalid or has expired. Sign in and ask "
                                 "for a new one.")
    user_store.set_email_verified(user.username)
    logger.info("email confirmed for %s", user.username)
    return {"verified": True, "username": user.username}


class ForgotRequest(BaseModel):
    login: str


_FORGOT_REPLY = ("If an account with that username or email exists and has an email "
                 "address, a link to reset the password is on its way.")


@app.post("/api/auth/forgot-password")
def forgot_password(req: ForgotRequest, request: Request, background: BackgroundTasks):
    """Email a reset link. The answer is the same whether or not the
    account exists, and takes as long, so it cannot be used to find out who
    has one: looking the account up and sending the email come after it."""
    from fastapi import HTTPException
    from app.services import emails
    if not emails.enabled():
        raise HTTPException(503, "Password reset by email is not available here; "
                                 "please contact support.")
    if not signup_limiter.allow("forgot:" + address_key(request)):
        raise HTTPException(429, "Too many requests. Try again in an hour.")
    base = links.for_email(request.headers, request.url.scheme)
    background.add_task(_send_reset_link, req.login.strip(), base)
    return {"message": _FORGOT_REPLY}


def _send_reset_link(login: str, base: str) -> None:
    from app.services import emails
    from app.services.tokens import issue_purpose_token
    try:
        user = user_store.find_by_email(login) if "@" in login else user_store.get(login)
        if user is None or not user.email \
                or not signup_limiter.allow("forgot-user:" + user.username):
            return
        tok = issue_purpose_token("reset", user.username, 3600, **_reset_claims(user.username))
        emails.send_password_reset(user.email, user.username,
                                   f"{base}/reset-password?token={tok}")
    except Exception:
        # Nobody is waiting for this any more: the log is the only place it
        # can be reported.
        logger.exception("a password reset email was not sent")


def _reset_claims(username: str) -> dict:
    """What a reset link is good for: this account, with its password and
    email address as they are now. Once used, or once any of them changes,
    the link stops working; nor does it open a new account that somebody
    opens under a deleted one's name."""
    user = user_store.get(username)
    if user is None:
        return {}
    return {"pc": user_store.password_changed_at(username), "c": user.created_at,
            "e": user.email}


class ResetRequest(BaseModel):
    token: str
    password: str


@app.post("/api/auth/reset-password")
def reset_password(req: ResetRequest):
    from fastapi import HTTPException
    from app.services.tokens import issue_token, verify_purpose_token
    claims = verify_purpose_token(req.token, "reset")
    current = _reset_claims(claims["u"]) if claims else {}
    if not current or any(claims.get(k) != v for k, v in current.items()):
        raise HTTPException(400, "This link is invalid, expired or already used. Ask "
                                 "for a new one.")
    try:
        user_store.set_password(claims["u"], req.password)
    except ValueError as e:
        raise HTTPException(422, str(e))
    # Opening the emailed link proves the mailbox too.
    if not user_store.get(claims["u"]).email_verified:
        user_store.set_email_verified(claims["u"])
    logger.info("password reset by email for %s", claims["u"])
    return {"token": issue_token(claims["u"]), "username": claims["u"]}


class ChangePasswordRequest(BaseModel):
    current_password: str
    new_password: str


@app.post("/api/auth/change-password")
def change_password(req: ChangePasswordRequest, request: Request):
    """Change the signed-in client's own password. Every other session of
    theirs is signed out; the answer carries a fresh token for this one."""
    from fastapi import HTTPException
    from app.services.tokens import issue_token
    username = _with_password(request, req.current_password)
    try:
        user_store.set_password(username, req.new_password)
    except ValueError as e:
        raise HTTPException(422, str(e))
    logger.info("password changed for %s", username)
    return {"token": issue_token(username), "username": username}


def _with_password(request: Request, password: str) -> str:
    """The signed-in client's name, once they have given their password
    again: a browser left open is not enough for what cannot be undone."""
    from fastapi import HTTPException
    from app.services.auth import _open_mode
    username = current_owner(request)
    if _open_mode() or not user_store.exists(username):
        raise HTTPException(400, "This sign-in has no account of its own.")
    start_password_check(username, request)
    if not user_store.verify(username, password):
        raise HTTPException(403, "The current password is not right.")
    password_was_right(username, request)
    return username


class ChangeEmailRequest(BaseModel):
    email: str
    password: str


@app.post("/api/account/email")
def change_email(req: ChangeEmailRequest, request: Request):
    """Use another email address. Where mail is set up it changes once the
    link sent to the new address is opened: a typing mistake would otherwise
    lock the owner out of password resets, and of free credits."""
    from fastapi import HTTPException
    from app.services import emails
    from app.services.tokens import issue_purpose_token
    username = _with_password(request, req.password)
    email, user = emails.check_address(req.email), user_store.get(username)
    if email == user.email:
        raise HTTPException(422, "That is the address your account has now.")
    if not emails.enabled():
        try:
            user_store.set_email(username, email, None)
        except ValueError as e:
            raise HTTPException(422, str(e))
        return {"changed": True, "email": email}
    other = user_store.find_by_email(email)
    if other is not None and other.username != username:
        raise HTTPException(422, "An account with that email address already exists")
    if not signup_limiter.allow("email:" + username):
        raise HTTPException(429, "Several emails were already sent; check your inbox and "
                                 "spam folder, or try again in an hour.")
    base = links.for_email(request.headers, request.url.scheme)
    tok = issue_purpose_token("email", username, 48 * 3600, e=email, old=user.email,
                              c=user.created_at)
    emails.send_new_address(email, username, f"{base}/verify-email?token={tok}")
    return {"changed": False, "sent_to": email}


def _use_new_address(claims: dict) -> dict:
    """The link sent to a new address was opened. It works once, and only for
    the account, with the address, that asked for it."""
    from fastapi import HTTPException
    from app.services import emails
    user = user_store.get(claims["u"])
    if user is None or (claims.get("c"), claims.get("old")) != (user.created_at, user.email):
        raise HTTPException(400, "This link is invalid, expired or already used. Ask for a "
                                 "new one on your Account page.")
    try:
        user_store.set_email(user.username, claims["e"], True)
    except ValueError as e:                 # taken by another account meanwhile
        raise HTTPException(422, str(e))
    logger.info("email address changed for %s", user.username)
    if user.email:
        emails.send_later("the change of address to the old one", lambda: emails.tell_old_address(
            user.email, user.username, claims["e"]))
    return {"verified": True, "username": user.username}


class DeleteAccountRequest(BaseModel):
    password: str


@app.post("/api/account/delete")
def delete_account(req: DeleteAccountRequest, request: Request):
    """Delete the signed-in client's own account and everything in it."""
    from app.services import emails
    from app.services.accounts import close_account
    username = _with_password(request, req.password)
    email = user_store.get(username).email
    close_account(username)
    logger.info("account deleted by its owner: %s", username)
    if email and emails.enabled():
        emails.send_later("the notice of a deleted account",
                          lambda: emails.send_account_deleted(email, username))
    return {"deleted": True}


@app.get("/api/account")
def account(request: Request):
    """Who is signed in, what they store and the limits that apply."""
    from app.services.auth import _open_mode
    from app.services.limits import owner_usage
    username = current_owner(request)
    return {
        "username": username,
        "has_password": not _open_mode() and user_store.exists(username),
        "usage": owner_usage(username) if username != "admin" else None,
        "max_file_mb": config.max_file_mb,
        "data_ttl_days": config.data_ttl_days,
        "support_email": config.support_email,
        "connector": _connector_info(request, username),
        "credits": _credits(request, username),
        "email": _user_email(username),
    }


def _user_email(username: str):
    from app.services import emails
    user = user_store.get(username)
    if user is None:
        return None
    return {"address": user.email, "verified": user.email_verified,
            "can_send": emails.enabled()}


def _credits(request: Request, username: str) -> dict:
    from app.services.credits import credit_store
    return credit_store.balance(username, is_admin(request))


def _connector_info(request: Request, username: str):
    """Where Claude connects, and whether this client has a key for it.
    None without accounts (single-user mode serves only this machine)."""
    from app.services.auth import _open_mode
    user = None if _open_mode() else user_store.get(username)
    if _mcp_mount is None or user is None:
        return None
    base = links.base_url(request.headers, request.url.scheme)
    return {"url": base + "/mcp/", "has_key": user.connector_key_at > 0,
            "key_created_at": user.connector_key_at or None}


@app.post("/api/account/connector-key")
def create_connector_key(request: Request):
    """A new key for this client's Claude connector, shown this once. Any
    earlier key stops working."""
    from fastapi import HTTPException
    from app.services.auth import _open_mode
    username = current_owner(request)
    if _open_mode() or not user_store.exists(username):
        raise HTTPException(400, "Connector keys need a client account.")
    key = user_store.new_connector_key(username)
    logger.info("connector key created for %s", username)
    return {"key": key, "connector": _connector_info(request, username)}


@app.delete("/api/account/connector-key")
def delete_connector_key(request: Request):
    username = current_owner(request)
    removed = user_store.revoke_connector_key(username)
    if removed:
        logger.info("connector key removed for %s", username)
    return {"removed": removed}


app.include_router(admin.router)
app.include_router(datasets.router)
app.include_router(analytics.router)
app.include_router(advanced_analytics.router)
app.include_router(charts.router)
app.include_router(ml.router)
app.include_router(chat.router)
app.include_router(reports.router)
app.include_router(billing.router)
app.include_router(billing.admin_router)

try:
    from app.api import rag
    app.include_router(rag.router)
except Exception as e:  # RAG deps optional in dev
    logging.getLogger(__name__).warning(f"RAG module not loaded: {e}")

if _mcp_mount is not None:
    app.mount("/mcp", _mcp_mount)

    @app.get("/api/mcp-reports/{name}")
    def mcp_report_download(name: str, exp: int, sig: str):
        """A PDF the generate_report tool wrote for a remote caller. The link
        is signed and expires after an hour, so it needs no login: it is
        opened in a browser, which has no Analytiq token."""
        from fastapi import HTTPException
        from fastapi.responses import Response
        from app.mcp_server import verify_download
        pdf = verify_download(name, exp, sig)
        if pdf is None:
            raise HTTPException(404, "This report link is invalid or has expired.")
        return Response(pdf, media_type="application/pdf",
                        headers={"Content-Disposition": f'attachment; filename="{name}"'})


@app.get("/api/health")
async def health():
    from app.ai import writer
    from app.ai.local_llm import status as _llm_status
    from app.services.status import sign_in_state
    return {
        "status": "ok",
        # setup_required, auth_required and, with several servers, database
        **await sign_in_state(),
        "app": config.app_name,
        "version": config.app_version,
        "groq_configured": bool(config.groq_api_key),
        "claude_configured": bool(config.anthropic_api_key),
        "claude_model": config.claude_model if config.anthropic_api_key else None,
        "gemini_configured": bool(config.gemini_api_key),
        "max_file_mb": config.max_file_mb,
        "max_media_mb": config.max_media_mb,
        "data_ttl_days": config.data_ttl_days,
        "chat_available": writer.available(),
        "signup_enabled": config.signup_enabled,
        "turnstile_site_key": config.turnstile_site_key if config.turnstile_secret else "",
        "email_enabled": bool(config.smtp_host),
        "email_required": bool(config.smtp_host and config.require_email_verification),
        "business": {"name": config.business_name, "address": config.business_address,
                     "phone": config.business_phone, "email": config.support_email},
        # Which models data may be sent to, so a client on a server in
        # privacy mode can confirm it from outside the app. Anyone may ask,
        # so not where in the operator's network the local model is.
        "llm": {k: v for k, v in _llm_status().items() if k != "local_url"},
    }


# ── Serve built frontend (production single-container deploy) ──
_static = os.path.join(os.path.dirname(__file__), "..", "static")
if os.path.isdir(_static):
    app.mount("/assets", StaticFiles(directory=os.path.join(_static, "assets")),
              name="assets")

    @app.get("/{full_path:path}")
    async def spa(full_path: str):
        # Never let the SPA fallback swallow API routes — a typo'd path,
        # wrong HTTP method, or missing router must surface as a real
        # 404 JSON error, not a 200 with the app's index.html. Without
        # this guard, every broken /api/... call looks "successful" to
        # monitoring, tests, and browser devtools alike.
        if full_path.startswith("api/"):
            from fastapi import HTTPException
            raise HTTPException(404, f"No API route matches /{full_path}")
        target = _static_file(full_path)
        if target:
            return FileResponse(target)
        return FileResponse(os.path.join(_static_root, "index.html"))


_static_root = os.path.realpath(_static)


def _static_file(full_path: str) -> str | None:
    """The file under the static directory that `full_path` names, or None.

    The ASGI server percent-decodes the path before routing, so a request
    for `/%2Fetc%2Fpasswd` or `/..%2F..%2Fsrv%2Fdata%2F.secret_key` arrives
    here as an absolute or parent-relative path. `os.path.join` discards
    the static root for an absolute component and `..` walks out of it, so
    without a containment check this route served any file the process
    could read — the token-signing secret included — to anyone, with no
    authentication (the auth middleware only guards /api).
    """
    if not full_path:
        return None
    target = os.path.realpath(os.path.join(_static_root, full_path))
    if os.path.commonpath([target, _static_root]) != _static_root:
        return None
    return target if os.path.isfile(target) else None
