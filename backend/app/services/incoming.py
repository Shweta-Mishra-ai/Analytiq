"""
services/incoming.py — what a request may hold, checked before any route
reads it.

Two kinds of request used to reach the routes and break them:

  - one that is too large. A body was read into memory whole, whatever its
    size and whoever sent it: one 150 MB "sign in" took 750 MB, and needed
    no account;
  - one with text that nothing can store (a NUL character, or half of a
    surrogate pair: an emoji cut in two), or with a number that is not one
    (NaN, which JSON does not have but Python reads). Over twenty routes
    answered 500.

Both are refused here, once, in words the sender can act on. An upload has
the limit of the route it goes to; it is counted as it arrives, so it is cut
off at the limit rather than saved in full and then refused.
"""
from __future__ import annotations

import json
import logging
import math
import re
from typing import Any, Callable, Optional

from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse

from app.config import config
from app.services.text import IN_JSON, UNUSABLE

logger = logging.getLogger(__name__)

MB = 2 ** 20
# Nothing but an upload comes near this: the largest other requests are
# 200 KB of pasted CSV text and the roles of a few thousand columns.
MAX_BODY_BYTES = 2 * MB
# What a form adds around the file in it: boundaries, headers, the name.
_FORM_BYTES = MB
MAX_STATEMENT_MB = 10

_UPLOADS: tuple[tuple[re.Pattern, Callable[[], int]], ...] = (
    (re.compile(r"/api/datasets/upload"), lambda: config.max_file_mb),
    (re.compile(r"/api/datasets/extract-from-(?:image|video)"), lambda: config.max_media_mb),
    (re.compile(r"/api/rag/kb/[^/]+/files"), lambda: config.max_media_mb),
    (re.compile(r"/api/admin/upi-payments/statement"), lambda: MAX_STATEMENT_MB),
)

# Signed by the provider over the exact bytes. A buyer's name with half an
# emoji in it must not cost them the payment: these are never refused for
# what they hold, only for their size.
_SIGNED = {"/api/billing/webhook/razorpay", "/api/billing/webhook/stripe"}


def upload_limit_mb(path: str) -> Optional[int]:
    """The largest file the route at `path` takes; None if it takes none."""
    for pattern, limit in _UPLOADS:
        if pattern.fullmatch(path.rstrip("/")):
            return limit()
    return None


def too_large(limit_mb: int) -> str:
    return f"The file is larger than the {limit_mb} MB limit."


# ── what is in it ─────────────────────────────────────────

_BAD_TEXT = ("Your request holds a character that cannot be stored (a NUL character, or half "
             "of an emoji). Remove it and try again.")
_BAD_NUMBER = "Your request holds a number that is not one (NaN or infinity)."
_NOT_UTF8 = "The request is not UTF-8 text."
# Bodies that contain none of this are fine as they are, and are not parsed
# twice. The last two are numbers too large for a computer: 1e999.
_SUSPECT = re.compile(IN_JSON.pattern + rb"|NaN|Infinity|[eE]\+?[0-9]{3}|[0-9]{300}")


def content_problem(body: bytes) -> Optional[str]:
    """What is wrong with the text and numbers in a JSON body, or None."""
    if b"\x00" in body:
        return _NOT_UTF8                 # never valid in JSON sent over HTTP
    if not _SUSPECT.search(body):
        return None
    try:
        text = body.decode("utf-8-sig")
    except UnicodeDecodeError:
        return _NOT_UTF8
    try:
        value = json.loads(text)
    except (ValueError, RecursionError):
        return None                      # not JSON: the route says so
    todo: list[Any] = [value]
    while todo:
        v = todo.pop()
        if isinstance(v, str):
            if UNUSABLE.search(v):
                return _BAD_TEXT
        elif isinstance(v, float):
            if not math.isfinite(v):
                return _BAD_NUMBER
        elif isinstance(v, dict):
            todo.extend(v)
            todo.extend(v.values())
        elif isinstance(v, list):
            todo.extend(v)
    return None


# ── the middleware ────────────────────────────────────────

# Files that arrive are kept on the server's own disk until their turn, so
# one client may send only this many at the same moment. The page sends them
# one after another.
MAX_UPLOADS_AT_ONCE = 4


class _TooLarge(Exception):
    pass


class _CutOff(Exception):
    """The sender went away before the body was complete."""


async def _read(receive, most: int) -> bytes:
    body = bytearray()
    while True:
        message = await receive()
        if message["type"] == "http.disconnect":
            raise _CutOff
        body += message.get("body", b"")
        if len(body) > most:
            raise _TooLarge
        if not message.get("more_body", False):
            return bytes(body)


def _replayed(body: bytes, receive):
    """A `receive` that hands over `body`, then whatever comes after it."""
    given = False

    async def again():
        nonlocal given
        if given:
            return await receive()
        given = True
        return {"type": "http.request", "body": body, "more_body": False}
    return again


def _counted(receive, most: int, refusal: str):
    """A `receive` that ends the request once more than `most` bytes of it
    have arrived."""
    total = 0

    async def next_part():
        nonlocal total
        message = await receive()
        if message["type"] == "http.request":
            total += len(message.get("body", b""))
            if total > most:
                raise HTTPException(413, refusal)
        return message
    return next_part


def _header(scope, name: bytes) -> str:
    for k, v in scope.get("headers", ()):
        if k.lower() == name:
            return v.decode("latin-1").strip()
    return ""


class IncomingMiddleware:
    """Innermost, right around the routes: whoever is not signed in has been
    turned away before any body is read."""

    def __init__(self, app):
        self.app = app
        self._uploading: dict[str, int] = {}       # only touched on the event loop

    async def _upload(self, scope, receive, send, refuse) -> None:
        # "local": the one user of an install on their own machine.
        who = scope.get("state", {}).get("username", "local")
        now = self._uploading.get(who, 0)
        if who != "local" and now >= MAX_UPLOADS_AT_ONCE:
            await refuse(429, f"You already have {now} uploads in progress. Please try again "
                              "when one of them has finished.")
            return
        self._uploading[who] = now + 1
        try:
            await self.app(scope, receive, send)
        finally:
            self._uploading[who] -= 1
            if not self._uploading[who]:
                del self._uploading[who]

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path = scope["path"]
        if path == "/mcp":
            # The connector's address as people type it, without the slash.
            path = "/mcp/"
            scope = dict(scope, path=path, raw_path=b"/mcp/")
        proto = _header(scope, b"x-forwarded-proto").split(",")[0].strip().lower()
        if scope.get("scheme") == "http" and proto == "https":
            # Behind a proxy that ends HTTPS; redirects must not lose it.
            scope = dict(scope, scheme="https")

        async def refuse(status: int, message: str) -> None:
            await _refusal(path, status, message)(scope, receive, send)

        if "\x00" in path or b"%00" in scope.get("query_string", b""):
            await refuse(400, _BAD_TEXT)
            return
        if scope["method"] in ("GET", "HEAD", "OPTIONS"):
            await self.app(scope, receive, send)
            return

        limit_mb = upload_limit_mb(path)
        if limit_mb is None:
            most, refusal = MAX_BODY_BYTES, "This request is too large."
        else:
            most, refusal = limit_mb * MB + _FORM_BYTES, too_large(limit_mb)
        declared = _header(scope, b"content-length")
        if declared.isdigit() and int(declared) > most:
            await refuse(413, refusal)
            return
        if limit_mb is not None:
            await self._upload(scope, _counted(receive, most, refusal), send, refuse)
            return
        try:
            body = await _read(receive, most)
        except _TooLarge:
            await refuse(413, refusal)
            return
        except _CutOff:
            await refuse(400, "The request was cut off.")      # nobody is there to read it
            return
        wrong = None if path in _SIGNED else content_problem(body)
        if wrong:
            await refuse(400, wrong)
            return
        await self.app(scope, _replayed(body, receive), send)


def _refusal(path: str, status: int, message: str) -> JSONResponse:
    if path.startswith("/mcp"):
        # The connector's protocol has its own form for an error.
        return JSONResponse({"jsonrpc": "2.0", "id": None,
                             "error": {"code": -32600, "message": message}}, status_code=status)
    return JSONResponse({"detail": message}, status_code=status)


# ── a request that does not fit its route ─────────────────

_ERRORS_SHOWN = 20


async def invalid_request(_request, exc) -> JSONResponse:
    """Which fields are wrong, and how. The framework's own answer repeats
    what was sent: a password that was too long came back in it, and a
    number that is not one (NaN) made the answer itself fail."""
    return JSONResponse({"detail": [
        {"type": str(e.get("type", "")), "loc": [p if isinstance(p, int) else str(p)
                                                 for p in e.get("loc", ())],
         "msg": str(e.get("msg", ""))} for e in exc.errors()[:_ERRORS_SHOWN]]}, status_code=422)
