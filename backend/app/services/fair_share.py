"""
services/fair_share.py — no account may take the service from the rest.

Requests are answered by a fixed number of threads. The limits on reports
and training left everything else open: forty questions to a database that
never answers, or one browser asking for forty analyses at once, held
every thread there was, and nobody could so much as sign in.

Each account now has a few requests under way at a time and the rest of
its own wait their turn. They wait here, before a thread is given to
them, so waiting costs the others nothing.

The size of a request is checked here too. A file was measured once all
of it had been written to the server's disk, which is late.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Dict, List

from fastapi import HTTPException
from starlette.responses import JSONResponse

from app.config import config

logger = logging.getLogger(__name__)

# A browser opens six connections to one address, so this is every
# request a page can make at once and no more.
AT_ONCE = 6
WAIT_SECONDS = 60.0

MB = 1024 * 1024

# A question, a filter, a report in Markdown. Never a file.
PLAIN_BODY_MB = 2


# What a form adds around the file it carries.
WRAPPING = MB


def most_bytes(content_type: str) -> int:
    """The largest body worth reading. What a plan allows is less, and is
    asked where the kind of file is known."""
    if content_type.lower().startswith("multipart/form-data"):
        return (max(config.max_file_mb, config.max_media_mb)) * MB
    return PLAIN_BODY_MB * MB


class FairShareMiddleware:
    """Goes inside AuthMiddleware, which says whose request it is and
    turns away whoever is nobody's before anything here is counted."""

    def __init__(self, app):
        self.app = app
        # account -> [places, how many hold or want one]. Kept only while
        # somebody does.
        self._accounts: Dict[str, List] = {}

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not scope["path"].startswith("/api"):
            return await self.app(scope, receive, send)

        headers = {k.decode("latin-1").lower(): v.decode("latin-1")
                   for k, v in scope.get("headers", [])}
        most = most_bytes(headers.get("content-type", ""))
        said = headers.get("content-length", "")
        if said.isdigit() and int(said) > most + WRAPPING:
            return await JSONResponse(
                {"detail": _size_refusal(most)}, status_code=413,
            )(scope, receive, send)
        receive = _counted(receive, most)

        account = (scope.get("state") or {}).get("username")
        if not account:
            return await self.app(scope, receive, send)

        held = self._accounts.setdefault(
            account, [asyncio.Semaphore(AT_ONCE), 0])
        held[1] += 1
        try:
            try:
                await asyncio.wait_for(held[0].acquire(), WAIT_SECONDS)
            except asyncio.TimeoutError:
                logger.warning("%s has had %d requests under way for %.0fs; "
                               "one more was refused", account, AT_ONCE,
                               WAIT_SECONDS)
                return await JSONResponse(
                    {"detail": "Your earlier requests are still being worked "
                               "on. Try again when they have finished."},
                    status_code=429, headers={"Retry-After": "15"},
                )(scope, receive, send)
            try:
                await self.app(scope, receive, send)
            finally:
                held[0].release()
        finally:
            held[1] -= 1
            if not held[1]:
                self._accounts.pop(account, None)


def _size_refusal(most: int) -> str:
    return ("That is more than this server accepts in one request, which is "
            "{:,.0f} MB.".format(most / MB))


def _counted(receive, most: int):
    """For a body that did not say how long it is, or did not tell the
    truth."""
    seen = 0

    async def counting():
        nonlocal seen
        message = await receive()
        seen += len(message.get("body") or b"")
        if seen > most + WRAPPING:
            raise HTTPException(413, _size_refusal(most))
        return message

    return counting
