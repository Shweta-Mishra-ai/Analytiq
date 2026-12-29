"""
services/links.py — the address people reach this server at.

A link in an email is never built from the request that asked for it. The
Host and X-Forwarded-Host headers are the caller's to write, so anyone could
ask for a password reset for somebody else's account and have the email
point at their own site, which then received the token when the link was
opened. Emails use an address the server knows by itself: APP_PUBLIC_URL,
or what the host (Render, Railway) says it is.
"""
from __future__ import annotations

import logging
import os
from typing import Mapping
from urllib.parse import urlsplit

from fastapi import HTTPException

from app.config import config

logger = logging.getLogger(__name__)


def known() -> str:
    """This server's public address from its own settings, or ""."""
    for value in (config.public_url, os.environ.get("RENDER_EXTERNAL_URL", ""),
                  os.environ.get("RAILWAY_PUBLIC_DOMAIN", "")):
        value = value.strip().rstrip("/")
        if value:
            return value if "://" in value else "https://" + value
    return ""


def scheme_of(headers: Mapping[str, str], scheme: str) -> str:
    """"https" or "http" as the caller's browser sees it: a proxy that ends
    HTTPS says so in X-Forwarded-Proto, the first in a chain first."""
    return headers.get("x-forwarded-proto", "").split(",")[0].strip().lower() or scheme


def _asked_for(headers: Mapping[str, str], scheme: str) -> str:
    host = headers.get("x-forwarded-host") or headers.get("host") or "localhost"
    return f"{scheme_of(headers, scheme)}://{host}"


def base_url(headers: Mapping[str, str], scheme: str = "https") -> str:
    """For what goes back to the caller and nobody else (their connector's
    address, where their own checkout returns to): the known address, else
    the one they used."""
    return known() or _asked_for(headers, scheme)


def for_email(headers: Mapping[str, str], scheme: str = "https") -> str:
    """For a link in an email. Without a known address, only a server being
    tried out on somebody's own machine can send one."""
    if known():
        return known()
    asked = f"{scheme}://{headers.get('host') or ''}"
    try:
        host = urlsplit(asked).hostname or ""
    except ValueError:
        host = ""
    if host in ("localhost", "127.0.0.1", "::1"):
        return asked
    logger.error("no link can be emailed: set APP_PUBLIC_URL to this server's address")
    raise HTTPException(503, "Links cannot be emailed from this server yet; please contact "
                             "support.")
