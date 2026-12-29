"""
services/tokens.py — lightweight signed bearer tokens for per-user auth.

Deliberately not JWT (no extra dependency): a small HMAC-SHA256-signed
payload is all this needs — one claim (username) and an expiry. Anyone
holding APP_SECRET can forge tokens, so it's generated and persisted to
disk the same way a real secret would be, and never logged or returned
by any endpoint.
"""
from __future__ import annotations
import logging

import base64
import hashlib
import hmac
import json
import os
import threading
import time
from typing import NamedTuple, Optional

from app.config import config
from app.services import kept

logger = logging.getLogger(__name__)

_secret_cache: Optional[bytes] = None
_secret_lock = threading.Lock()


def _get_secret() -> bytes:
    """APP_SECRET env var if set; otherwise a persisted random secret, so
    tokens survive restarts without requiring config. Kept with the
    accounts: a new one signs everybody out and breaks every share link."""
    global _secret_cache
    if config.app_secret:
        return config.app_secret.encode("utf-8")
    if _secret_cache is not None:
        return _secret_cache
    path = os.path.join(config.data_dir, ".secret_key")
    with _secret_lock:
        if _secret_cache is None:
            secret = kept.read(path, private=True)
            if not secret:
                secret = os.urandom(32)
                kept.write(path, secret, private=True)
            _secret_cache = secret
    return _secret_cache


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(s: str) -> bytes:
    pad = "=" * (-len(s) % 4)
    return base64.urlsafe_b64decode(s + pad)


def issue_token(username: str, ttl_days: Optional[int] = None) -> str:
    ttl = ttl_days if ttl_days is not None else config.token_ttl_days
    now = time.time()
    payload = json.dumps({
        "u": username,
        "iat": now,
        "exp": now + ttl * 86400,
    }, separators=(",", ":")).encode("utf-8")
    payload_b64 = _b64url(payload)
    sig = hmac.new(_get_secret(), payload_b64.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{payload_b64}.{sig}"


class Claim(NamedTuple):
    """What a genuine, unexpired token says."""
    username: str
    issued_at: float


def read_token(token: str) -> Optional[Claim]:
    """What this token says, or None if it is not one of ours."""
    if not token or "." not in token:
        return None
    payload_b64, _, sig = token.partition(".")
    try:
        # Whatever a client puts in the header arrives here, and a
        # stray non-ASCII character is not a reason to answer 500.
        expected = hmac.new(_get_secret(), payload_b64.encode("ascii"),
                            hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig.encode("ascii"),
                                   expected.encode("ascii")):
            return None
        payload = json.loads(_b64url_decode(payload_b64))
        username, expires = payload.get("u"), float(payload.get("exp") or 0)
        # Tokens did not always say when they were issued. For one that
        # does not, it is the lifetime they were all given before that —
        # and a second, so that rounding cannot place it before the
        # account it was issued to.
        issued = float(payload.get("iat")
                       or expires - config.token_ttl_days * 86400 + 1.0)
    except Exception:
        return None
    if expires < time.time():
        return None
    if not isinstance(username, str) or not username:
        return None
    return Claim(username, issued)

