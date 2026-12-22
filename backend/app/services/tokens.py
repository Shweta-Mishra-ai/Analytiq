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
import time
from typing import Optional

from app.config import config

logger = logging.getLogger(__name__)

_secret_cache: Optional[bytes] = None


def _get_secret() -> bytes:
    """APP_SECRET env var if set; otherwise a persisted random secret, so
    tokens survive restarts without requiring config: in the shared database
    when there is one (every server must sign and check with the same key),
    else in DATA_DIR."""
    global _secret_cache
    if config.app_secret:
        return config.app_secret.encode("utf-8")
    if _secret_cache is not None:
        return _secret_cache
    from app.services import db
    if db.enabled():
        # The first server to ask publishes its key; a server moving from
        # files to the database keeps the key its tokens were signed with.
        _secret_cache = db.setting("token_secret", _file_secret_or_new)
        return _secret_cache
    path = os.path.join(config.data_dir, ".secret_key")
    os.makedirs(config.data_dir, exist_ok=True)
    if os.path.exists(path):
        with open(path, "rb") as f:
            _secret_cache = f.read()
    else:
        from app.services.files import replacing
        fresh = os.urandom(32)
        with replacing(path) as f:
            os.chmod(f.name, 0o600)       # before there is anything to read
            f.write(fresh)
        _secret_cache = fresh
    return _secret_cache


def _file_secret_or_new() -> bytes:
    path = os.path.join(config.data_dir, ".secret_key")
    try:
        with open(path, "rb") as f:
            existing = f.read()
        if len(existing) >= 32:
            return existing
    except OSError:
        pass
    return os.urandom(32)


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


def verify_token(token: str) -> Optional[str]:
    """Returns the username if the token is valid and unexpired, else None."""
    claims = verify_token_claims(token)
    return claims["u"] if claims else None


def verify_token_claims(token: str) -> Optional[dict]:
    """{"u": username, "iat": issued-at, "exp": expiry} for a valid,
    unexpired token, else None.

    `iat` lets the caller refuse a token issued before the account it
    names existed — see AuthMiddleware. Tokens issued before `iat` was
    added carry only `exp`; their issue time is recovered from it with the
    configured lifetime — exact while TOKEN_TTL_DAYS is unchanged, and
    approximate (by the size of the change) if it has been changed since.

    The token comes straight from a request header, so anything can be in
    it — including non-ASCII bytes, which `str.encode("ascii")` and
    `hmac.compare_digest` on str both raise on. An unhandled raise here is
    a 500 from the auth middleware for an unauthenticated caller; every
    malformed token must simply fail to verify.
    """
    if not token or "." not in token:
        return None
    payload_b64, _, sig = token.partition(".")
    try:
        payload_bytes = payload_b64.encode("ascii")
        sig_bytes = sig.encode("ascii")
    except UnicodeEncodeError:
        return None
    expected = hmac.new(_get_secret(), payload_bytes, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig_bytes, expected.encode("ascii")):
        return None
    try:
        payload = json.loads(_b64url_decode(payload_b64))
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    exp = payload.get("exp", 0)
    if not isinstance(exp, (int, float)) or exp < time.time():
        return None
    username = payload.get("u")
    if not (isinstance(username, str) and username):
        return None
    iat = payload.get("iat")
    if not isinstance(iat, (int, float)):
        iat = exp - config.token_ttl_days * 86400
    return {"u": username, "iat": float(iat), "exp": float(exp)}


# ── single-purpose links (email verification, password reset) ──────────
#
# Signed with a key derived for this use only, so a link mailed to someone
# can never be presented as a sign-in token, and a sign-in token can never
# be presented as a link.

def _purpose_key() -> bytes:
    return hmac.new(_get_secret(), b"analytiq-purpose-link-v1", hashlib.sha256).digest()


def issue_purpose_token(purpose: str, username: str, ttl_sec: int, **claims) -> str:
    payload = dict(claims, p=purpose, u=username, exp=time.time() + ttl_sec)
    body = _b64url(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    sig = hmac.new(_purpose_key(), body.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{body}.{sig}"


def verify_purpose_token(token: str, purpose: str) -> Optional[dict]:
    """The claims of a valid, unexpired link for `purpose`, else None."""
    if not token or "." not in token or len(token) > 2000:
        return None
    body, _, sig = token.partition(".")
    try:
        expected = hmac.new(_purpose_key(), body.encode("ascii"), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig.encode("ascii"), expected.encode("ascii")):
            return None
        payload = json.loads(_b64url_decode(body))
    except Exception:
        return None
    if (not isinstance(payload, dict) or payload.get("p") != purpose
            or not isinstance(payload.get("exp"), (int, float))
            or payload["exp"] < time.time() or not isinstance(payload.get("u"), str)):
        return None
    return payload
