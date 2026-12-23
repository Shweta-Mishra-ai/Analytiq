"""
services/sharing.py — sending someone a report without giving them an
account.

The product could produce a report and could not deliver one. A client
who wanted to show a finding to their CFO had to download a file and
attach it to an email, which means the CFO gets a PDF with no provenance
and the client's own audit trail has a hole in it where the most
important step happened.

A share link is a genuine widening of access, so every choice here is
about keeping it narrow:

**Signed, not guessed.** The link carries an HMAC over exactly what it
grants — one artifact, one owner, one expiry. Nothing in it is trusted;
a link that does not verify is refused without a database lookup, so a
flood of forged links costs no I/O.

**It expires, and the expiry is inside the signature.** A recipient
cannot extend their own access by editing a query parameter, because the
expiry is part of what was signed.

**One artifact, never a bearer token.** The link grants exactly the one
file it names. It is not a credential: it cannot list, cannot read a
dataset, cannot be traded for a session. If it leaks, the loss is that
report — which is the smallest a leak of a shareable link can be.

**Revocable.** A link can be withdrawn before it expires, because "we
sent it to the wrong address" happens and "wait three days" is not an
answer. Revocation is by artifact, recorded on the artifact itself, and
it is permanent: sharing the report again makes a new link and leaves
the withdrawn ones withdrawn.

**Recorded.** Creating a link and following one are both audit events.
Who a report was shared with is exactly the kind of question a client's
compliance team asks, and "we don't log that" is the wrong answer.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import threading
import time
from contextlib import contextmanager
from typing import List, Optional, Tuple

from app.services.load_control import Turns

logger = logging.getLogger(__name__)

# A share link is a wider grant than a session, so it lives a shorter
# life by default. Seven days covers "look at this on Monday" without
# covering "still works next quarter".
DEFAULT_TTL_DAYS = 7
MAX_TTL_DAYS = 90


class ShareError(Exception):
    """Refusal written for whoever followed the link."""


def _secret() -> bytes:
    # The same persisted secret the session tokens use: one secret to
    # protect, and rotating it invalidates both, which is the correct
    # blast radius for "the signing key leaked".
    from app.services.tokens import _get_secret
    return _get_secret()


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def mint(owner: str, artifact_id: str, ttl_days: int = DEFAULT_TTL_DAYS) -> Tuple[str, float]:
    """A share token for one artifact. Returns (token, expires_at)."""
    ttl = max(1, min(int(ttl_days or DEFAULT_TTL_DAYS), MAX_TTL_DAYS))
    expires = time.time() + ttl * 86400
    payload = json.dumps({"o": owner, "a": artifact_id, "exp": expires},
                         separators=(",", ":")).encode("utf-8")
    body = _b64(payload)
    sig = hmac.new(_secret(), body.encode("ascii"), hashlib.sha256).hexdigest()
    return "{}.{}".format(body, sig), expires


def _claims(token: str) -> dict:
    """What a valid token says, or raise ShareError.

    The signature is checked before anything is parsed, so a malformed
    or forged token costs one HMAC and no disk access.
    """
    if not token or "." not in token:
        raise ShareError("That link is not valid.")
    body, _, sig = token.partition(".")
    # The token arrives as a URL path segment, so it can be any text at
    # all. A mint always produces base64url; anything that is not even
    # ASCII is refused here rather than raising out of .encode() and
    # reaching whoever followed the link as a 500 on a public route.
    try:
        signed = body.encode("ascii")
        expected = hmac.new(_secret(), signed, hashlib.sha256).hexdigest()
        genuine = hmac.compare_digest(sig.encode("ascii"),
                                      expected.encode("ascii"))
    except UnicodeEncodeError:
        raise ShareError("That link is not valid.") from None
    if not genuine:
        raise ShareError("That link is not valid.")

    try:
        payload = json.loads(_unb64(body))
    except Exception:
        raise ShareError("That link is not valid.") from None

    if payload.get("exp", 0) < time.time():
        raise ShareError(
            "That link has expired. Ask whoever sent it for a new one — "
            "links are short-lived on purpose, so a report cannot keep "
            "circulating long after the data behind it moved on.")
    if not payload.get("o") or not payload.get("a"):
        raise ShareError("That link is not valid.")
    return payload


def read(token: str) -> Tuple[str, str]:
    """(owner, artifact_id) for a valid token, or raise ShareError."""
    payload = _claims(token)
    return str(payload["o"]), str(payload["a"])


# ── giving one out ───────────────────────────────────────

# Two links asked for together would each find the last place free.
_granting = Turns()


def share(owner: str, artifact_id: str, ttl_days: int = DEFAULT_TTL_DAYS,
          note: str = "", counted: bool = True) -> Tuple[str, float]:
    """A link to this report, written down in both places that ask.

    Returns (token, expires_at). Raises LookupError if there is no such
    report, and QuotaExceeded if the account has as many working links as
    its plan allows. `counted` is off for a scheduled report: that is its
    own allowance, and one already promised to somebody must not fail to
    arrive because of the links sent out by hand since.
    """
    from app.services import quota
    from app.services.artifacts import store as artifacts
    from app.services.dataset_store import store as datasets

    art = artifacts.get(owner, artifact_id)
    if art is None:
        raise LookupError("That report is not available.")

    with _granting(owner):
        if counted:
            quota.check_room(owner, "share_links", live_count(owner))
        token, expires = mint(owner, artifact_id, ttl_days)
        record_share(owner, artifact_id, expires, note)
    datasets.record_event(owner, art.dataset_id, "share", {
        "artifact_id": artifact_id, "expires_at": expires,
        "note": note[:120],
    })
    return token, expires


# ── what has been given out, and taken back ──────────────

# Every change to a report's sharing record goes through _editing().
# Opening a link counts a view, so a recipient reading the report while
# its owner withdrew it could write back the record as it was before —
# and undo the withdrawal at the exact moment it mattered.
_lock = threading.RLock()


@contextmanager
def _editing(owner: str, artifact_id: str):
    from app.services.artifacts import store as artifacts

    with _lock:
        art = artifacts.get(owner, artifact_id)
        yield art
        if art is not None:
            artifacts.update(art)


def _withdrawn(art, share: dict) -> bool:
    """Whether this link was taken back.

    A withdrawal covers every link that existed when it was made, and
    none made since. It used to be a flag that the next share cleared,
    so sending the report to the right person brought back the link that
    had gone to the wrong one.
    """
    revoked_at = float(art.meta.get("shares_revoked_at") or 0.0)
    return bool(revoked_at) and float(share.get("created_at") or 0.0
                                      ) <= revoked_at


def live_links(art, now: Optional[float] = None) -> List[dict]:
    """The links to this report that still open it."""
    now = time.time() if now is None else now
    return [share for share in art.meta.get("shares") or []
            if float(share.get("expires_at") or 0.0) > now
            and not _withdrawn(art, share)]


def live_count(owner: str) -> int:
    """How many links open something of this account's right now."""
    from app.services.artifacts import store as artifacts

    now = time.time()
    return sum(len(live_links(art, now))
               for art in artifacts.list(owner, limit=None))


def revoke(owner: str, artifact_id: str) -> bool:
    """Withdraw every link to an artifact before it expires."""
    with _editing(owner, artifact_id) as art:
        if art is None:
            return False
        art.meta["shares_revoked_at"] = time.time()
    logger.info("share links for artifact %s revoked by %s",
                artifact_id, owner)
    return True


def is_revoked(token: str) -> bool:
    """Whether the link carrying this token was taken back."""
    from app.services.artifacts import store as artifacts

    payload = _claims(token)
    art = artifacts.get(str(payload["o"]), str(payload["a"]))
    if art is None:
        return False
    # A link and its record share an expiry to the microsecond, which
    # is what identifies it — tokens already in people's inboxes carry
    # nothing else that could.
    for share in art.meta.get("shares") or []:
        if abs(float(share.get("expires_at") or 0.0)
               - float(payload["exp"])) < 1e-3:
            return _withdrawn(art, share)
    return bool(art.meta.get("shares_revoked_at"))


def record_share(owner: str, artifact_id: str, expires_at: float,
                 note: str = "") -> None:
    """Note on the artifact that a link exists, and when it dies.

    The report is kept for at least as long. A link could be given for
    ninety days and a report was swept after thirty, so whoever had the
    link was told the report had expired two months before the date they
    were given with it.
    """
    with _editing(owner, artifact_id) as art:
        if art is not None:
            if art.expires_at:
                art.expires_at = max(art.expires_at, float(expires_at))
            art.meta.setdefault("shares", []).append(
                {"created_at": time.time(), "expires_at": expires_at,
                 "note": note[:120]})


def record_access(owner: str, artifact_id: str) -> None:
    """Count a follow. Who saw the report is a question clients ask."""
    with _editing(owner, artifact_id) as art:
        if art is not None:
            art.meta["share_views"] = int(art.meta.get("share_views", 0)) + 1
            art.meta["last_viewed_at"] = time.time()
