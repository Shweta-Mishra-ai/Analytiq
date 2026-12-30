"""
services/alerts.py — what went wrong recently, and telling someone.

Every unexpected error is kept in a short in-memory list the admin screen
shows, so the owner sees a failure without reading server logs. With several
servers it is written to the shared database as well, and the screen shows
every server's errors, whichever one answers. With ALERT_WEBHOOK_URL set, it
is also posted to that address — at most once every five minutes, with a
count of what was held back, so a failing page hit a hundred times is one
message, not a hundred (one from each server, with several).
"""
from __future__ import annotations

import collections
import json
import logging
import queue
import threading
import time
import urllib.request
from typing import Optional

from app.config import config
from app.services import db

logger = logging.getLogger(__name__)

_KEPT = 50
_recent: collections.deque = collections.deque(maxlen=_KEPT)
_lock = threading.Lock()
_last_sent = 0.0
_held = 0
MIN_GAP_SEC = 300


def recent_errors() -> list:
    """The latest errors, newest first: every server's when they share a
    database that can be read, else this server's."""
    with _lock:
        here = list(reversed(_recent))
    if not db.enabled():
        return here
    try:
        shared = _read_shared()
    except Exception:
        logger.warning("other servers' errors could not be read", exc_info=True)
        return here
    # One of this server's may still be waiting to be written.
    known = {e["reference"] for e in shared}
    out = shared + [e for e in here if e["reference"] not in known]
    return sorted(out, key=lambda e: e["at"], reverse=True)[:_KEPT]


def _post(url: str, text: str) -> None:
    try:
        if not url.lower().startswith("https://"):
            raise ValueError("ALERT_WEBHOOK_URL must start with https://")
        req = urllib.request.Request(
            url, data=json.dumps({"text": text}).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST")
        # The address is checked to be https just above.
        urllib.request.urlopen(req, timeout=10).close()  # nosec B310
    except Exception as e:
        logger.warning("alert could not be sent: %s", e)


def record_error(reference: str, method: str, path: str, user: str, error: BaseException) -> None:
    """Note an unexpected error and, if configured, send an alert. Never
    raises and never waits on the network: this runs while a client is
    waiting for their answer."""
    global _last_sent, _held
    entry = {"reference": reference, "at": time.time(), "method": method, "path": path,
             "user": user, "error": "{}: {}".format(type(error).__name__, str(error)[:200])}
    if db.enabled():
        _share(entry)
    with _lock:
        _recent.append(entry)
        url = config.alert_webhook_url
        if not url:
            return
        now = time.time()
        if now - _last_sent < MIN_GAP_SEC:
            _held += 1
            return
        extra, _held, _last_sent = _held, 0, now
    text = "{} error: {} {} (user {}) - {} - reference {}".format(
        config.app_name, method, path, user, entry["error"], reference)
    if extra:
        text += " (+{} more since the last alert)".format(extra)
    threading.Thread(target=_post, args=(url, text), daemon=True).start()


# ── the list every server shares ─────────────────────────
#
# Written by one thread of its own. The error being recorded may be that the
# database is down: neither the client waiting for an answer nor a thread per
# error should hang on it. The thread waits, and stores them once it is back.

_AGAIN_SEC = 5.0

_unsaved: "queue.Queue[dict]" = queue.Queue(maxsize=200)
_writer: Optional[threading.Thread] = None


def _share(entry: dict) -> None:
    global _writer
    try:
        _unsaved.put_nowait(entry)
    except queue.Full:
        return                        # still in this server's list and log
    with _lock:
        if _writer is None or not _writer.is_alive():
            _writer = threading.Thread(target=_write_shared, name="error-log", daemon=True)
            _writer.start()


def _write_shared() -> None:
    while True:
        entry = _unsaved.get()
        waited = False
        while True:
            try:
                _save(entry)
            except Exception as e:
                if db.is_unavailable(e):
                    if not waited:
                        logger.warning("error %s will be stored when the database is back",
                                       entry["reference"])
                    waited = True
                    time.sleep(_AGAIN_SEC)
                    continue
                logger.warning("error %s is on this server's list only: %s",
                               entry["reference"], e)
            break
        _unsaved.task_done()


def _save(entry: dict) -> None:
    t = db.app_errors
    db.atomic(lambda c: c.execute(t.insert().values(
        at=entry["at"], reference=entry["reference"][:32], method=entry["method"][:10],
        path=entry["path"][:500], username=entry["user"][:64], error=entry["error"][:500],
        instance=db.INSTANCE_ID)))


def _read_shared() -> list:
    from sqlalchemy import select
    t = db.app_errors
    with db.transaction() as c:
        rows = c.execute(select(t).order_by(t.c.id.desc()).limit(_KEPT)).all()
    return [{"reference": r.reference, "at": r.at, "method": r.method, "path": r.path,
             "user": r.username, "error": r.error, "server": r.instance} for r in rows]
