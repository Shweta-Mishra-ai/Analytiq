"""
services/limits.py — the limits that keep one client from taking the
service down for all of them.

Measured on this app: the process idles at about 240 MB; a few PDF reports
at once take it to 700 MB; a 59 MB upload peaks at 1 GB. None of that was
bounded, so a handful of clients pressing "Generate report" together, or
one large upload, could run a small server out of memory and kill every
session. Three limits:

  - heavy jobs (uploads, reports, model training) run a few at a time and
    the rest wait their turn, then get a clear "busy" answer;
  - each client has a storage quota and a dataset count, and uploads stop
    before the disk is full rather than after;
  - each caller has a request rate.

All are settings (see config.py) so they can follow the size of the server.
"""
from __future__ import annotations

import logging
import shutil
import threading
import time
from contextlib import contextmanager
from typing import Optional

from fastapi import HTTPException

from app.config import config

logger = logging.getLogger(__name__)


# ── heavy jobs ───────────────────────────────────────────

class JobGate:
    """Jobs run `slots` at a time and the others wait their turn.

    Each one that waits holds one of the server's 40 worker threads, which
    every other request needs too. So only `queue` may wait, and the next is
    told the server is busy at once; and one client has at most `per_client`
    jobs running or waiting, or a burst from one would take every place.
    """

    def __init__(self, slots: int, wait_sec: float, queue: Optional[int] = None,
                 per_client: int = 4):
        self.slots = max(1, int(slots))
        self.wait_sec = wait_sec
        self.queue = self.slots * 6 if queue is None else queue
        self.per_client = per_client
        self._sem = threading.BoundedSemaphore(self.slots)
        self._lock = threading.Lock()
        self._of: dict[str, int] = {}
        self.running = 0
        self.waiting = 0

    @contextmanager
    def job(self, what: str = "request", client: str = ""):
        """`client`: whose job it is. "" and "local" (the one user of an
        install on their own machine) are not limited per client."""
        counted = client not in ("", "local")
        with self._lock:
            if counted and self._of.get(client, 0) >= self.per_client:
                raise HTTPException(
                    429, "You already have {} analyses in progress. Your {} was not started; "
                         "please try again when one of them has finished.".format(
                             self.per_client, what), headers={"Retry-After": "30"})
            if self.waiting >= self.queue:
                raise self._busy(what, "the queue is full")
            self.waiting += 1
            if counted:
                self._of[client] = self._of.get(client, 0) + 1
        try:
            got = self._sem.acquire(timeout=self.wait_sec)
            with self._lock:
                self.waiting -= 1
                if got:
                    self.running += 1
            if not got:
                raise self._busy(what, f"none finished in {self.wait_sec} s")
            try:
                yield
            finally:
                with self._lock:
                    self.running -= 1
                self._sem.release()
        finally:
            if counted:
                with self._lock:
                    self._of[client] -= 1
                    if not self._of[client]:
                        del self._of[client]

    def _busy(self, what: str, why: str) -> HTTPException:
        logger.warning("refused a %s: %d jobs running, %s", what, self.slots, why)
        return HTTPException(
            503, "The server is busy with other analyses. Your {} was not started; "
                 "please try again in a minute.".format(what),
            headers={"Retry-After": "60"})

    def stats(self) -> dict:
        with self._lock:
            return {"slots": self.slots, "running": self.running, "waiting": self.waiting}


job_gate = JobGate(config.max_heavy_jobs, config.heavy_job_wait_sec)
media_gate = JobGate(config.max_media_jobs, config.heavy_job_wait_sec, queue=8)


def heavy_job(what: str = "request", client: str = ""):
    """`with heavy_job("report", owner):` around work that takes real memory."""
    return job_gate.job(what, client)


def media_job(what: str = "file", client: str = ""):
    """The same around pictures, videos, documents and downloads: a lot of
    memory held for minutes, mostly spent waiting for somebody else."""
    return media_gate.job(what, client)


# ── storage ──────────────────────────────────────────────

def owner_usage(owner: str) -> dict:
    """What a client stores: bytes held (datasets and knowledge bases) and
    number of datasets."""
    return usage_of([owner])[owner]


def usage_of(owners: list) -> dict[str, dict]:
    """`owner_usage` of each of these clients."""
    from app.services.dataset_store import store
    held = store.held_by(owners)
    try:
        from app.rag.vector_store import rag_store
        for owner, size in rag_store.held_by(owners).items():
            held[owner] = (held[owner][0], held[owner][1] + size)
    except ImportError:
        pass  # RAG deps not installed in this environment
    return {owner: {"used_mb": round(size / 2**20, 1), "datasets": n,
                    "quota_mb": config.max_storage_mb_per_owner,
                    "max_datasets": config.max_datasets_per_owner}
            for owner, (n, size) in held.items()}


def check_storage(owner: str, incoming_bytes: int, dataset: bool = True) -> None:
    """Refuse an upload that would pass the client's quota or leave the
    disk nearly full. A stored dataset takes about twice its file size
    (the original and the working copy); a knowledge base keeps the text of
    a file, never more than the file (`dataset=False`)."""
    usage = owner_usage(owner)
    # "local" is the single user of an install on their own machine (open
    # mode, or the local MCP server): their disk, no per-client quota.
    personal = owner == "local"
    if dataset and not personal and config.max_datasets_per_owner \
            and usage["datasets"] >= config.max_datasets_per_owner:
        raise HTTPException(
            413, "You have {} datasets, the most this account can hold. Delete one "
                 "you no longer need, then upload again.".format(usage["datasets"]))
    need_mb = incoming_bytes * (2 if dataset else 1) / 2**20
    if not personal and config.max_storage_mb_per_owner and \
            usage["used_mb"] + need_mb > config.max_storage_mb_per_owner:
        raise HTTPException(
            413, "This upload would pass your storage limit ({:.0f} MB used of {} MB). "
                 "Delete datasets you no longer need, then upload again.".format(
                     usage["used_mb"], config.max_storage_mb_per_owner))
    if not room_on_disk(need_mb):
        logger.error("disk nearly full: an upload of %.0f MB was refused", need_mb)
        raise HTTPException(
            507, "The server is out of storage space, so uploads are paused. "
                 "Please contact support.")


def room_on_disk(need_mb: float = 0.0) -> bool:
    """Whether the data disk can take `need_mb` more and keep its reserve
    (MIN_FREE_DISK_MB). The last of a disk is for accounts, credits and
    payments: a server that cannot save those stops working for everyone."""
    from app.services import blobs
    if blobs.store().kind != "local":
        return True       # object storage has no disk to fill
    try:
        free_mb = shutil.disk_usage(config.data_dir).free / 2**20
    except OSError:
        return True
    return free_mb - need_mb >= config.min_free_disk_mb


# ── request rate ─────────────────────────────────────────

class RateLimiter:
    """Requests per caller in a sliding minute, in memory (one process)."""

    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self._hits: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> int:
        """0 when allowed, else seconds until the caller may try again."""
        if self.per_minute <= 0:
            return 0
        now = time.time()
        with self._lock:
            hits = [t for t in self._hits.get(key, ()) if now - t < 60]
            if len(hits) >= self.per_minute:
                self._hits[key] = hits
                return max(1, int(60 - (now - hits[0])))
            hits.append(now)
            self._hits[key] = hits
            if len(self._hits) > 20_000:
                for k in [k for k, v in self._hits.items() if not v or now - v[-1] > 60]:
                    del self._hits[k]
            return 0


# ── counted across servers (DATABASE_URL set) ─────────────

class SharedWindow:
    """Events per key in a sliding window, kept in the shared database so
    every server counts every event. `take` checks and records in one step:
    the key's lock is held while its events are counted, so two servers
    cannot both allow the last one."""

    def __init__(self, limit: int, window_sec: float, prefix: str, engine=None):
        from app.services import db
        self._db = db
        self.limit = int(limit)
        self.window_sec = float(window_sec)
        self.prefix = prefix
        self._engine = engine

    def _eng(self):
        return self._engine or self._db.engine()

    def _key(self, key: str) -> str:
        return (self.prefix + key)[:200]

    def _times(self, c, k: str, now: float) -> list[float]:
        from sqlalchemy import select
        t = self._db.throttle_events
        return [r[0] for r in c.execute(
            select(t.c.t).where(t.c.key == k).where(t.c.t > now - self.window_sec)
            .order_by(t.c.t))]

    def _wait(self, times: list[float], now: float) -> int:
        """Seconds until one more is allowed: until enough of the recent
        events have aged out of the window; 0 when one is allowed now."""
        if len(times) < self.limit:
            return 0
        must_expire = times[len(times) - self.limit]
        return max(1, int(self.window_sec - (now - must_expire)))

    def check(self, key: str) -> int:
        """Like `take`, without recording anything."""
        now = time.time()
        with self._db.transaction(self._eng()) as c:
            return self._wait(self._times(c, self._key(key), now), now)

    def take(self, key: str) -> int:
        """0 when one more is allowed (and it is recorded), else the seconds
        until one is."""
        from sqlalchemy import insert
        t = self._db.throttle_events

        def run(c):
            now = time.time()
            k = self._key(key)
            self._db.lock_key(c, k)
            wait = self._wait(self._times(c, k, now), now)
            if not wait:
                c.execute(insert(t).values(key=k, t=now))
            return wait
        return self._db.atomic(run, self._eng())

    def add(self, key: str) -> None:
        from sqlalchemy import insert
        t = self._db.throttle_events
        self._db.atomic(lambda c: c.execute(insert(t).values(key=self._key(key), t=time.time())),
                        self._eng())

    def clear(self, key: str) -> None:
        from sqlalchemy import delete
        t = self._db.throttle_events
        self._db.atomic(lambda c: c.execute(delete(t).where(t.c.key == self._key(key))),
                        self._eng())


class WindowLimiter:
    """At most `per_window` events per key in `window_sec`, in memory (one
    server)."""

    def __init__(self, per_window: int, window_sec: float):
        self.per_window = per_window
        self.window_sec = window_sec
        self._seen: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.time()
        with self._lock:
            recent = [t for t in self._seen.get(key, []) if now - t < self.window_sec]
            if len(self._seen) > 10_000:
                self._seen = {k: v for k, v in self._seen.items()
                              if v and now - v[-1] < self.window_sec}
            allowed = len(recent) < self.per_window
            if allowed:
                recent.append(now)
            self._seen[key] = recent
            return allowed


class SharedWindowLimiter:
    """`WindowLimiter`, counted across every server."""

    def __init__(self, per_window: int, window_sec: float, prefix: str, engine=None):
        self.window = SharedWindow(per_window, window_sec, prefix, engine)

    def allow(self, key: str) -> bool:
        return self.window.take(key) == 0


class SharedRateLimiter(RateLimiter):
    """The request rate counted across every server: a counter per caller
    per minute in the shared database, the previous minute weighted by how
    much of it the sliding minute still covers. The counter row is locked
    while it is read, so the limit holds exactly however the requests are
    spread over the servers.

    A database that cannot be reached does not refuse requests: the limit
    is skipped (and logged) until it is back, as every route that needs the
    database reports its own error."""

    shared = True

    def __init__(self, per_minute: int, engine=None):
        from app.services import db
        self._db = db
        self.per_minute = per_minute
        self._engine = engine
        self._warned = 0.0

    def _eng(self):
        return self._engine or self._db.engine()

    def allow(self, key: str) -> int:
        if self.per_minute <= 0:
            return 0
        from sqlalchemy import select, update
        t = self._db.rate_windows
        key = key[:100]

        def run(c):
            now = time.time()
            window = int(now // 60)
            into = now - window * 60
            n = self._db.upsert_add(c, t, {"key": key, "window": window, "n": 1},
                                    ["key", "window"], "n")
            prev = c.execute(select(t.c.n).where(t.c.key == key)
                             .where(t.c.window == window - 1)).scalar() or 0
            before = (n - 1) + prev * (60 - into) / 60
            if before < self.per_minute:
                return 0
            # Not allowed: take this request back off the count.
            c.execute(update(t).where(t.c.key == key).where(t.c.window == window)
                      .values(n=t.c.n - 1))
            counted = n - 1
            if counted >= self.per_minute or prev <= 0:
                return max(1, int(60 - into))
            # Until enough of the previous minute has slid out of the window:
            # counted + prev * (60 - x) / 60 < per_minute.
            free_at = 60 - (self.per_minute - counted) * 60 / prev
            return max(1, int(free_at - into) + 1)
        try:
            return self._db.atomic(run, self._eng())
        except Exception:
            now = time.time()
            if now - self._warned > 60:
                self._warned = now
                logger.warning("request rate not checked: the database is unavailable",
                               exc_info=True)
            return 0


def window_limiter(per_window: int, window_sec: float, prefix: str):
    """The limiter for this kind of installation. `prefix` keeps its keys
    apart from the others' in the shared database."""
    from app.services import db
    if db.enabled():
        return SharedWindowLimiter(per_window, window_sec, prefix)
    return WindowLimiter(per_window, window_sec)


def _make_rate_limiter() -> RateLimiter:
    from app.services import db
    if db.enabled():
        return SharedRateLimiter(config.rate_limit_per_minute)
    return RateLimiter(config.rate_limit_per_minute)


rate_limiter = _make_rate_limiter()

