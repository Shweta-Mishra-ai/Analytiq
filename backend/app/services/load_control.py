"""
services/load_control.py — refusing work is better than dying under it.

Two limits, for two different failures that both look like "the app is
down" from outside.

**Concurrency.** Building a report is 3.0 seconds of CPU, measured on a
1,500-row dataset, and it runs on the request thread. Nothing bounded
how many of those could be in flight at once, so ten concurrent report
requests meant thirty CPU-seconds of work queued ahead of everything
else — including the platform's health check, which times out, and the
container is restarted mid-report for every user on it. The failure is
not that the eleventh report is slow; it is that the first ten took the
service with them.

A bounded number run at a time and the rest are told to come back, with
a Retry-After. A queue that grows without limit is not politeness, it is
the same crash with a delay in front of it.

**Rate.** A single account looping the report endpoint costs the same as
a hundred clients using it normally. The bucket here is per account and
per operation, so a client running reports cannot starve their own
uploads, and one account cannot starve another's.

Both limits live in this process. That is honest rather than ideal: on a
single-container deployment it is exactly right, and across several
replicas each holds its own share, so the effective limit is the
configured one times the replica count. Making it exact needs shared
state (Redis), which is a dependency this does not have and should not
grow until a deployment actually runs more than one replica.
"""
from __future__ import annotations

import logging
import threading
import time
import zlib
from collections import Counter, deque
from contextlib import contextmanager, nullcontext
from typing import Deque, Dict, List, Tuple

# Imported at module level, not inside admit(): this module uses
# `from __future__ import annotations`, so FastAPI resolves the
# `request: Request` hint as a STRING against this module's globals. A
# local import leaves it unresolvable, and FastAPI then treats it as a
# query parameter — every gated endpoint answered 422 "Field required:
# query.request" instead of running.
from fastapi import HTTPException, Request

logger = logging.getLogger(__name__)

# How many pieces of expensive work run at once. Two is deliberate on a
# small container: the work is CPU-bound, so more in flight than cores
# makes every one of them slower without finishing any sooner.
DEFAULT_CONCURRENCY = 2

# How long a caller waits for a slot before being turned away. Long
# enough to ride out a burst, short enough that the client gets an
# answer rather than a socket that eventually times out.
SLOT_WAIT_SECONDS = 20.0


class Busy(Exception):
    """Raised when the server is at capacity. Carries a retry hint."""

    def __init__(self, retry_after: int = 30):
        self.retry_after = retry_after
        super().__init__(
            "The server is at capacity building other reports. Try again "
            "in about {} seconds — the work is queued behind a small "
            "number of slots on purpose, so that a busy moment slows "
            "requests down instead of taking the service offline."
            .format(retry_after))


class RateLimited(Exception):
    """Raised when one account has asked for too much, too quickly."""

    def __init__(self, retry_after: int, limit: int, window_s: int, what: str):
        self.retry_after = retry_after
        super().__init__(
            "That is more than {} {} requests in {} seconds for this "
            "account. Wait about {} seconds and try again."
            .format(limit, SAID.get(what, what), window_s, retry_after))


class _Gate:
    """A few places, given out fairly, and a refusal instead of a queue
    without end.

    An account that holds a place gets another only while nobody with
    fewer is waiting. Without that, one customer asking for ten reports
    held every place for as long as they lasted.
    """

    def __init__(self, slots: int = DEFAULT_CONCURRENCY,
                 wait: float = SLOT_WAIT_SECONDS):
        self.slots = slots
        self.wait = wait
        self._turn = threading.Condition()
        self._held: Counter = Counter()
        self._waiting: List[str] = []

    def _may_go(self, account: str) -> bool:
        return (sum(self._held.values()) < self.slots
                and not any(self._held[other] < self._held[account]
                            for other in self._waiting))

    def take(self, account: str = "") -> None:
        with self._turn:
            self._waiting.append(account)
            try:
                if not self._turn.wait_for(lambda: self._may_go(account),
                                           timeout=self.wait):
                    logger.warning("load shed: all %d slots busy for %.0fs",
                                   self.slots, self.wait)
                    raise Busy()
                self._held[account] += 1
            finally:
                self._waiting.remove(account)
                self._turn.notify_all()

    def give_back(self, account: str = "") -> None:
        with self._turn:
            self._held[account] -= 1
            if self._held[account] <= 0:
                del self._held[account]
            self._turn.notify_all()

    def __enter__(self):
        self.take()
        return self

    def __exit__(self, *exc):
        self.give_back()
        return False


# One gate for the whole process. Report building, deck building and
# model training all draw on it, because they compete for the same CPU.
heavy = _Gate()

# Checking a password takes a tenth of a second of CPU, which is the point
# of it, and anybody at all may ask for it.
passwords = _Gate(slots=2, wait=5.0)


class Turns:
    """One at a time for each key, without a lock kept for every key.

    Held from asking whether something may be done to having done it.
    Two requests that each ask first and act afterwards are both told yes.
    """

    def __init__(self) -> None:
        self._locks = [threading.Lock() for _ in range(64)]

    def __call__(self, key: str):
        return self._locks[zlib.crc32(str(key).encode("utf-8")) % 64]


# No window below is longer than this.
LONGEST_WINDOW = 3600


class _RateLimiter:
    """A sliding window per (account, operation)."""

    def __init__(self):
        self._hits: Dict[Tuple[str, str], Deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, account: str, what: str, limit: int, window_s: int) -> None:
        now = time.monotonic()
        key = (account or "anonymous", what)
        with self._lock:
            hits = self._live(key, window_s, now)
            if len(hits) >= limit:
                retry = int(window_s - (now - hits[0])) + 1
                logger.info("rate limit: %s hit %d %s requests in %ds",
                            account, limit, what, window_s)
                raise RateLimited(retry, limit, window_s, what)
            hits.append(now)
            if len(self._hits) > self.REMEMBERED:
                self._forget(now)

    def left(self, account: str, what: str, limit: int, window_s: int) -> int:
        """How many more would be let through, without being one."""
        with self._lock:
            return limit - len(self._live((account or "anonymous", what),
                                          window_s, time.monotonic()))

    def forgive(self, account: str, what: str) -> None:
        with self._lock:
            self._hits.pop((account or "anonymous", what), None)

    def _live(self, key, window_s: int, now: float) -> Deque[float]:
        hits = self._hits.setdefault(key, deque())
        while hits and now - hits[0] > window_s:
            hits.popleft()
        return hits

    # Past this many callers, the ones who stopped calling are dropped.
    REMEMBERED = 5000

    def _forget(self, now: float) -> None:
        for key in [k for k, hits in self._hits.items()
                    if not hits or now - hits[-1] > LONGEST_WINDOW]:
            del self._hits[key]

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


limiter = _RateLimiter()


# What each operation costs, and therefore how often one account may ask
# for it. Reports are seconds of CPU; a listing is a dictionary lookup.
LIMITS = {
    "report":  (10, 60),     # 10 per minute
    "train":   (10, 60),
    "upload":  (30, 60),
    "analyse": (120, 60),
    # Each one is a question to the payment processor. A page waiting for
    # a payment to clear asks every few seconds.
    "billing": (30, 60),
    # What strangers may ask, all of them together.
    "signup":  (30, 60),
    "chat":    (30, 60),
    "database": (30, 60),
    "export":  (30, 60),
    "share":   (30, 60),
    "clean":   (30, 60),
    # A dashboard asks once for every tile, and again for every filter.
    "chart":   (400, 60),
}

# What each is called in the refusal.
SAID = {"train": "training", "analyse": "analysis"}

# Wrong passwords for one account from one address, and from anywhere.
# Counted by address first, so that a stranger guessing cannot lock the
# owner out.
WRONG_HERE = (10, 300)
WRONG_ANYWHERE = (100, 300)


def guard(account: str, what: str) -> None:
    """Rate-limit one operation for one account. Raises RateLimited."""
    limit, window = LIMITS.get(what, LIMITS["analyse"])
    limiter.check(account, what, limit, window)


# ── FastAPI wiring ────────────────────────────────────────

def _within_limit(account: str, what: str) -> None:
    try:
        guard(account, what)
    except RateLimited as e:
        raise HTTPException(
            429, str(e),
            headers={"Retry-After": str(e.retry_after)}) from None


@contextmanager
def _or_503():
    try:
        yield
    except Busy as e:
        raise HTTPException(
            503, str(e),
            headers={"Retry-After": str(e.retry_after)}) from None


@contextmanager
def guessing(username: str, address: str):
    """Around checking a password. Set `.wrong()` when it was not theirs.

    Ten wrong ones and the next is not looked at for a while; a right one
    clears them.
    """
    name = str(username or "").strip().lower()[:64]
    tried = (("{}@{}".format(name, address or "?"), WRONG_HERE),
             (name, WRONG_ANYWHERE))
    for key, (limit, window) in tried:
        if limiter.left(key, "wrong password", limit, window) <= 0:
            raise HTTPException(
                429, "Too many wrong passwords for this account. Wait a few "
                     "minutes and try again.", headers={"Retry-After": "300"})

    class _Attempt:
        def wrong(self) -> None:
            for key, (limit, window) in tried:
                try:
                    limiter.check(key, "wrong password", limit, window)
                except RateLimited:
                    logger.warning("wrong passwords for %r from %s", name,
                                   address)

        def right(self) -> None:
            limiter.forgive(tried[0][0], "wrong password")

    with _or_503():
        passwords.take(name)
    try:
        yield _Attempt()
    finally:
        passwords.give_back(name)


class _OneAtATime:
    """For what waits on somebody else's machine, for as long as that
    takes."""

    def __init__(self) -> None:
        self._busy: set = set()
        self._lock = threading.Lock()

    @contextmanager
    def __call__(self, account: str, still: str):
        with self._lock:
            if account in self._busy:
                raise HTTPException(429, still, headers={"Retry-After": "15"})
            self._busy.add(account)
        try:
            yield
        finally:
            with self._lock:
                self._busy.discard(account)


one_at_a_time = _OneAtATime()


def limited(what: str):
    """A dependency that rate-limits and nothing more.

    For requests that wait on something instead of computing it. Taking
    a heavy slot for one means that two customers at the till stop every
    report, and that two reports stop a customer from paying.
    """
    def dependency(request: Request):
        from app.services.auth import current_owner

        _within_limit(current_owner(request), what)

    return dependency


def admit(what: str, metered: str = ""):
    """A dependency that rate-limits, meters, and holds a heavy-work slot.

    Written as a generator dependency so the slot is released when the
    work is done, and with scope="function" before the answer is sent: a
    report read over a slow connection must not keep a place. Including when the handler raises, which a
    manual acquire/release around a long function body gets wrong the
    first time somebody adds an early return.

        @router.post("/{ds_id}/pdf",
                     dependencies=[Depends(admit("report", "reports"),
                                           scope="function")])

    `metered` names the monthly counter this endpoint spends, if any.
    Room for one is set aside before the work and it is counted only
    after it succeeded — billing a customer for a report that then
    failed to build is the kind of thing they remember. The generator
    learns whether the handler raised by watching for the exception
    FastAPI throws back in, which is the only signal available here.

    Rate limit and plan ceiling answer different questions and both
    belong: the limiter stops one account monopolising the box in the
    next sixty seconds, the ceiling is what the account bought.
    """
    def dependency(request: Request):
        from app.services import quota
        from app.services.auth import current_owner

        owner = current_owner(request)
        _within_limit(owner, what)

        with quota.tab(owner, metered, 1) if metered else nullcontext():
            with _or_503():
                heavy.take(owner)
            # The release stays in a `finally`. Narrowing it to `except
            # Exception` looks equivalent and is not: a client that
            # disconnects mid-report raises CancelledError, which derives
            # from BaseException, so the slot would never come back. Two
            # of those and every caller gets 503 until the process
            # restarts — which is the exact failure this module exists to
            # prevent.
            try:
                yield
            finally:
                heavy.give_back(owner)

    return dependency
