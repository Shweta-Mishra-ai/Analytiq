"""
services/auth.py — multi-tenant auth.

Each client gets their own account (POST /api/admin/users, admin-key
protected) and logs in with username/password (POST /api/auth/login)
to receive a token scoped to only their own data — see
`request.state.username`, which every dataset/RAG store call is keyed
on for isolation.

Account management itself (/api/admin/*) is gated by a separate admin
key (APP_ADMIN_KEY, or the legacy APP_PASSWORD name) — a master key
held only by whoever runs the deployment, never by a client.

Unset admin key *and* zero accounts created → single-user open dev
mode (unchanged from the original single-workspace behavior), so local
development and the test suite need zero setup. The moment either an
admin key is set or an account exists, auth is enforced.
"""
from __future__ import annotations
import logging

import hmac
import threading
import time

from fastapi import HTTPException
from starlette.concurrency import run_in_threadpool
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse

from app.config import config
from app.services.tokens import verify_token_claims
from app.services.user_store import user_store

logger = logging.getLogger(__name__)

# endpoints that must stay reachable without a token
PUBLIC_PATHS = {"/api/health", "/api/auth/login", "/api/auth/signup",
                "/api/auth/verify-email", "/api/auth/forgot-password",
                "/api/auth/reset-password",
                "/api/billing/plans",
                # Called by the payment providers, which have no token; each
                # verifies the provider's signature itself.
                "/api/billing/webhook/razorpay", "/api/billing/webhook/stripe"}

# implicit owner used only in single-user open dev mode
LOCAL_OWNER = "local"


def _open_mode() -> bool:
    return (not config.require_auth and not config.effective_admin_key
            and user_store.is_empty())


# The value in .env.example. Copied along with the file it is known to
# everyone who can read the repository: a server with it is locked as if no
# key were set, never open.
EXAMPLE_ADMIN_KEY = "choose_a_long_random_key"
# Shorter than this a key can be guessed; the admin screen says so.
MIN_ADMIN_KEY = 16


def usable_admin_key() -> str:
    key = config.effective_admin_key
    return "" if key.strip() == EXAMPLE_ADMIN_KEY else key


def setup_required() -> bool:
    """Sign-in is required but nobody can sign in: no admin key (or only the
    example one), no accounts."""
    return ((config.require_auth or bool(config.effective_admin_key))
            and not usable_admin_key() and user_store.is_empty())


class _Refused(Exception):
    def __init__(self, status: int, message: str, retry_after: int = 0):
        super().__init__(message)
        self.status = status
        self.headers = {"Retry-After": str(retry_after)} if retry_after else None


class AuthMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        # The path the router will serve. request.url is put together from
        # the Host header too, which the caller writes.
        path = request.scope["path"]
        if (not path.startswith("/api")
                or path in PUBLIC_PATHS
                # Signed, expiring report links (app/mcp_server.py); the
                # route verifies the signature itself.
                or path.startswith("/api/mcp-reports/")
                or request.method == "OPTIONS"):
            return await call_next(request)

        from app.services import db
        try:
            if db.enabled():
                # Looking the account up is a round trip to the database: off
                # the event loop, or every other request waits for it.
                who = await run_in_threadpool(_identify, request, path)
            else:
                who = _identify(request, path)
        except _Refused as e:
            return JSONResponse({"detail": str(e)}, status_code=e.status, headers=e.headers)
        request.state.username, request.state.is_admin = who
        return await call_next(request)


def _identify(request: Request, path: str) -> tuple[str, bool]:
    """Who an /api request is from, as (username, is_admin)."""
    if _open_mode():
        return LOCAL_OWNER, True
    header = request.headers.get("authorization", "")
    token = header[7:] if header.lower().startswith("bearer ") else ""
    if path.startswith("/api/admin"):
        return _identify_admin(request, token)
    user = _user_for_token(token)
    if user is None:
        raise _Refused(401, "Not authenticated")
    return user.username, False


def _identify_admin(request: Request, token: str) -> tuple[str, bool]:
    if token:
        from app.services.callers import address_key
        address = address_key(request)
        wait = admin_throttle.retry_after(address)
        if wait:
            raise _Refused(429, f"Too many wrong admin keys from your address "
                                f"({address[3:]}). Try again in {wait} s.", wait)
        if check_admin_key(token):
            return "admin", True
        # also allow a regular admin-flagged user account
        try:
            user = _user_for_token(token)
        except Exception:
            # Accounts cannot be read just now. It was not the admin key, so
            # it counts, or an outage would be the time to guess at it.
            admin_throttle.record_failure(address)
            raise
        if user is not None and user.is_admin:
            return user.username, True
        if user is None:
            admin_throttle.record_failure(address)
    raise _Refused(401, "Admin key required")


def _user_for_token(token: str):
    """The account a bearer token speaks for, or None.

    A token names a username, and usernames can be reused: offboard
    "acme", onboard a new client as "acme", and every token the old client
    still held used to open the new client's data for up to
    TOKEN_TTL_DAYS. A token issued before the account was created is
    therefore not that account's token.
    """
    claims = verify_token_claims(token) if token else None
    if not claims:
        return None
    user = user_store.get(claims["u"])
    if user is None or claims["iat"] < user.created_at:
        return None
    # Issued before the password was last changed: signed out. (The token
    # handed back by the change itself is issued after it is recorded.)
    if claims["iat"] < user.password_changed_at:
        return None
    return user


class LoginThrottle:
    """Refuses further attempts on a username after repeated failures.

    Without it nothing slows online password guessing: every attempt is
    answered as fast as PBKDF2 allows, indefinitely. In memory, so a restart
    clears it, which is acceptable for a throttle whose job is to make
    guessing slow, not impossible.
    """

    def __init__(self, max_failures: int = 10, window_sec: float = 900.0):
        self.max_failures = max_failures
        self.window_sec = window_sec
        self._failures: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def _recent(self, key: str, now: float) -> list[float]:
        recent = [t for t in self._failures.get(key, []) if now - t < self.window_sec]
        if recent:
            self._failures[key] = recent
        else:
            self._failures.pop(key, None)
        return recent

    def _wait(self, recent: list[float], now: float) -> int:
        if len(recent) < self.max_failures:
            return 0
        # Until enough failures have aged out to leave room for one more.
        return max(1, int(self.window_sec - (now - recent[len(recent) - self.max_failures])))

    def retry_after(self, username: str) -> int:
        """Seconds until `username` may try again; 0 when it may now."""
        key = username.strip().lower()
        now = time.time()
        with self._lock:
            return self._wait(self._recent(key, now), now)

    def attempt(self, username: str) -> int:
        """Start a password check: 0 when it may go ahead, else the seconds
        to wait. An attempt that goes ahead is counted as a failure until
        `record_success` clears it, so a burst of guesses sent at once is
        held to the same limit as guesses sent one after another (checking
        and recording separately let every request of a burst through)."""
        key = username.strip().lower()
        now = time.time()
        with self._lock:
            wait = self._wait(self._recent(key, now), now)
            if not wait:
                self._failures.setdefault(key, []).append(now)
                if len(self._failures) > self._MAX_KEYS:
                    for k in list(self._failures):
                        self._recent(k, now)
            return wait

    _MAX_KEYS = 10_000

    def record_failure(self, username: str) -> None:
        key = username.strip().lower()
        now = time.time()
        with self._lock:
            self._recent(key, now)
            self._failures.setdefault(key, []).append(now)
            # A key is pruned only when that username is tried again, so one
            # failed attempt each on a stream of made-up usernames grew this
            # without bound. Drop every expired entry once it gets large.
            if len(self._failures) > self._MAX_KEYS:
                for k in list(self._failures):
                    self._recent(k, now)

    def record_success(self, username: str) -> None:
        with self._lock:
            self._failures.pop(username.strip().lower(), None)


class SharedLoginThrottle(LoginThrottle):
    """The same throttle counted in the shared database, so guesses spread
    over several servers meet one limit."""

    def __init__(self, max_failures: int = 10, window_sec: float = 900.0, engine=None,
                 prefix: str = "login:"):
        from app.services.limits import SharedWindow
        self.max_failures = max_failures
        self.window_sec = window_sec
        self._window = SharedWindow(max_failures, window_sec, prefix, engine)

    @staticmethod
    def _k(username: str) -> str:
        return username.strip().lower()

    def retry_after(self, username: str) -> int:
        return self._window.check(self._k(username))

    def attempt(self, username: str) -> int:
        return self._window.take(self._k(username))

    def record_failure(self, username: str) -> None:
        self._window.add(self._k(username))

    def record_success(self, username: str) -> None:
        self._window.clear(self._k(username))


class AdminKeyThrottle(SharedLoginThrottle):
    """The shared throttle, and this server's own count while the database
    cannot be reached. The admin key is checked without the database, and the
    screen that says what is wrong with it is behind that key."""

    def __init__(self, max_failures: int, window_sec: float = 900.0, engine=None,
                 prefix: str = "admin:"):
        super().__init__(max_failures, window_sec, engine, prefix)
        self._own = LoginThrottle(max_failures, window_sec)

    def _count(self, shared, own, key: str):
        from app.services import db
        try:
            return shared(key)
        except Exception as e:
            if not db.is_unavailable(e):
                raise
            logger.warning("wrong admin keys are counted by this server alone: %s", e)
            return own(key)

    def retry_after(self, username: str) -> int:
        return self._count(super().retry_after, self._own.retry_after, username)

    def record_failure(self, username: str) -> None:
        self._count(super().record_failure, self._own.record_failure, username)


def _make_throttle(max_failures: int, prefix: str, shared=SharedLoginThrottle) -> LoginThrottle:
    from app.services import db
    if db.enabled():
        return shared(max_failures, prefix=prefix)
    return LoginThrottle(max_failures)


# Wrong passwords: for one account from one address, and for one account from
# anywhere. Counted by the account alone, at ten, anybody who knew a username
# could keep its owner out.
login_throttle = _make_throttle(10, "login:")
account_throttle = _make_throttle(100, "account:")
# Wrong admin keys, by address. The admin page makes three requests with the
# key that was typed, so this is about ten tries.
admin_throttle = _make_throttle(30, "admin:", AdminKeyThrottle)


def _password_keys(username: str, request: Request) -> tuple[str, str]:
    from app.services.callers import address_key
    name = username.strip().lower()[:64]
    return f"{address_key(request)}|{name}", name


def start_password_check(username: str, request: Request) -> None:
    """Let a password be checked, or refuse with HTTPException 429. The check
    counts as a wrong password until `password_was_right`."""
    here, name = _password_keys(username, request)
    wait = login_throttle.attempt(here) or account_throttle.attempt(name)
    if wait:
        raise HTTPException(429, f"Too many failed attempts. Try again in {wait} s.",
                            headers={"Retry-After": str(wait)})


def password_was_right(username: str, request: Request) -> None:
    here, name = _password_keys(username, request)
    login_throttle.record_success(here)
    account_throttle.record_success(name)


def check_admin_key(candidate: str) -> bool:
    # Compared as bytes: compare_digest on str raises TypeError for any
    # non-ASCII character, and the candidate is an arbitrary header value.
    key = usable_admin_key()
    return bool(key) and hmac.compare_digest(
        candidate.encode("utf-8", "surrogateescape"),
        key.encode("utf-8", "surrogateescape"))


def current_owner(request: Request) -> str:
    """FastAPI dependency: the authenticated client's username, used to
    scope every dataset/RAG lookup. The middleware sets it on every
    non-public /api request, open mode included; a request that reached a
    route some other way is nobody's, and is refused."""
    username = getattr(request.state, "username", None)
    if username is None:
        raise HTTPException(401, "Not authenticated")
    return username


def is_admin(request: Request) -> bool:
    return bool(getattr(request.state, "is_admin", False))


def require_admin(request: Request) -> None:
    """FastAPI dependency of every /api/admin router."""
    if not is_admin(request):
        raise HTTPException(401, "Admin key required")
