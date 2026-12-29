"""
services/user_store.py — client accounts.

Each client gets a username/password created by the admin (see
POST /api/admin/users). Passwords are salted + PBKDF2-hashed, never
stored or returned in plaintext. Deliberately dependency-free (stdlib
hashlib) to match the rest of the project's minimal-dependency style.

Accounts persist as JSON rather than a pickle: this is the one file
whose contents are the login system, and unpickling it would run
whatever it happened to contain.

**Which plan an account is on is worked out, never written down.** The
store records facts — what signup gave the account, what Stripe has said
about each subscription it has held, what an operator granted by hand —
and `entitlement` derives the plan from them on every read. Storing the
answer instead meant every event had to be allowed to overwrite it, and
each way that can go wrong is somebody's money: an abandoned checkout
expiring took the plan off a customer who was paying for a different
subscription, and a late duplicate put a cancelled one back.
"""
from __future__ import annotations

import base64
import copy
import hashlib
import hmac
import json
import logging
import os
import secrets
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import Dict, Iterator, List, Optional, Tuple

from app.config import config
from app.services import kept, plans

logger = logging.getLogger(__name__)

_PBKDF2_ITERATIONS = 200_000

# Short enough not to drive people to a sticky note, long
# enough that the PBKDF2 work above is not the only defence.
MIN_PASSWORD_LENGTH = 8


# What Stripe has said about a subscription, reduced to what matters here.
#
# LIVE       somebody is paying for it.
# PAST_DUE   a charge failed and Stripe is retrying the card. The plan is
#            kept, for a while: cutting a customer off on the first
#            decline, for a card that usually succeeds on the retry, is a
#            worse mistake than a few days of unpaid service.
# SUSPENDED  nobody is paying, and it can still come back.
# ENDED      over. Stripe never revives one of these, so nothing that
#            arrives afterwards may either.
LIVE, PAST_DUE, SUSPENDED, ENDED = "live", "past_due", "suspended", "ended"

# How long a failing card keeps its plan. Stripe normally settles this
# itself within a few weeks, by collecting or by cancelling. This is the
# backstop for an account configured to leave an unpaid subscription
# past due indefinitely, which would otherwise be a paid plan for ever.
GRACE_DAYS = 30

# Ended subscriptions are kept so a replayed event is recognised as one.
# Only the recent ones can still be replayed.
KEEP_ENDED = 20

# How often to ask the bucket whether another container has written to the
# accounts. Only while there is a bucket.
LOOK_AGAIN_SECONDS = 15


@dataclass
class User:
    username: str
    salt: bytes
    password_hash: bytes
    created_at: float
    is_admin: bool = False
    # Added when accounts became self-service. Every field below has a
    # default because accounts created before them exist on disk, and a
    # deploy that cannot read its own users.json locks everyone out.
    email: str = ""
    # What the account has without paying for anything: the plan signup
    # put it on. Billing never writes here.
    plan: str = ""
    plan_since: float = 0.0
    # Set by the billing layer so a webhook can find the account again.
    billing_customer_id: str = ""
    # The last checkout opened for this account, so a second click can
    # find out what became of the first before it opens another.
    billing_checkout_id: str = ""
    # Every subscription Stripe has told us about, by id:
    #   plan         what it buys, or "" if its price is not one we know
    #   state        one of the four above
    #   at           the newest event about it so far. Delivery order is
    #                not promised, so an older one arriving later has to
    #                be recognisable as older. Kept per subscription:
    #                comparing one subscription's clock with another's
    #                refuses news that is perfectly good.
    #   customer     who Stripe charges for it
    #   test         bought with test keys, so no money is behind it
    #   failing_since  when the card first failed, or 0
    #   ends_at      when a cancellation already asked for takes effect
    subscriptions: Dict[str, dict] = field(default_factory=dict)
    # A plan an operator gave by hand, for a payment that did not come
    # through Stripe. It stands in for whatever signup gave, and it can
    # be made to end on its own: a month paid for by bank transfer should
    # not become a free year because nobody remembered to take it back.
    granted_plan: str = ""
    granted_until: float = 0.0
    granted_note: str = ""
    # When the password was last changed. Sessions from before then are
    # over: the reason to change one is often that somebody else has it.
    password_at: float = 0.0


@dataclass
class PublicUser:
    """Safe-to-return view of a user — never includes salt/hash."""
    username: str
    created_at: float
    is_admin: bool
    email: str = ""
    # The plan in force right now, and what puts it in force:
    # "granted", "subscription" or "signup".
    plan: str = ""
    plan_source: str = "signup"
    plan_until: float = 0.0
    plan_note: str = ""
    plan_since: float = 0.0
    billing_customer_id: str = ""
    billing_checkout_id: str = ""
    # The subscription Stripe is still billing this account for, or "".
    # Not the same question as whether it is paid: one whose card has
    # failed is still open, and a second checkout beside it would charge
    # the customer for both.
    billing_subscription_id: str = ""
    # Every open one. More than one means the customer is paying twice.
    open_subscriptions: Tuple[str, ...] = ()
    # Open ones whose price is not one this deployment sells: somebody is
    # being charged, and there is no telling what for.
    unpriced_subscriptions: Tuple[str, ...] = ()
    # A charge failed and the card is being tried again.
    past_due: bool = False
    # There is a subscription and nobody is paying for it any more. The
    # plan is off until they do.
    on_hold: bool = False
    cancels_at: float = 0.0
    # Sessions issued before this are not this account's any more.
    sessions_from: float = 0.0


def _counts(sub: dict) -> bool:
    """Whether a subscription means anything on this deployment.

    One bought while trying the shop out with Stripe's test keys stops
    counting the moment live keys are in place. Otherwise everybody who
    tested checkout would keep a paid plan for nothing, and be refused a
    real one because they already have it. The other way round it still
    counts: going back to test keys for an afternoon must not take
    anything away from people who are paying.
    """
    return not (sub.get("test") and config.stripe_live)


def _is_paid(sub: dict, now: float) -> bool:
    """Whether this subscription entitles its account to a plan."""
    if not _counts(sub):
        return False
    if sub.get("state") == LIVE:
        return True
    if sub.get("state") != PAST_DUE:
        return False
    failing = float(sub.get("failing_since") or 0.0)
    return not failing or now - failing < GRACE_DAYS * 86400


def _open(user: "User") -> List[str]:
    """Subscriptions Stripe has not finished with, best plan first."""
    ids = [i for i, sub in user.subscriptions.items()
           if sub.get("state") != ENDED and _counts(sub)]
    return sorted(ids, reverse=True, key=lambda i: (
        user.subscriptions[i].get("state") in (LIVE, PAST_DUE),
        plans.rank(user.subscriptions[i].get("plan", ""))))


def entitlement(user: "User", now: Optional[float] = None) -> Tuple[str, str]:
    """(plan, where it came from) for this account at this moment.

    What an operator granted stands in for what signup gave, while it
    lasts. Whatever is being paid for is on top of that, so neither
    paying nor being given something can leave a customer with less. To
    take a plan away from somebody who is paying for it, stop charging
    them for it.
    """
    now = time.time() if now is None else now
    plan, source = user.plan, "signup"
    if user.granted_plan and not (user.granted_until
                                  and now >= user.granted_until):
        plan, source = user.granted_plan, "granted"
    paid = plans.best(sub.get("plan", "")
                      for sub in user.subscriptions.values()
                      if _is_paid(sub, now))
    if paid and plans.rank(paid) >= plans.rank(plan):
        return paid, "subscription"
    return plan, source


def _plan_since(user: "User", now: float) -> float:
    """When the account came onto the plan it has at `now`.

    `plan_since` on the record is when somebody last changed it. A grant
    that runs out, and a failing card whose grace is up, change the plan
    with nobody there to write it down.
    """
    ends = [user.granted_until] + [
        float(sub["failing_since"]) + GRACE_DAYS * 86400
        for sub in user.subscriptions.values() if sub.get("failing_since")]
    since = user.plan_since
    for end in sorted(end for end in ends if since < end <= now):
        if entitlement(user, end)[0] != entitlement(user, end - 1)[0]:
            since = end
    return since


def _customer(user: "User") -> str:
    """The Stripe customer whose billing portal this account needs."""
    for subscription_id in _open(user):
        customer = user.subscriptions[subscription_id].get("customer")
        if customer:
            return str(customer)
    theirs = [sub for sub in user.subscriptions.values()
              if sub.get("customer") == user.billing_customer_id]
    if theirs and not any(_counts(sub) for sub in theirs):
        # Only ever a customer in Stripe's test mode, which live keys
        # cannot open. Whoever tried the shop out before it opened would
        # be left with a billing button that never works.
        return ""
    return user.billing_customer_id


def _hash_password(password: str, salt: bytes) -> bytes:
    return hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, _PBKDF2_ITERATIONS)


class UserStore:
    """Thread-safe, disk-backed store of client accounts."""

    def __init__(self, path: Optional[str] = None):
        self.path = path or os.path.join(config.data_dir, "users.json")
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self._lock = threading.RLock()
        self._looked = time.monotonic()
        self._looking = False
        self._version: Optional[str] = None
        self._users: dict[str, User] = self._load()

    def _load(self) -> dict[str, User]:
        try:
            # Asked for before the file is read, so that a change made in
            # between is noticed rather than missed.
            self._version = kept.version(self.path)
            held = kept.read(self.path, private=True)
            if held is None:
                return {}
            raw = json.loads(held.decode("utf-8"))
            return {name: self._from_record(rec)
                    for name, rec in raw.items()}
        except Exception:
            # An unreadable account file must not silently hand out an
            # empty store, because an empty store means first-run setup.
            logger.error("could not read the account file at %s", self.path,
                         exc_info=True)
            raise

    def _catch_up(self, within: float = 0.0) -> None:
        """Take in what another container has written since we last did.

        While a new version starts the old one is still answering, and
        whoever signs up or pays in those minutes does so there. Working
        on from what this one read at its own start would write over it.
        """
        with self._lock:
            if (kept.bucket() is None
                    or time.monotonic() - self._looked < within):
                return
            self._looked = time.monotonic()
            if kept.version(self.path) != self._version:
                self._users = self._load()

    def _glance(self) -> None:
        """The same, now and then, without keeping a request waiting."""
        with self._lock:
            if (self._looking or kept.bucket() is None
                    or time.monotonic() - self._looked < LOOK_AGAIN_SECONDS):
                return
            self._looking = True

        def look():
            try:
                self._catch_up()
            except Exception:
                logger.warning("could not check the accounts for changes",
                               exc_info=True)
            finally:
                self._looking = False
        threading.Thread(target=look, daemon=True,
                         name="accounts-check").start()

    @staticmethod
    def _from_record(rec: dict) -> User:
        """One account as it was written, whichever version wrote it.

        .get with a default throughout: a file written before a field
        existed is still a valid account file, and a KeyError here would
        lock every existing client out on the deploy that added it.
        """
        plan = str(rec.get("plan", "") or "")
        subscriptions = rec.get("subscriptions")
        if subscriptions is None:
            # Written when billing overwrote `plan` directly. The plan on
            # such an account is what its subscription bought, so it
            # moves onto the subscription and the account keeps nothing
            # of it once that ends.
            legacy = str(rec.get("billing_subscription_id", "") or "")
            subscriptions = {}
            if legacy:
                subscriptions[legacy] = {
                    "plan": plan, "state": LIVE,
                    "at": float(rec.get("billing_event_at", 0.0) or 0.0)}
                plan = plans.FALLBACK_PLAN
        return User(
            username=rec["username"],
            salt=base64.b64decode(rec["salt"]),
            password_hash=base64.b64decode(rec["password_hash"]),
            created_at=float(rec["created_at"]),
            is_admin=bool(rec.get("is_admin", False)),
            email=str(rec.get("email", "") or ""),
            plan=plan,
            plan_since=float(rec.get("plan_since", 0.0) or 0.0),
            billing_customer_id=str(rec.get("billing_customer_id", "") or ""),
            billing_checkout_id=str(rec.get("billing_checkout_id", "") or ""),
            subscriptions={str(k): dict(v)
                           for k, v in dict(subscriptions).items()},
            granted_plan=str(rec.get("granted_plan", "") or ""),
            granted_until=float(rec.get("granted_until", 0.0) or 0.0),
            granted_note=str(rec.get("granted_note", "") or ""),
            password_at=float(rec.get("password_at", 0.0) or 0.0),
        )

    @staticmethod
    def _to_record(user: User) -> dict:
        """The whole account, whatever fields it has grown.

        Not a list of names to keep in step: one left out would be a
        field that works until the next restart.
        """
        rec = asdict(user)
        rec["salt"] = base64.b64encode(user.salt).decode()
        rec["password_hash"] = base64.b64encode(user.password_hash).decode()
        return rec

    def _save(self) -> None:
        # JSON, not pickle: this file holds the credentials, and loading
        # a pickle executes whatever it contains. Salt and hash are raw
        # bytes, so they travel base64-encoded.
        payload = {name: self._to_record(u)
                   for name, u in self._users.items()}
        kept.write(self.path, json.dumps(payload).encode("utf-8"),
                   private=True)
        self._version = kept.version(self.path)

    @contextmanager
    def _edit(self, username: str) -> Iterator[Optional[User]]:
        """One account, to be changed and saved as a unit.

        Yields the account, or None if there is no such one. Nothing is
        written when nothing changed. If it cannot be written — a full
        disk — the change is taken back out of memory and the caller
        hears about it, so that what this process believes is always
        what the next one will read. A payment recorded only in memory
        is a payment lost at the next restart, after Stripe had been
        told that it arrived.
        """
        name = str(username or "").strip().lower()
        with self._lock:
            self._catch_up()
            user = self._users.get(name)
            if user is None:
                yield None
                return
            before = copy.deepcopy(user)
            try:
                yield user
                if user != before:
                    now = time.time()
                    # The change may take away what says when an earlier
                    # one happened, so that is written down with it.
                    user.plan_since = (
                        now if entitlement(user, now)[0]
                        != entitlement(before, now)[0]
                        else _plan_since(before, now))
                    self._save()
            except BaseException:
                self._users[name] = before
                raise

    def is_empty(self) -> bool:
        with self._lock:
            return len(self._users) == 0

    def exists(self, username: str) -> bool:
        with self._lock:
            return username in self._users

    def create(self, username: str, password: str,
               is_admin: bool = False, email: str = "",
               plan: str = "") -> PublicUser:
        username = username.strip().lower()
        if not username or not password:
            raise ValueError("Username and password are required")
        if len(password) < MIN_PASSWORD_LENGTH:
            raise ValueError("Password must be at least {} characters"
                             .format(MIN_PASSWORD_LENGTH))
        email = str(email or "").strip().lower()
        with self._lock:
            self._catch_up()
            if username in self._users:
                raise ValueError(f"User '{username}' already exists")
            # One account per address, so a password reset addresses one
            # account and "you already have an account" is answerable.
            if email and any(u.email == email for u in self._users.values()):
                raise ValueError("That email address already has an account")
            salt = secrets.token_bytes(16)
            now = time.time()
            user = User(
                username=username,
                salt=salt,
                password_hash=_hash_password(password, salt),
                created_at=now,
                is_admin=is_admin,
                email=email,
                plan=plan or "",
                plan_since=now if plan else 0.0,
            )
            self._users[username] = user
            try:
                self._save()
            except BaseException:
                del self._users[username]
                raise
            return self._public(user)

    def _public(self, user: User) -> PublicUser:
        now = time.time()
        plan, source = entitlement(user, now)
        open_ids = _open(user)
        current = user.subscriptions.get(open_ids[0], {}) if open_ids else {}
        granted = source == "granted"
        return PublicUser(
            username=user.username, created_at=user.created_at,
            is_admin=user.is_admin, email=user.email,
            plan=plan, plan_source=source,
            plan_until=user.granted_until if granted else 0.0,
            plan_note=user.granted_note if granted else "",
            plan_since=_plan_since(user, now),
            billing_customer_id=_customer(user),
            billing_checkout_id=user.billing_checkout_id,
            billing_subscription_id=open_ids[0] if open_ids else "",
            open_subscriptions=tuple(open_ids),
            unpriced_subscriptions=tuple(
                i for i in open_ids
                if not user.subscriptions[i].get("plan")),
            past_due=current.get("state") == PAST_DUE,
            on_hold=bool(open_ids) and not any(
                _is_paid(user.subscriptions[i], now) for i in open_ids),
            cancels_at=float(current.get("ends_at") or 0.0),
            sessions_from=max(user.created_at, user.password_at),
        )

    def record_subscription(self, username: str, subscription_id: str, *,
                            state: str, plan: str = "", asked_for: str = "",
                            customer_id: str = "", said_at: float = 0.0,
                            ends_at: float = 0.0, test: bool = False) -> str:
        """Write down what Stripe said about one subscription.

        Returns what became of it, because a caller holding somebody's
        payment has to know: "applied", "unchanged", "no such account",
        "already ended" or "out of date".

        `plan` is what its price buys. `asked_for` is the plan it was
        bought as, which is only true on the first day: the customer may
        have switched since. So the price is believed first, then what
        is already on record, and that only when there is nothing else —
        which is also what keeps people on their plan when the operator
        replaces a price and the old one is no longer in the settings.

        A subscription whose plan cannot be told is recorded all the
        same. Stripe is charging for it, so this account must not be
        sent through checkout to start another one beside it.

        `said_at` is when the event saying so was created. Leave it out
        for an answer Stripe has just given: that is how things stand,
        and there is nothing for it to be older than.
        """
        subscription_id = str(subscription_id or "").strip()
        if not subscription_id:
            raise ValueError("A subscription has to have an id")
        with self._edit(username) as user:
            if user is None:
                return "no such account"
            known = user.subscriptions.get(subscription_id) or {}
            if known.get("state") == ENDED:
                return "already ended"
            if (state != ENDED and said_at
                    and float(known.get("at") or 0.0) > said_at):
                return "out of date"

            recorded = known.get("plan") or ""
            sub = {
                # A change of plan is acted on once it is being paid for.
                # Until then the account keeps what it had.
                "plan": ((plan or recorded) if state == LIVE
                         else (recorded or plan)) or asked_for,
                "state": state,
                "at": max(float(known.get("at") or 0.0), float(said_at)),
                "customer": customer_id or known.get("customer") or "",
                "test": bool(test),
                "failing_since": (known.get("failing_since") or said_at
                                  or time.time()) if state == PAST_DUE
                else 0.0,
                "ends_at": float(ends_at or 0.0),
            }
            changed = {k: v for k, v in sub.items()
                       if k != "at" and v != known.get(k)}
            user.subscriptions[subscription_id] = sub
            # Whose cards and invoices the next checkout should be tied
            # to. Not one that is over: an abandoned checkout expires a
            # day later, under a customer Stripe made up for it.
            if customer_id and state != ENDED and (
                    state == LIVE or not user.billing_customer_id):
                user.billing_customer_id = customer_id
            self._forget_old_endings(user)
            return "applied" if changed else "unchanged"

    @staticmethod
    def _forget_old_endings(user: User) -> None:
        ended = sorted((i for i, sub in user.subscriptions.items()
                        if sub.get("state") == ENDED),
                       key=lambda i: float(user.subscriptions[i].get("at")
                                           or 0.0), reverse=True)
        for stale in ended[KEEP_ENDED:]:
            del user.subscriptions[stale]

    def grant_plan(self, username: str, plan: str, *, until: float = 0.0,
                   note: str = "") -> Optional[PublicUser]:
        """Put an account on a plan by hand.

        An empty plan takes the grant back, and the account returns to
        what it signed up on or is paying for.
        """
        plan = str(plan or "").strip().lower()
        if plan and plan not in plans.PLANS:
            raise ValueError("There is no plan called '{}'".format(plan))
        with self._edit(username) as user:
            if user is None:
                return None
            user.granted_plan = plan
            user.granted_until = float(until or 0.0) if plan else 0.0
            user.granted_note = str(note or "")[:200] if plan else ""
        return self.get(username)

    def note_checkout(self, username: str, session_id: str) -> None:
        """Remember the checkout this account was last sent to."""
        with self._edit(username) as user:
            if user is not None:
                user.billing_checkout_id = str(session_id or "")

    def by_email(self, email: str) -> Optional[PublicUser]:
        email = str(email or "").strip().lower()
        if not email:
            return None
        with self._lock:
            for user in self._users.values():
                if user.email == email:
                    return self._public(user)
        return None

    def by_customer_id(self, customer_id: str) -> Optional[PublicUser]:
        """The account a billing webhook is talking about."""
        customer_id = str(customer_id or "").strip()
        if not customer_id:
            return None
        self._catch_up(within=2)
        with self._lock:
            for user in self._users.values():
                if user.billing_customer_id == customer_id or any(
                        sub.get("customer") == customer_id
                        for sub in user.subscriptions.values()):
                    return self._public(user)
        return None

    def set_password(self, username: str, password: str) -> bool:
        if len(password or "") < MIN_PASSWORD_LENGTH:
            raise ValueError("Password must be at least {} characters"
                             .format(MIN_PASSWORD_LENGTH))
        with self._edit(username) as user:
            if user is None:
                return False
            # A new salt as well as a new hash: reusing the old one lets
            # anyone holding the previous file tell that the password
            # changed but the salt did not.
            user.salt = secrets.token_bytes(16)
            user.password_hash = _hash_password(password, user.salt)
            user.password_at = time.time()
        return True

    def verify(self, username: str, password: str) -> Optional[PublicUser]:
        username = username.strip().lower()
        try:
            # They may have signed up a moment ago, in the container this
            # one is replacing.
            self._catch_up(within=2)
        except kept.StoreUnavailable:
            logger.warning("could not check the accounts for changes",
                           exc_info=True)
        with self._lock:
            user = self._users.get(username)
        if not user:
            # Takes as long as a real one, or the clock says who has an
            # account here.
            _hash_password(password, b"nobody")
            return None
        candidate = _hash_password(password, user.salt)
        if not hmac.compare_digest(candidate, user.password_hash):
            return None
        return self.get(username)

    def get(self, username: str) -> Optional[PublicUser]:
        self._glance()
        with self._lock:
            user = self._users.get(str(username or "").strip().lower())
            return self._public(user) if user else None

    def list(self) -> list[PublicUser]:
        with self._lock:
            out = [self._public(u) for u in self._users.values()]
        out.sort(key=lambda u: u.created_at)
        return out

    def delete(self, username: str) -> bool:
        username = username.strip().lower()
        with self._lock:
            self._catch_up()
            user = self._users.pop(username, None)
            if user is None:
                return False
            try:
                self._save()
            except BaseException:
                self._users[username] = user
                raise
            return True


user_store = UserStore()
