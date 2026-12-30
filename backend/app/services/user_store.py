"""
services/user_store.py — client accounts.

Each client gets a username/password created by the admin (see
POST /api/admin/users). Passwords are salted + PBKDF2-hashed, never
stored or returned in plaintext. Deliberately dependency-free (stdlib
hashlib) to match the rest of the project's minimal-dependency style.
"""
from __future__ import annotations
import logging

import base64
import hashlib
import hmac
import json
import os
import pickle
import re
import secrets
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

from app.config import config
from app.services import files

logger = logging.getLogger(__name__)

_PBKDF2_ITERATIONS = 200_000


@dataclass
class User:
    username: str
    salt: bytes
    password_hash: bytes
    created_at: float
    is_admin: bool = False
    # When the password was last set. Tokens issued before it stop working,
    # so changing a password signs out every other device.
    password_changed_at: float = 0.0
    # SHA-256 of the key this client's Claude connector signs in with (the
    # key itself is shown once and never stored), and when it was made.
    connector_key_hash: bytes = b""
    connector_key_at: float = 0.0
    email: str = ""
    # False until the owner opens the link sent to `email`. None on accounts
    # made before verification existed and on accounts an admin created:
    # those are trusted as they are.
    email_verified: Optional[bool] = None
    # When the owner accepted the Terms and Privacy Policy at sign-up (0 for
    # accounts an admin made, which accept them by contract instead).
    terms_accepted_at: float = 0.0
    # What their invoices say about them (services/gst.py: buyer).
    billing: dict = field(default_factory=dict)


@dataclass
class PublicUser:
    """Safe-to-return view of a User — never includes the password hash."""
    username: str
    created_at: float
    is_admin: bool = False
    password_changed_at: float = 0.0
    connector_key_at: float = 0.0      # 0 when there is no connector key
    email: str = ""
    email_verified: bool = True
    terms_accepted_at: float = 0.0
    billing: dict = field(default_factory=dict)


CONNECTOR_KEY_PREFIX = "aqk-"


# The passwords tried first in any guessing attack. "password" was accepted.
_COMMON_PASSWORDS = {
    "password", "password1", "password12", "password123", "passw0rd", "12345678",
    "123456789", "1234567890", "qwertyui", "qwerty123", "qwertyuiop", "11111111",
    "00000000", "iloveyou", "admin123", "administrator", "letmein1", "welcome1",
    "welcome123", "abc12345", "abcd1234", "1q2w3e4r", "changeme", "analytiq",
    "analytiq123", "football", "baseball", "sunshine", "princess", "trustno1",
}


def check_password(password: str, username: str = "") -> None:
    """Raise ValueError saying what is wrong with a new password."""
    if len(password or "") < 8:
        raise ValueError("Password must be at least 8 characters")
    if len(password) > 200:
        raise ValueError("Password must be at most 200 characters")
    low = password.lower()
    if low in _COMMON_PASSWORDS or len(set(low)) < 4:
        raise ValueError("That password is too easy to guess; choose a less common one")
    if username and low == username.lower():
        raise ValueError("Password must not be the username")


def _public(user: "User") -> PublicUser:
    return PublicUser(user.username, user.created_at, user.is_admin,
                      float(getattr(user, "password_changed_at", 0.0) or 0.0),
                      float(getattr(user, "connector_key_at", 0.0) or 0.0)
                      if getattr(user, "connector_key_hash", b"") else 0.0,
                      str(getattr(user, "email", "") or ""),
                      getattr(user, "email_verified", None) is not False,
                      float(getattr(user, "terms_accepted_at", 0.0) or 0.0),
                      dict(getattr(user, "billing", None) or {}))


def _hash_password(password: str, salt: bytes) -> bytes:
    return hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, _PBKDF2_ITERATIONS)


# A username becomes a directory name under DATA_DIR (datasets/{owner}/,
# rag/{owner}/), so it is held to a filesystem-safe alphabet. Without this,
# "../x" or a name with a NUL byte was accepted at creation and then made
# every request that account sent fail with a 500.
_USERNAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
# "admin" is the principal an admin-key request runs as, and "local" owns
# every dataset uploaded in open dev mode — an account by either name would
# inherit an identity that is not its own.
_RESERVED_USERNAMES = {"admin", "local"}

# Verifying a password for an unknown user must cost the same as for a
# known one, or response time tells an attacker which usernames exist.
_DUMMY_SALT = secrets.token_bytes(16)
_DUMMY_HASH = _hash_password("not-a-real-password", _DUMMY_SALT)


class UserStoreCorrupt(RuntimeError):
    """users.pkl exists but cannot be read."""


def _new_user(username: str, password: str, is_admin: bool, email: str,
              email_verified: Optional[bool], terms_accepted_at: float) -> User:
    """A checked, hashed new account (not yet stored)."""
    username = username.strip().lower()
    if not username or not password:
        raise ValueError("Username and password are required")
    if not _USERNAME_RE.match(username):
        raise ValueError(
            "Username must be 1-64 characters of a-z, 0-9, '.', '_' or "
            "'-', starting with a letter or digit")
    if username in _RESERVED_USERNAMES:
        raise ValueError(f"'{username}' is reserved")
    check_password(password, username)
    salt = secrets.token_bytes(16)
    return User(username=username, salt=salt,
                password_hash=_hash_password(password, salt),
                created_at=time.time(), is_admin=is_admin, email=email,
                email_verified=email_verified,
                terms_accepted_at=float(terms_accepted_at or 0.0))


def _connector_key_for(username: str) -> tuple[str, bytes]:
    name = base64.urlsafe_b64encode(username.encode()).rstrip(b"=").decode()
    key = f"{CONNECTOR_KEY_PREFIX}{name}-{secrets.token_urlsafe(32)}"
    return key, hashlib.sha256(key.encode()).digest()


def _connector_key_owner(key: str) -> Optional[tuple[str, bytes]]:
    """(username, digest) a connector key claims, or None for anything that
    is not shaped like one. The key comes straight from a request header."""
    try:
        if not key.startswith(CONNECTOR_KEY_PREFIX) or len(key) > 400:
            return None
        name = key[len(CONNECTOR_KEY_PREFIX):].split("-", 1)[0]
        username = base64.urlsafe_b64decode(name + "=" * (-len(name) % 4)).decode()
        return username, hashlib.sha256(key.encode()).digest()
    except (ValueError, UnicodeError):
        return None


class UserStore:
    """Thread-safe, disk-backed store of client accounts."""

    def __init__(self, path: Optional[str] = None):
        self.path = path or os.path.join(config.data_dir, "users.pkl")
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self._lock = threading.RLock()
        self._users: dict[str, User] = self._load()

    def _load(self) -> dict[str, User]:
        """The persisted accounts.

        A file that exists but cannot be read must stop the app, not load
        as empty: an empty store with no admin key is open dev mode, so a
        truncated or corrupted users.pkl would silently switch off
        authentication and expose every client's data.
        """
        if not os.path.exists(self.path):
            return {}
        try:
            with open(self.path, "rb") as f:
                # A file this server wrote to its own data dir; uploads are never unpickled.
                users = pickle.load(f)  # nosec B301
        except Exception as e:
            raise UserStoreCorrupt(
                f"Cannot read the account store at {self.path} ({e}). Refusing "
                f"to start with no accounts, which would disable "
                f"authentication. Restore the file from backup, or delete it "
                f"deliberately to start over.") from e
        if not isinstance(users, dict):
            raise UserStoreCorrupt(
                f"The account store at {self.path} does not hold accounts.")
        return users

    def _save(self) -> None:
        try:
            with files.replacing(self.path) as f:
                pickle.dump(self._users, f, protocol=pickle.HIGHEST_PROTOCOL)
        except BaseException:
            self._users = self._load()    # what is on disk is what has happened
            raise

    def is_empty(self) -> bool:
        with self._lock:
            return len(self._users) == 0

    def count(self) -> int:
        with self._lock:
            return len(self._users)

    def exists(self, username: str) -> bool:
        with self._lock:
            return username.strip().lower() in self._users

    def create(self, username: str, password: str,
               is_admin: bool = False, email: str = "",
               email_verified: Optional[bool] = None,
               terms_accepted_at: float = 0.0) -> PublicUser:
        user = _new_user(username, password, is_admin, email, email_verified,
                         terms_accepted_at)
        with self._lock:
            if user.username in self._users:
                raise ValueError(f"User '{user.username}' already exists")
            if email and self._by_email(email) is not None:
                raise ValueError("An account with that email address already exists")
            # Created now, not when the password was hashed above: a token
            # issued while this account was being made must not open it.
            user.created_at = time.time()
            self._users[user.username] = user
            self._save()
        return _public(user)

    def set_password(self, username: str, new_password: str) -> PublicUser:
        """Set a new password (admin reset, or after the old one was
        verified). Every token issued before now stops working."""
        username = username.strip().lower()
        check_password(new_password, username)
        with self._lock:
            user = self._users.get(username)
            if user is None:
                raise ValueError("No such user")
            user.salt = secrets.token_bytes(16)
            user.password_hash = _hash_password(new_password, user.salt)
            user.password_changed_at = time.time()
            self._save()
            return _public(user)

    def new_connector_key(self, username: str) -> str:
        """A new key for this client's Claude connector, replacing any
        earlier one. Unlike a sign-in token it does not expire, so the
        connector keeps working until the key is replaced or removed; it
        opens the analysis tools only, not the web app or the account.
        Returned once: only its hash is kept."""
        username = username.strip().lower()
        with self._lock:
            user = self._users.get(username)
            if user is None:
                raise ValueError("No such user")
            key, digest = _connector_key_for(username)
            user.connector_key_hash = digest
            user.connector_key_at = time.time()
            self._save()
        return key

    def revoke_connector_key(self, username: str) -> bool:
        username = username.strip().lower()
        with self._lock:
            user = self._users.get(username)
            if user is None or not getattr(user, "connector_key_hash", b""):
                return False
            user.connector_key_hash = b""
            user.connector_key_at = 0.0
            self._save()
        return True

    def user_for_connector_key(self, key: str) -> Optional[PublicUser]:
        """The account a connector key belongs to, or None. The key comes
        straight from a request header, so anything can be in it."""
        claimed = _connector_key_owner(key)
        if claimed is None:
            return None
        username, digest = claimed
        with self._lock:
            user = self._users.get(username)
        stored = getattr(user, "connector_key_hash", b"") if user else b""
        if not stored or not hmac.compare_digest(stored, digest):
            return None
        return _public(user)

    def verify(self, username: str, password: str) -> Optional[PublicUser]:
        username = username.strip().lower()
        with self._lock:
            user = self._users.get(username)
        if not user:
            hmac.compare_digest(_hash_password(password, _DUMMY_SALT), _DUMMY_HASH)
            return None
        candidate = _hash_password(password, user.salt)
        if not hmac.compare_digest(candidate, user.password_hash):
            return None
        return _public(user)

    def _by_email(self, email: str) -> Optional[User]:
        from app.services.emails import normalize_email
        key = normalize_email(email)
        if not key:
            return None
        for u in self._users.values():
            if normalize_email(getattr(u, "email", "") or "") == key:
                return u
        return None

    def find_by_email(self, email: str) -> Optional[PublicUser]:
        """The account registered with this address, matched the way the
        mailbox would be (case, and Gmail's dots and +tags, ignored)."""
        with self._lock:
            user = self._by_email(email)
        return _public(user) if user else None

    def set_email_verified(self, username: str) -> None:
        with self._lock:
            user = self._users.get(username.strip().lower())
            if user is None:
                raise ValueError("No such user")
            user.email_verified = True
            self._save()

    def set_email(self, username: str, email: str, verified: Optional[bool]) -> PublicUser:
        """Change the account's address. `verified` False: unconfirmed until
        the link sent to it is opened."""
        username = username.strip().lower()
        with self._lock:
            user = self._users.get(username)
            if user is None:
                raise ValueError("No such user")
            other = self._by_email(email) if email else None
            if other is not None and other.username != username:
                raise ValueError("An account with that email address already exists")
            user.email = email
            user.email_verified = verified
            self._save()
            return _public(user)

    def set_billing(self, username: str, details: dict) -> None:
        """What the account's next invoices say about the buyer."""
        with self._lock:
            user = self._users.get(username.strip().lower())
            if user is None:
                raise ValueError("No such user")
            user.billing = dict(details)
            self._save()

    def password_changed_at(self, username: str) -> float:
        with self._lock:
            user = self._users.get(username.strip().lower())
            return float(getattr(user, "password_changed_at", 0.0) or 0.0) if user else -1.0

    def get(self, username: str) -> Optional[PublicUser]:
        with self._lock:
            user = self._users.get(username.strip().lower())
        return _public(user) if user else None

    def list(self) -> list[PublicUser]:
        with self._lock:
            out = [_public(u) for u in self._users.values()]
        out.sort(key=lambda u: u.created_at)
        return out

    def page(self, find: str = "", limit: int = 50, offset: int = 0) -> tuple[list, int]:
        """(`limit` accounts from `offset` on, how many there are in all), of
        those whose name or email address contains `find`, newest first."""
        find = find.strip().lower()
        found = [u for u in reversed(self.list())
                 if find in u.username or find in u.email.lower()]
        return found[offset:offset + limit], len(found)

    def delete(self, username: str) -> bool:
        username = username.strip().lower()
        with self._lock:
            if username in self._users:
                del self._users[username]
                self._save()
                return True
        return False


class SqlUserStore:
    """The same accounts, in the database every server shares
    (services/db.py). Uniqueness of usernames and email addresses is the
    database's, so two sign-ups racing on two servers cannot both win."""

    def __init__(self, engine=None):
        from app.services import db
        self._db = db
        self._engine = engine

    def _eng(self):
        return self._engine or self._db.engine()

    def _tx(self, fn):
        return self._db.atomic(fn, self._eng())

    def _row(self, username: str):
        from sqlalchemy import select
        t = self._db.users
        with self._db.transaction(self._eng()) as c:
            return c.execute(select(t).where(t.c.username == username.strip().lower())).first()

    @staticmethod
    def _user(row) -> User:
        return User(username=row.username, salt=bytes(row.salt),
                    password_hash=bytes(row.password_hash), created_at=row.created_at,
                    is_admin=bool(row.is_admin),
                    password_changed_at=row.password_changed_at or 0.0,
                    connector_key_hash=bytes(row.connector_key_hash or b""),
                    connector_key_at=row.connector_key_at or 0.0,
                    email=row.email or "", email_verified=row.email_verified,
                    terms_accepted_at=row.terms_accepted_at or 0.0,
                    billing=json.loads(row.billing or "{}"))

    @classmethod
    def row_of(cls, user: User) -> dict:
        """An account as its row. One saved to a file by an earlier release
        lacks the fields added since."""
        email = str(getattr(user, "email", "") or "")
        return {"username": user.username, "salt": user.salt,
                "password_hash": user.password_hash, "created_at": float(user.created_at),
                "is_admin": bool(getattr(user, "is_admin", False)),
                "password_changed_at": float(getattr(user, "password_changed_at", 0.0) or 0.0),
                "connector_key_hash": bytes(getattr(user, "connector_key_hash", b"") or b""),
                "connector_key_at": float(getattr(user, "connector_key_at", 0.0) or 0.0),
                "email": email, "email_key": cls._email_key(email) if email else None,
                "email_verified": getattr(user, "email_verified", None),
                "terms_accepted_at": getattr(user, "terms_accepted_at", 0.0) or None,
                "billing": cls._billing(getattr(user, "billing", None))}

    @staticmethod
    def _billing(details: Optional[dict]) -> Optional[str]:
        return json.dumps(details, ensure_ascii=False) if details else None

    @staticmethod
    def _email_key(email: str) -> Optional[str]:
        from app.services.emails import normalize_email
        return normalize_email(email) or None

    def count(self) -> int:
        from sqlalchemy import func, select
        with self._db.transaction(self._eng()) as c:
            return c.execute(select(func.count()).select_from(self._db.users)).scalar_one()

    def is_empty(self) -> bool:
        from sqlalchemy import select
        t = self._db.users
        with self._db.transaction(self._eng()) as c:
            return c.execute(select(t.c.username).limit(1)).first() is None

    def exists(self, username: str) -> bool:
        return self._row(username) is not None

    def create(self, username: str, password: str, is_admin: bool = False,
               email: str = "", email_verified: Optional[bool] = None,
               terms_accepted_at: float = 0.0) -> PublicUser:
        from sqlalchemy import insert, select
        from sqlalchemy.exc import IntegrityError
        user = _new_user(username, password, is_admin, email, email_verified,
                         terms_accepted_at)
        t = self._db.users
        key = self._email_key(email) if email else None

        def run(c):
            if c.execute(select(t.c.username).where(t.c.username == user.username)).first():
                raise ValueError(f"User '{user.username}' already exists")
            if key and c.execute(select(t.c.username).where(t.c.email_key == key)).first():
                raise ValueError("An account with that email address already exists")
            user.created_at = time.time()
            c.execute(insert(t).values(**self.row_of(user)))
        try:
            self._tx(run)
        except IntegrityError:
            # Another server created it between the checks and the insert.
            if self.exists(user.username):
                raise ValueError(f"User '{user.username}' already exists")
            raise ValueError("An account with that email address already exists")
        return _public(user)

    def _update(self, username: str, **values) -> User:
        from sqlalchemy import select, update
        t = self._db.users
        username = username.strip().lower()

        def run(c):
            if c.execute(update(t).where(t.c.username == username).values(**values)).rowcount != 1:
                raise ValueError("No such user")
            return self._user(c.execute(select(t).where(t.c.username == username)).one())
        return self._tx(run)

    def set_password(self, username: str, new_password: str) -> PublicUser:
        username = username.strip().lower()
        check_password(new_password, username)
        salt = secrets.token_bytes(16)
        digest = _hash_password(new_password, salt)
        return _public(self._update(username, salt=salt, password_hash=digest,
                                    password_changed_at=time.time()))

    def new_connector_key(self, username: str) -> str:
        username = username.strip().lower()
        key, digest = _connector_key_for(username)
        self._update(username, connector_key_hash=digest, connector_key_at=time.time())
        return key

    def revoke_connector_key(self, username: str) -> bool:
        from sqlalchemy import update
        t = self._db.users
        username = username.strip().lower()

        def run(c):
            return c.execute(update(t).where(t.c.username == username)
                             .where(t.c.connector_key_hash != b"")
                             .values(connector_key_hash=b"", connector_key_at=0.0)).rowcount == 1
        return self._tx(run)

    def user_for_connector_key(self, key: str) -> Optional[PublicUser]:
        claimed = _connector_key_owner(key)
        if claimed is None:
            return None
        username, digest = claimed
        row = self._row(username)
        stored = bytes(row.connector_key_hash or b"") if row is not None else b""
        if not stored or not hmac.compare_digest(stored, digest):
            return None
        return _public(self._user(row))

    def verify(self, username: str, password: str) -> Optional[PublicUser]:
        row = self._row(username)
        if row is None:
            hmac.compare_digest(_hash_password(password, _DUMMY_SALT), _DUMMY_HASH)
            return None
        user = self._user(row)
        if not hmac.compare_digest(_hash_password(password, user.salt), user.password_hash):
            return None
        return _public(user)

    def find_by_email(self, email: str) -> Optional[PublicUser]:
        from sqlalchemy import select
        key = self._email_key(email)
        if not key:
            return None
        t = self._db.users
        with self._db.transaction(self._eng()) as c:
            row = c.execute(select(t).where(t.c.email_key == key)).first()
        return _public(self._user(row)) if row is not None else None

    def set_email_verified(self, username: str) -> None:
        self._update(username, email_verified=True)

    def set_email(self, username: str, email: str, verified: Optional[bool]) -> PublicUser:
        from sqlalchemy.exc import IntegrityError
        key = self._email_key(email) if email else None
        current = self.find_by_email(email) if key else None
        if current is not None and current.username != username.strip().lower():
            raise ValueError("An account with that email address already exists")
        try:
            return _public(self._update(username, email=email, email_key=key,
                                        email_verified=verified))
        except IntegrityError:
            raise ValueError("An account with that email address already exists")

    def set_billing(self, username: str, details: dict) -> None:
        self._update(username, billing=self._billing(details))

    def password_changed_at(self, username: str) -> float:
        row = self._row(username)
        return float(row.password_changed_at or 0.0) if row is not None else -1.0

    def get(self, username: str) -> Optional[PublicUser]:
        row = self._row(username)
        return _public(self._user(row)) if row is not None else None

    def get_full(self, username: str) -> Optional[User]:
        row = self._row(username)
        return self._user(row) if row is not None else None

    def list(self) -> list[PublicUser]:
        from sqlalchemy import select
        t = self._db.users
        with self._db.transaction(self._eng()) as c:
            rows = c.execute(select(t).order_by(t.c.created_at)).all()
        return [_public(self._user(r)) for r in rows]

    def page(self, find: str = "", limit: int = 50, offset: int = 0) -> tuple[list, int]:
        from sqlalchemy import func, or_, select
        t = self._db.users
        find = find.strip().lower()
        which = or_(t.c.username.contains(find, autoescape=True),
                    func.lower(t.c.email).contains(find, autoescape=True))
        with self._db.transaction(self._eng()) as c:
            total = c.execute(select(func.count()).select_from(t).where(which)).scalar_one()
            rows = c.execute(select(t).where(which)
                             .order_by(t.c.created_at.desc(), t.c.username.desc())
                             .limit(limit).offset(offset)).all()
        return [_public(self._user(r)) for r in rows], total

    def delete(self, username: str) -> bool:
        from sqlalchemy import delete
        t = self._db.users
        username = username.strip().lower()
        return self._tx(lambda c: c.execute(delete(t).where(t.c.username == username))
                        .rowcount == 1)


def _make_store():
    from app.services import db
    return SqlUserStore() if db.enabled() else UserStore()


user_store = _make_store()
