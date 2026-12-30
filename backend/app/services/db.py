"""
services/db.py — the database every server shares, for running more than one.

Unset (the default), each store keeps its own files under DATA_DIR, as a
single server always has. With DATABASE_URL set, the records that must be
the same whichever server answers live in one SQL database:

  accounts, credits and their ledger, payment orders, UPI requests,
  invoices and their numbering, sign-in and sign-up throttles, the request
  rate, the token-signing key, the index of datasets and knowledge bases,
  recent errors, and which server runs the scheduled jobs.

    DATABASE_URL=postgresql://user:password@host:5432/analytiq
        servers on several machines behind a load balancer
    DATABASE_URL=sqlite:////srv/data/analytiq.db
        several worker processes on one machine (and the tests)

Files too large for a database row (uploaded data, knowledge bases, report
PDFs) go to the blob store (services/blobs.py): S3-compatible storage, or a
directory all the servers mount.

Correctness rules every store here follows:
  - a read-modify-write locks the row it changes first (SELECT ... FOR
    UPDATE on Postgres; on SQLite every transaction takes the write lock
    at BEGIN), so two servers never lose each other's update;
  - "only once" (a payment credited, an invoice issued, a UTR reported) is
    a unique key the database enforces, not a check in Python;
  - transactions that fail on a deadlock or a busy database are retried.
"""
from __future__ import annotations

import logging
import os
import random
import socket
import threading
import time
import uuid
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Optional, TypeVar

from app.config import config

logger = logging.getLogger(__name__)

T = TypeVar("T")

# Which server process this is: recorded on the jobs it takes (leases) and
# on the errors it reports.
INSTANCE_ID = "{}-{}-{}".format(socket.gethostname()[:40], os.getpid(), uuid.uuid4().hex[:6])


def enabled() -> bool:
    """Whether the shared database is configured."""
    return bool(config.database_url.strip())


def normalize_url(url: str) -> str:
    """The SQLAlchemy URL for a DATABASE_URL as providers write it.
    "postgres://" (Heroku, older Render) and "postgresql://" both mean the
    psycopg 3 driver this app installs; SQLAlchemy would pick psycopg2."""
    url = url.strip()
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url[len(prefix):]
    return url


# ── schema ────────────────────────────────────────────────

import sqlalchemy as sa  # noqa: E402  (after the module docstring on purpose)
from sqlalchemy import (  # noqa: E402
    BigInteger, Boolean, Column, Float, Index, Integer, LargeBinary, MetaData,
    Table, create_engine, event, select, text, update,
)
from sqlalchemy.engine import Connection, Engine  # noqa: E402
from sqlalchemy.exc import DBAPIError, OperationalError  # noqa: E402

from app.services.text import usable  # noqa: E402


class _Storable(sa.types.TypeDecorator):
    """Text, with the two kinds of character Postgres refuses (NUL, half of
    an emoji) replaced on the way in, in what is stored and in what is
    looked up. One in a username or a file name was an error 500 there and
    nowhere else."""

    impl = sa.Text
    cache_ok = True

    def process_bind_param(self, value, dialect):
        return usable(value) if isinstance(value, str) else value


class String(_Storable):
    impl = sa.String
    cache_ok = True


class Text(_Storable):
    impl = sa.Text
    cache_ok = True


metadata = MetaData()

# An auto-numbered key: BIGINT on Postgres, INTEGER (SQLite's rowid) on SQLite.
_Serial = BigInteger().with_variant(Integer(), "sqlite")

users = Table(
    "users", metadata,
    Column("username", String(64), primary_key=True),
    Column("salt", LargeBinary, nullable=False),
    Column("password_hash", LargeBinary, nullable=False),
    Column("created_at", Float, nullable=False),
    Column("is_admin", Boolean, nullable=False, default=False),
    Column("password_changed_at", Float, nullable=False, default=0.0),
    Column("connector_key_hash", LargeBinary, nullable=False, default=b""),
    Column("connector_key_at", Float, nullable=False, default=0.0),
    Column("email", String(320), nullable=False, default=""),
    # The address as the mailbox sees it (emails.normalize_email); NULL when
    # there is none. Unique, so two sign-ups racing with one address on two
    # servers cannot both succeed.
    Column("email_key", String(320), nullable=True),
    Column("email_verified", Boolean, nullable=True),
    Column("terms_accepted_at", Float, nullable=True),
    Column("billing", Text, nullable=True),            # JSON: gst.buyer()
)
Index("users_email_key", users.c.email_key, unique=True)

credit_accounts = Table(
    "credit_accounts", metadata,
    Column("username", String(64), primary_key=True),
    Column("paid", Integer, nullable=False, default=0),
    Column("free_day", String(10), nullable=False, default=""),
    Column("free_used", Integer, nullable=False, default=0),
    Column("unlimited", Boolean, nullable=False, default=False),
    Column("net", String(64), nullable=False, default=""),
)

# A payment reference credited once, whatever number of times it arrives.
credit_refs = Table(
    "credit_refs", metadata,
    Column("ref", String(200), primary_key=True),
    Column("username", String(64), nullable=False),
    Column("t", Float, nullable=False),
)

credit_ledger = Table(
    "credit_ledger", metadata,
    Column("id", _Serial, primary_key=True, autoincrement=True),
    Column("t", Float, nullable=False),
    Column("username", String(64), nullable=False),
    Column("change", Integer, nullable=False),
    Column("kind", String(32), nullable=False),
    Column("note", String(500), nullable=False, default=""),
    Column("ref", String(200), nullable=False, default=""),
)
Index("credit_ledger_user", credit_ledger.c.username, credit_ledger.c.id)

credit_networks = Table(
    "credit_networks", metadata,
    Column("net", String(64), primary_key=True),
    Column("day", String(10), nullable=False),
    Column("used", Integer, nullable=False, default=0),
)

# Credits taken for work that has not ended yet: what a server that dies at it
# took for nothing (credits.give_back_lost).
credit_holds = Table(
    "credit_holds", metadata,
    Column("id", String(32), primary_key=True),
    Column("username", String(64), nullable=False),
    Column("action", String(64), nullable=False),
    Column("free", Integer, nullable=False),
    Column("paid", Integer, nullable=False),
    Column("day", String(10), nullable=False),
    Column("t", Float, nullable=False),
)
Index("credit_holds_t", credit_holds.c.t)

orders = Table(
    "orders", metadata,
    Column("key", String(200), primary_key=True),      # "stripe:cs_...", "razorpay:order_..."
    Column("username", String(64), nullable=False),
    Column("pack", String(64), nullable=False),
    Column("credits", Integer, nullable=False),
    Column("provider", String(32), nullable=False),
    Column("amount", Integer, nullable=False),
    Column("currency", String(8), nullable=False),
    Column("created", Float, nullable=False),
    Column("status", String(16), nullable=False),
    Column("extra", Text, nullable=False, default="{}"),   # JSON: provider_ref, ...
)
Index("orders_user_status", orders.c.username, orders.c.status)

upi_requests = Table(
    "upi_requests", metadata,
    Column("id", String(16), primary_key=True),
    Column("username", String(64), nullable=False),
    Column("pack", String(64), nullable=False),
    Column("credits", Integer, nullable=False),
    Column("amount", Integer, nullable=False),
    Column("utr", String(12), nullable=False),
    Column("created", Float, nullable=False),
    Column("status", String(16), nullable=False),
    Column("note", String(200), nullable=False, default=""),
    Column("decided", Float, nullable=True),
)
# A UTR can be reported again only after the earlier report was rejected.
Index("upi_utr_live", upi_requests.c.utr, unique=True,
      postgresql_where=upi_requests.c.status != "rejected",
      sqlite_where=upi_requests.c.status != "rejected")
Index("upi_user_status", upi_requests.c.username, upi_requests.c.status)

invoices = Table(
    "invoices", metadata,
    Column("number", String(40), primary_key=True),
    Column("ref", String(200), nullable=False, unique=True),
    Column("username", String(64), nullable=False),
    Column("email", String(320), nullable=False, default=""),
    Column("issued_at", Float, nullable=False),
    Column("description", String(500), nullable=False),
    Column("credits", Integer, nullable=False),
    Column("amount", Integer, nullable=False),
    Column("currency", String(8), nullable=False),
    Column("provider", String(32), nullable=False),
    Column("tax_invoice", Boolean, nullable=False),
    Column("gst_rate", Float, nullable=False),
    Column("taxable", Integer, nullable=False),
    Column("gst", Integer, nullable=False),
    Column("gstin", String(20), nullable=False, default=""),
    Column("details", Text, nullable=True),            # JSON: seller, buyer, taxes
)
Index("invoices_user", invoices.c.username, invoices.c.issued_at)

invoice_counters = Table(
    "invoice_counters", metadata,
    Column("fy", String(8), primary_key=True),
    Column("seq", Integer, nullable=False),
)

# Sliding-window throttles (failed sign-ins, sign-ups, emails): one row per
# event, counted over the window.
throttle_events = Table(
    "throttle_events", metadata,
    Column("id", _Serial, primary_key=True, autoincrement=True),
    Column("key", String(200), nullable=False),
    Column("t", Float, nullable=False),
)
Index("throttle_events_key_t", throttle_events.c.key, throttle_events.c.t)

# The request rate: a counter per caller per minute.
rate_windows = Table(
    "rate_windows", metadata,
    Column("key", String(100), primary_key=True),
    Column("window", BigInteger, primary_key=True),
    Column("n", Integer, nullable=False),
)

# Named locks: a row held for the rest of a transaction, so a check and the
# action it allows (count the recent sign-ups, then add one) happen as one
# step across every server.
named_locks = Table(
    "named_locks", metadata,
    Column("name", String(200), primary_key=True),
    Column("touched", Float, nullable=False),
)

leases = Table(
    "leases", metadata,
    Column("name", String(64), primary_key=True),
    Column("holder", String(100), nullable=False, default=""),
    Column("until", Float, nullable=False, default=0.0),
)

app_settings = Table(
    "app_settings", metadata,
    Column("name", String(64), primary_key=True),
    Column("value", LargeBinary, nullable=False),
)

app_errors = Table(
    "app_errors", metadata,
    Column("id", _Serial, primary_key=True, autoincrement=True),
    Column("at", Float, nullable=False),
    Column("reference", String(32), nullable=False),
    Column("method", String(10), nullable=False),
    Column("path", String(500), nullable=False),
    Column("username", String(64), nullable=False),
    Column("error", String(500), nullable=False),
    Column("instance", String(100), nullable=False),
)

datasets = Table(
    "datasets", metadata,
    Column("owner", String(64), primary_key=True),
    Column("dataset_id", String(32), primary_key=True),
    Column("meta", Text, nullable=False),               # DatasetMeta as JSON
    Column("revision", String(32), nullable=False),
    Column("active_key", String(200), nullable=False),  # the blob holding the working frame
    Column("uploaded_at", Float, nullable=False),
    # The size of its two files, so that what a client stores is a question
    # to this table and not a listing of the storage.
    Column("raw_bytes", BigInteger, nullable=False, default=0),
    Column("active_bytes", BigInteger, nullable=False, default=0),
)

knowledge_bases = Table(
    "knowledge_bases", metadata,
    Column("owner", String(64), primary_key=True),
    Column("kb_id", String(32), primary_key=True),
    Column("name", String(200), nullable=False),
    Column("created_at", Float, nullable=False),
    Column("revision", String(32), nullable=False),
    Column("blob_key", String(200), nullable=False),    # the blob holding it at that revision
    Column("files", Integer, nullable=False, default=0),
    Column("chunks", Integer, nullable=False, default=0),
    Column("bytes", BigInteger, nullable=False, default=0),
)


# ── engine ────────────────────────────────────────────────

_engine: Optional[Engine] = None


def make_engine(url: str) -> Engine:
    """An engine for `url`, set up for the concurrency rules above."""
    url = normalize_url(url)
    if url.startswith("sqlite"):
        if url in ("sqlite://", "sqlite:///:memory:"):
            raise ValueError("DATABASE_URL must name a SQLite file that every worker "
                             "opens, not an in-memory database.")
        eng = create_engine(url, connect_args={"timeout": 60, "check_same_thread": False},
                            pool_pre_ping=True, hide_parameters=True)

        @event.listens_for(eng, "connect")
        def _sqlite_connect(dbapi_conn, _record):
            # The driver's own transaction handling issues a deferred BEGIN,
            # which lets two writers read the same row and then fail or
            # overwrite each other. Turn it off and begin IMMEDIATE below.
            dbapi_conn.isolation_level = None
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL")
            cur.execute("PRAGMA synchronous=NORMAL")
            cur.execute("PRAGMA busy_timeout=60000")
            cur.close()

        @event.listens_for(eng, "begin")
        def _sqlite_begin(conn):
            conn.exec_driver_sql("BEGIN IMMEDIATE")

        return eng
    return create_engine(
        url, pool_pre_ping=True, pool_recycle=1800,
        pool_size=max(1, config.db_pool_size), max_overflow=max(0, config.db_pool_size * 2),
        pool_timeout=30,
        # An error's text goes to the log and the admin screen: without the
        # password hashes and addresses of the statement that failed.
        hide_parameters=True,
        connect_args={
            # A database that does not answer is an error in seconds, not a
            # request that hangs for minutes.
            "connect_timeout": 5,
            "keepalives": 1, "keepalives_idle": 30, "keepalives_interval": 10,
            "keepalives_count": 3,
            # The same for a connection that is open already: without this, a
            # question sent just as the network goes silent is sent again for
            # a quarter of an hour, and every worker ends up waiting for one.
            "tcp_user_timeout": 15_000,
            # Prepared statements belong to one connection; a pooler in
            # transaction mode (Neon, Supabase, PgBouncer) hands the next
            # statement to another, which does not know them.
            "prepare_threshold": None})


class Unavailable(RuntimeError):
    """The database could not be reached a moment ago."""


_engine_lock = threading.Lock()
_last_failure = (0.0, "")            # when the first connection last failed, and why
_RECONNECT_SEC = 3


def engine() -> Engine:
    """The shared engine (created, with the schema, on first use).

    While the database cannot be reached, one request in a few seconds
    tries it and the rest are told at once: they would otherwise queue for
    this lock, each waiting out the connection timeout in turn."""
    global _engine, _last_failure
    if _engine is not None:
        return _engine
    with _engine_lock:
        if _engine is None:
            if not enabled():
                raise RuntimeError("DATABASE_URL is not set")
            when, why = _last_failure
            if time.time() - when < _RECONNECT_SEC:
                raise Unavailable("the database cannot be reached: " + why)
            eng = make_engine(config.database_url)
            try:
                create_schema(eng)
            except Exception as e:
                eng.dispose()
                _last_failure = (time.time(), str(getattr(e, "orig", None) or e))
                raise
            _engine = eng
    return _engine


def set_engine(eng: Optional[Engine]) -> None:
    """Point the module at another engine (tests)."""
    global _engine, _last_failure
    _engine, _last_failure = eng, (0.0, "")


def create_schema(eng: Engine) -> None:
    """Create any missing table, and any column a newer release added to one
    that exists. Safe on every start of every server: two servers starting
    together may both try, and the loser's error is that it now exists."""
    for attempt in range(5):
        try:
            metadata.create_all(eng)
            _add_missing_columns(eng)
            return
        except DBAPIError as e:
            # SQLite reports "table already exists" as the same kind of error
            # Postgres uses for a server that is not there.
            away = eng.dialect.name != "sqlite" and is_unavailable(e)
            if attempt == 4 or away:
                raise
            logger.info("schema creation raced another server (%s); retrying", e.orig)
            time.sleep(0.2 * (attempt + 1))


def _add_missing_columns(eng: Engine) -> None:
    """create_all leaves an existing table as it is, so a release that adds
    a column would fail on every database made by an earlier one. A column
    added to a table above must therefore be nullable or have a default that
    is a plain value."""
    from sqlalchemy import inspect
    from sqlalchemy.schema import CreateColumn
    found = inspect(eng)
    for table in metadata.sorted_tables:
        have = {c["name"] for c in found.get_columns(table.name)}
        for col in table.columns:
            if col.name in have:
                continue
            ddl = "ALTER TABLE {} ADD COLUMN {}".format(
                table.name, CreateColumn(col).compile(eng))
            if not col.nullable:
                default = col.default.arg if col.default is not None else None
                if isinstance(default, bool):
                    literal = "TRUE" if default else "FALSE"
                elif isinstance(default, (int, float)):
                    literal = repr(default)
                elif isinstance(default, str):
                    literal = "'{}'".format(default.replace("'", "''"))
                else:
                    raise RuntimeError(f"{table.name}.{col.name} is new and required, "
                                       "but has no plain default to give existing rows")
                ddl += " DEFAULT " + literal
            with eng.begin() as conn:
                conn.exec_driver_sql(ddl)
            logger.info("database updated: added %s.%s", table.name, col.name)


def dialect(conn: Connection) -> str:
    return conn.dialect.name


def _insert(conn: Connection):
    if dialect(conn) == "postgresql":
        from sqlalchemy.dialects.postgresql import insert
    else:
        from sqlalchemy.dialects.sqlite import insert
    return insert


def insert_ignore(conn: Connection, table: Table, values: dict, keys: list) -> bool:
    """INSERT unless a row with the same `keys` exists. True if inserted."""
    # RETURNING, not rowcount: psycopg reports -1 for this statement.
    stmt = (_insert(conn)(table).values(**values).on_conflict_do_nothing(index_elements=keys)
            .returning(table.c[keys[0]]))
    return conn.execute(stmt).first() is not None


def upsert_add(conn: Connection, table: Table, values: dict, keys: list,
               column: str, amount: int = 1) -> int:
    """Insert `values`, or add `amount` to `column` of the existing row;
    returns the column's new value. One statement, so concurrent callers
    each see their own increment."""
    ins = _insert(conn)(table).values(**values)
    stmt = ins.on_conflict_do_update(
        index_elements=keys, set_={column: table.c[column] + amount}
    ).returning(table.c[column])
    return int(conn.execute(stmt).scalar_one())


def _retryable(e: BaseException) -> bool:
    orig = getattr(e, "orig", None)
    code = getattr(orig, "sqlstate", None) or getattr(orig, "pgcode", None)
    if code in ("40001", "40P01"):          # serialization failure, deadlock
        return True
    return isinstance(e, OperationalError) and "database is locked" in str(e).lower()


def is_unavailable(e: BaseException) -> bool:
    """Whether `e` means the database could not be reached or had no
    connection free, rather than a statement it refused."""
    from sqlalchemy.exc import InterfaceError, TimeoutError as PoolTimeout
    return (isinstance(e, (Unavailable, OperationalError, InterfaceError, PoolTimeout))
            or (isinstance(e, DBAPIError) and e.connection_invalidated))


_open = threading.local()       # the engines this thread has a transaction on


@contextmanager
def transaction(eng: Optional[Engine] = None) -> Iterator[Connection]:
    """One transaction: committed on success, rolled back on any error.

    Never one inside another: on SQLite the inner one would wait for the
    outer one's lock until it gave up, and on Postgres a busy server would
    run out of connections with every request holding one and waiting for
    another. Code that needs both passes the connection along."""
    eng = eng or engine()
    held = _open.__dict__.setdefault("engines", set())
    if id(eng) in held:
        raise RuntimeError("a database transaction was opened inside another")
    held.add(id(eng))
    try:
        with eng.begin() as conn:
            yield conn
    finally:
        held.discard(id(eng))


def _bound_waits(conn: Connection) -> None:
    """A server that freezes while it holds a lock must not freeze the rest:
    waiting for a lock ends in an error after 15 seconds, and a transaction
    left idle for a minute is ended, its locks with it. Set per transaction,
    as a pooler hands the connection to somebody else afterwards."""
    if dialect(conn) == "postgresql":
        conn.execute(text("SELECT set_config('lock_timeout', '15s', true), "
                          "set_config('idle_in_transaction_session_timeout', '60s', true)"))


def atomic(fn: Callable[[Connection], T], eng: Optional[Engine] = None,
           attempts: int = 6) -> T:
    """Run `fn(conn)` in a transaction, retried when the database reports a
    deadlock, a serialization failure or (SQLite) that it is busy. `fn` must
    do nothing outside the database that cannot be repeated."""
    for attempt in range(attempts):
        try:
            with transaction(eng) as conn:
                _bound_waits(conn)
                return fn(conn)
        except DBAPIError as e:
            if attempt == attempts - 1 or not _retryable(e):
                raise
            time.sleep(min(2.0, 0.02 * 2 ** attempt) * (0.5 + random.random()))
    raise AssertionError("unreachable")


# ── small shared records ─────────────────────────────────

def setting(name: str, default_factory: Callable[[], bytes],
            eng: Optional[Engine] = None) -> bytes:
    """The shared value of `name`, created with `default_factory()` by
    whichever server asks first; every server then reads that one."""
    def run(conn):
        insert_ignore(conn, app_settings, {"name": name, "value": default_factory()}, ["name"])
        return bytes(conn.execute(select(app_settings.c.value)
                                  .where(app_settings.c.name == name)).scalar_one())
    return atomic(run, eng)


def put_setting(name: str, value: bytes, eng: Optional[Engine] = None) -> None:
    def run(conn):
        if not insert_ignore(conn, app_settings, {"name": name, "value": value}, ["name"]):
            conn.execute(update(app_settings).where(app_settings.c.name == name)
                         .values(value=value))
    atomic(run, eng)


def run_when_due(name: str, every: float, job: Callable[[], Any],
                 eng: Optional[Engine] = None, lease: float = 3600) -> bool:
    """Run the scheduled job `name`, unless a server has in the last `every`
    seconds or is running it now. True if it ran here.

    The job is held for `lease` seconds while it runs: one that fails (or
    returns False: not now), or whose server stops half way through it, is
    due again after that."""
    started = time.time()
    holder = "{} {}".format(INSTANCE_ID, uuid.uuid4().hex[:6])

    def take(conn):
        insert_ignore(conn, leases, {"name": name, "holder": "", "until": 0.0}, ["name"])
        due = conn.execute(select(leases.c.until).where(leases.c.name == name)
                           .with_for_update()).scalar_one()
        if due > started:
            return False
        conn.execute(update(leases).where(leases.c.name == name)
                     .values(holder=holder, until=started + min(lease, every)))
        return True
    if not atomic(take, eng):
        return False
    if job() is False:
        return True                  # could not be done now: due when the lease ends
    atomic(lambda conn: conn.execute(
        update(leases).where(leases.c.name == name).where(leases.c.holder == holder)
        .values(until=started + every)), eng)
    return True


def lock_key(conn: Connection, name: str) -> None:
    """Hold the lock `name` until the transaction `conn` ends; another
    server asking for the same name waits until then."""
    ins = _insert(conn)(named_locks).values(name=name[:200], touched=time.time())
    conn.execute(ins.on_conflict_do_update(index_elements=["name"],
                                           set_={"touched": ins.excluded.touched}))


def prune(eng: Optional[Engine] = None, now: Optional[float] = None) -> dict:
    """Delete what has aged out: throttle events and request counts past
    their windows, locks no one has asked for in a day, and all but the
    latest recent errors. Run by the scheduled cleanup."""
    from sqlalchemy import delete, func
    now = now or time.time()
    out = {}

    def run(conn):
        out["throttle_events"] = conn.execute(
            delete(throttle_events).where(throttle_events.c.t < now - 2 * 86400)).rowcount
        out["rate_windows"] = conn.execute(
            delete(rate_windows).where(rate_windows.c.window < int(now // 60) - 2)).rowcount
        out["named_locks"] = conn.execute(
            delete(named_locks).where(named_locks.c.touched < now - 86400)).rowcount
        newest = conn.execute(select(func.max(app_errors.c.id))).scalar()
        if newest is not None:
            out["app_errors"] = conn.execute(
                delete(app_errors).where(app_errors.c.id <= newest - ERRORS_KEPT)).rowcount
        return out
    return atomic(run, eng)


ERRORS_KEPT = 200


def check(eng: Optional[Engine] = None) -> None:
    """Raise, with the reason, if the database does not answer."""
    with (eng or engine()).connect() as conn:
        conn.execute(text("SELECT 1"))


def ping(eng: Optional[Engine] = None) -> bool:
    try:
        check(eng)
        return True
    except Exception:
        logger.warning("database unreachable", exc_info=True)
        return False


def row_dict(row: Any) -> dict:
    return dict(row._mapping)
