"""
services/warehouse.py — reading a dataset out of a database instead of a
file upload.

Why this exists: every analysis in this app started with someone
exporting a CSV. That export is the weakest link in the whole chain. It
is a point-in-time copy with no lineage, it is usually stale by the time
it is analysed, it silently loses types (a date becomes a string, a
decimal becomes a float), and it means the platform can only ever see
what somebody remembered to extract. A client with their data in
Postgres or Snowflake was, until now, doing manual work to use this
product at all.

Design decisions worth stating, because each one is a refusal of an
easier option:

**Read-only, enforced twice.** Statements are checked against a
whitelist before they are sent, and the connection is opened in a
transaction that is always rolled back. An analytics tool has no
business writing to a client's warehouse, and "we only ever send
SELECTs" is not a guarantee — it is an intention.

**No credentials at rest.** A connection URL carries a password. This
module never writes one to disk, and never returns one: URLs are
redacted on the way out. A client's warehouse password living in our
storage is a liability with no upside, so the caller supplies it per
request. That is less convenient than saved connections, deliberately.

**Drivers stay optional.** SQLAlchemy is the only dependency added.
Each backend's driver (psycopg, pymysql, snowflake-connector-python,
the BigQuery dialect) is installed only if a deployment actually needs
it, and a missing one produces a message naming the exact package to
install rather than an ImportError traceback.

**Row caps are not a suggestion.** A query against a fact table can
return a hundred million rows and take the process down. Every read is
capped, and the cap is enforced while fetching rather than trusted to a
LIMIT the dialect may or may not honour inside a wrapper. Fetching has
to be streamed for that to mean anything: left alone, the PostgreSQL and
MySQL drivers put the whole result in memory before the first row can be
counted.

**The server on the other end is somebody else's.** Anybody with an
account can name any address, including one where they run a "database"
of their own. So what may be dialled, what the URL may ask the driver to
do and how long an answer may take are all decided here.

Ingested data goes through the same door as an upload — same store, same
integrity record, same audit trail — so a dataset that came from a
warehouse is exactly as traceable as one that came from a file, and the
audit trail records the query it came from.
"""
from __future__ import annotations

import ipaddress
import logging
import os
import re
import socket
import threading
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

from app.config import config

logger = logging.getLogger(__name__)

DEFAULT_ROWS = 200_000

# How long a server may take to pick up, and then to answer in full.
# Without the second one, a server that accepts the connection and says
# nothing more holds a thread here until the process is restarted.
CONNECT_SECONDS = 10
READ_SECONDS = 120

# One entry per backend we claim to support. `driver` is the pip package
# a deployment installs to turn the row on; `prefix` is what a URL for it
# starts with. Claiming support for a backend nobody can install is worse
# than not listing it, so this table is also what the API reports as
# available — computed, not asserted.
BACKENDS = {
    "postgresql": {
        "label": "PostgreSQL",
        "prefix": "postgresql+psycopg://",
        "driver": "psycopg[binary]",
        "module": "psycopg",
        "example": "postgresql://user:password@host:5432/database",
    },
    "mysql": {
        "label": "MySQL / MariaDB",
        "prefix": "mysql+pymysql://",
        "driver": "pymysql",
        "module": "pymysql",
        "example": "mysql://user:password@host:3306/database",
    },
    "snowflake": {
        "label": "Snowflake",
        "prefix": "snowflake://",
        "driver": "snowflake-sqlalchemy",
        "module": "snowflake.sqlalchemy",
        "example": "snowflake://user:password@account/database/schema"
                   "?warehouse=COMPUTE_WH&role=ANALYST",
    },
    "bigquery": {
        "label": "Google BigQuery",
        "prefix": "bigquery://",
        "driver": "sqlalchemy-bigquery",
        "module": "sqlalchemy_bigquery",
        "example": "bigquery://project/dataset",
    },
    "mssql": {
        "label": "SQL Server",
        "prefix": "mssql+pyodbc://",
        "driver": "pyodbc",
        "module": "pyodbc",
        "example": "mssql+pyodbc://user:password@host/database"
                   "?driver=ODBC+Driver+18+for+SQL+Server",
    },
    "sqlite": {
        "label": "SQLite",
        "prefix": "sqlite:///",
        "driver": "",                  # in the standard library
        "module": "sqlite3",
        "example": "sqlite:////absolute/path/to/file.db",
    },
}

# Anything that is not one of these is refused before it reaches the
# database. A blacklist of dangerous words is the wrong shape here: it
# fails open on the one keyword nobody thought of.
_READ_ONLY_START = re.compile(r"^\s*(select|with)\b", re.IGNORECASE)
# A second statement is how a read-only check gets walked around, so a
# query carrying one is refused rather than split and partly run.
_STATEMENT_SPLIT = re.compile(r";\s*\S")

# The above two were the whole guard, and five things walked past them.
# Measured, not imagined:
#
#   WITH x AS (DELETE FROM users RETURNING *) SELECT * FROM x
#   WITH x AS (SELECT 1) DELETE FROM users
#       PostgreSQL data-modifying CTEs. Both start with "with", so the
#       start-anchor matched and the statement deleted rows.
#   SELECT * INTO new_table FROM users
#       PostgreSQL and SQL Server: a SELECT that creates a table.
#   SELECT * FROM users INTO OUTFILE '/tmp/pwned.txt'
#       MySQL writes a file on the database server. Not transactional,
#       so the rollback below does not undo it.
#   SELECT lo_import('/etc/passwd')
#       PostgreSQL large-object import: reads a server-side file.
#
# The rollback was described as the second of two guards. It is a
# genuine second guard against DML, and no guard at all against a file
# write or a DDL statement that auto-commits — so the statement check
# has to carry the weight it was assumed to share.
_FORBIDDEN_IN_READ = (
    (re.compile(r"\b(insert|update|delete|merge|truncate|drop|alter|create|"
                r"grant|revoke|call|do|copy|vacuum|reindex|attach|detach|"
                r"pragma|load_extension)\b", re.IGNORECASE),
     "It contains a statement that changes data or schema ({}). This "
     "tool only reads."),
    (re.compile(r"\binto\s+(outfile|dumpfile)\b", re.IGNORECASE),
     "It writes a file on the database server (INTO {})."),
    (re.compile(r"\bselect\b[\s\S]*?\binto\s+(?!outfile|dumpfile)"
                r"[a-z_\"\[]", re.IGNORECASE),
     "SELECT ... INTO creates a table. Use a plain SELECT."),
    (re.compile(r"\b(lo_import|lo_export|pg_read_file|pg_read_binary_file|"
                r"pg_ls_dir|pg_sleep|dblink|readfile|load_file|"
                r"sys_exec|sys_eval|xp_cmdshell|openrowset|opendatasource)\s*\(",
     re.IGNORECASE),
     "It calls {}, which reads server files, runs commands or holds "
     "the connection open."),
)


# Which URL schemes may be dialled at all. SQLAlchemy will happily build
# an engine for any dialect it can import, and `sqlite:////etc/passwd`
# made every file on the APPLICATION server readable by any
# authenticated client — other tenants' datasets, the user store with
# its credential hashes, the environment file with the API keys. The
# feature is "read from your warehouse", and a path on our own disk is
# not that.
_ALLOWED_SCHEMES = frozenset(
    spec["prefix"].split("://")[0] for key, spec in BACKENDS.items()
    if key != "sqlite"
)

# How the same databases are written everywhere else. Every hosting
# company hands out "postgres://" or "postgresql://", and being told that
# "postgresql is not a database type this server connects to" helps
# nobody.
_ALSO_WRITTEN = {
    "postgres": "postgresql+psycopg",
    "postgresql": "postgresql+psycopg",
    "mysql": "mysql+pymysql",
    "mariadb": "mysql+pymysql",
    "mssql": "mssql+pyodbc",
}

# What may follow the "?" in a connection URL. Nothing else may.
#
# The driver obeys every option it knows, and some of them undo the
# checks here after they have passed. Each of these was tried against
# the real driver, and each of them worked:
#
#   postgresql+psycopg://u:p@db.example.com/d?host=127.0.0.1
#   postgresql+psycopg://u:p@db.example.com/d?hostaddr=127.0.0.1
#   mysql+pymysql://u:p@db.example.com:6379/d?host=127.0.0.1
#       The address in front is the one that was checked. The one behind
#       it is the one that is dialled.
#   mysql+pymysql://u:p@db.example.com/d?local_infile=1
#       Whoever runs that server may then ask for any file on THIS one,
#       and the driver sends it: the accounts, the key that signs
#       sessions, the API keys in the environment.
#
# So this lists what is harmless, not what is dangerous. Drivers gain
# options with every release.
_OPTIONS = {
    "postgresql": ("sslmode", "channel_binding", "options", "connect_timeout",
                   "application_name", "client_encoding",
                   "target_session_attrs"),
    "mysql": ("charset", "collation", "connect_timeout", "ssl_disabled",
              "ssl_verify_cert", "ssl_verify_identity"),
    "mssql": ("driver", "encrypt", "trustservercertificate"),
    "snowflake": ("warehouse", "role"),
    "bigquery": ("location",),
    "sqlite": (),
}
# No slash and no backslash, so that nothing here can name a file. ODBC
# loads whatever library "driver" points at.
_OPTION_VALUE = re.compile(r"[\w .,:=+-]{0,200}")

# One server, by name. libpq takes "one.example.com,127.0.0.1" for a list
# of servers to try, and that list as a whole resolves to nothing, which
# used to be reason enough to let it through.
_HOSTNAME = re.compile(r"[A-Za-z0-9_](?:[A-Za-z0-9._-]{0,251}[A-Za-z0-9_])?\.?")

# SQLite stays available for local and self-hosted use, but only inside
# a directory the deployment names, and only when it names one. Off by
# default: on a hosted install there is no such directory, and the
# answer to "can a client read /etc/passwd" must not depend on nobody
# trying.
_SQLITE_SCHEME = "sqlite"


def _sqlite_root() -> Optional[str]:
    root = (os.environ.get("WAREHOUSE_SQLITE_DIR") or "").strip()
    return os.path.realpath(root) if root else None


class WarehouseError(RuntimeError):
    """Every failure here is something the caller can act on, so the
    message is written for them rather than for a log."""


@dataclass
class TableRef:
    schema: str
    name: str
    rows: Optional[int] = None

    @property
    def qualified(self) -> str:
        return f"{self.schema}.{self.name}" if self.schema else self.name


@dataclass
class QueryResult:
    df: pd.DataFrame
    sql: str
    source: str                        # redacted connection description
    truncated: bool = False
    limit: int = 0
    warnings: list = field(default_factory=list)


# ── availability ─────────────────────────────────────────

def sqlalchemy_available() -> bool:
    try:
        import sqlalchemy                            # noqa: F401
        return True
    except ImportError:
        return False


def _driver_installed(key: str) -> bool:
    module = BACKENDS[key]["module"]
    try:
        __import__(module)
        return True
    except ImportError:
        return False


def _allowed_here(key: str) -> bool:
    """Whether a URL for it could pass `_checked` on this deployment."""
    if key == _SQLITE_SCHEME:
        return bool(_sqlite_root())
    return key != "bigquery" or not config.signup_enabled


def backends() -> list[dict]:
    """What this deployment can actually connect to right now.

    Computed by importing, not declared: a list that claims Snowflake
    support on a box with no Snowflake driver produces a connection
    attempt that fails with an ImportError traceback, which tells the
    user nothing.
    """
    out = []
    for key, spec in BACKENDS.items():
        installed = _driver_installed(key)
        out.append({
            "key": key,
            "label": spec["label"],
            "available": (installed and sqlalchemy_available()
                          and _allowed_here(key)),
            "url_prefix": spec["prefix"],
            "example": spec["example"],
            "install": ("" if installed else
                        f"pip install {spec['driver']}" if spec["driver"]
                        else ""),
        })
    return out


# ── safety ───────────────────────────────────────────────

def _read(url: str):
    """The URL the way the connection will read it.

    With SQLAlchemy's own reader and not `urlsplit`. The two disagree
    about a password with a "#" or a "/" in it, and an address checked
    under one reading and dialled under the other has not been checked.
    """
    if not sqlalchemy_available():
        raise WarehouseError(
            "SQLAlchemy is not installed on this server, so database "
            "connections are unavailable. Install it with: "
            "pip install sqlalchemy")
    import sqlalchemy as sa
    text = str(url or "").strip()
    if "://" not in text:
        raise WarehouseError(
            "A connection URL needs to start with the database type, "
            "for example postgresql://")
    try:
        read = sa.make_url(text)
    except Exception:                                # noqa: BLE001
        raise WarehouseError("That connection URL could not be read.") from None
    name = read.drivername.lower()
    return read.set(drivername=_ALSO_WRITTEN.get(name, name))


def redact(url: str) -> str:
    """A connection URL carries a password, and this string ends up in
    error messages, audit entries and the report's provenance line."""
    try:
        read = _read(url)
    except WarehouseError:
        return "database"
    return read.set(query={}).render_as_string(hide_password=True)


def assert_read_only(sql: str) -> None:
    """Refuse anything that is not a single SELECT or CTE.

    Whitelist rather than blacklist, and enforced before the statement
    is sent rather than relying on database permissions the client may
    not have set up. The connection is *also* rolled back — one guard
    that can be reasoned about is not the same as two.
    """
    if not sql or not sql.strip():
        raise WarehouseError("No query was given.")
    if not _READ_ONLY_START.match(sql):
        raise WarehouseError(
            "Only SELECT and WITH queries are allowed. This tool reads "
            "from your warehouse and never writes to it.")
    if _STATEMENT_SPLIT.search(sql):
        raise WarehouseError(
            "Send one statement at a time. A query containing a second "
            "statement after a semicolon is refused rather than split.")

    # Starting with SELECT or WITH is necessary and, on its own, not
    # close to sufficient — see the cases listed beside
    # _FORBIDDEN_IN_READ, every one of which walked past the check
    # above while starting with one of those two words.
    for pattern, message in _FORBIDDEN_IN_READ:
        found = pattern.search(sql)
        if found:
            offending = (found.group(1) if found.groups() else found.group(0))
            raise WarehouseError(
                "That query was refused. " + message.format(
                    str(offending).strip().upper()))


def assert_dialable(url: str) -> None:
    """Refuse a connection URL before anything is built for it.

    Three separate risks, all of the same shape — the SERVER does
    something the CLIENT names:

    * a scheme we never meant to support (``sqlite:////etc/passwd`` read
      arbitrary files on the application server),
    * a host inside our own network (``127.0.0.1`` reaches services that
      are not exposed; ``169.254.169.254`` is the cloud metadata
      endpoint that hands out the instance's credentials), and
    * an option that has the driver do something else altogether.
    """
    _checked(url)


def _checked(url: str) -> tuple:
    """(the URL, the address to dial for it), or a refusal.

    The address is "" where there is none to choose: a SQLite file, or a
    service that is always reached under its own domain.
    """
    read = _read(url)
    scheme = read.drivername
    kind = scheme.split("+")[0]
    if kind != _SQLITE_SCHEME and scheme not in _ALLOWED_SCHEMES:
        raise WarehouseError(
            "'{}' is not a database type this server connects to. "
            "Supported: {}.".format(
                scheme, ", ".join(sorted(_ALLOWED_SCHEMES))))
    _refuse_odd_options(kind, read)

    if kind == _SQLITE_SCHEME:
        _refuse_files_outside(read.database or "")
        return read, ""
    if kind == "bigquery":
        if config.signup_enabled:
            raise WarehouseError(
                "BigQuery is not available here. It would be read with this "
                "server's own Google account rather than with yours.")
        return read, ""

    host = (read.host or "").strip()
    if not host:
        raise WarehouseError("That connection URL names no host.")
    if kind == "snowflake":
        # An account name, which the driver puts in front of Snowflake's
        # own domain. With a port, or a full name, it dials what it is
        # given instead.
        ours = host.endswith((".snowflakecomputing.com",
                              ".snowflakecomputing.cn"))
        if read.port or not _HOSTNAME.fullmatch(host) or (
                "snowflakecomputing" in host and not ours):
            raise WarehouseError(
                "A Snowflake URL names your account and nothing else, for "
                "example {}".format(BACKENDS["snowflake"]["example"]))
        return read, ""
    return read, _address_of(host)


def _refuse_odd_options(kind: str, read) -> None:
    for name, value in read.query.items():
        if name.lower() not in _OPTIONS[kind]:
            raise WarehouseError(
                "The option '{}' is not accepted in a connection URL here. "
                "Take it out and try again.{}".format(
                    name, " Accepted: {}.".format(", ".join(_OPTIONS[kind]))
                    if _OPTIONS[kind] else ""))
        if not isinstance(value, str) or not _OPTION_VALUE.fullmatch(value):
            raise WarehouseError(
                "The value of '{}' in that connection URL is not one this "
                "server accepts.".format(name))


def _refuse_files_outside(path: str) -> None:
    root = _sqlite_root()
    if not root:
        raise WarehouseError(
            "SQLite files are not available on this server. A path "
            "here is a path on the application's own disk rather "
            "than a database you own, so it is refused unless the "
            "deployment sets WAREHOUSE_SQLITE_DIR to a directory it "
            "is willing to expose.")
    target = os.path.realpath(path)
    try:
        shared = os.path.commonpath([target, root])
    except ValueError:            # different drives / bad path
        shared = ""
    if shared != root:
        raise WarehouseError(
            "That SQLite file is outside the directory this server "
            "allows database files to be read from.")


def _address_of(host: str) -> str:
    """The address a name stands for, once it is known to be allowed.

    Returned so that this one is dialled. A name can answer with a public
    address when it is checked and with 127.0.0.1 a moment later, when
    the driver looks it up again for itself.
    """
    try:
        found = [ipaddress.ip_address(host)]
    except ValueError:
        if not _HOSTNAME.fullmatch(host):
            raise WarehouseError(
                "'{}' is not the name of a server.".format(host[:100])
            ) from None
        try:
            found = [ipaddress.ip_address(info[4][0]) for info in
                     socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)]
        except (OSError, ValueError):
            found = []
        if not found:
            raise WarehouseError(
                "There is no server called '{}' that this one can find. "
                "Check the spelling.".format(host)) from None
    for ip in found:
        if (ip.is_loopback or ip.is_link_local or ip.is_multicast
                or ip.is_reserved or ip.is_unspecified):
            raise WarehouseError(
                "That address ({}) is on the application server's own "
                "network rather than a database you own. Connections "
                "there are refused.".format(ip))
        if not ip.is_global and not config.private_warehouses_allowed:
            raise WarehouseError(
                "That address ({}) is on a private network this server "
                "does not connect out to.".format(ip))
    return str(found[0])


def _engine(url: str, lines: Optional[list] = None):
    """Something that can connect to that URL, and only as it was checked.

    Any network connection opened here is also put in `lines`, so that
    somebody else can hang up on it.
    """
    read, address = _checked(url)
    import sqlalchemy as sa
    kind = read.get_backend_name()
    known = {
        # The encoding because a database without one (SQL_ASCII) would
        # otherwise answer in bytes, starting with its own version.
        "postgresql": {"hostaddr": address, "client_encoding": "utf8",
                       "connect_timeout": CONNECT_SECONDS},
        "mysql": {"connect_timeout": CONNECT_SECONDS,
                  "read_timeout": READ_SECONDS,
                  "write_timeout": READ_SECONDS},
        "mssql": {"timeout": CONNECT_SECONDS},
        # The last one because Snowflake is paid for by the second. See
        # _begin, which does the same for the others.
        "snowflake": {"login_timeout": CONNECT_SECONDS * 3,
                      "network_timeout": READ_SECONDS,
                      "session_parameters": {
                          "STATEMENT_TIMEOUT_IN_SECONDS": READ_SECONDS + 1}},
    }
    try:
        engine = sa.create_engine(read, poolclass=sa.pool.NullPool,
                                  connect_args=known.get(kind, {}))
    except ModuleNotFoundError as e:
        raise WarehouseError(_missing_driver_message(read, e)) from None
    except Exception as e:                           # noqa: BLE001
        raise WarehouseError(
            f"Could not read that connection URL: {_clean_db_error(e, url)}"
        ) from None

    if kind == "mysql":
        # PostgreSQL takes the address beside the name. This driver takes
        # only a name, but it also takes a line that is already open.
        @sa.event.listens_for(engine, "do_connect")
        def dial(dialect, _record, args, options):
            line = socket.create_connection(
                (address, read.port or 3306), CONNECT_SECONDS)
            if lines is not None:
                lines.append(line.dup())
            connection = dialect.loaded_dbapi.connect(
                *args, **{**options, "defer_connect": True})
            connection.connect(line)
            return connection
    return engine


def _begin(conn):
    """Start the transaction, and have the server stop when we do.

    Hanging up does not stop a question. PostgreSQL and MySQL find out
    that nobody is there when they have a row to send, and until then it
    goes on using up the customer's database: one that would never end
    was still running on both, long after this end had given up.
    """
    # A second later than here, so that the explanation comes from here.
    seconds = READ_SECONDS + 1
    kind = conn.dialect.name
    if kind == "postgresql":
        # LOCAL, or a connection pool in between would keep it for
        # whoever is given this connection next.
        words = "SET LOCAL statement_timeout = {}".format(seconds * 1000)
    elif kind == "mysql" and conn.dialect.is_mariadb:
        words = "SET SESSION max_statement_time = {}".format(seconds)
    elif kind == "mysql":
        words = "SET SESSION max_execution_time = {}".format(seconds * 1000)
    else:
        if kind == "mssql":
            conn.connection.dbapi_connection.timeout = READ_SECONDS
        return conn.begin()

    trans = conn.begin()
    try:
        conn.exec_driver_sql(words)
    except Exception:                                # noqa: BLE001
        if conn.invalidated:
            raise
        logger.info("this %s server has no time limit to set", kind,
                    exc_info=True)
        trans.rollback()
        trans = conn.begin()
    return trans


@contextmanager
def _session(url: str):
    """(a connection for one read, a way to hang up on it).

    Always inside a transaction that is rolled back. Belt and braces with
    assert_read_only: if a statement somehow got through that check, it
    still leaves no trace.

    Whatever the other end does, this is over within READ_SECONDS. The
    time limits the drivers have are per answer, so a server that sends a
    byte a minute never exceeds one.
    """
    lines: list = []
    interrupts: list = []
    engine = _engine(url, lines)
    down, overdue = threading.Event(), threading.Event()

    def hang_up() -> None:
        down.set()
        for interrupt in interrupts:
            interrupt()
        for line in lines:
            try:
                line.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass                                 # it is down already

    def too_long() -> None:
        overdue.set()
        hang_up()

    clock = threading.Timer(READ_SECONDS, too_long)
    clock.daemon = True
    try:
        clock.start()
        with engine.connect() as conn:
            raw = conn.connection.dbapi_connection
            if conn.dialect.name == "postgresql":
                lines.append(socket.socket(fileno=os.dup(raw.fileno())))
            elif conn.dialect.name == "sqlite":
                interrupts.append(raw.interrupt)
            trans = _begin(conn)
            try:
                yield conn, hang_up
            finally:
                if down.is_set():
                    # Nobody is left to say goodbye to, and PyMySQL would
                    # try: it wants to read the rest of an answer first.
                    unread = getattr(raw, "_result", None)
                    if unread is not None:
                        unread.unbuffered_active = False
                    conn.invalidate()
                else:
                    trans.rollback()
        if overdue.is_set():
            # Whoever was reading carried on without the part that never
            # came, and would call the rest of it the answer.
            raise TimeoutError
    except WarehouseError:
        raise
    except Exception as e:                           # noqa: BLE001
        if overdue.is_set():
            raise WarehouseError(
                "That took longer than {} seconds, so this server stopped "
                "waiting. Ask for less at a time, for example one month or "
                "fewer columns.".format(READ_SECONDS)) from None
        raise WarehouseError(_clean_db_error(e, url)) from None
    finally:
        clock.cancel()
        engine.dispose()
        for line in lines:
            line.close()


def _missing_driver_message(read, error: Exception) -> str:
    # A customer can install nothing here, and was told to run pip.
    from app.config import config
    if config.is_metered:
        name = next((spec["label"] for spec in BACKENDS.values()
                     if read.drivername == spec["prefix"].split("://")[0]),
                    "that kind of database")
        return (f"This server cannot read {name}. Export the table as CSV "
                "or Excel and upload that instead.")
    for spec in BACKENDS.values():
        if read.drivername == spec["prefix"].split("://")[0] and spec["driver"]:
            return (f"The driver for {spec['label']} is not installed on "
                    f"this server. Install it with: pip install "
                    f"{spec['driver']}")
    return f"That database driver is not installed on this server: {error}"


# ── operations ───────────────────────────────────────────

def test_connection(url: str) -> dict:
    """Connect, ask the database what it is, disconnect.

    Returns rather than raises for the ordinary failures, because the
    whole point of a connection test is to report what went wrong in a
    form the person entering the URL can act on.
    """
    source = redact(url)
    try:
        with _session(url) as (conn, _):
            conn.exec_driver_sql("SELECT 1")
            version = ".".join(
                str(p) for p in (conn.dialect.server_version_info or ())
            ) if hasattr(conn.dialect, "server_version_info") else ""
            return {"ok": True, "source": source, "dialect": conn.dialect.name,
                    "version": version, "error": ""}
    except WarehouseError as e:
        return {"ok": False, "source": source, "error": str(e)}


def list_tables(url: str, schema: str = "") -> list[TableRef]:
    """What is in there, so a user is not asked to type a table name from
    memory."""
    with _session(url) as (conn, _):
        import sqlalchemy as sa
        inspector = sa.inspect(conn)
        # PostgreSQL answers nothing more in a transaction once one
        # question in it has failed, so each schema gets one of its own.
        each = (conn.begin_nested if conn.dialect.name == "postgresql"
                else nullcontext)
        schemas = [schema] if schema else _candidate_schemas(inspector)
        out = []
        for sch in schemas:
            try:
                with each():
                    names = inspector.get_table_names(schema=sch or None)
                    views = inspector.get_view_names(schema=sch or None)
            except Exception:                        # noqa: BLE001
                logger.debug("could not list schema %r", sch, exc_info=True)
                continue
            for name in sorted(set(names) | set(views)):
                out.append(TableRef(schema=sch or "", name=name))
        return out


def _candidate_schemas(inspector) -> list[str]:
    """Every schema, minus the system ones nobody wants to scroll past."""
    system = {"information_schema", "pg_catalog", "pg_toast", "sys",
              "performance_schema", "mysql", "INFORMATION_SCHEMA"}
    try:
        found = [s for s in inspector.get_schema_names() if s not in system]
    except Exception:                                # noqa: BLE001
        return [""]
    return found or [""]


def run_query(url: str, sql: str, limit: int = DEFAULT_ROWS) -> QueryResult:
    """One guarded read.

    The cap is enforced while fetching rather than by wrapping the query
    in a LIMIT: dialects differ on whether a wrapper subquery is legal
    around an arbitrary statement, and a cap that some dialect quietly
    drops is not a cap. One extra row is fetched so that "there was
    more" can be reported rather than guessed at.
    """
    assert_read_only(sql)
    limit = max(1, min(int(limit or DEFAULT_ROWS), config.max_rows))
    source = redact(url)
    warnings: list[str] = []

    import sqlalchemy as sa
    with _session(url) as (conn, hang_up):
        result = conn.execution_options(stream_results=True).execute(
            sa.text(sql.rstrip().rstrip(";")))
        rows = result.fetchmany(limit + 1)
        columns = list(result.keys())
        if len(rows) > limit and conn.dialect.name == "mysql":
            # Said politely, goodbye takes as long as the rest of the
            # table: this driver reads every remaining row first.
            hang_up()
        else:
            result.close()

    truncated = len(rows) > limit
    if truncated:
        rows = rows[:limit]
        warnings.append(
            f"The query returned more than {limit:,} rows; the first "
            f"{limit:,} were loaded. Narrow the query with a WHERE clause "
            f"or a date range if the rest matter.")

    df = pd.DataFrame(rows, columns=columns)
    if df.empty:
        raise WarehouseError(
            "The query ran but returned no rows. There is nothing to "
            "analyse — check the filters in the WHERE clause.")
    return QueryResult(df=df, sql=sql.strip(), source=source,
                       truncated=truncated, limit=limit, warnings=warnings)


def preview_table(url: str, table: str, schema: str = "",
                  limit: int = 1000) -> QueryResult:
    """A first look at a table without asking the user to write SQL."""
    ident = _quote_identifier(url, table, schema)
    return run_query(url, f"SELECT * FROM {ident}", limit=limit)


def _quote_identifier(url: str, table: str, schema: str = "") -> str:
    """Quote through the dialect rather than by hand.

    A table name arrives from a client's warehouse and can contain
    anything the database allows — spaces, reserved words, mixed case.
    Interpolating it raw is both a correctness bug and an injection
    route; the dialect's own preparer is the one thing that knows the
    right quoting for that database.
    """
    engine = _engine(url)
    try:
        preparer = engine.dialect.identifier_preparer
        quoted = preparer.quote(table)
        if schema:
            quoted = f"{preparer.quote(schema)}.{quoted}"
        return quoted
    finally:
        engine.dispose()


def _clean_db_error(error: Exception, url: str) -> str:
    """Database errors are long, contain the driver's stack, and — worst
    — often echo the connection string back with the password in it."""
    text = " ".join(str(error).split())
    secrets = re.findall(r"://[^:/@]*:([^@]+)@", str(url))   # as written
    try:
        secrets.append(_read(url).password)                  # and as meant
    except WarehouseError:
        pass
    for secret in filter(None, secrets):
        text = text.replace(secret, "***")
    if "(Background on this error" in text:
        text = text.split("(Background on this error")[0].strip()
    return text[:400] or error.__class__.__name__
