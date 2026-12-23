"""
What a connection URL can make this server do.

Whoever types the URL also chooses the server at the other end, and may
well be running it. These tests use the real PostgreSQL and MySQL
drivers, because the holes were in what the drivers do with a URL after
it has been checked:

  * `?host=127.0.0.1` dialled an address nobody had looked at.
  * `?local_infile=1` let whoever ran the MySQL server take any file from
    this one, starting with the accounts and the key that signs sessions.
  * A hundred rows of a three-million-row table took 1,071 MB, because
    the driver read all of it before the first row could be counted.
"""
from __future__ import annotations

import contextlib
import ipaddress
import socket
import struct
import threading
import time

import pytest

from app.config import config
from app.services import warehouse as W
from app.services.warehouse import WarehouseError, assert_dialable

PUBLIC = "93.184.215.14"


@pytest.fixture()
def dns(monkeypatch):
    """Names and what they stand for. Anything else does not exist."""
    names = {"db.example.com": [PUBLIC]}

    def look_up(host, port, *args, **kwargs):
        with contextlib.suppress(ValueError):
            return [(2, 1, 6, "", (str(ipaddress.ip_address(host)), port))]
        if host not in names:
            raise socket.gaierror(-2, "Name or service not known")
        return [(2, 1, 6, "", (address, port)) for address in names[host]]

    monkeypatch.setattr(W.socket, "getaddrinfo", look_up)
    return names


@pytest.fixture()
def someone_elses(monkeypatch):
    """Start a server that a customer might be running. Returns its port.

    It has to be on this machine, which is the one place that may not be
    dialled, so the name in the URL is taken to stand for it. The name
    itself leads nowhere: whatever connects used the address it was given.
    """
    monkeypatch.setattr(W, "_address_of", lambda host: "127.0.0.1")
    listening = []

    def start(answer):
        server = socket.create_server(("127.0.0.1", 0))
        listening.append(server)

        def serve():
            with contextlib.suppress(OSError):
                while True:
                    line, _ = server.accept()
                    threading.Thread(target=each, args=(line,),
                                     daemon=True).start()

        def each(line):
            with contextlib.suppress(OSError), line:
                answer(line)

        threading.Thread(target=serve, daemon=True).start()
        return server.getsockname()[1]

    yield start
    for server in listening:
        server.close()


# ── the options after the "?" ────────────────────────────

@pytest.mark.parametrize("url, option", [
    # Dial something other than what was checked.
    ("postgresql+psycopg://u:p@db.example.com/d?host=127.0.0.1", "host"),
    ("postgresql+psycopg://u:p@db.example.com/d?hostaddr=127.0.0.1",
     "hostaddr"),
    ("postgresql+psycopg://u:p@db.example.com/d?service=internal", "service"),
    ("mysql+pymysql://u:p@db.example.com/d?host=127.0.0.1", "host"),
    ("mysql+pymysql://u:p@db.example.com/d?unix_socket=/run/x.sock",
     "unix_socket"),
    ("mssql+pyodbc://u:p@db.example.com/d?odbc_connect=Server%3D127.0.0.1",
     "odbc_connect"),
    ("mssql+pyodbc://u:p@db.example.com/d?x;Server=127.0.0.1", "x;Server"),
    ("snowflake://u:p@account/d?host=127.0.0.1", "host"),
    # Read a file on this server, or hand one over.
    ("mysql+pymysql://u:p@db.example.com/d?local_infile=1", "local_infile"),
    ("mysql+pymysql://u:p@db.example.com/d?read_default_file=/etc/x",
     "read_default_file"),
    ("mysql+pymysql://u:p@db.example.com/d?ssl_ca=/etc/x", "ssl_ca"),
    ("postgresql+psycopg://u:p@db.example.com/d?passfile=/etc/x", "passfile"),
    ("postgresql+psycopg://u:p@db.example.com/d?sslkey=/etc/x", "sslkey"),
    ("bigquery://project/d?credentials_path=/etc/x", "credentials_path"),
    # Not thought of yet.
    ("postgresql+psycopg://u:p@db.example.com/d?new_in_18=1", "new_in_18"),
])
def test_only_known_options_reach_the_driver(dns, url, option):
    with pytest.raises(WarehouseError) as refused:
        assert_dialable(url)
    assert "option '{}' is not accepted".format(option) in str(refused.value)


@pytest.mark.parametrize("url", [
    "mssql+pyodbc://u:p@db.example.com/d?driver=/srv/data/upload.so",
    "mssql+pyodbc://u:p@db.example.com/d?driver=..%5Cupload.dll",
    "mssql+pyodbc://u:p@db.example.com/d?driver=x%7D;Server=127.0.0.1",
    "postgresql+psycopg://u:p@db.example.com/d?sslmode=require&sslmode=x",
])
def test_an_option_cannot_name_a_file_or_carry_a_second_one(dns, url):
    """ODBC loads whatever library "driver" points at."""
    with pytest.raises(WarehouseError, match="not one this server accepts"):
        assert_dialable(url)


@pytest.mark.parametrize("url", [
    # As Neon, Supabase, Render and Azure hand them out.
    "postgresql://u:p@db.example.com/d?sslmode=require&channel_binding=require",
    "postgres://u.ref:p@db.example.com:6543/postgres",
    "postgresql://u:p@db.example.com:5432/d?options=-csearch_path%3Dsales",
    "postgresql+psycopg://u:p@db.example.com/d?sslmode=verify-full"
    "&connect_timeout=15&application_name=my+app",
    "mysql://u:p@db.example.com:3306/d?charset=utf8mb4",
    "mariadb://u:p@db.example.com/d?ssl_verify_identity=true",
    "mssql://u:p@db.example.com/d?driver=ODBC+Driver+18+for+SQL+Server"
    "&Encrypt=yes&TrustServerCertificate=no",
])
def test_the_urls_people_are_given_are_accepted(dns, url):
    assert_dialable(url)


@pytest.mark.parametrize("key", [k for k in W.BACKENDS if k != "sqlite"])
def test_our_own_examples_are_accepted(dns, key):
    dns["host"] = [PUBLIC]
    assert_dialable(W.BACKENDS[key]["example"])


# ── the address ──────────────────────────────────────────

@pytest.mark.parametrize("host", [
    "nowhere.example,127.0.0.1",       # libpq tries each of them in turn
    "db.example.com,127.0.0.1",
    "127.0.0.1%23.example.com",
    "db.example.com%00",
    "-oProxyCommand",
])
def test_a_host_is_the_name_of_one_server(dns, host):
    """Each of these resolves to nothing, which used to let it through."""
    with pytest.raises(WarehouseError, match="not the name of a server"):
        assert_dialable("postgresql+psycopg://u:p@{}:5432/d".format(host))


def test_a_name_nobody_knows_is_an_answer_and_not_an_attempt(dns):
    with pytest.raises(WarehouseError, match="no server called 'db.exmaple"):
        assert_dialable("postgresql://u:p@db.exmaple.com/d")


@pytest.mark.parametrize("inside", ["127.0.0.1", "169.254.169.254", "::1",
                                    "::ffff:127.0.0.1", "0.0.0.0"])
def test_every_address_of_a_name_has_to_be_allowed(dns, inside):
    dns["db.example.com"] = [PUBLIC, inside]
    with pytest.raises(WarehouseError, match="own network"):
        assert_dialable("postgresql://u:p@db.example.com/d")


@pytest.mark.parametrize("url", [
    "snowflake://u:p@127.0.0.1%23/d", "snowflake://u:p@account:8080/d",
    "snowflake://u:p@snowflakecomputing.com.example.net/d",
    "snowflake://u:p@account@127.0.0.1/d",
])
def test_a_snowflake_url_only_leads_to_snowflake(url):
    with pytest.raises(WarehouseError, match="names your account"):
        assert_dialable(url)


def test_the_address_that_was_checked_is_the_one_that_is_dialled(
        someone_elses):
    """A name can stand for one address when it is checked and for another
    when the driver looks it up again. This one cannot be looked up at
    all, so being reached proves that nobody tried to."""
    reached = []
    for scheme in ("postgresql", "mysql"):
        port = someone_elses(lambda line: reached.append(scheme))
        said = W.test_connection(
            "{}://u:p@db.invalid:{}/d".format(scheme, port))
        assert said["ok"] is False
        assert reached[-1:] == [scheme]


# ── whose network it is ──────────────────────────────────

@pytest.mark.parametrize("address", ["10.0.1.20", "192.168.1.5",
                                     "100.64.0.9", "fd00:ec2::254"])
def test_a_private_network_closes_when_strangers_can_sign_up(
        monkeypatch, address):
    url = "postgresql://u:p@{}/d".format(
        "[{}]".format(address) if ":" in address else address)
    monkeypatch.setattr(config, "warehouse_allow_private_hosts", None)

    monkeypatch.setattr(config, "signup_enabled", False)
    assert_dialable(url)                            # colleagues

    monkeypatch.setattr(config, "signup_enabled", True)
    with pytest.raises(WarehouseError, match="private network"):
        assert_dialable(url)                        # anybody

    # Said outright, it is the operator's decision.
    monkeypatch.setattr(config, "warehouse_allow_private_hosts", True)
    assert_dialable(url)


def test_bigquery_is_not_lent_to_strangers(monkeypatch):
    """There is no password in a BigQuery URL. The server signs in as
    itself, so a stranger would be reading the operator's own data."""
    monkeypatch.setattr(config, "signup_enabled", False)
    assert_dialable("bigquery://project/dataset")
    monkeypatch.setattr(config, "signup_enabled", True)
    with pytest.raises(WarehouseError, match="own Google account"):
        assert_dialable("bigquery://project/dataset")


def test_nothing_is_offered_that_would_be_refused(monkeypatch, tmp_path):
    monkeypatch.setattr(W, "_driver_installed", lambda key: True)
    monkeypatch.setattr(config, "signup_enabled", True)
    monkeypatch.delenv("WAREHOUSE_SQLITE_DIR", raising=False)

    def offered():
        return {b["key"] for b in W.backends() if b["available"]}

    assert offered() == {"postgresql", "mysql", "snowflake", "mssql"}
    monkeypatch.setattr(config, "signup_enabled", False)
    monkeypatch.setenv("WAREHOUSE_SQLITE_DIR", str(tmp_path))
    assert offered() == set(W.BACKENDS)


# ── the password ─────────────────────────────────────────

@pytest.mark.parametrize("written, password", [
    ("pa#ss", "pa#ss"), ("12/34", "12/34"), ("what?", "what?"),
    ("p%40ss%2Fword", "p@ss/word"), ("a+b%20c", "a+b c"),
])
def test_an_awkward_password_is_read_right_and_never_shown(
        dns, written, password):
    """Read with urlsplit, "12/34" became part of the port. The password
    was then written into the report as where the data came from."""
    url = "postgresql://amy:{}@db.example.com:5432/sales".format(written)
    assert_dialable(url)
    assert W.redact(url) == (
        "postgresql+psycopg://amy:***@db.example.com:5432/sales")
    for said in (written, password):
        shown = W._clean_db_error(Exception("cannot use " + said + "!"), url)
        assert shown == "cannot use ***!"


@pytest.mark.parametrize("url", ["postgresql://u:p@db.example.com:abc/d",
                                 "://", "postgresql", "", "http://x y/"])
def test_a_url_that_cannot_be_read_is_an_answer(dns, url):
    said = W.test_connection(url)
    assert said["ok"] is False and said["error"]


# ── a server that is slow, or silent, or endless ─────────

def _packet(number: int, body: bytes) -> bytes:
    return struct.pack("<I", len(body))[:3] + bytes([number % 256]) + body


def _question(line: socket.socket) -> bytes:
    head = line.recv(4, socket.MSG_WAITALL)
    if len(head) < 4:
        raise OSError("they hung up")
    return line.recv(int.from_bytes(head[:3], "little"), socket.MSG_WAITALL)


def _text(value: str) -> bytes:
    return bytes([len(value)]) + value.encode()


OK, END = b"\x00\x00\x00\x02\x00\x00\x00", b"\xfe\x00\x00\x02\x00"


def _mysql(table, version="8.0.30", told=None, on_other=None):
    """A MySQL server with one table, as whoever runs it likes it.

    `table(line, first)` sends the rows, numbering packets from `first`.
    What it is told other than questions goes in `told`, and is answered
    by `on_other(line, words)` if that returns True.
    """
    def answer(line):
        line.sendall(_packet(0, (
            b"\x0a" + version.encode() + b"\x00"
            + struct.pack("<I", 1) + b"abcdefgh\x00"
            # Everything a server can offer, but for TLS and compression.
            + struct.pack("<H", 0xFFFF & ~0x0820) + b"\x2d\x02\x00"
            + struct.pack("<H", 0x0008) + b"\x15" + b"\x00" * 10
            + b"ijklmnopqrst\x00mysql_native_password\x00")))
        _question(line)
        line.sendall(_packet(2, OK))
        while True:
            asked = _question(line)
            if asked[:1] == b"\x01":
                return
            words = asked[1:].decode("utf-8", "replace").upper()
            if asked[:1] != b"\x03" or not words.startswith("SELECT"):
                if told is not None:
                    told.append(words)
                if not (on_other and on_other(line, words)):
                    line.sendall(_packet(1, OK))
                continue
            column = (_text("def") + _text("") * 3 + _text("n") + _text("")
                      + b"\x0c\x2d\x00\xff\x00\x00\x00\xfd\x00\x00\x00\x00\x00")
            line.sendall(_packet(1, b"\x01") + _packet(2, column)
                         + _packet(3, END))
            if "FROM BIG" in words:
                table(line, 4)
            else:
                line.sendall(_packet(4, _text(version if "VERSION" in words
                                              else "1")) + _packet(5, END))
    return answer


def _read(port: int, limit: int = 5):
    return W.run_query("mysql://u:secret@db.invalid:{}/d".format(port),
                       "SELECT n FROM big", limit=limit)


def _three(line, first):
    for i in range(3):
        line.sendall(_packet(first + i, _text(str(i))))
    line.sendall(_packet(first + 3, END))


def test_a_small_table_is_read_whole(someone_elses):
    result = _read(someone_elses(_mysql(_three)))
    assert list(result.df["n"]) == ["0", "1", "2"]
    assert result.truncated is False


def test_no_more_is_read_than_was_asked_for(someone_elses, monkeypatch):
    """The table has no end. Whoever tries to read all of it, before the
    first row or while saying goodbye, is still here when time is up."""
    monkeypatch.setattr(W, "READ_SECONDS", 10)
    sent = []

    def endless(line, first):
        rows = b"".join(_packet(first + i, _text("row")) for i in range(256))
        while True:
            line.sendall(rows)
            sent.append(256)

    started = time.monotonic()
    result = _read(someone_elses(_mysql(endless)), limit=300)
    assert time.monotonic() - started < 5
    assert len(result.df) == 300
    assert result.truncated is True
    time.sleep(0.2)
    before = sum(sent)
    time.sleep(0.2)
    assert sum(sent) == before, "the server is still being listened to"


@pytest.mark.parametrize("behaviour", ["silent", "a byte at a time"])
@pytest.mark.parametrize("when", ["from the start", "after the question"])
def test_a_server_that_never_finishes_is_given_up_on(
        someone_elses, monkeypatch, behaviour, when):
    """Every one of these would hold a thread until the next restart, and
    it takes about forty to stop the whole service."""
    monkeypatch.setattr(W, "READ_SECONDS", 1)
    done = threading.Event()

    def dawdle(line, first=0):
        if behaviour != "silent":
            line.sendall(struct.pack("<I", 250)[:3] + bytes([first]))
        while not done.wait(0.05):
            if behaviour != "silent":
                line.sendall(b"\x0a")

    port = someone_elses(dawdle if when == "from the start"
                         else _mysql(dawdle))
    started = time.monotonic()
    with pytest.raises(WarehouseError, match="longer than 1 seconds"):
        _read(port)
    done.set()
    assert time.monotonic() - started < 4


def test_a_silent_postgresql_server_is_given_up_on(someone_elses,
                                                   monkeypatch):
    monkeypatch.setattr(W, "CONNECT_SECONDS", 2)
    done = threading.Event()
    port = someone_elses(lambda line: done.wait(20))
    started = time.monotonic()
    said = W.test_connection("postgresql://u:p@db.invalid:{}/d".format(port))
    done.set()
    assert said["ok"] is False
    assert time.monotonic() - started < 6


# ── the question has to stop as well ─────────────────────

@pytest.mark.parametrize("version, words", [
    ("8.0.30", "SET SESSION MAX_EXECUTION_TIME = 8000"),
    ("10.11.14-MariaDB", "SET SESSION MAX_STATEMENT_TIME = 8"),
])
def test_mysql_is_told_when_to_stop(someone_elses, monkeypatch,
                                    version, words):
    """Hanging up does not stop a question. One that would never end was
    still running on the customer's database minutes after we had gone."""
    monkeypatch.setattr(W, "READ_SECONDS", 7)
    told = []
    _read(someone_elses(_mysql(_three, version, told)))
    assert words in told


def test_a_server_without_a_time_limit_is_still_read(someone_elses):
    def unknown(line, words):
        if "MAX_EXECUTION_TIME" in words:
            line.sendall(_packet(1, b"\xff" + struct.pack("<H", 1193)
                                 + b"#HY000Unknown system variable"))
            return True

    port = someone_elses(_mysql(_three, "5.6.51", on_other=unknown))
    assert len(_read(port).df) == 3


def test_postgresql_is_told_for_this_transaction_only():
    """Between us and the database there is often a pool, which hands
    this same connection to the customer's own application afterwards.
    Without LOCAL, their next long job would be cut short."""
    from unittest.mock import MagicMock

    conn = MagicMock()
    conn.dialect.name = "postgresql"
    W._begin(conn)
    assert [str(call) for call in conn.mock_calls] == [
        "call.begin()", "call.exec_driver_sql("
        "'SET LOCAL statement_timeout = 121000')"]


def test_a_sqlite_query_that_never_ends_is_stopped(monkeypatch, tmp_path):
    import sqlite3

    monkeypatch.setenv("WAREHOUSE_SQLITE_DIR", str(tmp_path))
    monkeypatch.setattr(W, "READ_SECONDS", 1)
    with contextlib.closing(sqlite3.connect(tmp_path / "a.db")) as db:
        db.execute("CREATE TABLE t (a int)")
    started = time.monotonic()
    with pytest.raises(WarehouseError, match="longer than 1 seconds"):
        W.run_query("sqlite:///{}/a.db".format(tmp_path),
                    "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 "
                    "FROM c) SELECT count(*) FROM c")
    assert time.monotonic() - started < 4


def test_running_out_of_time_is_not_an_empty_database(someone_elses,
                                                      monkeypatch):
    """A schema that cannot be listed is skipped, so the rest can be
    shown. All of them were skipped when the time was up, and what came
    back was a database with no tables in it."""
    monkeypatch.setattr(W, "READ_SECONDS", 1)
    done = threading.Event()
    port = someone_elses(_mysql(
        _three, on_other=lambda line, words: (
            words.startswith("SHOW") and done.wait(20))))
    with pytest.raises(WarehouseError, match="longer than 1 seconds"):
        W.list_tables("mysql://u:p@db.invalid:{}/d".format(port))
    done.set()
