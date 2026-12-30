"""
Several servers on one database (services/db.py): what two of them do at the
same moment.

Each "server" has store objects and a connection pool of its own on one
empty database, as two processes have. Every test runs on SQLite and, where
TEST_POSTGRES_URL is set, on Postgres.
"""
from __future__ import annotations

import io
import json
import threading
import time
import types

import pytest
from fastapi import HTTPException
from sqlalchemy import func, insert, select, text

from app.config import config
from app.services import db

DAY = 86400


def _refused(results, status):
    return [r for r in results if isinstance(r, HTTPException) and r.status_code == status]


# ── credits ───────────────────────────────────────────────

@pytest.fixture()
def credits(engines, monkeypatch):
    from app.services.credits import SqlCreditStore
    monkeypatch.setattr(config, "free_daily_credits", 0)
    monkeypatch.setattr(config, "free_users", "")
    monkeypatch.setattr(config, "credit_costs", {})
    return [SqlCreditStore(e) for e in engines]


def test_two_servers_never_spend_the_same_credit_twice(credits, together):
    a, b = credits
    a.grant("buyer", 10, "bought")
    results = together(*[lambda s=s: s.spend("buyer", "chat") for s in (a, b) for _ in range(8)])
    assert len(_refused(results, 402)) == 6, results
    assert a.balance("buyer")["paid"] == b.balance("buyer")["paid"] == 0
    # The ledger tells the same story as the balance.
    history = b.history("buyer", 100)
    assert sum(e["change"] for e in history) == 0
    assert all(isinstance(e["t"], float) and abs(e["t"] - time.time()) < 60 for e in history)


def test_a_payment_confirmed_to_both_servers_is_credited_once(credits, together):
    a, b = credits
    results = together(*[lambda s=s: s.grant("buyer", 50, "pack", ref="stripe:cs_1")
                         for s in (a, b) for _ in range(4)])
    assert sorted(results) == [False] * 7 + [True]
    assert b.balance("buyer")["paid"] == 50


def test_accounts_on_one_network_share_its_free_credits_across_servers(credits, together,
                                                                       monkeypatch):
    monkeypatch.setattr(config, "free_daily_credits", 5)
    monkeypatch.setattr(config, "free_credits_per_network", 6)
    a, b = credits
    a.set_network("one", "203.0.113.0/24")
    a.set_network("two", "203.0.113.0/24")
    results = together(*[lambda s=s, u=u: s.spend(u, "chat")
                         for s, u in ((a, "one"), (b, "two")) for _ in range(5)])
    assert len(_refused(results, 402)) == 4, results


def test_a_failed_action_gives_back_what_it_took(credits):
    a, b = credits
    a.grant("buyer", 3, "bought")
    taken = a.spend("buyer", "pdf_report")
    b.refund("buyer", taken, "pdf_report")        # the job may have moved server
    assert a.balance("buyer")["paid"] == 3


# ── accounts and signing in ───────────────────────────────

def test_a_name_or_mailbox_signed_up_on_two_servers_at_once_goes_to_one(engines, together):
    from app.services.user_store import SqlUserStore
    a, b = SqlUserStore(engines[0]), SqlUserStore(engines[1])
    pw = "plenty-long-pw-9"
    names = together(lambda: a.create("asha", pw, email="asha@example.com"),
                     lambda: b.create("asha", pw, email="other@example.com"))
    assert sorted(isinstance(r, ValueError) for r in names) == [False, True], names
    # Gmail delivers both of these to one mailbox.
    mailboxes = together(lambda: a.create("ravi", pw, email="ravi.k@gmail.com"),
                         lambda: b.create("ravi2", pw, email="ravik+shop@gmail.com"))
    assert sorted(isinstance(r, ValueError) for r in mailboxes) == [False, True], mailboxes


def test_a_password_changed_on_one_server_is_changed_on_the_other(engines):
    from app.services.user_store import SqlUserStore
    a, b = SqlUserStore(engines[0]), SqlUserStore(engines[1])
    a.create("asha", "first-password-1")
    assert b.verify("asha", "first-password-1")
    b.set_password("asha", "second-password-2")
    assert a.verify("asha", "first-password-1") is None
    assert a.verify("asha", "second-password-2")
    key = a.new_connector_key("asha")
    assert b.user_for_connector_key(key).username == "asha"
    b.revoke_connector_key("asha")
    assert a.user_for_connector_key(key) is None


def test_guesses_sent_at_once_to_both_servers_meet_one_limit(engines, together):
    from app.services.auth import SharedLoginThrottle
    a, b = (SharedLoginThrottle(max_failures=5, engine=e) for e in engines)
    waits = together(*[lambda s=s: s.attempt("asha") for s in (a, b) for _ in range(8)])
    assert waits.count(0) == 5, waits
    assert b.retry_after("ASHA ") > 0             # the same account, however it is typed
    a.record_success("asha")
    assert b.retry_after("asha") == 0


def test_the_request_rate_is_one_limit_however_requests_are_spread(engines, together,
                                                                   monkeypatch):
    from app.services import limits
    clock = types.SimpleNamespace(time=lambda: clock.now, now=1_800_000_030.0)
    monkeypatch.setattr(limits, "time", clock)
    a, b = (limits.SharedRateLimiter(10, e) for e in engines)
    waits = together(*[lambda s=s: s.allow("t:1") for s in (a, b) for _ in range(8)])
    assert waits.count(0) == 10, waits
    assert max(waits) == 30, "half the minute has passed; the wait is the other half"
    assert a.allow("t:2") == 0, "another caller has a limit of their own"
    clock.now += 60                               # half of the last minute still counts
    assert [a.allow("t:1") for _ in range(6)].count(0) == 5


def test_a_database_that_is_down_does_not_refuse_requests(monkeypatch):
    from app.services import limits
    down = db.make_engine("postgresql://nobody@127.0.0.1:1/none")
    assert limits.SharedRateLimiter(1, down).allow("t:1") == 0


# ── invoices ──────────────────────────────────────────────

def _purchase(ref):
    return dict(user="asha", email="asha@example.com", description="50 credits", credits=50,
                amount=19900, currency="INR", provider="upi", ref=ref)


def test_invoice_numbers_run_without_gaps_when_two_servers_issue_at_once(engines, together):
    from app.services.invoices import SqlInvoiceBook
    a, b = (SqlInvoiceBook(e) for e in engines)
    # Ten payments, each confirmed to both servers.
    results = together(*[lambda s=s, i=i: s.issue(**_purchase(f"upi:{i}"))
                         for i in range(10) for s in (a, b)])
    assert sum(issued_now for _inv, issued_now in results) == 10, results
    numbers = sorted(int(i["number"].rsplit("-", 1)[1]) for i in a.all())
    assert numbers == list(range(1, 11))


def test_the_invoice_year_changes_at_midnight_in_india():
    from app.services.invoices import _fy
    # 31 March 2027, 18:29 and 18:31 UTC: 23:59 and 00:01 in India.
    assert _fy(1806517740) == "2627"
    assert _fy(1806517860) == "2728"


# ── orders and UPI payments ───────────────────────────────

@pytest.fixture()
def upi(engines, credits, monkeypatch):
    from app.services import billing
    monkeypatch.setattr(config, "upi_id", "shop@upi")
    monkeypatch.setattr(billing, "_tell_operator", lambda *a: None)
    monkeypatch.setattr(billing, "_buyer_is_here", lambda *a: True)
    monkeypatch.setattr(billing, "_invoice", lambda *a: True)
    return [billing.SqlUpiQueue(e) for e in engines]


def test_an_order_started_on_one_server_is_finished_on_another(engines):
    from app.services.billing import SqlOrderBook
    a, b = (SqlOrderBook(e) for e in engines)
    a.add("stripe:cs_1", user="asha", pack="starter", credits=50, provider="stripe",
          amount=500, currency="USD")
    assert [k for k, _o in b.pending_for("asha")] == ["stripe:cs_1"]
    b.mark("stripe:cs_1", "paid", provider_ref="pi_1")
    order = a.get("stripe:cs_1")
    assert order["status"] == "paid" and order["provider_ref"] == "pi_1"
    assert a.pending_for("asha") == [] and a.get("stripe:nope") is None


def test_one_upi_reference_is_accepted_once_across_servers(upi, together):
    a, b = upi
    results = together(lambda: a.submit("asha", "starter", "412345678901"),
                       lambda: b.submit("ravi", "starter", "4123 4567 8901"),
                       # The same digits, typed on a Hindi keyboard.
                       lambda: b.submit("meena", "starter", "४१२३४५६७८९०१"))
    assert len(_refused(results, 409)) == 2, results
    assert [i["utr"] for i in a.pending()] == ["412345678901"]


def test_the_cap_on_waiting_payments_holds_across_servers(upi, together):
    a, b = upi
    results = together(*[lambda s=s, i=i: s.submit("asha", "starter", f"4123456789{i:02d}")
                         for i, s in enumerate((a, b) * 4)])
    assert len(_refused(results, 429)) == 5, results
    assert len(b.pending()) == a.MAX_PENDING


def test_a_payment_approved_on_two_servers_at_once_is_credited_once(upi, credits, together):
    a, b = upi
    item = a.submit("asha", "starter", "412345678901")
    results = together(lambda: a.decide(item["id"], True), lambda: b.decide(item["id"], True))
    assert len(_refused(results, 409)) == 1, results
    assert credits[0].balance("asha")["paid"] == 50


def test_a_payment_whose_credits_cannot_be_given_stays_waiting(upi, credits, monkeypatch):
    a, b = upi
    item = a.submit("asha", "starter", "412345678901")

    def full(*args, **kw):
        raise RuntimeError("the database is out of space")
    monkeypatch.setattr(a._credits, "grant_in", full)
    with pytest.raises(RuntimeError):
        a.decide(item["id"], True)
    assert [i["id"] for i in b.pending()] == [item["id"]], "settled with nothing given"
    assert b.decide(item["id"], True)["status"] == "approved"
    assert credits[1].balance("asha")["paid"] == 50


# ── jobs that one server does for all ─────────────────────

def test_a_scheduled_job_runs_on_one_server_and_not_again_until_due(engines, together):
    ran = []
    results = together(*[lambda e=e: db.run_when_due("backup", 3600, lambda: ran.append(1), e)
                         for e in engines for _ in range(4)])
    assert sorted(results) == [False] * 7 + [True]
    assert len(ran) == 1


@pytest.mark.parametrize("outcome", ["fails", "says not now"])
def test_a_job_that_did_not_get_done_is_due_again_when_its_lease_ends(engines, monkeypatch,
                                                                      outcome):
    def job():
        if outcome == "fails":
            raise RuntimeError("disk full")
        return False
    a, b = engines
    try:
        db.run_when_due("backup", DAY, job, a, lease=3600)
    except RuntimeError:
        assert outcome == "fails"
    assert db.run_when_due("backup", DAY, lambda: None, b, lease=3600) is False
    now = time.time()
    monkeypatch.setattr(db, "time", types.SimpleNamespace(time=lambda: now + 3601,
                                                          sleep=time.sleep))
    assert db.run_when_due("backup", DAY, lambda: None, b, lease=3600) is True
    assert db.run_when_due("backup", DAY, lambda: None, a, lease=3600) is False


def test_the_schedule_uses_the_shared_clock(shared_mode, engines, monkeypatch):
    from app.services import jobs
    ran = []
    job = jobs.Job("payments", lambda: 3600.0, lambda: ran.append(1))
    assert jobs.run_if_due(job) is True
    db.set_engine(engines[1])                     # the other server asks
    assert jobs.run_if_due(job) is False
    assert jobs.run_if_due(jobs.Job("backup", lambda: 0, lambda: ran.append(2))) is False
    assert ran == [1]


# ── the database itself ───────────────────────────────────

def test_keys_are_made_once_whichever_server_asks_first(engines, together):
    import os
    keys = together(*[lambda e=e: db.setting("token_secret", lambda: os.urandom(32), e)
                      for e in engines for _ in range(3)])
    assert len(set(keys)) == 1 and len(keys[0]) == 32


def test_a_transaction_inside_another_is_refused(engines):
    with db.transaction(engines[0]):
        with pytest.raises(RuntimeError, match="inside another"):
            db.setting("x", lambda: b"y", engines[0])
        db.setting("x", lambda: b"y", engines[1]) if engines[0].dialect.name != "sqlite" else None
    db.setting("x", lambda: b"y", engines[0])     # and allowed again afterwards


def test_a_database_made_by_an_older_release_gets_the_new_columns(engines):
    eng = engines[0]
    with eng.begin() as c:
        c.execute(text("ALTER TABLE users DROP COLUMN terms_accepted_at"))
        c.execute(text("ALTER TABLE credit_accounts DROP COLUMN net"))
        c.execute(text("INSERT INTO credit_accounts (username, paid, free_day, free_used, "
                       "unlimited) VALUES ('asha', 7, '', 0, FALSE)"))
    db.create_schema(eng)
    with db.transaction(engines[1]) as c:
        row = c.execute(select(db.credit_accounts)).one()
        assert (row.paid, row.net) == (7, "")
        assert c.execute(select(db.users.c.terms_accepted_at)).all() == []


def test_two_servers_starting_together_both_get_their_tables(shared_url, together):
    pair = [db.make_engine(shared_url) for _ in range(2)]
    results = together(*[lambda e=e: db.create_schema(e) for e in pair])
    assert results == [None, None]
    assert all(db.ping(e) for e in pair)
    for e in pair:
        e.dispose()


def test_while_the_database_is_down_only_one_request_waits_for_it(monkeypatch):
    before = db._engine
    monkeypatch.setattr(config, "database_url", "postgresql://nobody@127.0.0.1:1/none")
    db.set_engine(None)
    try:
        with pytest.raises(Exception) as first:
            db.engine()
        with pytest.raises(db.Unavailable) as second:
            db.engine()
        assert db.is_unavailable(first.value) and db.is_unavailable(second.value)
        assert db.ping() is False
    finally:
        db.set_engine(before)


def test_errors_are_listed_while_the_database_is_down(shared_mode, monkeypatch):
    """The error to be noted may be that very outage. The client who met it
    must not wait for the note as well, and the operator still sees it."""
    from app.services import alerts
    monkeypatch.setattr(alerts, "_recent", type(alerts._recent)(maxlen=50))
    monkeypatch.setattr(alerts, "_AGAIN_SEC", 0.05)
    asked = threading.Event()

    def down(*_a, **_k):
        asked.set()
        time.sleep(0.3)
        raise db.Unavailable("the database cannot be reached")
    with monkeypatch.context() as m:
        m.setattr(db, "atomic", down)
        m.setattr(db, "transaction", down)
        start = time.monotonic()
        for i in range(5):
            alerts.record_error(f"ref{i}", "GET", "/api/datasets", "asha", db.Unavailable("down"))
        assert time.monotonic() - start < 0.2, "the client waited for the database"
        assert asked.wait(5)
        listed = alerts.recent_errors()
        assert [e["reference"] for e in listed] == [f"ref{i}" for i in (4, 3, 2, 1, 0)]
    # Back again: they are stored for every server to show, and none twice.
    alerts.record_error("ref5", "GET", "/", "-", ValueError("x"))
    alerts._unsaved.join()
    for listed in (alerts._read_shared(), alerts.recent_errors()):
        assert sorted(e["reference"] for e in listed) == [f"ref{i}" for i in range(6)]
        assert {e["server"] for e in listed} == {db.INSTANCE_ID}


def test_an_error_the_database_refuses_does_not_hold_up_the_others(shared_mode, monkeypatch):
    from app.services import alerts
    monkeypatch.setattr(alerts, "_recent", type(alerts._recent)(maxlen=50))
    real = alerts._save

    def save(entry):
        if entry["reference"] == "odd":
            raise ValueError("a string literal cannot contain NUL")
        real(entry)
    monkeypatch.setattr(alerts, "_save", save)
    alerts.record_error("odd", "GET", "/", "-", ValueError("x"))
    alerts.record_error("fine", "GET", "/", "-", ValueError("x"))
    alerts._unsaved.join()
    assert [e["reference"] for e in alerts._read_shared()] == ["fine"]
    assert {e["reference"] for e in alerts.recent_errors()} == {"odd", "fine"}


def test_errors_do_not_quote_the_row_that_failed(engines):
    from app.services.user_store import SqlUserStore
    store = SqlUserStore(engines[0])
    store.create("asha", "plenty-long-pw-9", email="asha@example.com")
    with pytest.raises(Exception) as e:
        db.atomic(lambda c: c.execute(insert(db.users).values(
            username="asha", salt=b"s", password_hash=b"private-hash", created_at=1.0,
            email="private@example.com")), engines[0])
    assert "private" not in str(e.value).split("DETAIL")[0]


def test_expired_counters_and_locks_are_deleted(engines):
    eng, now = engines[0], time.time()

    def fill(c):
        for t in (now - 3 * DAY, now - 60):
            c.execute(insert(db.throttle_events).values(key="k", t=t))
        for w in (int(now // 60) - 10, int(now // 60)):
            c.execute(insert(db.rate_windows).values(key="k", window=w, n=1))
        for name, t in (("old", now - 2 * DAY), ("new", now)):
            c.execute(insert(db.named_locks).values(name=name, touched=t))
        for i in range(db.ERRORS_KEPT + 5):
            c.execute(insert(db.app_errors).values(
                at=now, reference=str(i), method="GET", path="/", username="-", error="e",
                instance="s"))
    db.atomic(fill, eng)
    db.prune(eng)
    with db.transaction(eng) as c:
        left = {t.name: c.execute(select(func.count()).select_from(t)).scalar_one()
                for t in (db.throttle_events, db.rate_windows, db.named_locks, db.app_errors)}
    assert left == {"throttle_events": 1, "rate_windows": 1, "named_locks": 1,
                    "app_errors": db.ERRORS_KEPT}


# ── the export a backup is made of ────────────────────────

@pytest.fixture()
def filled(engines, monkeypatch):
    """A database with something in every kept table."""
    monkeypatch.setattr(config, "free_daily_credits", 0)
    from app.services.credits import SqlCreditStore
    from app.services.invoices import SqlInvoiceBook
    from app.services.user_store import SqlUserStore
    eng = engines[0]
    SqlUserStore(eng).create("asha", "plenty-long-pw-9", email="आशा@example.com")
    SqlCreditStore(eng).grant("asha", 50, "Starter pack – UPI", ref="upi:1")
    SqlCreditStore(eng).spend("asha", "chat", hold=True)
    SqlInvoiceBook(eng).issue(**_purchase("upi:1"))
    db.setting("token_secret", lambda: b"\x00\xff" * 16, eng)

    def rows(c):
        c.execute(insert(db.credit_networks).values(net="n", day="2026-12-22", used=2))
        c.execute(insert(db.orders).values(
            key="stripe:1", username="asha", pack="starter", credits=50, provider="stripe",
            amount=500, currency="USD", created=1.5, status="paid", extra="{}"))
        c.execute(insert(db.upi_requests).values(
            id="u1", username="asha", pack="starter", credits=50, amount=19900,
            utr="412345678901", created=2.5, status="approved", note="", decided=3.5))
        c.execute(insert(db.datasets).values(
            owner="asha", dataset_id="d1", meta="{}", revision="r", active_key="k",
            uploaded_at=4.5))
        c.execute(insert(db.knowledge_bases).values(
            owner="asha", kb_id="k1", name="Policies", created_at=5.5, revision="r",
            blob_key="b", files=1, chunks=2))
    db.atomic(rows, eng)
    return eng


def _everything(eng):
    from app.services import dbdump
    with db.transaction(eng) as c:
        return {t.name: sorted(({k: v for k, v in r._mapping.items()
                                 if not dbdump._is_serial(t.c[k])}
                                for r in c.execute(select(t))), key=repr)
                for t in dbdump.TABLES}


def _export(eng, hold_back=()):
    from app.services import dbdump
    out = io.BytesIO()
    dbdump.finish(out, dbdump.write(out, hold_back, eng))
    return out


def _empty_database(tmp_path, name="fresh"):
    eng = db.make_engine(f"sqlite:///{tmp_path}/{name}.db")
    db.create_schema(eng)
    return eng


def test_an_export_restores_every_record_into_an_empty_database(filled, tmp_path):
    from app.services import dbdump
    fresh = _empty_database(tmp_path)
    db.setting("token_secret", lambda: b"the key the new server made" * 2, fresh)
    counts = dbdump.read(_export(filled, hold_back=["datasets"]), fresh)
    assert _everything(fresh) == _everything(filled)
    assert all(rows for rows in _everything(fresh).values()), "a table was not covered"
    assert counts["users"] == counts["datasets"] == 1
    # New rows continue after the restored ones.
    from app.services.credits import SqlCreditStore
    from app.services.invoices import SqlInvoiceBook
    assert SqlCreditStore(fresh).grant("asha", 50, "again", ref="upi:1") is False
    SqlCreditStore(fresh).grant("asha", 1, "gift")
    assert SqlInvoiceBook(fresh).issue(**_purchase("upi:2"))[0]["number"].endswith("-00002")


@pytest.mark.parametrize("damage, message", [
    (lambda b: b[:len(b) // 2], "damaged|cut short"),
    (lambda b: b"".join(b.splitlines(True)[:-1]), "cut short"),
    (lambda b: b.replace(b'"analytiq_database":1', b'"analytiq_database":99'), "newer version"),
    (lambda b: b.replace(b'["orders"', b'["subscriptions"'), "subscriptions"),
    (lambda b: b"PK\x03\x04" + b, "not a database export"),
])
def test_an_export_that_is_damaged_or_newer_restores_nothing(filled, tmp_path, damage, message):
    from app.services import dbdump
    fresh = _empty_database(tmp_path)
    bad = io.BytesIO(damage(_export(filled).getvalue()))
    with pytest.raises(dbdump.NotADump, match=message):
        dbdump.check(bad)
    with pytest.raises(dbdump.NotADump, match=message):
        dbdump.read(bad, fresh)
    assert dbdump.in_use(fresh) is None


def test_an_export_is_never_restored_over_existing_accounts(filled):
    from app.services import dbdump
    before = _everything(filled)
    with pytest.raises(ValueError, match="already holds"):
        dbdump.read(_export(filled), filled)
    assert _everything(filled) == before


def test_an_export_is_one_moment_even_while_payments_arrive(filled, engines, monkeypatch):
    """A balance and the ledger it adds up from must agree in the copy."""
    if engines[0].dialect.name == "sqlite":
        pytest.skip("SQLite makes writers wait for the export")
    from app.services import dbdump
    from app.services.credits import SqlCreditStore
    other, real = SqlCreditStore(engines[1]), dbdump._line

    def line(obj):
        if isinstance(obj, list) and obj[0] == "users":
            other.grant("asha", 5, "arrived meanwhile")
        return real(obj)
    monkeypatch.setattr(dbdump, "_line", line)
    rows = [json.loads(x) for x in _export(filled).getvalue().splitlines()[1:-1]]
    paid = sum(v["paid"] for t, v in rows if t == "credit_accounts")
    assert paid == sum(v["change"] for t, v in rows if t == "credit_ledger")
    assert other.balance("asha")["paid"] == 54
