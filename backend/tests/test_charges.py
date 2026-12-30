"""
tests/test_charges.py — a client pays for what they got, whatever happens.

Credits are taken when the work starts and given back when it fails. A server
that was killed at it (out of memory, or a release that did not wait) gave
nothing back: the client had paid for a report nobody made.
"""
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest
from sqlalchemy import select

from app.config import config
from app.services import credits, db, files
from test_two_servers import ADMIN, PASSWORD, Server, _csv, _upload


@pytest.fixture(params=["files", "database"])
def shop(request, tmp_path, monkeypatch):
    """(the store, restart()): the credits of one server in files, or of
    several in a database, and the same after a server has died."""
    for name, value in (("free_daily_credits", 3), ("free_users", ""), ("credit_costs", {})):
        monkeypatch.setattr(config, name, value)

    def use(store):
        monkeypatch.setattr(credits, "credit_store", store)
        return store

    if request.param == "files":
        def make():
            return use(credits.CreditStore(str(tmp_path)))
        return make(), make
    eng = db.make_engine(f"sqlite:///{tmp_path}/shared.db")
    db.create_schema(eng)
    return use(credits.SqlCreditStore(eng)), lambda: _later(monkeypatch) or credits.credit_store


def _later(monkeypatch, seconds=credits.HELD_SEC + 1):
    now = time.time
    monkeypatch.setattr(credits.time, "time", lambda: now() + seconds)


def test_work_that_died_with_its_server_is_given_back_once(shop):
    store, restart = shop
    store.grant("asha", 5, "bought")
    lost = credits.Charge("asha", "pdf_report")              # the server dies at it
    with credits.charging("asha", "pdf_report"):             # this one was finished
        pass
    assert store.balance("asha")["total"] == 4
    assert store.give_back_lost() == 0, "work still going on was given back"
    store = restart()
    assert store.give_back_lost() == 1
    assert store.balance("asha")["total"] == 6
    assert store.history("asha")[0]["note"] == "PDF report did not complete"
    # Neither a second round nor the server, should it be alive after all.
    assert store.give_back_lost() == 0
    lost.give_back()
    lost.done()
    assert store.balance("asha")["total"] == 6


def test_credits_come_from_where_they_were_taken(shop):
    """Two free ones and one bought: the free ones are free ones again."""
    store, restart = shop
    store.grant("asha", 5, "bought")
    store.spend("asha", "chat")
    credits.Charge("asha", "pdf_report"), credits.Charge("asha", "chat")
    before = store.balance("asha")
    assert (before["free_left"], before["paid"]) == (0, 4)
    store = restart()
    assert store.give_back_lost() == 2
    after = store.balance("asha")
    assert (after["free_left"], after["paid"]) == (2, 5)


def test_a_refund_that_fails_is_made_later(shop, monkeypatch):
    store, _restart = shop

    def no_space(*_a, **_k):
        raise OSError(28, "No space left on device")

    # What went wrong with the work is told, not what went wrong with this.
    with pytest.raises(ZeroDivisionError), monkeypatch.context() as m:
        with credits.charging("asha", "pdf_report"):
            m.setattr(files, "save_json", no_space)
            m.setattr(db, "atomic", no_space)
            1 / 0
    assert store.balance("asha")["total"] == 1
    _later(monkeypatch)
    assert store.give_back_lost() == 1
    assert store.balance("asha")["total"] == 3


def test_a_charge_that_cannot_be_settled_does_not_undo_the_work(shop, monkeypatch):
    store, _restart = shop

    def away(*_a, **_k):
        raise db.Unavailable("the database cannot be reached")

    with monkeypatch.context() as m:
        with credits.charging("asha", "pdf_report"):
            m.setattr(files, "save_json", away)
            m.setattr(db, "atomic", away)
    assert store.balance("asha")["total"] == 1


def test_a_deleted_account_leaves_nothing_to_the_next_of_that_name(shop):
    store, restart = shop
    store.grant("asha", 5, "bought")
    running = credits.Charge("asha", "pdf_report")
    store.forget("asha")
    store = restart()
    assert store.give_back_lost() == 0
    running.give_back()
    assert store.balance("asha")["paid"] == 0


def test_two_servers_give_a_lost_charge_back_once(engines, together, monkeypatch):
    monkeypatch.setattr(config, "free_daily_credits", 0)
    monkeypatch.setattr(config, "credit_costs", {})
    a, b = (credits.SqlCreditStore(e) for e in engines)
    a.grant("asha", 10, "bought")
    for _ in range(3):
        a.spend("asha", "pdf_report", hold=True)
    _later(monkeypatch)
    together(a.give_back_lost, b.give_back_lost, a.give_back_lost, b.give_back_lost)
    assert a.balance("asha")["paid"] == 10
    with db.transaction(engines[0]) as c:
        assert not c.execute(select(db.credit_holds)).all()


def test_a_server_killed_at_a_report_gives_the_credits_back_when_it_starts(tmp_path):
    server = Server("only", tmp_path, {
        "DATA_DIR": str(tmp_path / "data"), "REQUIRE_AUTH": "1", "BACKUP_EVERY_HOURS": "0",
        "RATE_LIMIT_PER_MINUTE": "0", "APP_ADMIN_KEY": ADMIN["Authorization"][7:]})
    server.start().ready()
    try:
        who = {"Authorization": "Bearer " + server.ask("POST", "/api/auth/signup", json={
            "username": "asha", "password": PASSWORD, "email": "asha@example.com",
            "accept_terms": True})["token"]}
        ds = _upload(server, who, _csv(4000))

        def left(until=None):
            """The credits left, once they are `until`, or after ten seconds."""
            end = time.monotonic() + 10
            while True:
                now = server.ask("GET", "/api/billing", who)["balance"]["total"]
                if now == until or time.monotonic() > end:
                    return now
                time.sleep(0.02)

        start = left()
        with ThreadPoolExecutor(1) as pool:
            report = pool.submit(httpx.post, f"{server.base}/api/reports/{ds}/pdf", headers=who,
                                 json={}, timeout=60, trust_env=False)
            assert left(start - 2) == start - 2
            server.kill()
            assert isinstance(report.exception(), httpx.TransportError)
        server.start().ready()
        assert left(start) == start
        # What it does finish is paid for, also after the next start.
        assert server.ask("POST", f"/api/reports/{ds}/pdf", who, False, json={}).content[:4] == b"%PDF"
        assert left(start - 2) == start - 2
        server.stop()
        server.start().ready()
        time.sleep(1.5)
        assert left() == start - 2
    finally:
        if server.process.poll() is None:
            server.kill()
