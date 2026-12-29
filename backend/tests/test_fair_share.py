"""One customer must not be able to take the service from the others."""
import asyncio
import threading
import time

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from app.services import fair_share, jobs, load_control
from app.services.load_control import (Busy, _Gate, _RateLimiter,
                                       one_at_a_time)


def _app(at_once_seen):
    app = FastAPI()

    @app.get("/api/slow")
    async def slow(request: Request):
        who = request.state.username
        now, most = at_once_seen.get(who, (0, 0))
        at_once_seen[who] = (now + 1, max(most, now + 1))
        await asyncio.sleep(0.05)
        now, most = at_once_seen[who]
        at_once_seen[who] = (now - 1, most)
        return "ok"

    @app.post("/api/said")
    async def said(request: Request):
        return len(await request.body())

    app.add_middleware(fair_share.FairShareMiddleware)

    class Who:
        def __init__(self, inner):
            self.inner = inner

        async def __call__(self, scope, receive, send):
            if scope["type"] == "http":
                names = dict(scope["headers"])
                scope.setdefault("state", {})["username"] = (
                    names.get(b"who", b"").decode())
            await self.inner(scope, receive, send)

    app.add_middleware(Who)
    return app


def _together(app, asked):
    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://x") as c:
            return await asyncio.gather(*[
                c.get("/api/slow", headers={"who": w}) for w in asked])
    return asyncio.run(go())


def test_an_account_waits_behind_itself_and_nobody_else():
    seen = {}
    answers = _together(_app(seen), ["amy"] * 30 + ["bob"] * 2)
    assert {r.status_code for r in answers} == {200}
    assert seen["amy"][1] == fair_share.AT_ONCE
    assert seen["bob"][1] == 2


def test_whoever_waits_too_long_is_told(monkeypatch):
    monkeypatch.setattr(fair_share, "WAIT_SECONDS", 0.01)
    answers = _together(_app({}), ["amy"] * 12)
    codes = [r.status_code for r in answers]
    assert codes.count(200) == 6 and codes.count(429) == 6
    refused = next(r for r in answers if r.status_code == 429)
    assert refused.headers["retry-after"]


def test_nobody_is_remembered_once_they_are_done():
    app = _app({})
    app.middleware_stack = app.build_middleware_stack()
    _together(app, ["amy"] * 10)
    layer = app.middleware_stack
    while not isinstance(layer, fair_share.FairShareMiddleware):
        layer = getattr(layer, "inner", None) or layer.app
    assert layer._accounts == {}


@pytest.mark.parametrize("sized", [True, False])
def test_a_body_that_is_too_large_is_not_read_to_the_end(sized):
    client = TestClient(_app({}))
    big = b"x" * (4 * 1024 * 1024)
    sent = []

    def in_parts():
        for i in range(40):
            sent.append(i)
            yield big[:100_000]

    r = client.post("/api/said", content=big if sized else in_parts())
    assert r.status_code == 413
    assert "2 MB" in r.json()["detail"]
    assert client.post("/api/said", content=b"x" * 1000).json() == 1000


# ── places ────────────────────────────────────────────────

def test_the_next_place_goes_to_whoever_has_none():
    gate, order = _Gate(slots=2, wait=5), []
    gate.take("amy")
    gate.take("amy")          # nobody else wanted it

    def want(who):
        gate.take(who)
        order.append(who)

    threads = []
    for who in ("amy", "amy", "bob"):
        t = threading.Thread(target=want, args=(who,))
        t.start()
        threads.append(t)
        time.sleep(0.05)
    gate.give_back("amy")
    time.sleep(0.1)
    assert order == ["bob"]
    for who in ("amy", "bob", "amy"):
        gate.give_back(who)
        time.sleep(0.05)
    for t in threads:
        t.join(2)
    assert order == ["bob", "amy", "amy"]
    gate.give_back("amy")
    assert not gate._held and not gate._waiting


def test_a_full_house_is_said_and_leaves_nothing_behind():
    gate = _Gate(slots=1, wait=0.05)
    with gate:
        with pytest.raises(Busy):
            gate.take("bob")
    gate.take("bob")
    gate.give_back("bob")


def test_background_reports_take_turns_between_accounts():
    line = jobs._Line()
    for owner in ("amy", "amy", "amy", "bob"):
        line.add(jobs.Job(job_id=owner, owner=owner, kind="k",
                          dataset_id="d", created_at=0))
    first, second = line.take(), line.take()
    assert [first.owner, second.owner] == ["amy", "bob"]
    line.done(first)
    line.done(second)
    for job in (line.take(), line.take()):
        assert job.owner == "amy"
        line.done(job)
    assert not line._building and not line._served


def test_one_question_to_a_database_at_a_time():
    from fastapi import HTTPException
    with one_at_a_time("amy", "wait"):
        with one_at_a_time("bob", "wait"):
            pass
        with pytest.raises(HTTPException) as e:
            with one_at_a_time("amy", "wait"):
                pass
        assert e.value.status_code == 429
    with one_at_a_time("amy", "wait"):
        pass


def test_the_limiter_forgets_who_stopped_calling(monkeypatch):
    limiter = _RateLimiter()
    monkeypatch.setattr(limiter, "REMEMBERED", 50)
    clock = [0.0]
    monkeypatch.setattr(load_control.time, "monotonic", lambda: clock[0])
    for i in range(50):
        limiter.check("old%d" % i, "x", 5, 60)
    clock[0] = load_control.LONGEST_WINDOW + 1
    limiter.check("new", "x", 5, 60)
    assert list(limiter._hits) == [("new", "x")]


# ── the real application ──────────────────────────────────

@pytest.fixture()
def door(monkeypatch, tmp_path):
    from app import main
    from app.services import auth, user_store as us
    from app.api import accounts
    store = us.UserStore(str(tmp_path / "users.json"))
    monkeypatch.setattr(us, "_PBKDF2_ITERATIONS", 10)
    for module in (main, auth, accounts, us):
        monkeypatch.setattr(module, "user_store", store)
    store.create("amy", "right-password")
    return TestClient(main.app)


def _sign_in(door, password, address="1.1.1.1", name="amy"):
    return door.post("/api/auth/login",
                     json={"username": name, "password": password},
                     headers={"X-Forwarded-For": "9.9.9.9, " + address})


def test_guessing_is_stopped_and_the_owner_is_not(door):
    for _ in range(10):
        assert _sign_in(door, "guess").status_code == 401
    assert _sign_in(door, "guess").status_code == 429
    assert _sign_in(door, "right-password").status_code == 429
    assert _sign_in(door, "right-password", "2.2.2.2").status_code == 200


def test_getting_it_right_clears_the_wrong_ones(door):
    for _ in range(3):
        for _ in range(9):
            assert _sign_in(door, "guess").status_code == 401
        assert _sign_in(door, "right-password").status_code == 200


def test_a_name_nobody_has_is_answered_like_one_somebody_has(door, monkeypatch):
    from app.services import user_store as us
    hashed = []
    real = us._hash_password
    monkeypatch.setattr(us, "_hash_password",
                        lambda *a: hashed.append(a) or real(*a))
    a, b = _sign_in(door, "x"), _sign_in(door, "x", name="nobody-here")
    assert a.json() == b.json() and len(hashed) == 2


def test_health_does_not_say_where_the_model_runs(door):
    assert "local_url" not in str(door.get("/api/health").json())
