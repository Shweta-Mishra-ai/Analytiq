"""
What a request may hold, whom it counts against, and what an email may link
to: the checks that stand in front of every route.
"""
from __future__ import annotations

import asyncio
import http.client
import json
import os
import re
import socket
import threading
import time
import uuid
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from app import main
from app.config import config
from app.services import auth, callers, emails, incoming, limits, links
from app.services.credits import credit_store
from app.services.limits import WindowLimiter
from app.services.user_store import user_store

KEY = "guard-tests-admin-key"
ADMIN = {"Authorization": f"Bearer {KEY}"}
PASSWORD = "correct-horse-7"


@pytest.fixture
def account(client, monkeypatch):
    """A client's account on a server that asks for sign-in: (headers, name)."""
    monkeypatch.setattr(config, "app_admin_key", KEY)
    monkeypatch.setattr(config, "require_email_verification", False)
    name = "g" + uuid.uuid4().hex[:10]
    r = client.post("/api/admin/users", headers=ADMIN,
                    json={"username": name, "password": PASSWORD})
    assert r.status_code == 200, r.text
    tok = client.post("/api/auth/login",
                      json={"username": name, "password": PASSWORD}).json()["token"]
    yield {"Authorization": f"Bearer {tok}"}, name
    from app.services.accounts import close_account
    if user_store.exists(name):
        close_account(name)


@pytest.fixture
def signed_up():
    """Names made by a test through sign-up, removed after it."""
    names: list[str] = []
    yield names
    for n in names:
        user_store.delete(n)


def _csv(rows=20) -> bytes:
    return ("a,b\n" + "\n".join(f"{i},{i % 3}" for i in range(rows))).encode()


# ── too large ─────────────────────────────────────────────

def _send(path, parts, headers=(), method="POST"):
    """Give the middleware a request in `parts`; returns (status, body, how
    many parts it took, whether the route behind it was reached)."""
    taken, answer, reached = [], [], []
    rest = list(parts)

    async def receive():
        part = rest.pop(0)
        taken.append(part)
        return {"type": "http.request", "body": part, "more_body": bool(rest)}

    async def send(message):
        answer.append(message)

    async def app(scope, receive, send):
        reached.append(scope["path"])
        while (await receive()).get("more_body"):
            pass
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"{}"})

    scope = {"type": "http", "method": method, "path": path, "raw_path": path.encode(),
             "query_string": b"", "scheme": "http",
             "headers": [(k.encode(), v.encode()) for k, v in headers]}
    asyncio.run(incoming.IncomingMiddleware(app)(scope, receive, send))
    return (answer[0]["status"], b"".join(m.get("body", b"") for m in answer[1:]).decode(),
            len(taken), bool(reached))


def test_a_body_declared_too_large_is_refused_unread():
    status, body, taken, reached = _send(
        "/api/auth/login", [b"x"], [("content-length", str(150 * 2 ** 20))])
    assert (status, taken, reached) == (413, 0, False)
    assert "too large" in body


def test_a_body_that_never_says_how_long_it_is_stops_at_the_limit():
    status, _body, taken, reached = _send("/api/auth/login", [b"x" * 2 ** 20] * 50)
    assert (status, reached) == (413, False)
    assert taken == 3, "reading went on past the 2 MB limit"


def test_one_client_may_send_a_few_files_at_the_same_moment():
    """Each is kept on the server's disk while it arrives: dozens of large
    ones at once from one account could fill it for everyone."""
    async def run():
        arrived = asyncio.Event()

        async def app(scope, receive, send):
            await arrived.wait()
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b""})
        guard = incoming.IncomingMiddleware(app)

        async def upload(who):
            answer = []

            async def send(m):
                answer.append(m)

            async def receive():
                return {"type": "http.request", "body": b"", "more_body": False}
            await guard({"type": "http", "method": "POST", "path": "/api/datasets/upload",
                         "query_string": b"", "scheme": "http", "headers": [],
                         "state": {"username": who}}, receive, send)
            return answer[0]["status"]
        jobs = [asyncio.create_task(upload(w))
                for w in ["acme"] * 6 + ["globex"] * 2 + ["local"] * 6]
        await asyncio.sleep(0)
        arrived.set()
        first = [await j for j in jobs]
        return first, await upload("acme"), guard._uploading
    first, later, left = asyncio.run(run())
    assert first == [200] * 4 + [429] * 2 + [200] * 8
    assert later == 200 and left == {}


def test_an_ordinary_body_arrives_whole():
    status, _body, _taken, reached = _send("/api/chat/abc", [b'{"message":', b' "hi"}'])
    assert (status, reached) == (200, True)


def test_every_route_that_takes_a_file_has_a_limit_of_its_own(client):
    """A new upload route without an entry would be held to the 2 MB of an
    ordinary request, and refuse every real file."""
    takes_files = [
        path for path, ops in main.app.openapi()["paths"].items() for op in ops.values()
        if "multipart/form-data" in op.get("requestBody", {}).get("content", {})]
    assert len(takes_files) >= 5
    for path in takes_files:
        assert incoming.upload_limit_mb(re.sub(r"\{\w+\}", "x1", path)), path


def test_a_file_over_the_limit_is_refused_in_words(client, account, monkeypatch):
    headers, _name = account
    monkeypatch.setattr(config, "max_file_mb", 1)
    r = client.post("/api/datasets/upload", headers=headers,
                    files={"file": ("big.csv", b"a,b\n" + b"1,2\n" * 400_000, "text/csv")})
    assert r.status_code == 413 and r.json()["detail"] == "The file is larger than the 1 MB limit."
    # Also when it is cut off while it arrives, long before its end.
    r = client.post("/api/datasets/upload", headers=headers,
                    files={"file": ("big.csv", b"x" * 5 * 2 ** 20, "text/csv")})
    assert r.status_code == 413 and "larger than the 1 MB limit" in r.json()["detail"]


def test_a_refused_upload_is_answered_over_a_real_connection():
    """The refusal comes while the browser is still sending: it must be able
    to read it, and the connection's next request must still work."""
    import uvicorn
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    srv = uvicorn.Server(uvicorn.Config(main.app, host="127.0.0.1", port=port,
                                        log_level="error", lifespan="off"))
    t = threading.Thread(target=srv.run, daemon=True)
    t.start()
    while not srv.started:
        time.sleep(0.02)
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
        conn.request("POST", "/api/auth/login", body=b"x" * 30 * 2 ** 20,
                     headers={"Content-Type": "application/json"})
        r = conn.getresponse()
        assert r.status == 413 and b"too large" in r.read()
        conn.close()
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
        conn.request("GET", "/api/health")
        assert conn.getresponse().status == 200
    finally:
        srv.should_exit = True
        t.join(timeout=10)


# ── text and numbers nothing can hold ─────────────────────

@pytest.mark.parametrize("path, body", [
    ("/api/auth/login", '{"username": "a\\ud83d", "password": "x"}'),
    ("/api/auth/login", '{"username": "a", "password": "x\\u0000y"}'),
    ("/api/chat/none", '{"message": "what is \\ud83d here"}'),
    ("/api/rag/kb", '{"name": "\\udfffdocs"}'),
    ("/api/datasets/none/column-roles", '{"roles": {"col\\ud800": "category"}}'),
    ("/api/ml/none/train", '{"target": "x\\u0000"}'),
])
def test_half_an_emoji_or_a_nul_is_refused_with_a_reason(client, path, body):
    r = client.post(path, content=body, headers={"Content-Type": "application/json"})
    assert r.status_code == 400, r.text
    assert "cannot be stored" in r.json()["detail"]


@pytest.mark.parametrize("number", ["NaN", "Infinity", "-Infinity", "1e999", "9" * 400 + ".5"])
def test_a_number_that_is_not_one_is_refused(client, number):
    r = client.post("/api/ml/none/train", content='{"target": "x", "max_rows": %s}' % number,
                    headers={"Content-Type": "application/json"})
    assert r.status_code == 400 and "number that is not one" in r.json()["detail"]


def test_a_nul_in_the_address_is_refused(client):
    assert client.get("/api/datasets/a%00b").status_code == 400
    assert client.get("/api/datasets/abc/preview?rows=1%00").status_code == 400
    assert client.get("/pricing%00.html").status_code == 400


@pytest.mark.parametrize("body", [
    '{"message": "\\ud83d\\ude00 total by region"}',            # a whole emoji, escaped
    '{"message": "\U0001f600 कुल बिक्री"}',                       # and written out
    '{"message": "what does \\\\u0000 mean; NaN, Infinity, 1e999"}',
])
def test_whole_emoji_and_text_about_odd_characters_pass(client, body):
    r = client.post("/api/chat/none", content=body.encode(),
                    headers={"Content-Type": "application/json"})
    assert r.status_code == 404 and r.json()["detail"] == "Dataset not found"


def test_a_payment_notice_is_never_refused_for_what_it_holds(client, monkeypatch):
    """The provider signs the exact bytes, and a buyer's name in them can
    hold anything: the notice must reach the code that checks and books it."""
    from app.services import billing
    seen = []
    monkeypatch.setattr(billing, "razorpay_webhook",
                        lambda body, signature: seen.append(body) or {"ok": True})
    body = b'{"payload": {"name": "Asha \\ud83d", "fee": NaN}}'
    r = client.post("/api/billing/webhook/razorpay", content=body,
                    headers={"Content-Type": "application/json", "X-Razorpay-Signature": "s"})
    assert r.status_code == 200 and seen == [body]
    assert client.post("/api/billing/webhook/razorpay", content=b"x" * 3 * 2 ** 20
                       ).status_code == 413


def test_a_wrong_request_is_not_repeated_in_the_answer(client):
    """The framework's answer to a field that does not fit held the field:
    a password typed in the wrong place came back, and was logged by proxies."""
    r = client.post("/api/auth/login", json={"username": "a", "password": {"typed": "s3cret-pw"}})
    assert r.status_code == 422 and "s3cret-pw" not in r.text
    assert r.json()["detail"][0]["loc"] == ["body", "password"]


def test_the_connector_answers_at_its_address_without_the_slash(client, account):
    """People paste https://…/mcp. It answered 405, and the connector could
    not be added."""
    with_slash = client.post("/mcp/", json={"jsonrpc": "2.0", "id": 1, "method": "ping"})
    without = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "ping"})
    assert without.status_code == with_slash.status_code != 405
    bad = client.post("/mcp", content=b'{"id": 1, "method": "\\ud83d"}')
    assert bad.status_code == 400 and bad.json()["jsonrpc"] == "2.0"


# ── who is asking ─────────────────────────────────────────

def _from(peer, path="/api/x", **headers):
    from starlette.requests import Request
    return Request({"type": "http", "method": "GET", "path": path, "query_string": b"",
                    "client": (peer, 1) if peer else None,
                    "headers": [(k.replace("_", "-").encode(), v.encode())
                                for k, v in headers.items()]})


VISITOR = "49.36.10.20"
CLOUDFLARE = "172.70.1.2"


@pytest.mark.parametrize("peer, forwarded, expected", [
    # straight from the internet: nothing the caller writes matters
    (VISITOR, None, VISITOR),
    (VISITOR, "1.2.3.4", VISITOR),
    # one proxy of the host's own
    ("10.0.0.5", VISITOR, VISITOR),
    ("10.0.0.5", f"1.2.3.4, {VISITOR}", VISITOR),
    ("100.64.0.7", VISITOR, VISITOR),
    # Cloudflare, then the host's proxies
    ("10.1.2.3", f"{VISITOR}, {CLOUDFLARE}", VISITOR),
    ("10.1.2.3", f"{VISITOR}, {CLOUDFLARE}, 10.9.9.9", VISITOR),
    ("10.1.2.3", f"6.6.6.6, {VISITOR}, {CLOUDFLARE}, 10.9.9.9", VISITOR),
    # a made-up "Cloudflare" address at the start gains nothing
    ("10.1.2.3", f"6.6.6.6, {CLOUDFLARE}, {VISITOR}", VISITOR),
    # written with a port, in brackets, in IPv6 form
    ("10.0.0.5", f"{VISITOR}:51234", VISITOR),
    ("10.0.0.5", "[2401:4900::1]:443", "2401:4900::1"),
    ("::ffff:10.0.0.5", f"::ffff:{VISITOR}", VISITOR),
    # an office server: everybody is on the inside
    ("127.0.0.1", "192.168.1.20", "192.168.1.20"),
    ("127.0.0.1", None, "127.0.0.1"),
    # not written by a proxy that says who it saw
    ("10.0.0.5", "unknown", "10.0.0.5"),
])
def test_the_visitors_address_is_found_behind_proxies(peer, forwarded, expected):
    headers = {"x_forwarded_for": forwarded} if forwarded else {}
    assert callers.client_ip(_from(peer, **headers)) == expected


def test_cloudflare_names_the_visitor_and_only_cloudflare_is_believed():
    # Cloudflare's own header, when the request did come through Cloudflare …
    r = _from("10.1.2.3", x_forwarded_for=CLOUDFLARE, cf_connecting_ip=VISITOR)
    assert callers.client_ip(r) == VISITOR
    # … and written by a caller who came another way.
    r = _from("10.1.2.3", x_forwarded_for=VISITOR, cf_connecting_ip="6.6.6.6")
    assert callers.client_ip(r) == VISITOR


def test_railways_and_a_named_header(monkeypatch):
    r = _from("100.64.0.2", x_real_ip=VISITOR, x_forwarded_for="6.6.6.6")
    assert callers.client_ip(r) == "6.6.6.6"
    monkeypatch.setenv("RAILWAY_PROJECT_ID", "p")
    assert callers.client_ip(r) == VISITOR
    monkeypatch.delenv("RAILWAY_PROJECT_ID")
    monkeypatch.setattr(config, "client_ip_header", "True-Client-IP")
    assert callers.client_ip(_from("10.0.0.1", true_client_ip=VISITOR,
                                   x_forwarded_for="6.6.6.6")) == VISITOR
    assert callers.client_ip(_from("10.0.0.1", x_forwarded_for=VISITOR)) == VISITOR


def test_the_operator_sees_when_visitors_are_counted_as_one(client, account):
    seen = client.get("/api/admin/status", headers={
        **ADMIN, "X-Forwarded-For": VISITOR}).json()["your_address"]
    assert set(seen) == {"ip", "problem"}
    assert callers.proxy_problem(VISITOR) == ""
    assert "Cloudflare" in callers.proxy_problem(CLOUDFLARE)
    assert "CLIENT_IP_HEADER" in callers.proxy_problem("10.0.0.5")


def test_a_made_up_token_is_not_a_caller_of_its_own(client, account):
    headers, name = account
    r = _from(VISITOR, authorization="Bearer made-up")
    assert callers.caller_key(r) == f"ip:{VISITOR}"
    assert callers.caller_key(_from(VISITOR, authorization=headers["Authorization"])) == f"u:{name}"
    assert callers.caller_key(_from(VISITOR, authorization=f"Bearer {KEY}")) == "admin"
    key = user_store.new_connector_key(name)
    assert callers.caller_key(_from(VISITOR, "/mcp/", authorization=f"Bearer {key}")) == f"u:{name}"
    # One home has 2^64 IPv6 addresses to choose from.
    assert callers.address_key(_from("2401:4900:1:2::9")) == "ip:2401:4900:1:2::/64"


def test_new_made_up_tokens_do_not_lift_the_request_rate(client, account, monkeypatch):
    monkeypatch.setattr(limits, "rate_limiter", limits.RateLimiter(5))
    codes = [client.get("/api/datasets", headers={"Authorization": f"Bearer made-up-{i}"}
                        ).status_code for i in range(9)]
    assert codes == [401] * 5 + [429] * 4


def test_new_made_up_tokens_do_not_lift_the_sign_up_limit(client, account, signed_up,
                                                          monkeypatch):
    monkeypatch.setattr(main, "signup_limiter", WindowLimiter(3, 3600))
    codes = []
    for i in range(5):
        name = f"many{uuid.uuid4().hex[:8]}"
        signed_up.append(name)
        codes.append(client.post("/api/auth/signup",
                                 json={"accept_terms": True, "username": name, "password": PASSWORD},
                                 headers={"Authorization": f"Bearer made-up-{i}"}).status_code)
    assert codes == [200] * 3 + [429] * 2


# ── links in emails ───────────────────────────────────────

@pytest.fixture
def mail(monkeypatch):
    box = []
    monkeypatch.setattr(emails, "_deliver", box.append)
    monkeypatch.setattr(config, "smtp_host", "smtp.test")
    monkeypatch.setattr(config, "public_url", "")
    for name in ("RENDER_EXTERNAL_URL", "RAILWAY_PUBLIC_DOMAIN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(main, "signup_limiter", WindowLimiter(50, 3600))
    return box


def test_a_reset_link_never_points_where_the_request_says(client, account, mail, monkeypatch):
    """Anyone could ask for somebody else's reset with a made-up address in
    the request; the owner got a real email from us with a link to it."""
    _headers, name = account
    user_store.set_email(name, "owner@example.com", True)
    evil = {"X-Forwarded-Host": "evil.example", "Host": "evil.example"}
    r = client.post("/api/auth/forgot-password", json={"login": name}, headers=evil)
    assert r.status_code == 503 and mail == []          # no address known: no email

    monkeypatch.setenv("RENDER_EXTERNAL_URL", "https://real.onrender.com")
    r = client.post("/api/auth/forgot-password", json={"login": name}, headers=evil)
    assert r.status_code == 200
    text = mail[0].get_content()
    assert "https://real.onrender.com/reset-password?token=" in text and "evil" not in text


def test_where_links_point(monkeypatch, mail):
    assert links.for_email({"host": "localhost:8000"}, "http") == "http://localhost:8000"
    for host in ("evil.example", "localhost.evil.example", "localhost@evil.example", ""):
        with pytest.raises(HTTPException) as e:
            links.for_email({"host": host}, "http")
        assert e.value.status_code == 503
    monkeypatch.setenv("RAILWAY_PUBLIC_DOMAIN", "app.up.railway.app")
    assert links.for_email({"host": "x"}) == "https://app.up.railway.app"
    monkeypatch.setattr(config, "public_url", "https://own.example/")
    assert links.for_email({"host": "x"}) == "https://own.example"


def test_a_reset_request_does_not_tell_who_has_an_account(client, account, mail, monkeypatch):
    """Sending the email took half a second, and only for a real account:
    the answer's delay said who had one."""
    _headers, name = account
    user_store.set_email(name, "owner@example.com", True)
    monkeypatch.setattr(config, "public_url", "https://own.example")
    later = SimpleNamespace(tasks=[], add_task=lambda f, *a: later.tasks.append((f, a)))
    req = _from("49.1.1.1", host="own.example")
    answers = [main.forgot_password(main.ForgotRequest(login=who), req, later)
               for who in (name, "nobody-of-that-name")]
    assert answers[0] == answers[1]
    assert mail == [], "the email was sent while the caller waited"
    for f, args in later.tasks:
        f(*args)
    assert [m["To"] for m in mail] == ["owner@example.com"]


def test_a_line_break_in_an_address_is_refused():
    """It would end the header of the message and start one of the sender's
    choosing."""
    for bad in ("a@b.co\nBcc: x@y.zz", "a\r\n@b.co", "a@b.co\u2028x", "a\tb@c.de", "a@b\x7f.co"):
        with pytest.raises(HTTPException) as e:
            emails.check_address(bad)
        assert e.value.status_code == 422
    assert emails.check_address("  आशा@example.com ") == "आशा@example.com"


# ── the admin key ─────────────────────────────────────────

def test_the_example_admin_key_opens_nothing(client, monkeypatch):
    from app.services.status import problems
    monkeypatch.setattr(config, "app_admin_key", auth.EXAMPLE_ADMIN_KEY)
    example = {"Authorization": f"Bearer {auth.EXAMPLE_ADMIN_KEY}"}
    assert client.get("/api/admin/users", headers=example).status_code == 401
    assert client.get("/api/datasets").status_code == 401, "the server fell back to no sign-in"
    assert client.get("/api/health").json()["setup_required"] is True
    assert any("still the example" in p for p in problems())
    # The value the app refuses is the one in the file people copy.
    text = open(os.path.join(os.path.dirname(main.__file__), "..", ".env.example"),
                encoding="utf-8").read()
    assert auth.EXAMPLE_ADMIN_KEY in text
    monkeypatch.setattr(config, "app_admin_key", "short")
    assert any("fewer than 16" in p for p in problems())


def test_guessing_the_admin_key_is_slowed_down_by_address(client, account):
    def ask(key, address):
        return client.get("/api/admin/users", headers={"Authorization": f"Bearer {key}",
                                                       "X-Forwarded-For": address})
    assert [ask(f"guess-{i}", "9.9.9.9").status_code for i in range(31)] == [401] * 30 + [429]
    r = ask(KEY, "9.9.9.9")
    assert r.status_code == 429 and int(r.headers["Retry-After"]) > 0 and "9.9.9.9" in r.text
    assert ask(KEY, "8.8.4.4").status_code == 200, "the operator elsewhere was locked out too"


def test_every_admin_route_needs_the_admin(client, account):
    headers, _name = account
    tried = 0
    for path, ops in main.app.openapi()["paths"].items():
        if not path.startswith("/api/admin"):
            continue
        for method in ops:
            url = re.sub(r"\{\w+\}", "x", path)
            for h in ({}, headers):
                assert client.request(method.upper(), url, headers=h).status_code == 401, url
                tried += 1
    assert tried >= 20


# ── one client cannot take every place ────────────────────

def _hold(gate, client, n):
    """`n` jobs of `client` that run or wait until the returned call."""
    release, threads = threading.Event(), []

    def work():
        with gate.job("report", client):
            release.wait(10)
    for _ in range(n):
        t = threading.Thread(target=work, daemon=True)
        t.start()
        threads.append(t)

    def finish():
        release.set()
        for t in threads:
            t.join(timeout=10)
    return finish


def _until(check, seconds=5.0):
    end = time.time() + seconds
    while not check() and time.time() < end:
        time.sleep(0.005)
    assert check()


def test_one_client_does_not_hold_up_the_others():
    gate = limits.JobGate(slots=2, wait_sec=5, per_client=3)
    finish = _hold(gate, "acme", 3)
    _until(lambda: gate.stats() == {"slots": 2, "running": 2, "waiting": 1})
    with pytest.raises(HTTPException) as e:
        with gate.job("report", "acme"):
            pass
    assert e.value.status_code == 429 and "already have 3 analyses" in e.value.detail
    other = _hold(gate, "globex", 1)
    _until(lambda: gate.stats()["waiting"] == 2)
    finish(), other()
    assert gate.stats() == {"slots": 2, "running": 0, "waiting": 0}
    with gate.job("report", "acme"):
        pass                                     # and may start again


def test_a_full_queue_answers_at_once():
    gate = limits.JobGate(slots=1, wait_sec=30, queue=2)
    finish = _hold(gate, "", 3)
    _until(lambda: gate.stats()["waiting"] == 2)
    started = time.time()
    with pytest.raises(HTTPException) as e:
        with gate.job("report"):
            pass
    assert e.value.status_code == 503 and "busy" in e.value.detail
    assert time.time() - started < 1
    finish()


def test_a_waiting_upload_is_not_held_in_memory(client, account, monkeypatch):
    """Quota, then a place, then the file is read: every waiting upload was
    in memory before, and the limit on heavy jobs limited nothing."""
    from app.api import datasets
    from app.services import uploads
    headers, name = account
    order = []
    monkeypatch.setattr(datasets, "check_storage", lambda *a, **k: order.append("quota"))
    read = uploads.Received.read
    monkeypatch.setattr(uploads.Received, "read",
                        lambda self: order.append("read") or read(self))
    gate = limits.JobGate(slots=1, wait_sec=0.1)
    monkeypatch.setattr(limits, "job_gate", gate)
    upload = {"file": ("d.csv", _csv(), "text/csv")}
    finish = _hold(gate, "", 1)
    _until(lambda: gate.stats()["running"] == 1)
    r = client.post("/api/datasets/upload", headers=headers, files=upload)
    assert r.status_code == 503 and order == ["quota"]
    finish()
    r = client.post("/api/datasets/upload", headers=headers, files=upload)
    assert r.status_code == 200 and order == ["quota", "quota", "read"]


def test_results_are_not_kept_on_a_nearly_full_disk(client, monkeypatch, caplog):
    """The last of the disk is for accounts and payments."""
    from app.services.dataset_store import store
    ds = client.post("/api/datasets/upload", files={"file": ("d.csv", _csv(), "text/csv")}
                     ).json()["meta"]["dataset_id"]
    used = store.bytes_stored("local")
    monkeypatch.setattr(config, "min_free_disk_mb", 10 ** 12)
    assert client.get(f"/api/datasets/{ds}/profile").status_code == 200
    assert store.bytes_stored("local") == used and "is not kept" in caplog.text
    monkeypatch.setattr(config, "min_free_disk_mb", 0)
    assert client.get(f"/api/analytics/{ds}/stats").status_code == 200
    assert store.bytes_stored("local") > used
    client.delete(f"/api/datasets/{ds}")


@pytest.mark.parametrize("path", ["/api/datasets/x/preview?rows=-1", "/api/datasets/x/preview?rows=0",
                                  "/api/analytics/x/benchmarks?max_metrics=-1",
                                  "/api/analytics/x/benchmarks?max_metrics=9999"])
def test_a_count_out_of_range_is_refused(client, path):
    """`rows=-1` answered with all rows but the last, of any table."""
    assert client.get(path).status_code == 422


# ── accounts ──────────────────────────────────────────────

def test_a_new_account_does_not_get_what_an_old_one_left(client, account):
    """A refund for a report that failed after its account was deleted made
    a new credit record, which the next owner of the name was given."""
    from app.services.accounts import close_account, open_account
    _headers, name = account
    credit_store.grant(name, 100, "purchase")
    close_account(name)
    credit_store.refund(name, {"free": 0, "paid": 7, "day": "2026-01-01"}, "report")
    open_account(name, PASSWORD)
    assert credit_store.balance(name)["paid"] == 0


def test_a_closed_accounts_files_are_gone(client, account):
    from app.rag.vector_store import rag_store
    from app.services.accounts import close_account
    from app.services.dataset_store import store
    headers, name = account
    client.post("/api/datasets/upload", headers=headers,
                files={"file": ("d.csv", _csv(), "text/csv")})
    client.post("/api/rag/kb", headers=headers, json={"name": "docs"})
    assert len(store.list_meta(name)) == len(rag_store.list(name)) == 1
    out = close_account(name.upper())
    assert out["deleted_user"] == name
    assert len(out["datasets_removed"]) == len(out["knowledge_bases_removed"]) == 1
    assert store.list_meta(name) == [] and rag_store.list(name) == []
    assert client.get("/api/datasets", headers=headers).status_code == 401
    with pytest.raises(ValueError, match="No such user"):
        close_account(name)


def test_the_shared_database_holds_any_text(new_database):
    """Postgres refuses NUL, and no driver can send half an emoji: a file
    name or an error message holding one was a 500 there, and only there."""
    from app.services import db
    from app.services.credits import SqlCreditStore
    from app.services.user_store import SqlUserStore
    eng = db.make_engine(new_database())
    db.create_schema(eng)
    odd = "a\x00b\ud83dc"
    ledger = SqlCreditStore(eng)
    ledger.grant("acme", 5, odd, ref=odd)
    assert ledger.history("acme")[0]["note"] == "a\ufffdb\ufffdc"
    assert ledger.grant("acme", 5, odd, ref=odd) is False, "the same payment was credited twice"
    store = SqlUserStore(eng)
    assert store.get(odd) is None and not store.exists(odd) and store.verify(odd, "x") is None
    assert store.find_by_email(odd + "@x.co") is None
    eng.dispose()


def test_what_the_guard_says_is_json(client):
    """Every refusal has the form the page knows how to show."""
    for r in (client.post("/api/auth/login", content=b"x" * 3 * 2 ** 20),
              client.post("/api/auth/login", content=b'{"username": "\\ud83d"}'),
              client.get("/api/datasets/a%00")):
        assert isinstance(json.loads(r.content)["detail"], str)
        assert r.headers["X-Request-ID"]
