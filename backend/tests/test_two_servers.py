"""Two servers as they run in production: two processes with a disk each, one
database, and clients' files in S3 or in a folder both mount.

The other tests of shared mode call the stores directly. These go through
HTTP, and kill a server and cut the database and the bucket off meanwhile."""
import io
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import numpy as np
import pandas as pd
import pytest
from sqlalchemy.engine import make_url

from _databases import POSTGRES, empty_databases
from app.config import AppConfig
from test_mcp_server import _remote, _run

BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ADMIN = {"Authorization": "Bearer two-servers-admin-key"}
PASSWORD = "plenty-long-pw-9"


class Wire:
    """The way from the servers to something they share, which can be cut."""

    def __init__(self, port: int):
        self.to, self.ends = port, set()
        with socket.create_server(("127.0.0.1", 0)) as s:
            self.port = s.getsockname()[1]
        self.mend()

    def mend(self) -> None:
        self.listener = socket.create_server(("127.0.0.1", self.port), backlog=64)
        threading.Thread(target=self._accept, args=(self.listener,), daemon=True).start()

    def cut(self) -> None:
        self.listener.shutdown(socket.SHUT_RDWR)
        self.listener.close()
        for end in list(self.ends):
            self._close(end)

    def _close(self, end) -> None:
        self.ends.discard(end)
        try:
            end.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        end.close()

    def _accept(self, listener) -> None:
        while True:
            try:
                near = listener.accept()[0]
            except OSError:
                return
            far = socket.create_connection(("127.0.0.1", self.to))
            self.ends |= {near, far}
            for a, b in ((near, far), (far, near)):
                threading.Thread(target=self._pump, args=(a, b), daemon=True).start()

    def _pump(self, a, b) -> None:
        try:
            while data := a.recv(65536):
                b.sendall(data)
        except OSError:
            pass
        self._close(a)
        self._close(b)


class Server:
    """The app, started the way the Docker image starts it."""

    def __init__(self, name: str, folder, env: dict):
        self.name, self.folder, self.env = name, folder, env
        self.log = folder / f"{name}.log"

    def start(self):
        with socket.create_server(("127.0.0.1", 0)) as s:
            port = s.getsockname()[1]
        names = {f.alias for f in AppConfig.model_fields.values()}
        env = {k: v for k, v in os.environ.items() if k not in names}
        env.update(self.env, PYTHONPATH=BACKEND)
        with open(self.log, "ab") as log:
            self.process = subprocess.Popen(
                [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1",
                 "--port", str(port), "--no-proxy-headers"],
                cwd=self.folder, env=env, stdout=log, stderr=log)
        self.base = f"http://127.0.0.1:{port}"
        self.http = httpx.Client(base_url=self.base, timeout=90, trust_env=False)
        return self

    def ready(self):
        until = time.monotonic() + 90
        while time.monotonic() < until and self.process.poll() is None:
            try:
                if self.http.get("/api/health").status_code == 200:
                    return self
            except httpx.TransportError:
                time.sleep(0.1)
        raise AssertionError(f"{self.name} did not start:\n{self.said()[-3000:]}")

    def said(self) -> str:
        return self.log.read_text(errors="replace") if self.log.exists() else ""

    def kill(self) -> None:
        """As when the machine is lost: no goodbye."""
        self.process.kill()
        self.process.wait()

    def stop(self) -> float:
        """A normal stop. -> the seconds it took."""
        start = time.monotonic()
        self.process.send_signal(signal.SIGTERM)
        self.process.wait(timeout=60)
        return time.monotonic() - start

    def ask(self, method: str, path: str, who=None, ok=True, **kw):
        r = self.http.request(method, path, headers=who, **kw)
        assert not ok or r.status_code == 200, f"{self.name} {method} {path}: {r.status_code} {r.text[:500]}"
        return r.json() if ok else r


class Site:
    """Both servers and what they share."""

    def __init__(self, a, b, database, bucket, keys):
        self.a, self.b, self.database, self.bucket, self.keys = a, b, database, bucket, keys
        self.people = 0

    def account(self, server=None) -> tuple[dict, str]:
        """A new account, signed up from an address of its own."""
        self.people += 1
        name = f"person{self.people}"
        r = (server or self.a).ask("POST", "/api/auth/signup",
                                   {"X-Forwarded-For": f"203.0.113.{self.people}"},
                                   json={"accept_terms": True, "username": name, "password": PASSWORD})
        return {"Authorization": "Bearer " + r["token"]}, name


WAYS = [("sqlite", "folder"), ("postgresql" if POSTGRES else "sqlite", "s3")]


@pytest.fixture(scope="module", params=WAYS, ids="-".join)
def site(request, tmp_path_factory):
    kind, storage = request.param
    folder = tmp_path_factory.mktemp("site")
    env = {"APP_ADMIN_KEY": ADMIN["Authorization"][7:], "REQUIRE_AUTH": "1",
           "RATE_LIMIT_PER_MINUTE": "0", "BACKUP_EVERY_HOURS": "24",
           "CREDIT_COSTS": '{"health_report": 1}', "FREE_CREDITS_PER_NETWORK": "0"}
    database = bucket = moto = None
    with empty_databases(kind, folder) as make:
        url = make()
        if kind == "postgresql":
            there = make_url(url)
            database = Wire(there.port or 5432)
            url = there.set(host="127.0.0.1", port=database.port).render_as_string(False)
        env["DATABASE_URL"] = url
        if storage == "s3":
            import boto3
            from moto.server import ThreadedMotoServer
            moto = ThreadedMotoServer(ip_address="127.0.0.1", port=0)
            moto.start()
            port = moto.get_host_and_port()[1]
            bucket = Wire(port)
            aws = dict(region_name="us-east-1", aws_access_key_id="k", aws_secret_access_key="s")
            s3 = boto3.client("s3", endpoint_url=f"http://127.0.0.1:{port}", **aws)
            s3.create_bucket(Bucket="clients")
            env.update(S3_BUCKET="clients", S3_ENDPOINT_URL=f"http://127.0.0.1:{bucket.port}",
                       S3_REGION="us-east-1", S3_ACCESS_KEY_ID="k", S3_SECRET_ACCESS_KEY="s")

            def keys():
                return [o["Key"] for p in s3.get_paginator("list_objects_v2").paginate(Bucket="clients")
                        for o in p.get("Contents", [])]
        else:
            def keys():
                return [str(p.relative_to(folder / "mount")) for p in (folder / "mount").rglob("*")
                        if p.is_file()]
        disks = {n: folder / ("mount" if storage == "folder" else f"disk-{n}") for n in "ab"}
        # Both at once, on an empty database: who makes the tables?
        servers = [Server(n, folder, {**env, "DATA_DIR": str(disks[n])}).start() for n in "ab"]
        try:
            yield Site(*(s.ready() for s in servers), database, bucket, keys)
        finally:
            for s in servers:
                if s.process.poll() is None:
                    s.kill()
            if moto:
                moto.stop()


def _csv(n=400, seed=1) -> bytes:
    rng = np.random.default_rng(seed)
    days = pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 600, n), unit="D")
    df = pd.DataFrame({"order_id": np.arange(n) + 1000, "order_date": days.strftime("%Y-%m-%d"),
                       "region": rng.choice(["North", "South", "East"], n),
                       "sales": rng.gamma(2, 250, n).round(2)})
    return pd.concat([df, df.head(20)]).to_csv(index=False).encode()


def _upload(server, who, data=None, name="sales.csv") -> str:
    r = server.ask("POST", "/api/datasets/upload", who,
                   files={"file": (name, io.BytesIO(data or _csv()), "text/csv")})
    return r["meta"]["dataset_id"]


def _rows(server, who, ds: str) -> int:
    return server.ask("GET", f"/api/datasets/{ds}/preview?rows=1", who)["total_rows"]


def _both(site, *jobs):
    """Each job(server) at the same moment, the first on one server, the next
    on the other, and so on."""
    ready = threading.Barrier(len(jobs))

    def run(i, job):
        ready.wait()
        return job((site.a, site.b)[i % 2])
    with ThreadPoolExecutor(len(jobs)) as pool:
        return [f.result() for f in [pool.submit(run, i, j) for i, j in enumerate(jobs)]]


# ── everything is where the client left it ────────────────

def test_an_account_made_on_one_server_is_known_to_the_other(site):
    who, name = site.account()
    assert site.b.ask("GET", "/api/account", who)["username"] == name
    login = {"username": name, "password": PASSWORD}
    again = site.b.ask("POST", "/api/auth/login", json=login)
    assert site.a.ask("GET", "/api/datasets", {"Authorization": "Bearer " + again["token"]})
    # A changed password ends the sessions on both.
    site.b.ask("POST", "/api/auth/change-password", who,
               json={"current_password": PASSWORD, "new_password": "another-long-pw-1"})
    time.sleep(1.1)
    assert site.a.ask("GET", "/api/account", who, ok=False).status_code == 401
    assert site.a.ask("POST", "/api/auth/login", ok=False, json=login).status_code == 401


def test_a_file_uploaded_to_one_is_analysed_cleaned_and_deleted_on_the_other(site):
    who, name = site.account()
    ds = _upload(site.a, who)
    assert [d["dataset_id"] for d in site.b.ask("GET", "/api/datasets", who)["datasets"]] == [ds]
    assert site.b.ask("GET", f"/api/analytics/{ds}/eda", who)
    pdf = site.b.ask("POST", f"/api/reports/{ds}/pdf", who, ok=False, json={})
    assert pdf.status_code == 200 and pdf.content[:4] == b"%PDF"
    assert _rows(site.a, who, ds) == 420     # now in a's memory
    site.b.ask("POST", f"/api/datasets/{ds}/clean", who)
    assert _rows(site.a, who, ds) == 400, "an old copy was served"
    assert any(name in k for k in site.keys())
    site.a.ask("DELETE", f"/api/datasets/{ds}", who)
    assert site.b.ask("GET", f"/api/datasets/{ds}", who, ok=False).status_code == 404
    assert not [k for k in site.keys() if name in k]


def test_a_knowledge_base_filled_from_both_servers_at_once(site):
    who, _ = site.account()
    kb = site.a.ask("POST", "/api/rag/kb", who, json={"name": "Policies"})["kb_id"]

    def add(i):
        text = f"Policy {i}: claims over {i}00 rupees need approval by manager number {i}."
        return lambda s: s.ask("POST", f"/api/rag/kb/{kb}/files", who,
                               files={"file": (f"p{i}.txt", text.encode(), "text/plain")})
    _both(site, *(add(i) for i in range(1, 7)))
    for server in (site.a, site.b):
        assert len(server.ask("GET", f"/api/rag/kb/{kb}", who)["files"]) == 6
        answer = server.ask("POST", f"/api/rag/kb/{kb}/query", who,
                            json={"question": "Who approves claims over 400 rupees?"})
        assert "manager number 4" in str(answer)


def test_the_claude_connector_works_on_either(site):
    who, _ = site.account()
    ds = _upload(site.a, who)
    key = site.a.ask("POST", "/api/account/connector-key", who)["key"]
    for server in (site.a, site.b):
        assert ds in _run(_remote(server.base, key, "list_datasets", {}))
        assert "Not signed in" in _run(_remote(server.base, "aqk-forged-key", "list_datasets", {}))
    site.b.ask("DELETE", "/api/account/connector-key", who)
    assert "Not signed in" in _run(_remote(site.a.base, key, "list_datasets", {}))


# ── limits hold over both together ────────────────────────

def test_free_credits_cannot_be_spent_twice_by_using_both(site):
    who, _ = site.account()
    ds = _upload(site.a, who)
    codes = _both(site, *[lambda s: s.ask("POST", f"/api/reports/{ds}/health-pdf", who, ok=False,
                                          json={}).status_code] * 8)
    assert sorted(codes) == [200] * 5 + [402] * 3
    for server in (site.a, site.b):
        shown = server.ask("GET", "/api/billing", who)
        assert shown["balance"]["total"] == 0
        assert sum(e["change"] for e in shown["history"]) == -5


def test_new_accounts_from_one_address_are_limited_over_both_together(site):
    here = {"X-Forwarded-For": "198.51.100.7"}
    codes = [s.ask("POST", "/api/auth/signup", here, ok=False,
                   json={"accept_terms": True, "username": f"many{i}", "password": PASSWORD}).status_code
             for i, s in enumerate([site.a, site.b] * 4)]
    assert codes == [200] * 5 + [429] * 3


def test_guessing_a_password_is_stopped_over_both_together(site):
    _, name = site.account()
    codes = [s.ask("POST", "/api/auth/login", ok=False,
                   json={"username": name, "password": f"wrong-{i}"}).status_code
             for i, s in enumerate([site.a, site.b] * 6)]
    assert codes == [401] * 10 + [429] * 2


def test_the_administrator_sees_and_manages_all_from_either(site):
    who, name = site.account()
    _upload(site.a, who)
    users = {u["username"]: u for u in site.b.ask("GET", "/api/admin/users", ADMIN)["users"]}
    assert name in users
    site.b.ask("POST", f"/api/admin/users/{name}/credits", ADMIN, json={"amount": 25, "note": "x"})
    assert site.a.ask("GET", "/api/billing", who)["balance"]["paid"] == 25
    site.b.ask("DELETE", f"/api/admin/users/{name}", ADMIN)
    assert site.a.ask("GET", "/api/account", who, ok=False).status_code == 401
    assert not [k for k in site.keys() if name in k], "a deleted client's files were kept"
    status = site.a.ask("GET", "/api/admin/status", ADMIN)
    assert status["problems"] == [] and status["server"] != \
        site.b.ask("GET", "/api/admin/status", ADMIN)["server"]


def test_the_scheduled_backup_is_taken_once_not_by_each(site):
    until = time.monotonic() + 30
    while not (saved := site.a.ask("GET", "/api/admin/status", ADMIN)["backups"]) \
            and time.monotonic() < until:
        time.sleep(0.5)
    assert len(saved) == 1
    assert site.b.ask("GET", "/api/admin/status", ADMIN)["backups"] == saved
    got = site.b.http.get(f"/api/admin/backups/{saved[0]['name']}", headers=ADMIN)
    assert got.status_code == 200 and got.content[:2] == b"\x1f\x8b"


def test_odd_characters_are_an_answer_and_not_a_server_error(site):
    who, _ = site.account()
    ds = _upload(site.b, who)
    nul, half = "a\\u0000b", "a\\ud83d"
    asked = [(path, '{"%s": "%s", "password": "%s", "accept_terms": true}' % (field, bad, bad))
             for bad in (nul, half)
             for path, field in (("/api/auth/login", "username"), ("/api/auth/signup", "username"),
                                 ("/api/rag/kb", "name"), (f"/api/chat/{ds}", "message"),
                                 ("/api/billing/upi", "utr"))]
    for path, body in asked:
        r = site.a.http.post(path, content=body, headers={**who, "Content-Type": "application/json"})
        assert r.status_code < 500 or r.status_code == 503 and "chat" in path, (path, body, r.text)


# ── a server is lost ──────────────────────────────────────

def test_a_server_that_dies_takes_nothing_with_it(site):
    who, _ = site.account()
    before = _upload(site.a, who)
    kb = site.a.ask("POST", "/api/rag/kb", who, json={"name": "Notes"})["kb_id"]
    big = _csv(150_000)

    def cut_off():
        try:
            _upload(site.a, who, big, "cut.csv")
        except httpx.TransportError:
            return "cut off"
    with ThreadPoolExecutor(1) as pool:
        upload = pool.submit(cut_off)
        time.sleep(0.25)
        site.a.kill()
        assert upload.result() == "cut off"
    # The other one goes on, and lists nothing that cannot be opened.
    meanwhile = _upload(site.b, who, _csv(seed=2), "meanwhile.csv")
    listed = [d["dataset_id"] for d in site.b.ask("GET", "/api/datasets", who)["datasets"]]
    assert {before, meanwhile} <= set(listed) and len(listed) <= 3
    for ds in listed:
        assert site.b.ask("GET", f"/api/datasets/{ds}/preview", who)
    # A new one takes its place, with a disk of its own that is empty.
    if site.bucket:
        site.a.env["DATA_DIR"] += "-new"
    site.a.start().ready()
    assert _rows(site.a, who, meanwhile) == 420
    assert site.a.ask("GET", f"/api/rag/kb/{kb}", who)["name"] == "Notes"
    assert site.a.ask("GET", "/api/admin/status", ADMIN)["problems"] == []


def test_a_normal_stop_finishes_the_work_in_hand(site):
    """What a new release does to each server in turn."""
    who, _ = site.account(site.b)
    ds = _upload(site.b, who)
    with ThreadPoolExecutor(1) as pool:
        report = pool.submit(site.b.ask, "POST", f"/api/reports/{ds}/pdf", who, False, json={})
        time.sleep(0.4)
        assert site.b.stop() < 45
        assert report.result().content[:4] == b"%PDF", "the client's report was cut off"
    assert "Traceback" not in site.b.said()
    site.b.start().ready()
    assert _rows(site.b, who, ds) == 420


# ── what they share is out of reach ───────────────────────

def _soon(check, seconds=20):
    until = time.monotonic() + seconds
    while not (done := check()) and time.monotonic() < until:
        time.sleep(0.25)
    return done


def test_without_the_database_both_say_so_and_recover_by_themselves(site):
    if site.database is None:
        pytest.skip("a SQLite file cannot be cut off")
    who, name = site.account()
    ds = _upload(site.a, who)
    site.database.cut()
    try:
        for server in (site.a, site.b):
            start = time.monotonic()
            health = server.ask("GET", "/api/health")       # 200: a restart would help nobody
            assert _soon(lambda s=server: s.ask("GET", "/api/health")["database"] == "unreachable")
            for path in ("/api/account", "/api/datasets", f"/api/analytics/{ds}/eda"):
                r = server.ask("GET", path, who, ok=False)
                assert r.status_code == 503 and "Retry-After" in r.headers, (path, r.text)
                assert "127.0.0.1" not in r.text and "server at" not in r.text, r.text
            assert health["auth_required"] is True, "without its database it opened to everyone"
            r = server.ask("POST", "/api/auth/login", ok=False,
                           json={"username": name, "password": PASSWORD})
            assert r.status_code == 503, "a right password was called wrong"
            assert time.monotonic() - start < 40
            # The operator's screen works, and names what is away: once, and
            # not as a fault of the file storage. A figure it cannot know is
            # not shown as 0.
            said = server.ask("GET", "/api/admin/status", ADMIN)
            assert [p.split(":")[0] for p in said["problems"]] == \
                ["The shared database (DATABASE_URL) cannot be reached"]
            assert said["clients"] is None
            wrong = {"Authorization": "Bearer not-the-admin-key"}
            codes = [server.ask("GET", "/api/admin/status", wrong, ok=False).status_code
                     for _ in range(33)]
            assert codes == [401] * 30 + [429] * 3, "guessing the key was not limited"
    finally:
        site.database.mend()
    for server in (site.a, site.b):
        assert _soon(lambda s=server: s.ask("GET", "/api/account", who, ok=False).status_code == 200)
        assert server.ask("GET", f"/api/analytics/{ds}/eda", who)


def test_without_the_bucket_files_wait_and_the_rest_works(site):
    if site.bucket is None:
        pytest.skip("this one keeps files in a folder")
    who, _ = site.account()
    ds = _upload(site.a, who)
    site.bucket.cut()
    try:
        assert _soon(lambda: site.b.ask("GET", "/api/health")["database"] == "ok")
        assert site.b.ask("GET", "/api/billing", who)["balance"]["free_left"] == 5
        r = site.b.ask("GET", f"/api/datasets/{ds}/preview", who, ok=False)
        assert r.status_code == 503 and "127.0.0.1" not in r.text, r.text
        r = site.b.ask("POST", "/api/datasets/upload", who, ok=False,
                       files={"file": ("x.csv", _csv(), "text/csv")})
        assert r.status_code == 503, r.text
        said = site.b.ask("GET", "/api/admin/status", ADMIN)
        assert [p.split(":")[0] for p in said["problems"]] == ["The file storage cannot be used"]
        assert said["backups"] is None and said["clients"] >= 1
        usage = site.b.ask("GET", "/api/account", who)["usage"]
        assert usage["datasets"] == 1, "the account page needs no file"
    finally:
        site.bucket.mend()
    assert _soon(lambda: site.b.ask("GET", f"/api/datasets/{ds}/preview", who,
                                    ok=False).status_code == 200)
    assert len(site.b.ask("GET", "/api/datasets", who)["datasets"]) == 1, "half an upload is listed"
