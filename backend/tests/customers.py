"""
tests/customers.py — a deployment with customers on it, for tests.

Not a conftest: importing this imports the app, and a test that is about
how the app starts has to be able to get in first. A test file imports
the fixtures it uses by name.
"""
from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from app.config import config
from app.rag.vector_store import rag_store
from app.services import (artifacts, jobs, plans, quota, report_jobs,
                          schedules, usage)
from app.services.blobstore import LocalBlobStore
from app.services.dataset_store import store as datasets
from app.services.user_store import UserStore

PASSWORD = "a-good-password-1"
CSV = b"region,amount\nNorth,10\nSouth,20\nEast,30\nWest,40\n" * 10
TABLE = ('{"found": true, "columns": ["region", "amount"], '
         '"rows": [["North", 10], ["South", 20], ["East", 30]]}')

assert report_jobs, "importing it is what registers the kinds of job"


class Customer:
    """One account, and what it may still do."""

    def __init__(self, http, users, name):
        self.http, self.users, self.name = http, users, name
        token = http.post("/api/auth/login", json={
            "username": name, "password": PASSWORD}).json()["token"]
        self.headers = {"Authorization": "Bearer " + token}

    def on(self, plan, **limits):
        self.users.grant_plan(self.name, plan)
        return self

    def call(self, method, path, **kw):
        return self.http.request(method, path, headers=self.headers, **kw)

    def get(self, path):
        return self.call("GET", path)

    def post(self, path, body=None, **kw):
        return self.call("POST", path, json=body, **kw)

    def delete(self, path):
        return self.call("DELETE", path)

    def send(self, path, name, data):
        return self.call("POST", path, files={"file": (name, data)})

    def dataset(self, name="d.csv"):
        r = self.send("/api/datasets/upload", name, CSV)
        assert r.status_code == 200, r.text
        return r.json()["meta"]["dataset_id"]

    def used(self, event):
        return quota.usage_store.used(self.name, event)

    def report(self):
        """One already made, without the seconds it takes to make it."""
        return artifacts.store.put(self.name, "ds1", "report", "pdf",
                                   b"%PDF-1.4 x", "r.pdf",
                                   "Numbers").artifact_id


@pytest.fixture()
def service(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "app_admin_key", "operator-key",
                        raising=False)
    monkeypatch.setattr(config, "signup_enabled", True, raising=False)

    import app.api.accounts as accounts_api
    import app.api.customers as customers_api
    import app.api.billing as billing_api
    import app.main as main
    import app.services.auth as auth
    import app.services.user_store as us
    users = UserStore(str(tmp_path / "users.json"))
    for module in (us, accounts_api, customers_api, billing_api, auth,
                   main):
        monkeypatch.setattr(module, "user_store", users, raising=False)

    monkeypatch.setattr(quota, "usage_store",
                        usage.UsageStore(str(tmp_path / "usage.json")))
    monkeypatch.setattr(artifacts.store, "blobs",
                        LocalBlobStore(str(tmp_path / "artifacts")))
    monkeypatch.setattr(artifacts.store, "_known", {})
    monkeypatch.setattr(datasets, "base_dir", str(tmp_path / "datasets"))
    monkeypatch.setattr(rag_store, "base_dir", str(tmp_path / "rag"))
    monkeypatch.setattr(jobs.store, "base_dir", str(tmp_path / "jobs"))
    monkeypatch.setattr(schedules.store, "base_dir",
                        str(tmp_path / "schedules"))
    monkeypatch.setattr(jobs, "_HANDLERS", dict(jobs._HANDLERS))
    for name in ("SMTP_HOST", "SMTP_PORT", "SMTP_USER", "SMTP_FROM",
                 "SMTP_STARTTLS", "PUBLIC_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    http = TestClient(main.app, raise_server_exceptions=False)

    def customer(name="amy", plan="free"):
        users.create(name, PASSWORD, email=name + "@example.com",
                     plan="free")
        return Customer(http, users, name).on(plan)

    yield customer
    # Whatever was started has to be over before the stores go back.
    until(lambda: not quota.usage_store._held)


@pytest.fixture()
def plan_of(monkeypatch):
    """A plan of our own making, so that a test can say "two" and not
    depend on what is on sale this month."""
    def make(**limits):
        base = {"branding": False, **{name: None for name in plans.CEILINGS}}
        monkeypatch.setitem(plans.PLANS, "solo", plans.Plan(
            key="solo", label="Solo", price_inr_month=1,
            **{**base, **limits}))
    return make


def until(ready, seconds=20):
    deadline = time.time() + seconds
    while time.time() < deadline:
        if ready():
            return True
        time.sleep(0.02)
    return False


def refused(response, limit):
    assert response.status_code == 402, response.text
    detail = response.json()["detail"]
    assert detail["limit"] == limit, detail
    assert detail["upgrade"]
    return detail


@pytest.fixture()
def model(monkeypatch):
    """A model that can see, answering whatever the test last said."""
    from app.ai import multimodal, routing

    class Model:
        answer, asked = TABLE, 0

        def look(self, *a, **k):
            self.asked += 1
            if isinstance(self.answer, Exception):
                raise self.answer
            return self.answer

        # The chat client's name for it.
        def chat(self, messages, system):
            return self.look()

        def chat_task(self, **k):
            try:
                return self.look()
            except Exception:
                return None

    it = Model()
    monkeypatch.setattr(multimodal, "describe_image", it.look)
    monkeypatch.setattr(multimodal, "understand_video", it.look)
    # It reads. Building the search index is somebody else's job.
    monkeypatch.setattr(routing, "resolve_models", lambda task: (
        [] if "embed" in task else ["one"]))
    monkeypatch.setattr("app.api.chat.get_client", lambda *a: it)
    monkeypatch.setattr("app.ai.llm_client.get_client", lambda *a: it)
    return it


@pytest.fixture()
def kb(service, plan_of):
    def make(**limits):
        plan_of(**limits)
        amy = service(plan="solo")
        r = amy.post("/api/rag/kb", {"name": "Contracts"})
        assert r.status_code == 200, r.text
        return amy, "/api/rag/kb/" + r.json()["kb_id"]
    return make


@pytest.fixture()
def quick():
    """A kind of report that takes no time, and fails when told to."""
    class Quick:
        fails, made = None, 0

        def __call__(self, job):
            if self.fails:
                raise self.fails
            self.made += 1
            return b"%PDF-1.4 q", "q.pdf", "pdf", "Quick numbers"

    it = Quick()
    return it


@pytest.fixture()
def quickly(service, quick):
    jobs.register("quick", quick)
    return service


def finished(owner, n=1):
    assert until(lambda: len([j for j in jobs.store.list(owner)
                               if j.terminal]) >= n), "never finished"
    assert until(lambda: not quota.usage_store.held(owner, "reports"))


def scheduled(who, ds, **about):
    """One that owes its next report: the week it was set up in is over."""
    r = who.post("/api/schedules", {
        "dataset_id": ds, "kind": "quick", "cadence": "weekly", "hour": 0,
        **about})
    if r.status_code == 200:
        schedules.store.edit(who.name, r.json()["schedule_id"],
                             last_period="")
    return r


def listed(who):
    return who.get("/api/schedules").json()["schedules"]


class Post:
    """A mail server that remembers."""

    def __init__(self):
        self.sent, self.refuses, self.opened = [], {}, []

    def door(self, kind):
        post = self

        class Door:
            def __init__(self, host, port, timeout):
                post.opened.append((kind, port))

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def starttls(self):
                post.opened.append("starttls")

            def login(self, user, password):
                pass

            def send_message(self, msg):
                post.sent.append(msg)
                return post.refuses
        return Door


@pytest.fixture()
def post(quickly, monkeypatch):
    import smtplib
    it = Post()
    monkeypatch.setattr(smtplib, "SMTP", it.door("plain"))
    monkeypatch.setattr(smtplib, "SMTP_SSL", it.door("encrypted"))
    monkeypatch.setenv("SMTP_HOST", "mail.example.com")
    monkeypatch.setenv("SMTP_USER", "reports@example.com")
    monkeypatch.setenv("PUBLIC_BASE_URL", "https://app.example.com")
    return it


def run_schedules(who):
    before = len(jobs.store.list(who.name))
    assert schedules.run_due() == 1
    finished(who.name, before + 1)
    return listed(who)[0]["last_status"]
