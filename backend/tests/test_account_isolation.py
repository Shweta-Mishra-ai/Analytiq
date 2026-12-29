"""
What one customer can reach of another's: nothing, at any point.

test_multi_tenant.py covers two ordinary accounts side by side. These
are the ways in that it did not think of, each reproduced against the
running app before it was closed:

  * signing up as "amy." listed and downloaded every report belonging
    to "amy", and showed whom she sends them to
  * a deployment that opened signup handed its operator's own uploads to
    whoever registered the name "local"
  * a share link that had been withdrawn opened again as soon as the
    report was shared with somebody else
  * closing an account left its reports, schedules and links behind, for
    the next person to take the name — and the old owner's browser could
    still open the new account
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import threading
import time
import uuid

import pytest
from fastapi.testclient import TestClient

from app.config import config
from app.services import (artifacts, jobs, schedules, sharing, tokens,
                          usage)
from app.rag.vector_store import rag_store
from app.services.blobstore import LocalBlobStore
from app.services.dataset_store import store as datasets
from app.services.load_control import limiter
from app.services.user_store import UserStore

ADMIN = {"Authorization": "Bearer operator-key"}
PASSWORD = "a-good-password-1"
CSV = b"region,amount\nNorth,10\nSouth,20\nEast,30\nWest,40\n" * 10


@pytest.fixture()
def app_client(monkeypatch, tmp_path):
    """A deployment that has invited strangers, with stores of its own."""
    monkeypatch.setattr(config, "app_admin_key", "operator-key",
                        raising=False)
    monkeypatch.setattr(config, "signup_enabled", True, raising=False)
    monkeypatch.setattr(config, "signup_plan", "free", raising=False)

    import app.api.accounts as accounts_api
    import app.api.customers as customers_api
    import app.api.billing as billing_api
    import app.main as main
    import app.services.auth as auth
    import app.services.user_store as us
    store = UserStore(str(tmp_path / "users.json"))
    for module in (us, accounts_api, customers_api, billing_api, auth,
                   main):
        monkeypatch.setattr(module, "user_store", store, raising=False)

    monkeypatch.setattr(artifacts.store, "blobs",
                        LocalBlobStore(str(tmp_path / "artifacts")))
    monkeypatch.setattr(datasets, "base_dir", str(tmp_path / "datasets"))
    monkeypatch.setattr(rag_store, "base_dir", str(tmp_path / "rag"))
    monkeypatch.setattr(jobs.store, "base_dir", str(tmp_path / "jobs"))
    monkeypatch.setattr(schedules.store, "base_dir",
                        str(tmp_path / "schedules"))
    limiter.reset()
    client = TestClient(main.app, raise_server_exceptions=False)
    client.users = store
    yield client
    limiter.reset()


def _login(client, name):
    r = client.post("/api/auth/login",
                    json={"username": name, "password": PASSWORD})
    assert r.status_code == 200, r.text
    return {"Authorization": "Bearer " + r.json()["token"]}


def _account(client, name, plan=""):
    """An account made by an operator, who may use any name at all."""
    r = client.post("/api/admin/users", headers=ADMIN,
                    json={"username": name, "password": PASSWORD,
                          "give_back_data": True})
    assert r.status_code == 200, r.text
    if plan:
        client.users.grant_plan(name, plan)
    return _login(client, name)


def _report(owner, title="Amy's numbers"):
    return artifacts.store.put(owner, "ds1", "report", "pdf", b"%PDF-1.4 x",
                               "r.pdf", title)


# ══════════════════════════════════════════════════════════
#  Two names, one folder
# ══════════════════════════════════════════════════════════

def test_a_neighbouring_name_opens_nothing(app_client):
    """The report folder drops a trailing dot, so these two accounts are
    filed in the same place. Being in the right place is not proof of
    ownership."""
    amy, neighbour = (_account(app_client, "amy", "solo"),
                      _account(app_client, "amy."))
    art = _report("amy")
    schedule = schedules.create("amy", "ds1", recipients=["cfo@client.com"])
    job = jobs.Job(job_id="j1", owner="amy", kind="report", dataset_id="ds1",
                   status=jobs.DONE, boot_id=jobs.BOOT_ID)
    jobs.store.save(job)

    get = lambda path: app_client.get(path, headers=neighbour)   # noqa: E731
    delete = lambda path: app_client.delete(path, headers=neighbour)  # noqa: E731,E501
    assert get("/api/artifacts").json()["artifacts"] == []
    assert get("/api/schedules").json()["schedules"] == []
    assert get("/api/jobs").json()["jobs"] == []
    assert get(f"/api/artifacts/{art.artifact_id}").status_code == 404
    assert get(f"/api/artifacts/{art.artifact_id}/download"
               ).status_code == 404
    assert get("/api/jobs/j1").status_code == 404
    assert delete(f"/api/artifacts/{art.artifact_id}").status_code == 404
    assert delete(f"/api/schedules/{schedule.schedule_id}"
                  ).status_code == 404
    assert app_client.post(f"/api/artifacts/{art.artifact_id}/share",
                           json={}, headers=neighbour).status_code == 404

    # And Amy still has all of it.
    assert len(app_client.get("/api/artifacts", headers=amy)
               .json()["artifacts"]) == 1
    assert len(app_client.get("/api/schedules", headers=amy)
               .json()["schedules"]) == 1


def test_closing_a_neighbours_account_leaves_yours_alone(app_client):
    amy = _account(app_client, "amy", "solo")
    _account(app_client, "amy.")
    art = _report("amy")
    schedules.create("amy", "ds1")

    assert app_client.delete("/api/admin/users/amy.",
                             headers=ADMIN).status_code == 200

    assert app_client.get(f"/api/artifacts/{art.artifact_id}",
                          headers=amy).status_code == 200
    assert len(schedules.store.list("amy")) == 1


def test_a_schedule_runs_whatever_its_owner_is_called(app_client,
                                                      monkeypatch):
    """An operator may name an account after its email address, which is
    not what its folder is called. Reading the owner off the folder would
    find no schedules at all for it."""
    started = []
    monkeypatch.setattr(jobs, "submit",
                        lambda owner, *a, **k: started.append(owner) or
                        jobs.Job("j", owner, "health-report", "ds1"))
    _account(app_client, "amy@example.com", "solo")
    s = schedules.create("amy@example.com", "ds1", hour=0)
    schedules.store.edit(s.owner, s.schedule_id, last_period="")

    schedules.run_due()

    assert started == ["amy@example.com"]


# ══════════════════════════════════════════════════════════
#  Names nobody may take
# ══════════════════════════════════════════════════════════

@pytest.mark.parametrize("name", ["local", "admin", "support", "Local"])
def test_a_stranger_cannot_sign_up_as_us(app_client, name):
    """"local" is where single-user mode files its uploads, so whoever
    registered it was given the operator's own data."""
    r = app_client.post("/api/auth/signup", json={
        "username": name, "email": "m@x.com", "password": PASSWORD})
    assert r.status_code == 409


@pytest.mark.parametrize("name", ["amy.", "amy-", "amy_", ".amy", "am"])
def test_a_name_that_could_be_taken_for_another_is_refused(app_client, name):
    r = app_client.post("/api/auth/signup", json={
        "username": name, "email": "m@x.com", "password": PASSWORD})
    assert r.status_code == 422


@pytest.mark.parametrize("name", ["amy", "a.m-y_2", "a1b"])
def test_an_ordinary_name_is_accepted(app_client, name):
    r = app_client.post("/api/auth/signup", json={
        "username": name, "email": "m@x.com", "password": PASSWORD})
    assert r.status_code == 200, r.text


@pytest.mark.parametrize("name", ["a/b", "..", "a\\b", "x" * 65, "a\nb"])
def test_an_operator_cannot_make_an_account_that_cannot_hold_data(
        app_client, name):
    """These were accepted, and failed with a 500 on the client's first
    upload."""
    r = app_client.post("/api/admin/users", headers=ADMIN,
                        json={"username": name, "password": PASSWORD})
    assert r.status_code == 422


# ══════════════════════════════════════════════════════════
#  Taking a link back
# ══════════════════════════════════════════════════════════

@pytest.fixture()
def amy(app_client):
    return _account(app_client, "amy")


def _share(client, headers, artifact_id):
    return client.post(f"/api/artifacts/{artifact_id}/share", json={},
                       headers=headers).json()["token"]


def test_a_withdrawn_link_stays_withdrawn(app_client, amy):
    """Sent to the wrong person, withdrawn, sent to the right one — and
    the wrong person could open it again."""
    art = _report("amy").artifact_id
    wrong = _share(app_client, amy, art)
    app_client.delete(f"/api/artifacts/{art}/share", headers=amy)
    right = _share(app_client, amy, art)

    assert app_client.get(f"/api/shared/{wrong}").status_code == 410
    assert app_client.get(f"/api/shared/{right}").status_code == 200


def test_the_reports_page_says_who_can_open_it_now(app_client, amy):
    art = _report("amy").artifact_id

    def state():
        a = app_client.get(f"/api/artifacts/{art}", headers=amy).json()
        return a["shared"], a["shares_revoked"]

    assert state() == (False, False)
    _share(app_client, amy, art)
    assert state() == (True, False)
    app_client.delete(f"/api/artifacts/{art}/share", headers=amy)
    assert state() == (True, True)
    _share(app_client, amy, art)
    assert state() == (True, False)


def test_reading_a_report_cannot_undo_its_withdrawal(app_client, amy,
                                                     monkeypatch):
    """Opening a link writes the view count back. If the owner withdraws
    it in between, the write must not restore the record from before."""
    art = _report("amy").artifact_id
    token = _share(app_client, amy, art)

    write = artifacts.store.update
    withdrawal = threading.Thread(target=sharing.revoke, args=("amy", art))

    def write_while_the_owner_withdraws(record):
        if not withdrawal.ident:
            withdrawal.start()
            withdrawal.join(0.3)
        write(record)

    monkeypatch.setattr(artifacts.store, "update",
                        write_while_the_owner_withdraws)
    sharing.record_access("amy", art)
    withdrawal.join(5)

    assert sharing.is_revoked(token)
    assert artifacts.store.get("amy", art).meta["share_views"] == 1


# ══════════════════════════════════════════════════════════
#  Closing an account
# ══════════════════════════════════════════════════════════

def _everything_that_mentions(name, *roots):
    needle, found = name.encode(), []
    for root in roots:
        for folder, _dirs, files in os.walk(root):
            for file in files:
                path = os.path.join(folder, file)
                with open(path, "rb") as fh:
                    if name in path or needle in fh.read():
                        found.append(path)
    return found


def test_closing_an_account_leaves_nothing_of_it(app_client, tmp_path):
    """Looks for the name in every file the app has written, rather than
    asking each store it knows about — so a store added later that is
    not cleaned up fails this instead of going unnoticed."""
    name = "zz" + uuid.uuid4().hex[:12]
    headers = _account(app_client, name)
    up = app_client.post("/api/datasets/upload", headers=headers,
                         files={"file": ("s.csv", CSV, "text/csv")})
    dataset = up.json()["meta"]["dataset_id"]
    app_client.get(f"/api/datasets/{dataset}/profile", headers=headers)
    app_client.post("/api/rag/kb", headers=headers, json={"name": "Notes"})
    app_client.post("/api/schedules", headers=headers,
                    json={"dataset_id": dataset})
    link = _share(app_client, headers, _report(name).artifact_id)
    jobs.store.save(jobs.Job("j1", name, "report", dataset, jobs.DONE))
    usage.usage_store.record(name, "reports")

    roots = (str(tmp_path), config.data_dir)
    assert _everything_that_mentions(name, *roots), "the check sees nothing"

    r = app_client.delete("/api/admin/users/" + name, headers=ADMIN)

    assert r.status_code == 200, r.text
    assert r.json()["reports_removed"] == 1
    assert _everything_that_mentions(name, *roots) == []
    assert app_client.get(f"/api/shared/{link}").status_code == 404
    assert app_client.get("/api/account", headers=headers).status_code == 401


def test_a_name_with_data_still_on_file_is_not_given_away(app_client):
    """Accounts closed by an earlier version left their reports behind,
    and an account file can be lost with a disk while the data survives.
    Either way the name is free and the data is somebody else's."""
    _report("amy")
    signup = {"username": "amy", "email": "m@x.com", "password": PASSWORD}

    refused = app_client.post("/api/auth/signup", json=signup)
    assert refused.status_code == 409
    assert "data" not in refused.json()["detail"]

    # The operator can clear it out, though there is no account...
    assert app_client.delete("/api/admin/users/amy",
                             headers=ADMIN).status_code == 200
    assert app_client.delete("/api/admin/users/amy",
                             headers=ADMIN).status_code == 404
    # ...and then the name really is free.
    assert app_client.post("/api/auth/signup", json=signup).status_code == 200


def test_the_operator_can_give_an_account_back_to_its_owner(app_client):
    """The other half: the account file was lost and the customer is
    asking for their work."""
    _report("amy")
    amy = _account(app_client, "amy")
    assert len(app_client.get("/api/artifacts", headers=amy)
               .json()["artifacts"]) == 1


def test_sharing_an_old_report_does_not_bring_its_dataset_back(app_client):
    """The report outlives the dataset. Its audit entry was written to a
    folder of its own, which nothing listed and nothing removed."""
    name = "zz" + uuid.uuid4().hex[:12]
    headers = _account(app_client, name)
    app_client.post("/api/artifacts/{}/share".format(
        _report(name).artifact_id), json={}, headers=headers)
    assert not datasets.holds_anything_for(name)


def test_an_account_that_never_could_hold_data_can_still_be_closed(
        app_client):
    """Names like this were accepted before they were checked."""
    from app.services import user_store as us
    us.user_store.create("a/b", PASSWORD)
    from app.services.account_data import remove_account
    remove_account("a/b")
    assert not us.user_store.exists("a/b")


def test_a_report_finishing_after_the_account_closed_is_not_kept(
        app_client, monkeypatch):
    """The build was already running when the account went. Storing what
    it made would leave a client's report with no owner."""
    _account(app_client, "amy")

    def build(job):
        app_client.delete("/api/admin/users/amy", headers=ADMIN)
        return b"%PDF", "r.pdf", "pdf", "Amy's numbers"

    monkeypatch.setitem(jobs._HANDLERS, "test-kind", build)
    job = jobs.Job("j1", "amy", "test-kind", "ds1")
    jobs._run(job)

    assert job.status == jobs.FAILED
    assert artifacts.store._ids_for("amy") == []


def test_a_closed_accounts_knowledge_base_is_gone_from_memory(app_client):
    """The API answers from a copy it keeps in memory. Removing the file
    left that copy answering until the next restart."""
    amy = _account(app_client, "amy")
    kb = app_client.post("/api/rag/kb", headers=amy,
                         json={"name": "Contracts"}).json()["kb_id"]
    app_client.delete("/api/admin/users/amy", headers=ADMIN)
    assert rag_store.get("amy", kb) is None


def test_an_expired_knowledge_base_is_gone_from_memory(app_client):
    from app.services.cleanup import sweep_expired
    _account(app_client, "amy")
    app_client.users._users["amy"].plan_since -= 40 * 86400
    kb = rag_store.create("amy", "Contracts")
    kb.created_at = time.time() - 40 * 86400
    kb.save()
    assert sweep_expired(ttl_days=30).kbs_deleted == [kb.kb_id]
    assert rag_store.get("amy", kb.kb_id) is None


def test_an_old_login_does_not_open_a_new_account(app_client):
    """The same name, a different person."""
    before = _account(app_client, "amy")
    app_client.delete("/api/admin/users/amy", headers=ADMIN)
    after = _account(app_client, "amy")

    assert app_client.get("/api/account", headers=before).status_code == 401
    assert app_client.get("/api/account", headers=after).status_code == 200


def _token_from_before_tokens_were_dated(name, issued_at):
    body = tokens._b64url(json.dumps(
        {"u": name, "exp": issued_at + config.token_ttl_days * 86400},
        separators=(",", ":")).encode())
    sig = hmac.new(tokens._get_secret(), body.encode(), hashlib.sha256)
    return {"Authorization": "Bearer {}.{}".format(body, sig.hexdigest())}


def test_nobody_is_signed_out_by_the_upgrade(app_client):
    """Tokens in people's browsers do not say when they were issued. They
    keep working for the account they were given to, and no other."""
    _account(app_client, "amy")
    now = time.time()
    mine = _token_from_before_tokens_were_dated("amy", now)
    theirs = _token_from_before_tokens_were_dated("amy", now - 3600)

    assert app_client.get("/api/account", headers=mine).status_code == 200
    assert app_client.get("/api/account", headers=theirs).status_code == 401


@pytest.mark.parametrize("header", ["Bearer \xe9.\xe9", "Bearer a.\xe9",
                                    "Bearer .", "Bearer \xe9"])
def test_a_nonsense_token_is_refused_rather_than_breaking(app_client, header):
    sent = {"Authorization": header.encode("latin-1")}
    assert app_client.get("/api/account", headers=sent).status_code == 401
    assert app_client.get("/api/admin/users", headers=sent).status_code == 401


def test_old_job_records_are_dropped(app_client):
    """Every report leaves a record, and nothing removed one."""
    old = time.time() - (jobs.KEEP_RECORDS_DAYS + 1) * 86400
    for job_id, created, status in (("old", old, jobs.DONE),
                                    ("new", time.time(), jobs.DONE)):
        jobs.store.save(jobs.Job(job_id, "amy", "report", "ds1", status,
                                 created_at=created, boot_id=jobs.BOOT_ID))
    jobs.reap_all()

    assert [j.job_id for j in jobs.store.everyone()] == ["new"]
