"""
How long an account's data stays, and who says so.

Every dataset and every set of documents was deleted thirty days after it
arrived, whoever it belonged to. A customer in their second paid month
found the first month's work gone; nothing had said it would be, and the
account page said that it "stays where it is".
"""
from __future__ import annotations

import asyncio
import re
import time

import pytest
from customers import (  # noqa: F401  the fixtures by name
    CSV, plan_of, quick, quickly, scheduled, service)

from app.config import config
from app.rag.vector_store import rag_store
from app.services import cleanup, plans, retention, schedules
from app.services.cleanup import sweep_expired
from app.services.dataset_store import store as datasets
from app.services.user_store import GRACE_DAYS, PAST_DUE

DAY = 86400


@pytest.fixture(autouse=True)
def thirty_days(monkeypatch):
    monkeypatch.setattr(config, "data_ttl_days", 30, raising=False)


def _older(who, days):
    """The account has been as it is for at least so many days."""
    user = _record(who)
    user.plan_since = min(user.plan_since, time.time() - days * DAY)


def _aged(who, days, name="d.csv"):
    """A dataset that arrived so many days ago."""
    _older(who, days)
    ds = who.dataset(name)
    meta = datasets.get_meta(who.name, ds)
    meta.uploaded_at = time.time() - days * DAY
    return ds


def _record(who):
    return who.users._users[who.name]


def _has(who, ds):
    return ds in [d["dataset_id"]
                  for d in who.get("/api/datasets").json()["datasets"]]


def _goes(who, ds):
    """In how many days, as the page is told. None is never."""
    due = next(d["removed_at"]
               for d in who.get("/api/datasets").json()["datasets"]
               if d["dataset_id"] == ds)
    return round((due - time.time()) / DAY) if due else None


# ══════════════════════════════════════════════════════════
#  A plan somebody pays for
# ══════════════════════════════════════════════════════════

def test_what_a_paying_customer_uploaded_is_not_deleted(service):
    amy, bob = service(plan="solo"), service("bob")
    hers, his = _aged(amy, 400), _aged(bob, 31)
    recent = _aged(bob, 29)
    assert _goes(amy, hers) is None and _goes(bob, recent) == 1

    assert sweep_expired().datasets_deleted == [his]
    assert _has(amy, hers) and _has(bob, recent) and not _has(bob, his)


def test_the_first_day_without_a_plan_is_not_the_day_it_goes(service):
    amy = service(plan="solo")
    ds = _aged(amy, 400)
    amy.on("free")
    assert _goes(amy, ds) == 30
    assert sweep_expired().total_deleted == 0

    _record(amy).plan_since -= 31 * DAY
    assert sweep_expired().datasets_deleted == [ds]


def test_a_grant_that_ran_out_by_itself_starts_the_clock(service):
    """Nobody was there to write down that the plan had changed, and the
    thirty days were counted from years before."""
    amy = service()
    ds = _aged(amy, 400)
    amy.users.grant_plan(amy.name, "solo", until=time.time() + 5 * DAY,
                         note="paid by UPI")
    assert _goes(amy, ds) is None

    user = _record(amy)
    user.plan_since -= 100 * DAY
    user.granted_until = time.time() - 10 * DAY
    assert amy.get("/api/account").json()["plan"] == "free"
    assert _goes(amy, ds) == 20

    # Something else about the account changes in the meantime. The day
    # the grant ran out is still the day it ran out.
    amy.users.set_password(amy.name, "another-good-one-2")
    assert round((time.time() - _record(amy).plan_since) / DAY) == 10
    amy.users.grant_plan(amy.name, "")
    assert round((time.time() - _record(amy).plan_since) / DAY) == 10


def test_a_card_that_keeps_failing_starts_the_clock_when_the_plan_goes(
        service):
    amy = service()
    ds = _aged(amy, 400)
    failing = time.time() - (GRACE_DAYS + 4) * DAY
    user = _record(amy)
    user.plan_since = failing - 200 * DAY
    user.subscriptions = {"sub_1": {
        "plan": "solo", "state": PAST_DUE, "at": failing, "customer": "c",
        "test": False, "failing_since": failing, "ends_at": 0.0}}
    assert amy.get("/api/account").json()["plan"] == "free"
    assert _goes(amy, ds) == 30 - 4

    # And while the card is still being tried, nothing is on its way out.
    user.subscriptions["sub_1"]["failing_since"] = time.time() - DAY
    assert _goes(amy, ds) is None


def test_the_price_list_and_the_account_say_how_long(service, monkeypatch):
    by_plan = {p["key"]: p["data_days"] for p in plans.public_catalogue()}
    assert by_plan["free"] == 30
    assert by_plan["solo"] == by_plan["practice"] == 0
    amy = service()
    assert amy.get("/api/account").json()["data_days"] == 30
    assert amy.on("solo").get("/api/account").json()["data_days"] == 0

    # A server that deletes nothing says that too.
    monkeypatch.setattr(config, "data_ttl_days", 0)
    amy.on("free")
    assert amy.get("/api/account").json()["data_days"] == 0
    assert _goes(amy, _aged(amy, 900)) is None
    assert sweep_expired().total_deleted == 0


# ══════════════════════════════════════════════════════════
#  What a report is still being made from
# ══════════════════════════════════════════════════════════

def test_data_a_schedule_reads_stays(quickly, plan_of, monkeypatch):
    """A weekly report on a server that anybody can run lost its data in
    the fifth week, and failed every Monday after that."""
    monkeypatch.setitem(plans.PLANS, "free", plans.Plan(
        key="free", label="Free", price_inr_month=0, keeps_data=False,
        **{name: None for name in plans.CEILINGS}))
    amy = quickly()
    ds, other = _aged(amy, 31), _aged(amy, 31, "e.csv")
    s = scheduled(amy, ds).json()["schedule_id"]
    assert _goes(amy, ds) is None

    assert sweep_expired().datasets_deleted == [other]
    amy.delete("/api/schedules/" + s)
    assert sweep_expired().datasets_deleted == [ds]


def test_data_only_a_paused_schedule_reads_goes_with_it(quickly):
    amy = quickly(plan="solo")
    ds = _aged(amy, 400)
    scheduled(amy, ds)
    amy.on("free")                    # which has room for no schedule
    _record(amy).plan_since -= 31 * DAY
    assert sweep_expired().datasets_deleted == [ds]
    assert schedules.store.list(amy.name) == []


# ══════════════════════════════════════════════════════════
#  Sets of documents
# ══════════════════════════════════════════════════════════

def test_a_set_that_is_still_being_added_to_stays(service):
    """Its age was counted from the day it was made, so a file added to
    it yesterday went with it today."""
    amy, bob = service(), service("bob", plan="solo")
    made = {}
    _older(amy, 40), _older(bob, 400)
    for who, name, age, added in ((amy, "old", 40, 40), (amy, "used", 40, 1),
                                  (bob, "theirs", 400, 400)):
        kb = rag_store.create(who.name, name)
        kb.created_at = time.time() - age * DAY
        kb.files = [{"filename": "a.txt", "added_at": time.time()
                     - added * DAY}]
        kb.save()
        made[name] = kb.kb_id
    listed = {k["name"]: k["removed_at"] for k in
              amy.get("/api/rag/kb").json()["knowledge_bases"]}
    assert listed["old"] < time.time() < listed["used"]
    assert bob.get("/api/rag/kb").json()["knowledge_bases"][0][
        "removed_at"] == 0

    assert sweep_expired().kbs_deleted == [made["old"]]
    assert amy.get("/api/rag/kb/" + made["used"]).status_code == 200


# ══════════════════════════════════════════════════════════
#  When something is wrong
# ══════════════════════════════════════════════════════════

def test_data_whose_account_is_missing_is_left_alone(service, caplog):
    """An accounts file that was lost in a move would otherwise take
    every customer's data with it at the next sweep."""
    amy = service(plan="solo")
    ds = _aged(amy, 400)
    kb = rag_store.create(amy.name, "Contracts")
    kb.created_at = 0.0
    kb.save()
    lost = amy.users._users.pop(amy.name)
    assert sweep_expired().total_deleted == 0
    assert "amy" in caplog.text and "no account" in caplog.text

    amy.users._users[amy.name] = lost
    assert _has(amy, ds)


def test_one_account_in_trouble_does_not_keep_everybody_elses(
        service, monkeypatch):
    amy, bob = service(), service("bob")
    hers, his = _aged(amy, 31), _aged(bob, 31)
    real = retention.datasets_due

    def due(owner, *a):
        if owner == "amy":
            raise OSError("unreadable")
        return real(owner, *a)
    monkeypatch.setattr(retention, "datasets_due", due)
    result = sweep_expired()
    assert result.datasets_deleted == [his]
    assert result.errors == ["datasets of amy: unreadable"]
    assert datasets.get_meta("amy", hers) is not None


def test_a_server_without_plans_works_as_it_did(client, monkeypatch,
                                                tmp_path):
    """Everything goes after DATA_TTL_DAYS. It is one team's own."""
    monkeypatch.setattr(datasets, "base_dir", str(tmp_path / "datasets"))
    monkeypatch.setattr(schedules.store, "base_dir", str(tmp_path / "s"))
    ids = [client.post("/api/datasets/upload",
                       files={"file": ("d.csv", CSV)}).json()["meta"][
                           "dataset_id"] for _ in range(2)]
    owner = datasets.list_all_meta()[0].owner
    datasets.get_meta(owner, ids[0]).uploaded_at -= 31 * DAY
    assert ids[0] in sweep_expired().datasets_deleted
    left = client.get("/api/datasets").json()["datasets"]
    assert [d["dataset_id"] for d in left] == [ids[1]]
    assert round((left[0]["removed_at"] - time.time()) / DAY) == 30


def test_the_sweep_does_not_hold_up_everybody_elses_requests(monkeypatch):
    monkeypatch.setattr(cleanup, "sweep_expired", lambda: time.sleep(0.4))

    async def watch():
        task = asyncio.create_task(cleanup.cleanup_loop())
        longest = 0.0
        for _ in range(20):
            before = time.perf_counter()
            await asyncio.sleep(0.01)
            longest = max(longest, time.perf_counter() - before)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return longest
    assert asyncio.run(watch()) < 0.3


# ══════════════════════════════════════════════════════════
#  What the report's own record says
# ══════════════════════════════════════════════════════════

def _said(who, ds):
    record = who.get("/api/datasets/{}/governance".format(ds)).json()
    # A client of theirs reads this. What plan they are on is not in it.
    assert not re.search("(?i)plan|analytiq", record["retention_note"])
    assert "Reports made from it are deleted 30 days" \
        in record["retention_note"]
    return record["retention"], record["retention_note"]


def test_the_record_says_what_will_really_happen(quickly):
    """It said "deleted automatically 30 days after upload", of data that
    was not, and "everything derived from it", of reports that are kept
    on their own clock."""
    amy = quickly()
    ds = _aged(amy, 10)
    day = time.strftime("%d %B %Y", time.localtime(time.time() + 20 * DAY)
                        ).lstrip("0")
    short, note = _said(amy, ds)
    assert short == "Until " + day
    assert day in note and "30 days after it was uploaded" in note

    amy.on("solo")
    short, note = _said(amy, ds)
    assert short == "Until deleted" and "is kept until" in note

    # From here the thirty days are not counted from the upload.
    amy.on("free")
    short, note = _said(amy, ds)
    assert "after it was uploaded" not in note
    assert short.startswith("Until ") and short != "Until " + day


def test_the_same_is_printed_in_the_report(service, monkeypatch):
    import app.engines.governance as governance
    seen = {}

    def build(df, **k):
        seen.update(k)
        raise RuntimeError("that is enough")
    monkeypatch.setattr(governance, "build_governance", build)
    from app.api.reports import PdfRequest, build_analysis
    amy = service(plan="solo")
    built = build_analysis(amy.name, _aged(amy, 1), PdfRequest(
        include_stats=False, include_bi=False, max_charts=0))
    assert seen["retention"] == "Until deleted"
    assert built.meta["skipped"] == ["governance"]
