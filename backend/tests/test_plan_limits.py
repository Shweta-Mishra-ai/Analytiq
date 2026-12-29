"""
What a plan includes, held to — in both directions.

A limit that is advertised and not checked gives the paid plans away. A
limit that charges for work that failed, or stops something already paid
for, is the worse mistake: the customer notices that one. Each of these
was one or the other before:

  * scheduled reports, share links and photo, video and database imports
    were never counted against a plan at all
  * background and scheduled reports were not counted as reports
  * five reports started together on the last one of the month were all
    let through, because the count was read first and added to afterwards
  * a schedule promised for 07:00 ran at 07:00 on the server's clock
  * a scheduled report that failed left its schedule reading "queued"
"""
from __future__ import annotations

import io
import threading
import time
from datetime import datetime, timedelta, timezone

import pytest
from customers import (  # noqa: F401  the fixtures by name
    CSV, finished, kb, listed, model, plan_of, post, quick, quickly, refused,
    run_schedules, scheduled, service, TABLE)

from app.config import config
from app.services import (artifacts, jobs, plans, quota, schedules, sharing)
from app.services.dataset_store import store as datasets


# ══════════════════════════════════════════════════════════
#  The price list
# ══════════════════════════════════════════════════════════

def test_no_plan_advertises_what_the_server_would_refuse(monkeypatch):
    """Solo and Practice were both sold with more rows and megabytes than
    any file the server accepts."""
    monkeypatch.setattr(config, "max_rows", 60_000)
    monkeypatch.setattr(config, "max_file_mb", 50)
    for plan in plans.public_catalogue():
        assert plan["rows_per_dataset"] <= 60_000, plan["key"]
        assert plan["max_upload_mb"] <= 50, plan["key"]
    # And a server with room gives each plan what it was designed with.
    assert plans.get("free").rows_per_dataset == 25_000


def test_every_ceiling_is_on_the_price_list_and_on_the_account(service):
    """One that is only found by running into it is not a price, it is a
    trap."""
    for plan in plans.public_catalogue():
        for name in plans.CEILINGS:
            assert plan[name] is not None, (plan["key"], name)
    amy = service()
    allowance = amy.get("/api/account").json()
    for name in plans.CEILINGS:
        assert allowance["limits"][name] == plans.get("free").limit(name)
        assert name in allowance["remaining"]


# ══════════════════════════════════════════════════════════
#  Counting work by the month
# ══════════════════════════════════════════════════════════

def test_work_started_together_cannot_slip_past_the_last_one(service,
                                                             plan_of):
    plan_of(reports_per_month=3)
    amy = service(plan="solo")
    start, got = threading.Barrier(12), []

    def ask():
        start.wait()
        try:
            quota.hold(amy.name, "reports")
            got.append("yes")
        except quota.QuotaExceeded:
            got.append("no")

    threads = [threading.Thread(target=ask) for _ in range(12)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert got.count("yes") == 3

    for _ in range(3):
        quota.settle(amy.name, "reports", done=True)
    assert amy.used("reports") == 3


def test_what_was_not_made_leaves_its_place_free(service, plan_of):
    plan_of(reports_per_month=1)
    amy = service(plan="solo")
    for _ in range(3):
        with pytest.raises(ValueError):
            with quota.tab(amy.name, "reports", 1):
                raise ValueError("the report could not be built")
    assert amy.used("reports") == 0
    with quota.tab(amy.name, "reports", 1):
        pass
    with pytest.raises(quota.QuotaExceeded) as e:
        quota.hold(amy.name, "reports")
    assert "1 reports a month and you have used 1" in str(e.value)
    assert "next month" in str(e.value), "it does not say when it comes back"


# ══════════════════════════════════════════════════════════
#  Files
# ══════════════════════════════════════════════════════════

def test_a_file_too_large_for_the_plan_is_refused_by_size(service, plan_of):
    plan_of(max_upload_mb=1)
    amy = service(plan="solo")
    big = b"a,b\n" + b"1,2\n" * 300_000
    detail = refused(amy.send("/api/datasets/upload", "big.csv", big),
                      "max_upload_mb")
    assert "1.1 MB" in detail["error"] and "up to 1 MB" in detail["error"]
    assert amy.send("/api/datasets/extract-from-image", "p.png",
                    big).status_code == 402
    kb = amy.post("/api/rag/kb", {"name": "K"}).json()["kb_id"]
    assert amy.send(f"/api/rag/kb/{kb}/files", "n.txt",
                    big).status_code == 402


def test_the_page_that_takes_files_knows_what_it_can_take(
        service, plan_of, monkeypatch):
    """It said "up to 200 MB" to an account that may send ten."""
    plan_of(max_upload_mb=150, rows_per_dataset=5000)
    amy = service(plan="solo")
    monkeypatch.setattr(config, "max_media_mb", 100)
    takes = amy.get("/api/account").json()["accepts"]
    assert (takes["file_mb"], takes["media_mb"], takes["rows"]) \
        == (150, 100, 5000)
    # With no plan in the way, what is left is the server's own limit.
    monkeypatch.setattr(config, "signup_enabled", False)
    takes = amy.get("/api/account").json()["accepts"]
    assert (takes["file_mb"], takes["rows"]) \
        == (config.max_file_mb, config.max_rows)


def test_a_file_no_plan_could_take_is_not_answered_with_a_price(
        service, plan_of, monkeypatch):
    """Buying a larger plan does not make the server bigger."""
    plan_of(max_upload_mb=1)
    monkeypatch.setattr(config, "max_file_mb", 1)
    monkeypatch.setattr(config, "max_media_mb", 1)
    amy = service(plan="solo")
    big = b"a,b\n" + b"1,2\n" * 300_000
    assert amy.send("/api/datasets/upload", "b.csv", big).status_code == 413
    assert amy.send("/api/datasets/extract-from-image", "b.png",
                    big).status_code == 413


def test_two_files_sent_together_do_not_both_take_the_last_place(
        service, plan_of, monkeypatch):
    plan_of(datasets=1)
    amy = service(plan="solo")
    # Long enough for the second to ask while the first is being stored.
    real = datasets.create
    monkeypatch.setattr(datasets, "create", lambda *a, **k: (
        time.sleep(0.3), real(*a, **k))[1])
    codes = []
    threads = [threading.Thread(target=lambda i=i: codes.append(
        amy.send("/api/datasets/upload", f"{i}.csv", CSV).status_code))
        for i in range(2)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sorted(codes) == [200, 402]
    assert len(datasets.list_meta(amy.name)) == 1


def test_a_table_longer_than_the_plan_analyses_is_refused(service, plan_of,
                                                          model):
    plan_of(rows_per_dataset=2)
    amy = service(plan="solo")
    detail = refused(amy.send("/api/datasets/upload", "d.csv", CSV),
                      "rows_per_dataset")
    assert "has 49 rows" in detail["error"] and "up to 2 " in detail["error"]
    # Whichever way it arrived.
    refused(amy.send("/api/datasets/extract-from-image", "p.png", _png()),
             "rows_per_dataset")
    assert datasets.list_meta(amy.name) == []


def test_a_full_plan_is_said_before_the_file_is_read(service, plan_of,
                                                     monkeypatch):
    plan_of(datasets=1)
    amy = service(plan="solo")
    amy.dataset()
    monkeypatch.setattr("app.api.datasets.load_file",
                        lambda *a, **k: pytest.fail("read it anyway"))
    refused(amy.send("/api/datasets/upload", "2.csv", CSV), "datasets")


# ══════════════════════════════════════════════════════════
#  A database
# ══════════════════════════════════════════════════════════

@pytest.fixture()
def warehouse(monkeypatch):
    import pandas as pd

    from app.services import warehouse as W
    asked = []

    def run_query(url, sql, limit=0):
        asked.append(limit)
        rows = min(limit, 500)
        return W.QueryResult(
            df=pd.DataFrame({"n": range(rows), "v": range(rows)}),
            sql=sql, source="postgresql://db/shop", limit=limit,
            truncated=rows < 500, warnings=[])
    monkeypatch.setattr(W, "run_query", run_query)
    return asked


def test_a_database_is_asked_for_what_the_plan_can_hold(service, plan_of,
                                                        warehouse):
    plan_of(rows_per_dataset=100, datasets=2)
    amy = service(plan="solo")
    ask = {"url": "postgresql://u:p@db/shop", "sql": "SELECT * FROM t"}

    r = amy.post("/api/datasets/warehouse/import", ask)
    assert r.status_code == 200, r.text
    assert r.json()["meta"]["rows"] == 100
    assert any("Solo plan" in w and "100 rows" in w
               for w in r.json()["warnings"]), r.json()["warnings"]
    # Asking for less than the plan allows is not the plan's doing.
    r = amy.post("/api/datasets/warehouse/import", {**ask, "limit": 10})
    assert not any("Solo plan" in w for w in r.json()["warnings"])
    assert warehouse == [100, 10]

    # No room left, and the customer's database is not troubled for it.
    refused(amy.post("/api/datasets/warehouse/import", ask), "datasets")
    assert warehouse == [100, 10]


# ══════════════════════════════════════════════════════════
#  What a model is asked to read
# ══════════════════════════════════════════════════════════



def _png(colour="white"):
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), colour).save(buf, format="PNG")
    return buf.getvalue()


def test_a_photo_costs_one_request_once_it_has_been_read(service, model):
    from app.ai.multimodal import NoCapableModel
    amy = service()
    photo = lambda: amy.send(                                # noqa: E731
        "/api/datasets/extract-from-image", "p.png", _png())

    assert photo().status_code == 200
    assert amy.used("ai_requests") == 1

    # Nobody read it, so nobody is charged for it.
    model.answer = TimeoutError("no answer")
    assert photo().status_code == 422
    model.answer = NoCapableModel("No model is configured that can see.")
    assert photo().status_code == 503
    assert amy.send("/api/datasets/extract-from-image", "p.png",
                    b"not a picture").status_code == 422
    assert amy.used("ai_requests") == 1

    # It was read, and there was no table in it.
    model.answer = '{"found": false, "columns": [], "rows": []}'
    assert photo().status_code == 422
    assert amy.used("ai_requests") == 2


def test_a_photo_there_is_no_room_for_is_not_read_first(service, plan_of,
                                                        model):
    plan_of(datasets=1)
    amy = service(plan="solo")
    amy.dataset()
    refused(amy.send("/api/datasets/extract-from-image", "p.png", _png()),
             "datasets")
    assert model.asked == 0 and amy.used("ai_requests") == 0


def test_a_video_has_one_price_however_many_stills_it_takes(
        service, plan_of, model, monkeypatch):
    from app.services import video_frames
    monkeypatch.setattr(video_frames, "extract_table_frames_with_budget",
                        lambda path: ([_png(), _png("red"), _png("blue")],
                                      0))
    plan_of(ai_requests_per_month=2 * quota.AI_PER_VIDEO + 1)
    amy = service(plan="solo")
    video = lambda: amy.send(                                # noqa: E731
        "/api/datasets/extract-from-video", "v.mp4", b"clip")

    model.answer = TimeoutError("no answer")
    assert video().status_code == 422
    assert amy.used("ai_requests") == 0

    model.answer = TABLE
    assert video().status_code == 200
    assert amy.used("ai_requests") == quota.AI_PER_VIDEO

    # Watched to the end, and there was no table in it.
    model.answer = '{"found": false, "columns": [], "rows": []}'
    assert video().status_code == 422
    assert amy.used("ai_requests") == 2 * quota.AI_PER_VIDEO

    detail = refused(video(), "ai_requests_per_month")
    assert "takes 5 AI requests, and you have 1 of 11 left" in detail["error"]


def test_a_question_is_charged_only_when_a_model_had_to_read_it(
        service, plan_of, model):
    from app.ai.intent_parser import answerable_examples
    plan_of(ai_requests_per_month=1)
    amy = service(plan="solo")
    ds = amy.dataset()
    ask = lambda q: amy.post(f"/api/chat/{ds}",              # noqa: E731
                             {"message": q, "history": []}).json()
    hard = "why did it go so badly for us"
    easy = answerable_examples(datasets.get_df(amy.name, ds))[0]

    # The app reads this one by itself.
    assert ask(easy)["tool"] != "none"
    assert model.asked == 0 and amy.used("ai_requests") == 0

    model.answer = TimeoutError("no answer")
    assert "not counted" in ask(hard)["text"]
    assert amy.used("ai_requests") == 0

    model.answer = ('{"tool": "none", "params": {}, '
                    '"explanation": "Here is why."}')
    ask(hard)
    assert amy.used("ai_requests") == 1

    # None left. The questions that cost nothing still work, and the
    # answer says which those are.
    asked = model.asked
    refused = ask(hard)["text"]
    assert "used 1" in refused and easy in refused
    assert ask(easy)["tool"] != "none"
    assert model.asked == asked


# ── knowledge bases ───────────────────────────────────────

def _scan(pages):
    """A PDF of photographs of pages: nothing in it is text."""
    from PIL import Image
    first, *rest = [Image.new("RGB", (60, 80), "white")
                    for _ in range(pages)]
    buf = io.BytesIO()
    first.save(buf, format="PDF", save_all=True, append_images=rest)
    return buf.getvalue()


def test_scanned_pages_are_all_read_or_none_are(kb, model):
    amy, base = kb(ai_requests_per_month=5)
    model.answer = "Clause 4. Payment within thirty days of the invoice."

    assert amy.send(base + "/files", "a.pdf", _scan(3)).status_code == 200
    assert amy.used("ai_requests") == 3

    asked = model.asked
    detail = refused(amy.send(base + "/files", "b.pdf", _scan(3)),
                      "ai_requests_per_month")
    assert "Reading the 3 scanned pages in b.pdf" in detail["error"]
    assert model.asked == asked and amy.used("ai_requests") == 3
    names = [f["filename"] for f in amy.get(base).json()["files"]]
    assert names == ["a.pdf"], "half a document was kept"


def test_a_page_no_model_could_read_is_not_charged_for(kb, model):
    amy, base = kb()
    answers = ["Clause 1. The parties agree to the following terms here.",
               TimeoutError("no answer"),
               "Clause 3. This agreement is governed by the laws of India."]

    def look(*a, **k):
        model.answer = answers.pop(0)
        return type(model).look(model)
    import app.ai.multimodal as multimodal
    multimodal.describe_image = look          # put back by the fixture

    assert amy.send(base + "/files", "a.pdf", _scan(3)).status_code == 200
    assert amy.used("ai_requests") == 2


def test_nothing_is_read_that_could_not_be_kept(kb, model, monkeypatch):
    amy, base = kb()
    monkeypatch.setattr(config, "rag_max_files_per_kb", 0)
    assert amy.send(base + "/files", "p.png", _png()).status_code == 413
    assert model.asked == 0 and amy.used("ai_requests") == 0


def test_a_text_document_costs_nothing_to_add(kb, model):
    amy, base = kb(ai_requests_per_month=0)
    note = b"Payment is due within thirty days of the invoice date. " * 5
    assert amy.send(base + "/files", "n.txt", note).status_code == 200
    assert model.asked == 0


def test_a_question_with_nothing_left_still_finds_the_passages(kb, model):
    amy, base = kb(ai_requests_per_month=1)
    note = b"Payment is due within thirty days of the invoice date. " * 5
    amy.send(base + "/files", "n.txt", note)
    ask = lambda: amy.post(base + "/query", {                # noqa: E731
        "question": "When is payment due?"}).json()

    model.answer = TimeoutError("no answer")
    assert ask()["retrieval_only"] is True
    assert amy.used("ai_requests") == 0

    model.answer = "Within thirty days of the invoice date [1]."
    assert ask()["answer"] == model.answer
    assert amy.used("ai_requests") == 1

    asked = model.asked
    last = ask()
    assert last["retrieval_only"] is True and model.asked == asked
    assert "used up" in last["answer"]
    assert "thirty days" in last["sources"][0]["excerpt"]


def test_the_report_in_the_pdf_is_the_one_that_was_read(kb, model):
    """It was written a second time: other words than the ones just
    approved, and a second report off the allowance."""
    amy, base = kb(reports_per_month=1)
    note = b"Payment is due within thirty days of the invoice date. " * 5
    amy.send(base + "/files", "n.txt", note)

    model.answer = TimeoutError("no answer")
    assert amy.post(base + "/report", {"title": "T"}).status_code == 503
    assert amy.used("reports") == 0

    model.answer = "# T\n\nPayment within thirty days [1]."
    text = amy.post(base + "/report", {"title": "T"}).json()["markdown"]
    assert amy.used("reports") == 1

    asked = model.asked
    pdf = amy.post(base + "/report/pdf", {"title": "T", "markdown": text})
    assert pdf.content[:4] == b"%PDF"
    assert model.asked == asked and amy.used("reports") == 1

    # Without a text there is one to write, and none left to write it on.
    refused(amy.post(base + "/report/pdf", {"title": "T"}),
             "reports_per_month")


# ══════════════════════════════════════════════════════════
#  Reports made in the background
# ══════════════════════════════════════════════════════════

def test_a_background_report_is_a_report(quickly, quick, plan_of):
    plan_of(reports_per_month=1)
    amy = quickly(plan="solo")
    ask = {"dataset_id": amy.dataset(), "kind": "quick"}

    quick.fails = RuntimeError("no")
    assert amy.post("/api/jobs", ask).status_code == 200
    finished(amy.name, 1)
    assert amy.used("reports") == 0

    quick.fails = None
    assert amy.post("/api/jobs", ask).status_code == 200
    finished(amy.name, 2)
    assert amy.used("reports") == 1
    refused(amy.post("/api/jobs", ask), "reports_per_month")


def test_asking_for_a_background_report_does_not_wait_for_a_slot(quickly):
    """It is the job that is heavy. Writing down that somebody wants one
    used to need a place among the two that may build at once."""
    from app.services.load_control import DEFAULT_CONCURRENCY, heavy
    amy = quickly(plan="solo")
    ds = amy.dataset()
    for _ in range(DEFAULT_CONCURRENCY):
        heavy.__enter__()
    try:
        began = time.monotonic()
        r = amy.post("/api/jobs", {"dataset_id": ds, "kind": "quick"})
        assert r.status_code == 200, r.text
        assert time.monotonic() - began < 5
    finally:
        for _ in range(DEFAULT_CONCURRENCY):
            heavy.__exit__(None, None, None)
    finished(amy.name)


def test_a_request_cannot_pass_itself_off_as_a_scheduled_run(quickly):
    """Naming a schedule had its recipients emailed and its status
    changed by a report it never asked for."""
    amy = quickly(plan="solo")
    ds = amy.dataset()
    s = schedules.create(amy.name, ds, "quick",
                         recipients=["cfo@client.com"])
    amy.post("/api/jobs", {"dataset_id": ds, "kind": "quick", "params": {
        "_schedule_id": s.schedule_id, "title": "Mine"}})
    finished(amy.name)
    assert jobs.store.list(amy.name)[0].params == {"title": "Mine"}
    assert schedules.store.get(amy.name, s.schedule_id).last_status == ""


# ══════════════════════════════════════════════════════════
#  Schedules
# ══════════════════════════════════════════════════════════

def test_a_plan_without_schedules_has_none(quickly):
    amy = quickly()
    ds = amy.dataset()
    detail = refused(scheduled(amy, ds), "scheduled_reports")
    assert "does not include scheduled reports" in detail["error"]


def test_the_last_schedule_is_the_last(quickly, plan_of):
    plan_of(scheduled_reports=2)
    amy = quickly(plan="solo")
    ds = amy.dataset()
    ids = [scheduled(amy, ds).json()["schedule_id"] for _ in range(2)]
    refused(scheduled(amy, ds), "scheduled_reports")
    amy.delete("/api/schedules/" + ids[0])
    assert scheduled(amy, ds).status_code == 200


def test_a_smaller_plan_pauses_schedules_and_a_larger_one_resumes_them(
        quickly, quick, plan_of):
    plan_of(scheduled_reports=3)
    amy = quickly(plan="solo")
    ds = amy.dataset()
    ids = [scheduled(amy, ds).json()["schedule_id"] for _ in range(3)]

    plan_of(scheduled_reports=1)
    said = {s["schedule_id"]: s for s in listed(amy)}
    assert said[ids[0]]["paused"] == "" and said[ids[0]]["next_run_at"] > 0
    for later in ids[1:]:
        assert "allows 1 scheduled reports at a time" \
            in said[later]["paused"]
        assert said[later]["next_run_at"] == 0
    assert schedules.run_due() == 1
    finished(amy.name)
    assert schedules.store.get(amy.name, ids[0]).last_status == "ready"

    plan_of(scheduled_reports=3)
    assert schedules.run_due() == 2, "the plan has room and they do not run"
    finished(amy.name, 3)
    assert not any(s["paused"] for s in listed(amy))


def test_a_schedule_waits_out_a_spent_month_and_then_runs(quickly, quick,
                                                          plan_of):
    plan_of(reports_per_month=1)
    amy = quickly(plan="solo")
    ds = amy.dataset()
    scheduled(amy, ds)
    quota.usage_store.record(amy.name, "reports")

    for _ in range(3):
        assert schedules.run_due() == 0
    only = listed(amy)[0]
    assert "used 1" in only["paused"] and only["next_run_at"] == 0
    assert jobs.store.list(amy.name) == []

    # Its window was never spent, so an upgrade this afternoon is a
    # report this afternoon.
    plan_of(reports_per_month=5)
    assert schedules.run_due() == 1
    finished(amy.name)


def test_the_last_report_of_the_month_goes_to_one_schedule(quickly, plan_of):
    """Both are owed one and one is left. The other must not lose its
    week over it."""
    plan_of(reports_per_month=1)
    amy = quickly(plan="solo")
    ds = amy.dataset()
    scheduled(amy, ds), scheduled(amy, ds)
    assert schedules.run_due() == 1
    finished(amy.name)
    waiting = [s for s in schedules.store.list(amy.name)
               if not s.last_period]
    assert len(waiting) == 1 and "used" in waiting[0].last_status


def test_seven_in_the_morning_is_the_customers_seven(quickly):
    """Said by a browser in India the way browsers there say it."""
    amy = quickly(plan="solo")
    ds = amy.dataset()
    r = scheduled(amy, ds, cadence="daily", hour=7, timezone="Asia/Calcutta")
    assert r.status_code == 200, r.text
    s = schedules.store.get(amy.name, r.json()["schedule_id"])

    at = lambda h, m: datetime(2026, 3, 9, h, m,             # noqa: E731
                               tzinfo=timezone.utc)
    assert not schedules.due(s, at(1, 29))      # 06:59 in Mumbai
    assert schedules.due(s, at(1, 30))          # 07:00
    s.last_period = "2026-03-09"
    assert schedules.next_run(s, at(2, 0)).astimezone(timezone.utc) \
        == at(1, 30) + timedelta(days=1)

    assert scheduled(amy, ds, timezone="Mars/Olympus").status_code == 422


@pytest.mark.parametrize("cadence, waits_until", [
    ("daily", datetime(2026, 3, 12, 7)),        # tomorrow
    ("weekly", datetime(2026, 3, 16, 7)),       # Monday
    ("monthly", datetime(2026, 4, 1, 7)),
])
def test_the_first_report_waits_for_its_time(quickly, monkeypatch, cadence,
                                             waits_until):
    """The client had one within five minutes of the schedule being
    saved, on a Wednesday afternoon."""
    amy = quickly(plan="solo")
    ds = amy.dataset()
    wednesday = datetime(2026, 3, 11, 15)
    monkeypatch.setattr(schedules, "clock",
                        lambda s, now=None: now or wednesday)
    s = schedules.create(amy.name, ds, "quick", cadence, hour=7)

    assert schedules.run_due() == 0
    assert schedules.next_run(s) == waits_until
    assert not schedules.due(s, waits_until - timedelta(minutes=1))
    assert schedules.due(s, waits_until)


def test_a_time_still_to_come_today_is_today(quickly, monkeypatch):
    amy = quickly(plan="solo")
    early = datetime(2026, 3, 9, 5)             # a Monday
    monkeypatch.setattr(schedules, "clock", lambda s, now=None: now or early)
    for cadence in ("daily", "weekly"):
        s = schedules.create(amy.name, amy.dataset(), "quick", cadence,
                             hour=7)
        assert schedules.next_run(s) == datetime(2026, 3, 9, 7), cadence
        assert schedules.due(s, datetime(2026, 3, 9, 7)), cadence


def test_a_monday_the_server_was_down_for_is_made_up_for(quickly):
    """Once, as soon as it is back, whatever the day."""
    s = schedules.Schedule("s1", "amy", "ds1", cadence="weekly", hour=7,
                           last_period="2026-W10")
    tuesday = datetime(2026, 3, 10, 3)
    assert schedules.due(s, tuesday)
    assert schedules.next_run(s, tuesday) == tuesday


@pytest.mark.parametrize("wrong", [
    {"kind": "no-such-report"},
    {"recipients": ["cfo at client"]},
    {"recipients": ["a@b.com, c@d.com"]},
    {"recipients": ["a@b.com\nBcc: everyone@x.com"]},
    {"recipients": [f"p{i}@client.com" for i in range(26)]},
])
def test_a_schedule_that_could_never_work_is_refused_now(quickly, wrong):
    """And not by a report that fails to arrive every Monday."""
    amy = quickly(plan="solo")
    ds = amy.dataset()
    assert scheduled(amy, ds, **wrong).status_code == 422
    assert listed(amy) == []


def test_a_failed_run_is_tried_once_more_and_then_said(quickly, quick):
    amy = quickly(plan="solo")
    scheduled(amy, amy.dataset())
    quick.fails = RuntimeError("the numbers would not add up")

    assert schedules.run_due() == 1
    finished(amy.name, 1)
    assert "trying once more" in listed(amy)[0]["last_status"]
    assert schedules.run_due() == 1
    finished(amy.name, 2)
    assert listed(amy)[0]["last_status"] \
        == "failed: the numbers would not add up"
    assert schedules.run_due() == 0, "it would now fail every five minutes"
    assert amy.used("reports") == 0


def test_a_restart_does_not_cost_a_customer_their_week(quickly, quick,
                                                       monkeypatch):
    amy = quickly(plan="solo")
    scheduled(amy, amy.dataset())
    monkeypatch.setattr(jobs._pool, "submit", lambda *a: None)
    monkeypatch.setattr(jobs, "_in_line", jobs._Line())
    assert schedules.run_due() == 1
    quota.usage_store._held.clear()             # memory does not survive

    monkeypatch.setattr(jobs, "BOOT_ID", "the-next-process")
    assert jobs.reap_all() == 1
    assert schedules.run_due() == 1

    # Twice is enough. The report may be what brings the server down.
    quota.usage_store._held.clear()
    monkeypatch.setattr(jobs, "BOOT_ID", "the-one-after")
    assert jobs.reap_all() == 1
    assert schedules.run_due() == 0
    assert "without finishing" in listed(amy)[0]["last_status"]


def test_a_schedule_removed_while_it_runs_stays_removed(quickly, quick):
    """Writing the outcome down used to write the whole schedule back."""
    amy = quickly(plan="solo")
    ds = amy.dataset()
    began, go = threading.Event(), threading.Event()

    def slow(job):
        began.set()
        go.wait(10)
        return quick(job)
    jobs.register("quick", slow)

    made = scheduled(amy, ds).json()["schedule_id"]
    assert schedules.run_due() == 1
    assert began.wait(10)
    amy.delete("/api/schedules/" + made)
    go.set()
    finished(amy.name)
    assert listed(amy) == []


def test_nor_does_the_email_going_out_bring_it_back(quickly, monkeypatch):
    amy = quickly(plan="solo")
    scheduled(amy, amy.dataset(), recipients=["cfo@client.com"])

    def send(s, artifact_id):
        amy.delete("/api/schedules/" + s.schedule_id)
        return "sent to cfo@client.com"
    monkeypatch.setattr(schedules, "_send_email", send)
    assert schedules.run_due() == 1
    finished(amy.name)
    assert listed(amy) == []


def test_two_ticks_at_once_make_one_report(quickly):
    amy = quickly(plan="solo")
    scheduled(amy, amy.dataset())
    stale = schedules.store.list(amy.name)[0]
    assert schedules._start(stale, None) is True
    assert schedules._start(stale, None) is False
    finished(amy.name)
    assert len(jobs.store.list(amy.name)) == 1


def test_one_accounts_trouble_is_not_the_next_ones(quickly, monkeypatch):
    amy, bob = quickly("amy", "solo"), quickly("bob", "solo")
    scheduled(amy, amy.dataset()), scheduled(bob, bob.dataset())
    real = quota.plan_for

    def plan_for(owner):
        if owner == "amy":
            raise OSError("unreadable")
        return real(owner)
    monkeypatch.setattr(quota, "plan_for", plan_for)
    assert schedules.run_due() == 1
    finished("bob")


def test_removing_a_dataset_removes_its_schedules(quickly, plan_of):
    """They could only fail from then on, and each held a place."""
    plan_of(scheduled_reports=2)
    amy = quickly(plan="solo")
    gone, kept = amy.dataset("a.csv"), amy.dataset("b.csv")
    scheduled(amy, gone), scheduled(amy, kept)
    r = amy.delete("/api/datasets/" + gone)
    assert r.json()["schedules_removed"] == 1
    assert [s["dataset_id"] for s in listed(amy)] == [kept]


# ══════════════════════════════════════════════════════════
#  Email
# ══════════════════════════════════════════════════════════

def test_a_scheduled_report_arrives_and_opens(quickly, post):
    amy = quickly(plan="solo")
    scheduled(amy, amy.dataset(), recipients=["cfo@client.com"])
    assert amy.get("/api/schedules").json()["cannot_email"] == ""
    assert run_schedules(amy) == "sent to cfo@client.com"

    msg, = post.sent
    assert msg["From"] == "reports@example.com"
    assert "Quick numbers" in msg["Subject"]
    assert "Analytiq" not in msg.as_string()
    link = next(line for line in msg.get_content().splitlines()
                if line.startswith("https://app.example.com/"))
    opened = amy.http.get(link.replace("https://app.example.com", ""))
    assert opened.content == b"%PDF-1.4 q"


def test_no_link_is_made_for_an_email_that_is_not_sent(quickly, post,
                                                       monkeypatch):
    monkeypatch.delenv("SMTP_HOST")
    amy = quickly(plan="solo")
    scheduled(amy, amy.dataset(), recipients=["cfo@client.com"])
    # Said before anybody waits for one.
    assert "no email configured" \
        in amy.get("/api/schedules").json()["cannot_email"]
    assert "no email configured" in run_schedules(amy)
    assert sharing.live_count(amy.name) == 0


def test_an_email_never_links_to_nowhere(quickly, post, monkeypatch):
    monkeypatch.delenv("PUBLIC_BASE_URL")
    amy = quickly(plan="solo")
    scheduled(amy, amy.dataset(), recipients=["cfo@client.com"])
    assert "address" in run_schedules(amy)
    assert post.sent == [] and sharing.live_count(amy.name) == 0


def test_an_address_the_mail_server_refuses_is_named(quickly, post):
    post.refuses = {"old@client.com": (550, b"no such user")}
    amy = quickly(plan="solo")
    scheduled(amy, amy.dataset(),
              recipients=["cfo@client.com", "old@client.com"])
    assert run_schedules(amy) == ("sent to cfo@client.com; the mail server would not "
                         "take old@client.com")


def test_port_465_is_encrypted_from_the_start(quickly, post, monkeypatch):
    monkeypatch.setenv("SMTP_PORT", "465")
    amy = quickly(plan="solo")
    scheduled(amy, amy.dataset(), recipients=["cfo@client.com"])
    run_schedules(amy)
    assert post.opened == [("encrypted", 465)]


# ══════════════════════════════════════════════════════════
#  Share links
# ══════════════════════════════════════════════════════════

def test_share_links_are_counted_while_they_open_something(service, plan_of,
                                                           monkeypatch):
    plan_of(share_links=2)
    amy = service(plan="solo")
    first, second = amy.report(), amy.report()
    share = lambda art: amy.post(                            # noqa: E731
        f"/api/artifacts/{art}/share", {"ttl_days": 7})

    assert share(first).status_code == 200
    assert share(second).status_code == 200
    detail = refused(share(second), "share_links")
    assert "allows 2 working share links" in detail["error"]
    assert amy.get("/api/account").json()["remaining"]["share_links"] == 0

    # Taking one back makes room, and so does one running out.
    amy.delete(f"/api/artifacts/{first}/share")
    assert share(second).status_code == 200
    assert share(second).status_code == 402
    later = time.time() + 8 * 86400
    monkeypatch.setattr(sharing.time, "time", lambda: later)
    assert sharing.live_count(amy.name) == 0


def test_links_sent_by_hand_do_not_stop_a_scheduled_report(quickly, post,
                                                           plan_of):
    """Somebody is waiting for that one, and was promised it first."""
    plan_of(share_links=1)
    amy = quickly(plan="solo")
    amy.post(f"/api/artifacts/{amy.report()}/share", {})
    scheduled(amy, amy.dataset(), recipients=["cfo@client.com"])
    assert run_schedules(amy) == "sent to cfo@client.com"


def test_counting_links_does_not_open_every_report_every_time(service):
    """On a bucket each of those is a request, and the account page asks
    whenever it is opened."""
    amy = service(plan="solo")
    for _ in range(3):
        amy.report()
    artifacts.store._known.clear()
    read = []
    real = artifacts.store.blobs.get
    artifacts.store.blobs.get = lambda key: read.append(key) or real(key)
    for _ in range(5):
        assert sharing.live_count(amy.name) == 0
    assert len(read) == 3


# ══════════════════════════════════════════════════════════
#  And for whoever runs their own copy, none of it
# ══════════════════════════════════════════════════════════

def test_a_copy_nobody_signs_up_to_has_no_limits(service, monkeypatch):
    amy = service()
    monkeypatch.setattr(config, "signup_enabled", False)
    ds = amy.dataset()
    for i in range(plans.PLANS["free"].datasets + 1):
        amy.dataset(f"{i}.csv")
    assert scheduled(amy, ds, kind="report").status_code == 200
    remaining = amy.get("/api/account").json()["remaining"]
    assert set(remaining.values()) == {None}


def test_a_schedule_says_which_file_it_reports_on(quickly):
    """Two schedules of one kind were two lines with the same words."""
    amy = quickly(plan="solo")
    schedules.create(amy.name, amy.dataset(), "quick", "daily", hour=7)
    listed = amy.get("/api/schedules").json()
    rows = listed["schedules"] if isinstance(listed, dict) else listed
    assert rows[0]["dataset"].endswith(".csv")
