"""
A report after it is made: what the file is called, where it is kept,
who gets it.

  * every download was "analytiq_report.pdf", whoever it was for, and one
    with a name in Hindi would have been a server error
  * a report downloaded from the page existed nowhere else: losing the
    file cost another one off the month's allowance, and it could not be
    sent on
  * the scheduled report and the downloaded one were built by two pieces
    of code, and only one of them had the names on it
  * settings that could not work were accepted, and failed on Monday
  * a link was given for ninety days to a report deleted after thirty
"""
from __future__ import annotations

import io
import re
import time
from urllib.parse import unquote

import numpy as np
import pandas as pd
import pypdf
import pytest
from customers import (  # noqa: F401  the fixtures by name
    finished, kb, listed, model, plan_of, post, quick, quickly, refused,
    run_schedules, scheduled, service)

from app.config import config
from app.rag.vector_store import RagStore, rag_store
from app.services import artifacts, filenames, jobs, schedules
from app.services.dataset_store import store as datasets
from app.services.spreadsheet_safety import safe_for_export

DAY = 86400
TODAY = time.strftime("%Y-%m-%d")


def _name(response):
    """What a browser saves it as."""
    said = response.headers["content-disposition"]
    return unquote(re.search(r"filename\*=UTF-8''(\S+)$", said).group(1))


def _text(data):
    return "\n".join(p.extract_text()
                     for p in pypdf.PdfReader(io.BytesIO(data)).pages)


# ══════════════════════════════════════════════════════════
#  What the file is called
# ══════════════════════════════════════════════════════════

def test_a_file_is_named_after_who_it_is_for_and_what_it_is():
    assert filenames.named("Acme", "FY24 Review", ext="pdf") \
        == "Acme - FY24 Review - {}.pdf".format(TODAY)
    assert filenames.named("", "FY24 Review", ext="pptx") \
        == "FY24 Review - {}.pptx".format(TODAY)
    # Said once, not twice.
    assert filenames.named("Acme", "ACME", ext="pdf", dated=False) \
        == "Acme.pdf"
    assert filenames.named("", "  ", ext="pdf", dated=False) == "Report.pdf"


@pytest.mark.parametrize("name", [
    "रिपोर्ट", "Café «Noir»", 'He said "go"', "a/b\\c:d*e?f", "x\r\nSet-Cookie: y",
    "CON", "..", "." * 300, "z" * 300, "\u2028", "日本 🙂", "a;b=c", "%0d%0a"],
    ids=range(13))
def test_whatever_somebody_types_can_be_a_file_name(name):
    made = filenames.named(name, ext="pdf")
    assert made.endswith(TODAY + ".pdf") and len(made) <= 120
    assert not re.search(r'[\\/:*?"<>|\x00-\x1f\u2028]', made)
    header = filenames.disposition(made)
    header.encode("latin-1")                # or the answer is a 500
    assert "\n" not in header and "\r" not in header
    plain = re.search(r'filename="([^"]*)"; filename\*=UTF-8\'\'(\S+)$',
                      header)
    assert unquote(plain.group(2)) == made
    assert re.fullmatch(r"[\x20-\x7e]*[A-Za-z][\x20-\x7e]*\.pdf",
                        plain.group(1))


def test_an_export_is_named_after_the_file_it_came_from(service):
    amy = service()
    ds = amy.dataset("sales, बिक्री.csv")
    assert _name(amy.get("/api/reports/{}/csv".format(ds))) \
        == "sales, बिक्री - cleaned.csv"
    assert _name(amy.get("/api/reports/{}/excel".format(ds))) \
        == "sales, बिक्री - cleaned.xlsx"


def test_a_page_on_another_address_can_read_the_name(monkeypatch):
    import importlib

    from fastapi.testclient import TestClient

    import app.main as main
    monkeypatch.setattr(config, "cors_origins", "https://app.example.com",
                        raising=False)
    try:
        client = TestClient(importlib.reload(main).app)
        said = client.get("/api/health", headers={
            "Origin": "https://app.example.com"}).headers
    finally:
        monkeypatch.undo()
        importlib.reload(main)
    exposed = said["access-control-expose-headers"]
    assert "Content-Disposition" in exposed
    assert "X-Skipped-Sections" in exposed


# ══════════════════════════════════════════════════════════
#  A workbook of whatever the data was
# ══════════════════════════════════════════════════════════

def test_dates_from_a_database_do_not_stop_the_excel_export(service):
    """A date with a time zone is what a database hands over, and Excel
    has none. The button answered with a server error."""
    amy = service()
    when = pd.date_range("2024-01-01 07:30", periods=4, tz="Asia/Kolkata")
    ds = datasets.create(amy.name, pd.DataFrame({
        "when": when, "note": ["a\x0bb", "=1+1", "ok", None]}), "db.csv",
        0.1).dataset_id
    r = amy.get("/api/reports/{}/excel".format(ds))
    assert r.status_code == 200, r.text
    back = pd.read_excel(io.BytesIO(r.content))
    assert back["when"].tolist() == list(when.tz_localize(None))
    assert back["note"].tolist()[1] == "'=1+1"


def test_a_column_of_categories_can_be_exported():
    out, changed = safe_for_export(pd.DataFrame(
        {"c": pd.Categorical(["a", "=1+1", "a"])}))
    assert changed == 1 and out["c"].tolist() == ["a", "'=1+1", "a"]


# ══════════════════════════════════════════════════════════
#  One report, wherever it was asked for
# ══════════════════════════════════════════════════════════

SETTINGS = {"title": "FY24 Review", "client_name": "Acme",
            "agency_name": "Mishra & Co", "include_stats": False,
            "include_bi": False, "max_charts": 0}


@pytest.fixture()
def both(service):
    """The same report from the button and from the queue. Of the same
    file sent twice, because a report lists the ones made before it."""
    def make(kind, path, settings):
        amy = service(plan="solo")
        clicked = amy.post("/api/reports/{}/{}".format(
            amy.dataset("q3.csv"), path), settings)
        assert clicked.status_code == 200, clicked.text
        started = amy.post("/api/jobs", {
            "dataset_id": amy.dataset("q3.csv"), "kind": kind,
            "params": settings})
        assert started.status_code == 200, started.text
        finished(amy.name)
        job = jobs.store.list(amy.name)[0]
        assert job.status == "done", job.error
        return amy, clicked, amy.get("/api/artifacts/{}/download".format(
            job.artifact_id))
    return make


@pytest.mark.parametrize("kind, path, settings, name", [
    ("report", "pdf", SETTINGS, "Acme - FY24 Review - {}.pdf"),
    ("health-report", "health-pdf",
     {"client_name": "Acme", "agency_name": "Mishra & Co"},
     "Acme - Data Health - {}.pdf")])
def test_a_scheduled_report_is_the_one_from_the_page(both, kind, path,
                                                     settings, name):
    amy, clicked, queued = both(kind, path, settings)
    assert _name(clicked) == _name(queued) == name.format(TODAY)
    # Down to the words. Only the reference the queue gives a run, and
    # the time of day, are their own.
    def said(response):
        return re.sub(r"\d{1,2}:\d{2}(:\d{2})?|Ref[^\n]*|[0-9a-f]{12,}", "",
                      _text(response.content))
    assert "Mishra & Co" in said(clicked)
    assert said(clicked) == said(queued)

    # Both are in the list, by the names that tell them apart.
    kept = amy.get("/api/artifacts").json()["artifacts"]
    assert len(kept) == 2
    for one in kept:
        assert (one["dataset"], one["client"]) == ("q3.csv", "Acme")
        assert one["filename"] == name.format(TODAY)


def test_a_downloaded_report_can_be_sent_on(service, monkeypatch):
    import app.api.reports as reports
    monkeypatch.setattr(reports, "build_analysis",
                        lambda owner, ds, req: artifacts.Built(
                            b"%PDF-1.4 x", "r.pdf", "pdf", "Numbers",
                            {"client": "Acme", "skipped": ["forecast"]}))
    amy = service()
    ds = amy.dataset()
    r = amy.post("/api/reports/{}/pdf".format(ds), {})
    assert r.headers["x-skipped-sections"] == "forecast"
    assert amy.used("reports") == 1

    amy.delete("/api/datasets/" + ds)
    kept, = amy.get("/api/artifacts").json()["artifacts"]
    assert kept["skipped"] == ["forecast"]
    link = amy.post("/api/artifacts/{}/share".format(kept["artifact_id"]),
                    {}).json()["url"]
    assert amy.http.get(link).content == b"%PDF-1.4 x"
    # Having it again is not another report.
    assert amy.get("/api/artifacts/{}/download".format(
        kept["artifact_id"])).content == b"%PDF-1.4 x"
    assert amy.used("reports") == 1


def test_a_report_that_cannot_be_kept_is_still_handed_over(service,
                                                           monkeypatch):
    import app.api.reports as reports

    def full(**k):
        raise OSError("No space left on device")
    monkeypatch.setattr(artifacts.store, "put", full)
    monkeypatch.setattr(reports, "build_analysis",
                        lambda *a: artifacts.Built(b"%PDF-1.4 x", "r.pdf",
                                                   "pdf", "Numbers"))
    amy = service()
    r = amy.post("/api/reports/{}/pdf".format(amy.dataset()), {})
    assert r.status_code == 200 and r.content == b"%PDF-1.4 x"


@pytest.mark.parametrize("path, fails", [("pdf", "pdf_builder.build_pdf"),
                                         ("health-pdf",
                                          "health_pdf_builder."
                                          "build_health_pdf")])
def test_a_report_that_fails_says_so_in_plain_words(service, monkeypatch,
                                                    path, fails):
    def broken(*a, **k):
        raise ValueError("Flowable <Table@0x7f> too large on page 3")
    monkeypatch.setattr("app.engines." + fails, broken)
    amy = service()
    r = amy.post("/api/reports/{}/{}".format(amy.dataset(), path),
                 {"include_stats": False, "include_bi": False,
                  "max_charts": 0} if path == "pdf" else {})
    assert r.status_code == 500
    assert "Flowable" not in r.text and "not been counted" in r.text
    assert amy.used("reports") == 0


# ══════════════════════════════════════════════════════════
#  What can be asked of one
# ══════════════════════════════════════════════════════════

@pytest.mark.parametrize("settings, says", [
    ({"title": "x" * 121}, "title"),
    ({"max_charts": 500}, "max charts"),
    ({"format": "docx"}, "format"),
    ({"avg_salary_k": -5}, "avg salary k"),
    ({"client_name": {"a": 1}}, "client name")])
def test_settings_that_cannot_work_are_refused_at_once(service, settings,
                                                       says):
    """Not by a report that fails to arrive on Monday."""
    amy = service(plan="solo")
    ds = amy.dataset()
    for path in ("/api/jobs", "/api/schedules"):
        r = amy.post(path, {"dataset_id": ds, "kind": "report",
                            "params": settings})
        assert r.status_code == 422, r.text
        assert says in r.json()["detail"], r.text
    assert jobs.store.list(amy.name) == []
    assert schedules.store.list(amy.name) == []


def test_a_schedule_shows_what_its_reports_will_say(service):
    amy = service(plan="solo")
    r = amy.post("/api/schedules", {
        "dataset_id": amy.dataset(), "kind": "report",
        "params": {**SETTINGS, "_schedule_id": "x", "nonsense": 1}})
    assert r.status_code == 200, r.text
    shown, = listed(amy)
    assert (shown["title"], shown["client"], shown["agency_name"]) \
        == ("FY24 Review", "Acme", "Mishra & Co")
    assert schedules.store.list(amy.name)[0].params == SETTINGS


# ══════════════════════════════════════════════════════════
#  The email it comes in
# ══════════════════════════════════════════════════════════

def test_the_email_is_from_whoever_the_report_is_from(quickly, post):
    amy = quickly(plan="solo")
    jobs.register("quick", jobs._HANDLERS["quick"], dict)
    scheduled(amy, amy.dataset(), recipients=["cfo@client.com"],
              params={"client_name": "Acme", "agency_name": "Mishra & Co"})
    run_schedules(amy)
    msg, = post.sent
    assert msg["From"] == '"Mishra & Co" <reports@example.com>' \
        or msg["From"] == "Mishra & Co <reports@example.com>"
    body = msg.get_content()
    assert "Prepared for Acme by Mishra & Co" in body
    assert body.rstrip().endswith("Mishra & Co")
    assert "analytiq" not in msg.as_string().lower()


def test_a_name_cannot_write_a_header_of_its_own(quickly, post):
    amy = quickly(plan="solo")
    scheduled(amy, amy.dataset(), recipients=["cfo@client.com"], params={
        "agency_name": "Mishra\r\nBcc: everyone@example.com",
        "client_name": "A\nB"})
    run_schedules(amy)
    msg, = post.sent
    assert msg["Bcc"] is None and msg["To"] == "cfo@client.com"


def test_the_operators_own_name_is_only_on_plans_that_carry_one(
        quickly, post, plan_of, monkeypatch):
    monkeypatch.setenv("SMTP_FROM", "Analytiq <reports@example.com>")
    amy = quickly(plan="solo")
    scheduled(amy, amy.dataset(), recipients=["cfo@client.com"])
    run_schedules(amy)
    assert post.sent[0]["From"] == "reports@example.com"

    plan_of(branding=True)
    bob = quickly("bob", plan="solo")
    scheduled(bob, bob.dataset(), recipients=["cfo@client.com"])
    run_schedules(bob)
    assert post.sent[1]["From"] == "Analytiq <reports@example.com>"


# ══════════════════════════════════════════════════════════
#  How long a link works
# ══════════════════════════════════════════════════════════

def test_a_report_is_kept_for_as_long_as_a_link_to_it_works(service):
    amy = service(plan="solo")
    art = amy.report()
    until = lambda: amy.get("/api/artifacts/" + art             # noqa: E731
                            ).json()["expires_at"]
    before = until()
    amy.post("/api/artifacts/{}/share".format(art), {"ttl_days": 7})
    assert until() == before
    given = amy.post("/api/artifacts/{}/share".format(art),
                     {"ttl_days": 90}).json()["expires_at"]
    assert until() == given > before + 50 * DAY


# ══════════════════════════════════════════════════════════
#  The report on a set of documents
# ══════════════════════════════════════════════════════════

NOTE = b"Payment is due within thirty days of the invoice date. " * 5


def test_the_report_on_a_set_is_still_there_tomorrow(kb, model):
    """It was gone with the browser tab, and writing it again was another
    report off the month."""
    amy, base = kb()
    amy.send(base + "/files", "n.txt", NOTE)
    model.answer = "# T\n\nPayment within thirty days [1]."
    amy.post(base + "/report", {"title": "Terms", "focus": "payment"})

    kept = amy.get(base).json()["report"]
    assert (kept["title"], kept["focus"], kept["markdown"]) \
        == ("Terms", "payment", model.answer)
    # And after a restart.
    again = RagStore(rag_store.base_dir).get(amy.name, base[-12:])
    assert again.report["markdown"] == model.answer

    pdf = amy.post(base + "/report/pdf", {
        "title": "Terms", "client_name": "Acme",
        "agency_name": "Mishra & Co", "markdown": model.answer})
    assert _name(pdf) == "Acme - Terms - {}.pdf".format(TODAY)
    text = _text(pdf.content)
    assert "Mishra & Co" in text and "n.txt" in text, \
        "a [1] with nothing to say what it refers to"
    # A text that is not the one that was written has no such list.
    other = amy.post(base + "/report/pdf", {"title": "T",
                                            "markdown": "Something else"})
    assert "n.txt" not in _text(other.content)


def test_a_set_deleted_while_it_is_read_stays_deleted(kb, model,
                                                      monkeypatch):
    """The upload that was still running saved the set again when it
    finished, with everything in it."""
    from app.rag import service as reading
    amy, base = kb()
    amy.send(base + "/files", "n.txt", NOTE)
    real = reading.ingest_file

    def slow(kb_, *a, **k):
        assert amy.delete(base).status_code == 200
        return real(kb_, *a, **k)
    monkeypatch.setattr(reading, "ingest_file", slow)
    amy.send(base + "/files", "late.txt", NOTE)
    assert amy.get(base).status_code == 404
    assert amy.get("/api/rag/kb").json()["knowledge_bases"] == []


def test_the_list_of_sets_does_not_open_them_all(kb, monkeypatch):
    """A set in memory is every passage in it and a vector for each, and
    every set anybody ever opened stayed there."""
    import gc

    import app.rag.vector_store as vs
    amy, base = kb()
    amy.send(base + "/files", "n.txt", NOTE)
    monkeypatch.setattr(vs, "KEEP_LOADED", 2)
    fresh = RagStore(rag_store.base_dir)
    for i in range(4):
        fresh.create(amy.name, "set {}".format(i))
    gc.collect()
    assert len(fresh._cache) == 2

    fresh._cache.clear(), fresh._recent.clear()
    said = {k["name"]: k for k in fresh.list(amy.name)}
    assert len(said) == 5 and len(fresh._cache) == 0
    assert said["Contracts"]["files"] == 1
    assert said["Contracts"]["chunks"] >= 1
    # What is in use is one object, however many ask for it.
    one = fresh.get(amy.name, said["Contracts"]["kb_id"])
    fresh._recent.clear()
    assert fresh.get(amy.name, said["Contracts"]["kb_id"]) is one
    # And a list says what is there now.
    one.name = "Renamed"
    one.save()
    assert "Renamed" in {k["name"] for k in fresh.list(amy.name)}
    del one
    fresh._recent.clear()
    gc.collect()
    assert "Renamed" in {k["name"] for k in fresh.list(amy.name)}


def test_files_sent_together_are_all_kept(kb, model):
    from concurrent.futures import ThreadPoolExecutor
    amy, base = kb()
    names = ["{}.txt".format(i) for i in range(6)]
    with ThreadPoolExecutor(6) as pool:
        codes = list(pool.map(lambda n: amy.send(
            base + "/files", n, NOTE + n.encode()).status_code, names))
    assert codes == [200] * 6
    again = RagStore(rag_store.base_dir).get(amy.name, base[-12:])
    assert sorted(f["filename"] for f in again.files) == names
    assert again.vectors is None \
        or np.asarray(again.vectors).shape[0] == len(again.chunks)
