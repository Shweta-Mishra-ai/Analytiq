"""
Which AI model is asked, in what order, and what the client is told, given
and charged when none of them answers.
"""
from __future__ import annotations

import io
import json
from types import SimpleNamespace

import pytest

from app.ai import claude_client, gemini_client, llm_client, local_llm, writer
from app.ai.replies import NoModelAvailable
from app.config import config
from app.rag import service
from app.rag.vector_store import rag_store
from app.services import alerts, credits
from app.services.accounts import close_account, open_account
from app.services.credits import credit_store
from app.services.tokens import issue_token

QUESTION = [{"role": "user", "content": "Total sales?"}]
KEYS = {"Claude": "anthropic_api_key", "Groq": "groq_api_key", "Gemini": "gemini_api_key"}


@pytest.fixture
def ai(monkeypatch):
    """Every provider set up. `say[name]` is what it replies: a text, None, or
    an exception to raise."""
    say, asked, told = {}, [], []

    def answering(name):
        def answer(*args, **kw):
            asked.append((name, args, kw))
            reply = say.get(name)
            if isinstance(reply, Exception):
                raise reply
            return reply
        return answer
    for key in KEYS.values():
        monkeypatch.setattr(config, key, "k")
    monkeypatch.setattr(config, "local_llm_url", "http://127.0.0.1:9")
    monkeypatch.setattr(config, "local_llm_model", "m")
    monkeypatch.setattr(config, "llm_privacy_mode", False)
    monkeypatch.setattr(claude_client, "chat", answering("Claude"))
    monkeypatch.setattr(llm_client, "get_client", lambda: SimpleNamespace(chat=answering("Groq")))
    monkeypatch.setattr(gemini_client, "generate_text", answering("Gemini"))
    monkeypatch.setattr(gemini_client, "embed", lambda *a, **k: None)
    monkeypatch.setattr(local_llm, "generate", answering("Local model"))
    monkeypatch.setattr(alerts, "record_error", lambda ref, *a: told.append(a))

    def only(*names):
        for name, key in KEYS.items():
            monkeypatch.setattr(config, key, "k" if name in names else "")
        monkeypatch.setattr(config, "local_llm_url", "http://x" if "Local model" in names else "")
    return SimpleNamespace(say=say, asked=asked, told=told, only=only,
                           order=lambda: [a[0] for a in asked])


# ── who is asked ──────────────────────────────────────────

@pytest.mark.parametrize("order", [writer.CHAT, writer.DOCUMENTS])
def test_each_provider_is_asked_until_one_answers(ai, order):
    for i, name in enumerate(order):
        ai.say.clear()
        ai.asked.clear()
        ai.say[name] = "Sales were 12."
        assert writer.write("s", QUESTION, 300, order=order) == "Sales were 12."
        assert ai.order() == list(order[:i + 1])


def test_a_model_on_the_clients_own_network_reads_their_documents_first():
    assert writer.DOCUMENTS[0] == "Local model" and set(writer.DOCUMENTS) == set(writer.CHAT)


def test_only_providers_with_a_key_are_asked(ai):
    ai.only("Gemini")
    ai.say["Gemini"] = "Sales were 12."
    assert writer.available() and writer.write("s", QUESTION, 300) == "Sales were 12."
    assert ai.order() == ["Gemini"]


def test_a_provider_that_fails_is_passed_over_and_reported(ai):
    ai.say.update({"Claude": TimeoutError("late"), "Groq": "Sales were 12."})
    assert writer.write("s", QUESTION, 300) == "Sales were 12."
    assert [t[1] for t in ai.told] == ["Claude"]


def test_a_conversation_reaches_a_model_that_takes_one_text(ai):
    ai.only("Gemini")
    ai.say["Gemini"] = "ok"
    writer.write("Be brief.", [{"role": "user", "content": "Sales by city?"},
                               {"role": "assistant", "content": "Pune 5"},
                               {"role": "user", "content": "And by month?"}], 300)
    _, (contents,), kw = ai.asked[0]
    assert contents[0].index("Sales by city?") < contents[0].index("Pune 5")
    assert contents[0].endswith("Current request: And by month?")
    assert kw["system"] == "Be brief." and kw["max_output_tokens"] == 300


def test_in_privacy_mode_only_the_local_model_is_asked(ai, monkeypatch):
    monkeypatch.setattr(config, "llm_privacy_mode", True)
    with pytest.raises(NoModelAvailable, match="No data was sent anywhere"):
        writer.write("s", QUESTION, 300)
    assert ai.order() == ["Local model"]
    monkeypatch.setattr(config, "local_llm_url", "")
    assert not writer.available()
    with pytest.raises(NoModelAvailable, match="No data was sent anywhere"):
        writer.write("s", QUESTION, 300)
    assert ai.order() == ["Local model"]


def test_no_model_set_up_is_not_the_same_as_no_answer(ai):
    with pytest.raises(NoModelAvailable, match="did not answer") as e:
        writer.write("s", QUESTION, 300)
    assert not e.value.off
    ai.only()
    with pytest.raises(NoModelAvailable, match="No AI model is switched on") as e:
        writer.write("s", QUESTION, 300)
    assert e.value.off and not writer.available()


# ── what the client is given, and charged ─────────────────

@pytest.fixture
def buyer(client, monkeypatch):
    """A client with three credits, a dataset and a knowledge base."""
    monkeypatch.setattr(config, "app_admin_key", "writer-tests-admin-key")
    monkeypatch.setattr(config, "free_daily_credits", 0)
    monkeypatch.setattr(config, "credit_costs", {})
    open_account("buyer", "correct-horse-7")
    credit_store.grant("buyer", 3, "for the test")
    h = {"Authorization": "Bearer " + issue_token("buyer")}

    def post(path, **kw):
        return client.post(path, headers=h, **kw)
    try:
        ds = post("/api/datasets/upload", files={
            "file": ("d.csv", b"city,sales\nPune,1\nAgra,2\n", "text/csv")}).json()
        kb = post("/api/rag/kb", json={"name": "Policies"}).json()["kb_id"]
        yield SimpleNamespace(
            post=post, ds="/api/chat/" + ds["meta"]["dataset_id"], kb="/api/rag/kb/" + kb,
            credits=lambda: credit_store.balance("buyer")["paid"],
            empty=lambda: credit_store.deduct("buyer", 100, "for the test"),
            knowledge=lambda: rag_store.get("buyer", kb))
    finally:
        close_account("buyer")


@pytest.fixture
def policies(buyer, ai):
    r = buyer.post(buyer.kb + "/files", files={"file": (
        "leave.txt", b"Staff receive 25 days of annual leave each year.", "text/plain")})
    assert r.status_code == 200, r.text
    return buyer


def test_chat_works_with_a_gemini_key_alone(ai, buyer, client):
    ai.only("Gemini")
    ai.say["Gemini"] = json.dumps({"tool": "count_values", "params": {"column": "city"},
                                   "explanation": "Rows per city."})
    assert client.get("/api/health").json()["chat_available"] is True
    r = buyer.post(buyer.ds, json={"message": "rows per city?"}).json()
    assert r["tool"] == "count_values" and r["table"]["total_rows"] == 2
    assert buyer.credits() == 2


def test_a_question_without_an_analysis_is_not_charged(ai, buyer, monkeypatch):
    """The first ten a day: each still costs the operator, so a script cannot
    go on asking for ever."""
    monkeypatch.setattr(credits._without_answer, "per_window", 2)
    ai.say["Claude"] = "Hello! How can I help?"
    for _ in range(2):
        r = buyer.post(buyer.ds, json={"message": "hi"}).json()
        assert "couldn't work out" in r["text"] and "not charged" in r["text"]
        assert buyer.credits() == 3
    r = buyer.post(buyer.ds, json={"message": "hi"}).json()
    assert "couldn't work out" in r["text"] and "not charged" not in r["text"]
    assert buyer.credits() == 2


def test_an_analysis_that_fails_is_not_charged(ai, buyer):
    ai.say["Claude"] = json.dumps({"tool": "count_values", "params": {"column": "nowhere"}})
    r = buyer.post(buyer.ds, json={"message": "count them"}).json()
    assert "didn't work" in r["text"] and "not charged" in r["text"] and buyer.credits() == 3


def test_an_answer_from_documents_is_charged_when_a_model_wrote_it(ai, policies):
    ai.say["Claude"] = "Staff get 25 days [1]."
    r = policies.post(policies.kb + "/query", json={"question": "How much annual leave?"}).json()
    assert r["answer"] == "Staff get 25 days [1]." and r["written"] and not r["uncited"]
    assert policies.credits() == 2


def test_passages_quoted_because_no_model_answered_are_free(ai, policies):
    """It said that no model was switched on, when the one that is was down."""
    r = policies.post(policies.kb + "/query", json={"question": "How much annual leave?"}).json()
    assert r["extractive"] and "25 days" in r["answer"]
    assert "did not answer" in r["answer"] and "switched on" not in r["answer"]
    r = policies.post(policies.kb + "/report", json={}).json()
    assert r["extractive"] and "did not answer" in r["markdown"]
    assert policies.credits() == 3


def test_a_question_the_documents_do_not_cover_asks_no_model(ai, policies):
    r = policies.post(policies.kb + "/query", json={"question": "Warehouse throughput?"}).json()
    assert r["grounded"] is False and ai.asked == [] and policies.credits() == 3


def test_without_a_model_documents_are_quoted_even_with_no_credits(ai, policies):
    ai.only()
    policies.empty()
    r = policies.post(policies.kb + "/query", json={"question": "How much annual leave?"})
    assert r.status_code == 200 and "25 days" in r.json()["answer"]
    assert "No AI model is switched on" in r.json()["answer"]
    assert policies.post(policies.kb + "/report", json={}).status_code == 200


def test_with_a_model_and_no_credits_the_client_is_told_to_buy_some(ai, policies):
    policies.empty()
    r = policies.post(policies.kb + "/query", json={"question": "How much annual leave?"})
    assert r.status_code == 402 and "credit" in r.json()["detail"] and ai.asked == []


def _text(pdf: bytes) -> str:
    import pypdfium2
    return "\n".join(p.get_textpage().get_text_range() for p in pypdfium2.PdfDocument(pdf))


def test_the_pdf_is_the_report_on_the_page(ai, policies):
    """It was written anew by the model: another text than the one the client
    had just read, and paid for a second time."""
    ai.only("Claude")
    ai.say["Claude"] = "# Leave\n\n## Executive Summary\n\nStaff get 25 days [1]."
    shown = policies.post(policies.kb + "/report", json={"title": "Leave"}).json()["markdown"]
    assert policies.credits() == 2 and len(ai.asked) == 1
    ai.say["Claude"] = "# Leave\n\nSomething else."
    r = policies.post(policies.kb + "/report/pdf", json={"title": "Leave", "markdown": shown})
    assert r.headers["content-type"] == "application/pdf"
    assert "Staff get 25 days [1]." in _text(r.content) and "leave.txt" in _text(r.content)
    assert policies.credits() == 2 and len(ai.asked) == 1
    # Asked for by itself, it is written first.
    r = policies.post(policies.kb + "/report/pdf", json={"title": "Leave"})
    assert "Something else." in _text(r.content) and policies.credits() == 1


# ── pictures and videos ───────────────────────────────────

def _photo() -> dict:
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (80, 60), "white").save(buf, "PNG")
    return {"file": ("table.png", buf.getvalue(), "image/png")}


TABLE = json.dumps({"found": True, "columns": ["city", "sales"], "rows": [["Pune", 1], ["Agra", 2]]})


def test_a_picture_read_by_a_model_costs_a_credit(ai, buyer):
    ai.say["Gemini"] = TABLE
    r = buyer.post("/api/datasets/extract-from-image", files=_photo())
    assert r.status_code == 200, r.text
    assert buyer.credits() == 2
    ai.say["Gemini"] = "A chart of sales by city: Pune 1, Agra 2."
    r = buyer.post(buyer.kb + "/files", files=_photo())
    assert r.status_code == 200, r.text
    assert buyer.credits() == 1
    r = buyer.post(buyer.kb + "/files", files={"file": ("n.txt", b"Leave is 25 days.", "text/plain")})
    assert r.status_code == 200 and buyer.credits() == 1       # read here, by no model


def test_a_picture_nothing_came_of_is_not_charged(ai, buyer, monkeypatch):
    for path in ("/api/datasets/extract-from-image", buyer.kb + "/files"):
        ai.say["Gemini"] = TimeoutError("late")
        r = buyer.post(path, files=_photo())
        assert r.status_code == 503 and "did not answer" in r.json()["detail"]
        ai.say["Gemini"] = ""
        assert buyer.post(path, files=_photo()).status_code == 422
        assert buyer.credits() == 3
    # Our failure is never charged for; a picture that cannot be read is, after a while.
    monkeypatch.setattr(credits._without_answer, "per_window", 0)
    ai.say["Gemini"] = TimeoutError("late")
    assert buyer.post(buyer.kb + "/files", files=_photo()).status_code == 503
    assert buyer.credits() == 3
    ai.say["Gemini"] = ""
    assert buyer.post(buyer.kb + "/files", files=_photo()).status_code == 422
    assert buyer.credits() == 2


@pytest.mark.parametrize("off", ["no key", "privacy mode"])
def test_nobody_is_asked_to_buy_credits_for_what_is_not_switched_on(ai, buyer, monkeypatch, off):
    """In privacy mode the client was told to try again in a few minutes."""
    if off == "no key":
        ai.only("Claude")
    else:
        monkeypatch.setattr(config, "llm_privacy_mode", True)
    buyer.empty()
    for path in ("/api/datasets/extract-from-image", buyer.kb + "/files"):
        r = buyer.post(path, files=_photo())
        assert r.status_code == 503 and "not switched on" in r.json()["detail"], r.text
    assert ai.asked == []


def test_every_charge_has_a_name_and_a_price():
    assert set(credits.ACTIONS) == set(credits.costs())
    from typing import get_args
    from app.config import Charged
    assert set(credits.ACTIONS) == set(get_args(Charged))
