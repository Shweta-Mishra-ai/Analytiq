"""
Replies that stop at their length limit, models that count their thinking
against it, and providers that fail while nobody is watching the log.
"""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from app.ai import claude_client, gemini_client, llm_client, local_llm, replies, writer
from app.ai.replies import THINKING_ROOM, CutOff, provider_failed, whole_sentences, without_thinking
from app.config import AppConfig, config
from app.services import alerts

CUT = "Sales rose 5%. Profit fell by 12."            # the point in 12.5: the reply was cut off


# ── a reply that stopped early ────────────────────────────

@pytest.mark.parametrize("text, kept", [
    ("Sales rose 5%. Profit fell", "Sales rose 5%."),
    (CUT, "Sales rose 5%."),
    ("Is it seasonal? Probably! Next", "Is it seasonal? Probably!"),
    ('They said "no change." After', 'They said "no change."'),
    ("Orders average Rs. 5,000 and No. 3 of", ""),
    ("Costs, e.g. rent, rose. Then i.e. the", "Costs, e.g. rent, rose."),
    ("1. North leads.\n2. South lags.\n3. Eas", "1. North leads.\n2. South lags."),
    ("Two risks.\n2. Sou", "Two risks."),
    ("- North leads\n- South la", "- North leads"),
    ("Growth held.\n\n**Next steps:**\nCal", "Growth held."),
    ("Growth held.\n\n## Risks\nTh", "Growth held."),
    ("Growth held.\n\nThe risks are:\n- ", "Growth held."),
    ("बिक्री बढ़ी। लाभ घ", "बिक्री बढ़ी।"),
    ("Nothing whole here", ""),
    ("", ""),
])
def test_a_cut_off_reply_ends_at_its_last_whole_sentence(text, kept):
    assert whole_sentences(text) == kept


def test_reasoning_written_into_a_reply_is_removed():
    assert without_thinking("<think>The user wants…</think>\n\nSales rose.") == "Sales rose."
    assert without_thinking("<think>still thinking when it was cut") == ""
    assert without_thinking("x < 5 and y > 3") == "x < 5 and y > 3"
    assert without_thinking(None) == ""


# ── each provider ─────────────────────────────────────────

@pytest.fixture
def claude(monkeypatch):
    reply = SimpleNamespace(stop="end_turn", text="Sales rose.", asked=[])

    def create(**kw):
        reply.asked.append(kw)
        return SimpleNamespace(stop_reason=reply.stop, stop_details=None,
                               content=[SimpleNamespace(type="text", text=reply.text)])
    monkeypatch.setattr(config, "anthropic_api_key", "k")
    monkeypatch.setattr(config, "llm_privacy_mode", False)
    monkeypatch.setattr(claude_client, "_get", lambda: SimpleNamespace(
        beta=SimpleNamespace(messages=SimpleNamespace(create=create))))
    return reply


def test_claude_has_room_to_think_and_never_ends_mid_sentence(claude):
    assert claude_client.generate("s", "u", 350) == "Sales rose."
    assert claude.asked[0]["max_tokens"] == 350 + THINKING_ROOM
    claude.stop, claude.text = "max_tokens", CUT
    assert claude_client.generate("s", "u", 350) == "Sales rose 5%."
    claude.text = "Not one whole sen"
    assert claude_client.generate("s", "u", 350) is None      # the next provider is asked


@pytest.fixture
def gemini(monkeypatch):
    reply = SimpleNamespace(stop="STOP", text="Sales rose.", asked=[])

    def generate_content(model, contents, config):
        reply.asked.append((contents, config))
        return SimpleNamespace(text=reply.text, candidates=[
            SimpleNamespace(finish_reason=SimpleNamespace(value=reply.stop))])
    monkeypatch.setattr(gemini_client, "get_client", lambda: SimpleNamespace(
        models=SimpleNamespace(generate_content=generate_content)))
    return reply


def test_gemini_has_room_to_think_and_says_when_it_was_cut_off(gemini):
    assert gemini_client.generate_text(["x"], max_output_tokens=700) == "Sales rose."
    assert gemini.asked[0][1].max_output_tokens == 700 + THINKING_ROOM
    gemini.stop, gemini.text = "MAX_TOKENS", CUT
    assert gemini_client.generate_text(["x"]) == "Sales rose 5%."
    with pytest.raises(CutOff):
        gemini_client.generate_text(["x"], json_mode=True)    # half a document is no use
    gemini.text = None
    with pytest.raises(CutOff):
        gemini_client.generate_text(["x"])


def test_gemini_is_sent_pictures_we_encoded(gemini):
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (30, 20), "white").save(buf, "JPEG")
    gemini_client.generate_text(["read this", gemini_client.photo(buf.getvalue())])
    text, picture = gemini.asked[0][0]
    assert text == "read this" and picture.inline_data.mime_type == "image/jpeg"


@pytest.fixture
def groq(monkeypatch):
    reply = SimpleNamespace(stop="stop", text="Sales rose.", asked=[], error=None)

    def create(**kw):
        reply.asked.append(kw)
        if reply.error:
            raise reply.error
        return SimpleNamespace(choices=[SimpleNamespace(
            finish_reason=reply.stop, message=SimpleNamespace(content=reply.text))])
    monkeypatch.setattr(llm_client, "Groq", lambda api_key: SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    monkeypatch.setattr(config, "llm_privacy_mode", False)
    monkeypatch.setattr(config, "anthropic_api_key", "")
    monkeypatch.setattr(config, "gemini_api_key", "")
    monkeypatch.setattr(config, "local_llm_url", "")
    return reply


def test_groq_is_asked_in_the_way_its_models_expect(groq):
    ai, question = llm_client.LLMClient("k"), [{"role": "user", "content": "hi"}]
    assert ai.chat(question, "s", 350) == "Sales rose."
    asked = groq.asked[0]
    assert asked["model"] == config.llm_model and asked["timeout"]
    assert asked["max_completion_tokens"] > 350 + 500
    assert asked["reasoning_effort"] == "low" and asked["include_reasoning"] is False
    # Options a model does not know make the request fail.
    ai.model = "some/other-model"
    ai.chat(question, "s")
    assert groq.asked[1]["max_completion_tokens"] == config.llm_max_tokens
    assert "reasoning_effort" not in groq.asked[1]
    groq.stop, groq.text = "length", CUT
    assert ai.chat(question, "s", 350) == "Sales rose 5%."


class _Status(Exception):
    def __init__(self, code):
        super().__init__(f"HTTP {code} for account acct_9")
        self.status_code = code


@pytest.mark.parametrize("code, times", [(401, 1), (404, 1), (400, 1), (429, 3), (503, 3)])
def test_a_refusal_that_will_not_change_is_not_asked_again(groq, monkeypatch, code, times):
    """A retired model answers 404 however often it is asked: three tries
    made every chat question wait six seconds for the same error."""
    from tenacity import wait_none
    monkeypatch.setattr(llm_client.LLMClient.chat.retry, "wait", wait_none())
    groq.error = _Status(code)
    with pytest.raises(_Status):
        llm_client.LLMClient("k").chat([{"role": "user", "content": "hi"}])
    assert len(groq.asked) == times


def test_a_local_model_is_read_without_its_thinking(monkeypatch):
    answer = {"choices": [{"finish_reason": "stop", "message": {
        "content": "<think>hmm</think>Sales rose."}}]}

    asked = []

    def answered(req, timeout):
        asked.append(json.loads(req.data))
        return io.BytesIO(json.dumps(answer).encode())
    monkeypatch.setattr(config, "local_llm_url", "http://127.0.0.1:9")
    monkeypatch.setattr(config, "local_llm_model", "m")
    monkeypatch.setattr(local_llm.urllib.request, "build_opener",
                        lambda *a: SimpleNamespace(open=answered))
    assert local_llm.generate("s", "u", 300) == "Sales rose."
    assert asked[0]["max_tokens"] > 1000
    answer["choices"][0] = {"finish_reason": "length", "message": {"content": CUT}}
    assert local_llm.generate("s", "u") == "Sales rose 5%."


# ── failures the operator has to know about ───────────────

@pytest.fixture
def told(monkeypatch):
    out = []
    monkeypatch.setattr(alerts, "record_error", lambda ref, *a: out.append(a))
    return out


def test_a_failing_provider_is_reported_once_an_hour(told, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(replies.time, "monotonic", lambda: now[0])
    gone = _Status(404)
    for _ in range(5):
        provider_failed("Groq", gone)
    assert told == [("AI", "Groq", "", gone)]
    provider_failed("Groq", _Status(401))               # another fault, another report
    provider_failed("Gemini", gone)
    assert len(told) == 3
    now[0] += 3601
    provider_failed("Groq", gone)
    assert len(told) == 4


def test_the_operator_sees_it_on_the_admin_screen(monkeypatch):
    monkeypatch.setattr(alerts, "_post", lambda *a, **k: None)
    provider_failed("Groq", _Status(404))
    newest = alerts.recent_errors()[0]
    assert "HTTP 404" in newest["error"] and "Groq" in json.dumps(newest)


def test_every_way_of_asking_reports_a_failure(told, groq, claude, gemini, monkeypatch):
    import anthropic
    import httpx2
    monkeypatch.setattr(config, "gemini_api_key", "k")
    monkeypatch.setattr(config, "anthropic_api_key", "k")
    down = anthropic.APIConnectionError(request=httpx2.Request("POST", "https://x.test"))
    monkeypatch.setattr(claude_client, "_get", lambda: SimpleNamespace(beta=SimpleNamespace(
        messages=SimpleNamespace(create=lambda **k: (_ for _ in ()).throw(down)))))
    monkeypatch.setattr(gemini_client, "generate_text",
                        lambda *a, **k: (_ for _ in ()).throw(_Status(403)))
    monkeypatch.setattr(config, "groq_api_key", "k")
    groq.error = _Status(404)
    with pytest.raises(replies.NoModelAvailable):
        writer.write("s", [{"role": "user", "content": "u"}], 100)
    assert sorted(a[1] for a in told) == ["Claude", "Gemini", "Groq"]


def test_a_question_nobody_answered_is_not_charged(client, monkeypatch, groq):
    from app.services.accounts import close_account, open_account
    from app.services.credits import credit_store
    from app.services.tokens import issue_token
    monkeypatch.setattr(config, "app_admin_key", "ai-tests-admin-key")
    monkeypatch.setattr(config, "groq_api_key", "k")
    monkeypatch.setattr(config, "require_email_verification", False)
    open_account("asker", "correct-horse-7")
    h = {"Authorization": "Bearer " + issue_token("asker")}
    try:
        ds = client.post("/api/datasets/upload", headers=h, files={
            "file": ("d.csv", b"city,sales\nPune,1\nAgra,2\n", "text/csv")}
        ).json()["meta"]["dataset_id"]
        before = credit_store.balance("asker")
        monkeypatch.setattr(llm_client.LLMClient, "chat", lambda *a, **k: "")
        r = client.post(f"/api/chat/{ds}", headers=h, json={"message": "total sales"})
        assert r.status_code == 503 and "not charged" in r.json()["detail"]
        assert credit_store.balance("asker") == before
    finally:
        close_account("asker")


# ── the models we ask for ─────────────────────────────────

def test_the_key_check_asks_for_the_models_the_app_uses(tmp_path):
    """It asked for a model of its own, which had been shut down: a good key
    was reported as bad, and a retired model of the app's as fine."""
    script = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "scripts", "check_api_keys.py")
    code = ("import runpy, sys; g = runpy.run_path(sys.argv[1]); "
            "print(g['GROQ_MODEL'], g['GEMINI_MODEL'])")
    env = {k: v for k, v in os.environ.items()
           if k not in ("GROQ_MODEL", "LLM_MODEL", "GEMINI_MODEL")}
    out = subprocess.run([sys.executable, "-c", code, script], cwd=tmp_path, env=env,
                         capture_output=True, text=True, timeout=60)
    assert out.stdout.split() == [AppConfig.model_fields["llm_model"].default,
                                  AppConfig.model_fields["gemini_model"].default], out.stderr


def test_models_can_be_changed_without_a_release(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "old/name")
    assert AppConfig().llm_model == "old/name"
    monkeypatch.setenv("GROQ_MODEL", "new/name")
    monkeypatch.setenv("GEMINI_MODEL", "g")
    assert (AppConfig().llm_model, AppConfig().gemini_model) == ("new/name", "g")


def test_the_numeric_libraries_are_told_to_use_one_thread():
    """In a worker thread, where requests run, a model training took three
    times as long with the libraries' own choice of threads."""
    code = "import os, app; print(os.environ['OMP_NUM_THREADS'])"
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for given, expected in ((None, "1"), ("4", "4")):
        env = {k: v for k, v in os.environ.items() if k != "OMP_NUM_THREADS"}
        if given:
            env["OMP_NUM_THREADS"] = given
        out = subprocess.run([sys.executable, "-c", code], cwd=root, env=env,
                             capture_output=True, text=True, timeout=60)
        assert out.stdout.strip() == expected, out.stderr
