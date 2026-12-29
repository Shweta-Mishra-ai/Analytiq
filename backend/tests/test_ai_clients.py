"""
tests/test_ai_clients.py — coverage for ai/gemini_client.py and
ai/llm_client.py, neither of which had any tests.

These are the modules where the "dead model" bug lived: `llm_client`
hardcoded its own Gemini model name (a different, already-shut-down one)
instead of reading config, so every AI call 404'd against Google while
the app reported no error. The regression tests here lock in the two
properties that prevent a repeat:

  * model names come from config, never from a literal in the call site
  * a hung network call is bounded by our own wall-clock deadline rather
    than trusting the SDK's unreliable timeout

No network access and no API key required — the SDK boundary is faked.
"""
from __future__ import annotations

import re
import time
from pathlib import Path

import pytest

from app.ai import gemini_client
from app.config import config


# ══════════════════════════════════════════════════════════
#  Unconfigured behaviour — must degrade, not explode
# ══════════════════════════════════════════════════════════

@pytest.fixture()
def no_gemini_key(monkeypatch):
    monkeypatch.setattr(config, "gemini_api_key", "", raising=False)
    monkeypatch.setattr(gemini_client, "_client", None, raising=False)
    monkeypatch.setattr(gemini_client, "_client_key", None, raising=False)


def test_is_configured_reflects_key(monkeypatch):
    monkeypatch.setattr(config, "gemini_api_key", "", raising=False)
    assert gemini_client.is_configured() is False
    monkeypatch.setattr(config, "gemini_api_key", "fake-key", raising=False)
    assert gemini_client.is_configured() is True


def test_get_client_returns_none_without_key(no_gemini_key):
    assert gemini_client.get_client() is None


def test_generate_text_raises_without_key(no_gemini_key):
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        gemini_client.generate_text(["hello"])


def test_upload_file_raises_without_key(no_gemini_key):
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        gemini_client.upload_file("/tmp/whatever.mp4")


def test_embed_returns_none_without_key(no_gemini_key):
    """embed() must return None rather than raise — callers fall back to
    the local hashing embedder, so raising here would break RAG ingest
    for every user without a Gemini key."""
    assert gemini_client.embed(["some text"]) is None


def test_delete_file_never_raises_without_key(no_gemini_key):
    gemini_client.delete_file("files/abc123")  # must not raise


def test_embed_returns_none_when_underlying_call_fails(monkeypatch):
    monkeypatch.setattr(config, "gemini_api_key", "fake-key", raising=False)
    monkeypatch.setattr(gemini_client, "get_client", lambda: object())
    monkeypatch.setattr(gemini_client, "_run_with_hard_timeout",
                        lambda fn, t: (_ for _ in ()).throw(RuntimeError("boom")))
    assert gemini_client.embed(["text"]) is None


# ══════════════════════════════════════════════════════════
#  Hard timeout — the actual safety mechanism
# ══════════════════════════════════════════════════════════

def test_hard_timeout_returns_value_on_success():
    assert gemini_client._run_with_hard_timeout(lambda: "done", timeout_sec=5) == "done"


def test_hard_timeout_propagates_original_exception():
    def _boom():
        raise ValueError("inner failure")
    with pytest.raises(ValueError, match="inner failure"):
        gemini_client._run_with_hard_timeout(_boom, timeout_sec=5)


def test_hard_timeout_gives_up_on_a_hanging_call():
    """The core guarantee: a call that never returns must not hang the
    worker thread serving the request. Without this the SDK's own
    unreliable timeout could stall a request indefinitely."""
    started = time.monotonic()
    with pytest.raises(TimeoutError, match="timed out"):
        gemini_client._run_with_hard_timeout(lambda: time.sleep(30), timeout_sec=0.5)
    elapsed = time.monotonic() - started
    assert elapsed < 5, f"timeout was not enforced promptly (took {elapsed:.1f}s)"


# ══════════════════════════════════════════════════════════
#  Model names must come from config (the dead-model bug)
# ══════════════════════════════════════════════════════════

class _FakeModels:
    def __init__(self):
        self.model_used = None

    def generate_content(self, model, contents, config):  # noqa: A002
        self.model_used = model
        self.config_used = config
        class _R:
            text = "fake response"
        return _R()


class _FakeClient:
    def __init__(self):
        self.models = _FakeModels()


def test_get_client_caches_the_same_instance(monkeypatch):
    """A new genai.Client per call would re-open connections on every
    request; the module caches one per key."""
    built = []

    class _Genai:
        @staticmethod
        def Client(api_key):
            built.append(api_key)
            return object()

    monkeypatch.setattr(config, "gemini_api_key", "key-one", raising=False)
    monkeypatch.setattr(gemini_client, "_client", None, raising=False)
    monkeypatch.setattr(gemini_client, "_client_key", None, raising=False)
    monkeypatch.setitem(__import__("sys").modules, "google", type(
        "M", (), {"genai": _Genai})())

    first = gemini_client.get_client()
    second = gemini_client.get_client()
    assert first is second
    assert built == ["key-one"], "client should be constructed exactly once"


def test_get_client_rebuilds_when_the_key_changes(monkeypatch):
    """Regression: the cached client is keyed on the API key, so rotating
    GEMINI_API_KEY takes effect immediately. If this branch broke, a key
    rotation would silently keep using the old (possibly revoked) key."""
    built = []

    class _Genai:
        @staticmethod
        def Client(api_key):
            built.append(api_key)
            return object()

    monkeypatch.setattr(gemini_client, "_client", None, raising=False)
    monkeypatch.setattr(gemini_client, "_client_key", None, raising=False)
    monkeypatch.setitem(__import__("sys").modules, "google", type(
        "M", (), {"genai": _Genai})())

    monkeypatch.setattr(config, "gemini_api_key", "key-one", raising=False)
    first = gemini_client.get_client()
    monkeypatch.setattr(config, "gemini_api_key", "key-two", raising=False)
    second = gemini_client.get_client()

    assert first is not second
    assert built == ["key-one", "key-two"]


def test_generate_text_uses_configured_model(monkeypatch):
    fake = _FakeClient()
    monkeypatch.setattr(config, "gemini_api_key", "fake-key", raising=False)
    monkeypatch.setattr(config, "gemini_model", "gemini-test-model", raising=False)
    monkeypatch.setattr(gemini_client, "get_client", lambda: fake)

    out = gemini_client.generate_text(["hi"], system="be brief")
    assert out == "fake response"
    assert fake.models.model_used == "gemini-test-model", (
        "generate_text must send config.gemini_model — a hardcoded model "
        "name is exactly the bug that made every Gemini call 404")


def test_generate_text_sends_no_deprecated_sampling_parameters(monkeypatch):
    # Gemini 3.6 ignores temperature/top_p/top_k and later models reject
    # them with HTTP 400 — sending one is dead weight now and an outage on
    # the next model upgrade.
    fake = _FakeClient()
    monkeypatch.setattr(config, "gemini_api_key", "fake-key", raising=False)
    monkeypatch.setattr(gemini_client, "get_client", lambda: fake)
    gemini_client.generate_text(["hi"], system="s", json_mode=True)
    cfg = fake.models.config_used
    for name in ("temperature", "top_p", "top_k"):
        assert getattr(cfg, name, None) is None, name


AI_DIR = Path(__file__).resolve().parent.parent / "app" / "ai"
_MODEL_LITERAL = re.compile(r'["\'](gemini-[\w.\-]+|text-embedding-\d+)["\']')


def test_no_hardcoded_model_names_in_ai_modules():
    """Regression: model identifiers must live in config.py only. A
    literal in a call site is how llm_client ended up pinned to a
    different, already-retired model than the configured one."""
    offenders = []
    for path in sorted(AI_DIR.glob("*.py")):
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith("#") or stripped.startswith("*"):
                continue  # commentary about retired models is fine
            if _MODEL_LITERAL.search(line):
                offenders.append(f"app/ai/{path.name}:{i}: {stripped}")
    assert not offenders, (
        "Hardcoded model name(s) outside config.py:\n" + "\n".join(offenders))
