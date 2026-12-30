"""
ai/local_llm.py — an open-source model running on the client's own
hardware, for work that must not leave it.

Two jobs:

1. **Privacy.** A chat question sends the client's column names, sample
   values and computed figures to the model, and a knowledge-base answer
   passages of their documents. For a lot of consulting work that is
   simply not allowed when the model is somebody else's —
   employee records, patient data, anything under an NDA that names a
   third-party processor. Setting LLM_PRIVACY_MODE=1 makes cloud calls
   impossible rather than merely unlikely: they are refused at the client
   layer, not skipped by convention.

2. **Fallback.** When the cloud providers are down, out of quota, or the
   keys are missing, a local model keeps the app working instead of
   returning "No LLM available".

Talks to any OpenAI-compatible /v1/chat/completions endpoint, which is
what Ollama, llama.cpp's server, vLLM, LM Studio and text-generation-webui
all expose. Nothing here is specific to one of them, and no new dependency
is added — it is a plain HTTP POST.

No LLM is ever load-bearing: the engines calculate every finding and
sentence of a dataset's reports themselves. Privacy mode with no local model
is therefore a supported configuration: chat is off, knowledge bases quote
the matching passages, and everything else works as usual.
"""
from __future__ import annotations

import json
import logging
import urllib.error
import urllib.request
from typing import Optional

from app.ai.replies import provider_failed, whole_sentences, without_thinking
from app.config import config

logger = logging.getLogger(__name__)


# Many local models think before they answer too, within the same limit.
# Less room than in the cloud: here every token takes the client's own time.
_THINKING_ROOM = 1024


class LocalLLMError(RuntimeError):
    pass


def is_configured() -> bool:
    return bool(config.local_llm_url and config.local_llm_model)


def privacy_mode() -> bool:
    """True when no client data may be sent to a third-party API."""
    return bool(config.llm_privacy_mode)


def assert_cloud_allowed(provider: str) -> None:
    """Raise if a cloud provider is about to be called in privacy mode.

    Deliberately an exception rather than a silent skip. A silent skip
    means a misconfiguration goes unnoticed; an exception means it shows
    up immediately, which is the correct
    trade-off when the alternative is client data on someone else's
    server.
    """
    if privacy_mode():
        raise LocalLLMError(
            f"LLM_PRIVACY_MODE is on: {provider} was not called and no data "
            f"left this machine. Configure LOCAL_LLM_URL/LOCAL_LLM_MODEL to "
            f"answer on this machine, or turn privacy mode off if this "
            f"dataset may be sent to a third-party API.")


def generate(system: str, user: str, max_tokens: int = 1024,
             temperature: float = 0.2,
             timeout_sec: Optional[float] = None) -> Optional[str]:
    """One completion from the local model, or None if it is unavailable.

    Returns None rather than raising for the ordinary "not configured /
    not running" cases, so callers can fall through to the next provider
    without special-casing.
    """
    if not is_configured():
        return None

    url = config.local_llm_url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": config.local_llm_model,
        "messages": (
            ([{"role": "system", "content": system}] if system else [])
            + [{"role": "user", "content": user}]),
        "temperature": temperature,
        "max_tokens": max_tokens + _THINKING_ROOM,
        "stream": False,
    }
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST")

    timeout = timeout_sec or config.local_llm_timeout_sec
    try:
        # A local model is on localhost or the client's own network, so
        # no proxy: sending it through one would defeat the point of
        # privacy mode.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, ValueError) as e:
        # Not running, too slow, or not a model server at that address.
        provider_failed("Local model", e)
        return None

    try:
        choice = body["choices"][0]
        text = without_thinking(choice["message"]["content"])
        if choice.get("finish_reason") == "length":
            logger.warning("the local model's reply was cut off at its length limit (%s)",
                           max_tokens)
            text = whole_sentences(text)
    except (KeyError, IndexError, TypeError, AttributeError):
        logger.warning("local model response had an unexpected shape: %s",
                       str(body)[:200])
        return None
    return text or None


def status() -> dict:
    """Which models a client's data may be sent to."""
    return {
        "privacy_mode": privacy_mode(),
        "local_configured": is_configured(),
        "local_url": config.local_llm_url if is_configured() else "",
        "local_model": config.local_llm_model if is_configured() else "",
        "cloud_allowed": not privacy_mode(),
    }
