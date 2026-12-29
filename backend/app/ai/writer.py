"""
ai/writer.py — which AI models this server may use, and text from them.

Which providers are asked, in what order, and that privacy mode allows only
the local model, is decided here and nowhere else. It was written out three
times before: chat's copy left privacy mode out and sent data to the cloud,
and never tried Gemini, so a server with only that key had no chat.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence

from app.ai import claude_client, gemini_client, llm_client, local_llm
from app.ai.replies import NoModelAvailable, provider_failed
from app.config import config

logger = logging.getLogger(__name__)

Messages = List[Dict[str, str]]          # {"role": "user" | "assistant", "content": …}

# A question about a dataset, answered while somebody waits.
CHAT = ("Claude", "Groq", "Gemini", "Local model")
# Clients' own contracts and reports: a model on the server's own network
# first, when there is one.
DOCUMENTS = ("Local model", "Claude", "Gemini", "Groq")

_PRIVATE = ("This workspace uses only an AI model of its own, and none answered. No data was "
            "sent anywhere.")
_OFF = "No AI model is switched on for this workspace."
_NO_ANSWER = "The AI model did not answer. Please try again in a few minutes."


def _as_one(messages: Messages) -> str:
    """A conversation as one text, for a model that takes a single prompt."""
    earlier = "\n".join(f"{m['role']}: {m['content']}" for m in messages[:-1])
    latest = messages[-1]["content"]
    return (f"Conversation so far:\n{earlier}\n\nCurrent request: {latest}" if earlier
            else latest)


def _ready(provider: str) -> bool:
    if provider == "Local model":
        return local_llm.is_configured()
    if local_llm.privacy_mode():
        return False
    return {"Claude": claude_client.is_configured, "Gemini": gemini_client.is_configured,
            "Groq": lambda: bool(config.groq_api_key)}[provider]()


def _ask(provider: str, system: str, messages: Messages, max_tokens: int,
         effort: str) -> Optional[str]:
    if provider == "Claude":
        return claude_client.chat(system, messages, max_tokens=max_tokens, effort=effort)
    if provider == "Groq":
        return llm_client.get_client().chat(messages, system, max_tokens)
    if provider == "Gemini":
        return gemini_client.generate_text([_as_one(messages)], system=system,
                                           max_output_tokens=max_tokens, timeout_sec=60)
    return local_llm.generate(system, _as_one(messages), max_tokens=max_tokens)


def available() -> bool:
    """Whether a model is set up that this server may use."""
    return any(_ready(p) for p in CHAT)


def need_picture_reader() -> None:
    """NoModelAvailable when no model here may look at pictures and videos;
    only Gemini does."""
    if not _ready("Gemini"):
        logger.info("a picture or video was refused: no GEMINI_API_KEY, or LLM_PRIVACY_MODE is on")
        raise NoModelAvailable("Reading pictures and videos is not switched on for this "
                               "workspace.", off=True)


def write(system: str, messages: Messages, max_tokens: int, order: Sequence[str] = CHAT,
          effort: str = "low") -> str:
    """The reply of the first provider that gives one. `max_tokens` is the
    length wanted for the reply itself. NoModelAvailable, in words for the
    client, when none does; why is on the operator's screen."""
    for provider in order:
        if not _ready(provider):
            continue
        try:
            text = (_ask(provider, system, messages, max_tokens, effort) or "").strip()
        except Exception as e:
            provider_failed(provider, e)
            continue
        if text:
            return text
    if local_llm.privacy_mode():
        logger.warning("LLM_PRIVACY_MODE is on and no local model answered (LOCAL_LLM_URL)")
        raise NoModelAvailable(_PRIVATE)
    raise NoModelAvailable(_NO_ANSWER) if available() else NoModelAvailable(_OFF, off=True)
