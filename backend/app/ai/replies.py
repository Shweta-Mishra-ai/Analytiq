"""
ai/replies.py — what comes back from a language model, or does not.

A model stops at its length limit wherever it happens to be, and current
models count their own thinking, which is not shown, against that limit: a
report summary asked for in 350 tokens could come back as half a sentence or
as nothing. So every request leaves room for the thinking on top of the
length wanted, and a reply that is cut off all the same ends at its last
whole sentence.
"""
from __future__ import annotations

import logging
import re
import secrets
import threading
import time

logger = logging.getLogger(__name__)

# Tokens allowed for thinking, on top of the length asked for. Only what is
# used is paid for.
THINKING_ROOM = 8192


class NoModelAvailable(RuntimeError):
    """No language model did what was asked. The message is for the client;
    `off`: none is set up, so asking again will not help."""

    def __init__(self, message: str, off: bool = False):
        super().__init__(message)
        self.off = off


class CutOff(RuntimeError):
    """The reply reached its length limit, and what there is of it is no use."""


# ── a reply that stopped early ────────────────────────────

# A full stop at the very end of a cut-off text may be the point in "12.5",
# so it counts only with something after it.
_SENTENCE_END = re.compile(
    r"(?<!\bRs)(?<!\bNo)(?<!\bvs)(?<!\bDr)(?<!\bMr)(?<!\bMs)(?<!\bMrs)(?<!\bapprox)"
    r"(?<!e\.g)(?<!i\.e)[.!?।][\"')\]*_]*(?=\s)")
_LEADS_ON = re.compile(r"\s*(?:#.*|\*\*[^*]+\*\*:?\s*|.*:\s*|[-*•]?\s*)")


def whole_sentences(text: str) -> str:
    """A reply that was cut off, back to the end of its last whole sentence
    or list item, without a heading left hanging; "" if there is none."""
    text = text.rstrip()
    cut = max(text.rfind("\n"), 0)
    for m in _SENTENCE_END.finditer(text):
        line = text[text.rfind("\n", 0, m.start()) + 1:m.start()]
        if not line.strip().isdigit():               # "2." opens a list item
            cut = max(cut, m.end())
    lines = text[:cut].split("\n")
    while lines and _LEADS_ON.fullmatch(lines[-1]):
        lines.pop()
    return "\n".join(lines).rstrip()


def without_thinking(text: str) -> str:
    """A reply without the reasoning some open models write into it."""
    return re.sub(r"<think(?:ing)?>.*?(?:</think(?:ing)?>|\Z)", "", text or "",
                  flags=re.DOTALL).strip()


# ── a provider that does not answer ───────────────────────

_HOLD_SEC = 3600
_reported: dict[str, float] = {}
_lock = threading.Lock()


def provider_failed(provider: str, error: BaseException) -> None:
    """Put an AI provider's failure where the operator looks.

    The app works around one, with another provider or plainer text, so a
    key that stopped working or a model its maker had retired showed only in
    the log, and clients got lesser answers for as long as nobody read it.
    Each kind of failure is reported once an hour. Never raises."""
    logger.warning("%s failed: %s: %s", provider, type(error).__name__, error)
    status = getattr(error, "status_code", None) or getattr(error, "code", None) or ""
    kind = f"{provider} {type(error).__name__} {status}"
    now = time.monotonic()
    with _lock:
        last = _reported.get(kind)
        if last is not None and now - last < _HOLD_SEC:
            return
        _reported[kind] = now
    from app.services.alerts import record_error
    record_error(secrets.token_hex(4), "AI", provider, "", error)
