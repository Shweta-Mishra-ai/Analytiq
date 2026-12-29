"""
ai/llm_client.py — Analytiq
MERGED v2: Existing Groq client preserved + Google Gemini added.

Existing behaviour (unchanged):
  - LLMClient(api_key) constructor
  - chat(messages, system) with tenacity retry
  - chat_safe(messages, system, fallback)
  - config.settings used for model/temperature/max_tokens/timeout

New additions:
  - chat_task(system, user, task) — routes chart→Groq, summary→Gemini
  - status() — provider availability
  - get_client() — module-level singleton helper
  - Gemini loaded from GEMINI_API_KEY secret (optional)
"""

import logging
import os

from groq import Groq
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception,
)
from app.config import config
from app.ai import gemini_client, local_llm
from app.ai.replies import provider_failed, whole_sentences

logger = logging.getLogger(__name__)

# Groq counts the longest reply a request allows against the account's tokens
# per minute, used or not, so the room for thinking is kept small there and
# the model is asked to think briefly.
_GROQ_THINKING_ROOM = 1024


def _worth_retrying(e: BaseException) -> bool:
    """Not a decision of ours (privacy mode), nor an answer that stays the
    same however often it is asked: a refused key, a retired model."""
    status = getattr(e, "status_code", None)
    return not isinstance(e, local_llm.LocalLLMError) and (
        status is None or status in (408, 409, 429) or status >= 500)


# ── Task → provider routing ───────────────────────────────
TASK_ROUTING = {
    "chart_analysis":    "groq",
    "narrative":         "groq",
    "json_output":       "groq",
    "executive_summary": "gemini",
    "insight":           "gemini",
    "root_cause":        "gemini",
    "story":             "gemini",
    "default":           "groq",
}


class LLMClient:

    def __init__(self, api_key: str):
        # ── Existing Groq setup — unchanged ──────────────
        self._client = Groq(api_key=api_key)
        self.model   = config.llm_model
        self._gemini_model = config.gemini_model

    # ─────────────────────────────────────────────────────
    #  EXISTING METHODS — completely unchanged
    #  All other files continue working with no changes
    # ─────────────────────────────────────────────────────

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception(_worth_retrying),
        reraise=True,
    )
    def chat(self, messages: list, system: str = "") -> str:
        """Groq chat. Refuses in privacy mode — this is client data."""
        from app.ai.local_llm import assert_cloud_allowed
        assert_cloud_allowed("Groq")
        full = []
        if system:
            full.append({"role": "system", "content": system})
        full.extend(messages)
        return self._ask(full, config.llm_max_tokens, config.llm_temperature)

    def _ask(self, messages: list, max_tokens: int, temperature: float) -> str:
        """Groq's reply; `max_tokens` is the length wanted for the reply
        itself. Raises on any failure."""
        thinks = "gpt-oss" in self.model
        resp = self._client.chat.completions.create(
            messages=messages, model=self.model, temperature=temperature,
            max_completion_tokens=max_tokens + (_GROQ_THINKING_ROOM if thinks else 0),
            timeout=config.llm_timeout_sec,
            **({"reasoning_effort": "low", "include_reasoning": False} if thinks else {}))
        choice = resp.choices[0]
        text = (choice.message.content or "").strip()
        if getattr(choice, "finish_reason", None) == "length":
            logger.warning("Groq's reply was cut off at its length limit (%s)", max_tokens)
            text = whole_sentences(text)
        return text

    def chat_safe(
        self,
        messages: list,
        system:   str = "",
        fallback: str = '{"tool":"none","params":{},"explanation":"Unable to process."}',
    ) -> str:
        """Existing safe wrapper — unchanged."""
        try:
            return self.chat(messages, system)
        except Exception as e:
            logger.error(f"LLM failed: {e}")
            return fallback

    # ─────────────────────────────────────────────────────
    #  NEW METHODS — for report_narrator.py only
    #  Does NOT affect any existing code
    # ─────────────────────────────────────────────────────

    def chat_task(
        self,
        system:     str,
        user:       str,
        task:       str = "default",
        max_tokens: int = 400,
        force:      str = "",
    ) -> str | None:
        """
        Route request to best provider by task type.
        chart_analysis → Groq  (fast)
        executive_summary → Gemini (deep reasoning), Groq fallback
        Returns text or None — caller should use rule-based fallback on None.
        """
        from app.ai import local_llm

        provider = force or TASK_ROUTING.get(task, "groq")
        order    = (["gemini", "groq"] if provider == "gemini"
                    else ["groq", "gemini"])
        # A local model runs on the client's own hardware, so it is both
        # the only permitted provider under privacy mode and a working
        # fallback when the cloud providers are down or out of quota.
        from app.ai import claude_client
        if claude_client.is_configured() and not force:
            order = ["claude"] + order
        if local_llm.privacy_mode():
            order = ["local"]
        elif local_llm.is_configured():
            order = order + ["local"]

        for prov in order:
            try:
                if prov == "local":
                    result = local_llm.generate(system, user, max_tokens)
                elif prov == "claude":
                    result = claude_client.generate(system, user, max_tokens)
                elif prov == "groq":
                    result = self._groq_report(system, user, max_tokens)
                elif prov == "gemini" and gemini_client.is_configured():
                    result = self._gemini(system, user, max_tokens)
                else:
                    continue
                if result and result.strip():
                    return result.strip()
            except Exception as e:
                logger.warning(f"[{prov}] task={task} failed: {e}")
                continue

        return None

    def status(self) -> dict:
        from app.ai import claude_client
        return {
            **claude_client.status(),
            "groq":         True,
            "gemini":       gemini_client.is_configured(),
            "groq_model":   self.model,
            "gemini_model": self._gemini_model,
        }

    # ─────────────────────────────────────────────────────
    #  PRIVATE HELPERS
    # ─────────────────────────────────────────────────────

    def _groq_report(self, system: str, user: str,
                     max_tokens: int) -> str | None:
        """
        Simple Groq call for report tasks.
        Uses low temperature to reduce hallucination.
        No tenacity retry — fast fail preferred for reports.
        """
        from app.ai.local_llm import assert_cloud_allowed
        assert_cloud_allowed("Groq")
        try:
            return self._ask([{"role": "system", "content": system},
                              {"role": "user", "content": user}], max_tokens, 0.15)
        except Exception as e:
            provider_failed("Groq", e)
            return None

    def _gemini(self, system: str, user: str,
                max_tokens: int) -> str | None:
        if not gemini_client.is_configured():
            return None
        try:
            return gemini_client.generate_text(
                [user], system=system, max_output_tokens=max_tokens,
                timeout_sec=60)
        except Exception as e:
            provider_failed("Gemini", e)
            return None

    @staticmethod
    def _load_secret(key: str) -> str:
        return os.environ.get(key, "").strip()


# ─────────────────────────────────────────────────────────
#  SINGLETON — used by report_narrator.py
# ─────────────────────────────────────────────────────────

_instance: LLMClient | None = None


def get_client(api_key: str = "") -> LLMClient:
    """Get or create singleton. Used by report_narrator.py."""
    global _instance
    if _instance is None:
        key = api_key or _load_groq_key()
        _instance = LLMClient(api_key=key)
    return _instance


def _load_groq_key() -> str:
    return os.environ.get("GROQ_API_KEY", "").strip()
