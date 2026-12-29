"""
ai/llm_client.py — Groq. ai/writer.py decides when it is asked.
"""

import logging

from groq import Groq
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception,
)
from app.config import config
from app.ai import local_llm
from app.ai.replies import whole_sentences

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


class LLMClient:

    def __init__(self, api_key: str):
        self._client = Groq(api_key=api_key)
        self.model   = config.llm_model

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception(_worth_retrying),
        reraise=True,
    )
    def chat(self, messages: list, system: str = "", max_tokens: int = 0) -> str:
        """The reply to a conversation; `max_tokens` is the length wanted for
        the reply itself. Raises on any failure, and in privacy mode: this is
        client data."""
        local_llm.assert_cloud_allowed("Groq")
        max_tokens = max_tokens or config.llm_max_tokens
        thinks = "gpt-oss" in self.model
        resp = self._client.chat.completions.create(
            messages=([{"role": "system", "content": system}] if system else []) + messages,
            model=self.model, temperature=config.llm_temperature,
            max_completion_tokens=max_tokens + (_GROQ_THINKING_ROOM if thinks else 0),
            timeout=config.llm_timeout_sec,
            **({"reasoning_effort": "low", "include_reasoning": False} if thinks else {}))
        choice = resp.choices[0]
        text = (choice.message.content or "").strip()
        if getattr(choice, "finish_reason", None) == "length":
            logger.warning("Groq's reply was cut off at its length limit (%s)", max_tokens)
            text = whole_sentences(text)
        return text


_instance: LLMClient | None = None
_instance_key = ""


def get_client() -> LLMClient:
    """The client for the key in the settings."""
    global _instance, _instance_key
    if _instance is None or _instance_key != config.groq_api_key:
        _instance, _instance_key = LLMClient(config.groq_api_key), config.groq_api_key
    return _instance
