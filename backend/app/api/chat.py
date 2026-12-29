"""
api/chat.py — AI chat over the dataset (mirrors page 9, AI Chat).
Safe tool-calling: the LLM picks a whitelisted tool + params;
no generated code is ever executed.
"""
from __future__ import annotations
import logging

import json
from typing import List

import plotly.io as pio
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, field_validator

from app.ai.llm_client import get_client
from app.ai.prompt_builder import build_chat_system_prompt
from app.ai.replies import provider_failed
from app.ai.response_parser import parse_tool_call
from app.ai.tool_dispatcher import dispatch
from app.config import config
from app.services.credits import charge
from app.services.auth import current_owner
from app.services.dataset_store import store
from app.services.serialize import df_records

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/chat", tags=["chat"])


class ChatMessage(BaseModel):
    role: str = Field(max_length=20)
    content: str = Field(max_length=20_000)


class ChatRequest(BaseModel):
    # Each message is sent to a paid model: an empty one buys nothing and an
    # unlimited one was any size a caller cared to send.
    message: str = Field(min_length=1, max_length=4000)
    history: List[ChatMessage] = Field(default_factory=list, max_length=50)

    @field_validator("message")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Type a question first.")
        return v


def chat_available() -> bool:
    """Whether a model is set up that chat is allowed to use."""
    from app.ai import claude_client, local_llm
    if local_llm.privacy_mode():
        return local_llm.is_configured()
    return bool(claude_client.is_configured() or config.groq_api_key
                or local_llm.is_configured())


_NO_ANSWER = ("The AI model did not answer. Please try again in a few minutes. You were not "
              "charged for this question.")
# Clients read this, not the operator: it says what they can do. The settings
# that would switch chat on are in docs/OPERATIONS.md.
_NOT_ON = ("Chat is not switched on for this workspace. You can ask questions about your data "
           "from your own Claude account instead: see Account, 'Use Analytiq in Claude'.")
_PRIVATE = ("This workspace is in privacy mode: only an AI model of its own may answer, and none "
            "did. No data was sent anywhere.")


def _complete(system: str, messages: list[dict]) -> str:
    """The model's reply, from the first provider this deployment allows that
    gives one. HTTPException 503, in words for the client, when none does;
    why is on the operator's screen.

    The system prompt carries the dataset's schema and sample rows, so this
    is client data leaving the machine. In privacy mode only the local model
    may see it; before, the route called Groq unconditionally and privacy
    mode did not apply to chat at all.
    """
    from app.ai import claude_client, local_llm
    private = local_llm.privacy_mode()

    if not private and claude_client.is_configured():
        text = claude_client.chat(system, messages, max_tokens=config.llm_max_tokens)
        if text:
            return text
    if not private and config.groq_api_key:
        try:
            text = get_client(config.groq_api_key).chat(messages, system)
            if text:
                return text
        except Exception as e:
            # A provider outage, bad key or rate limit used to come back as
            # "Couldn't understand", blaming the user's wording.
            provider_failed("Groq", e)

    transcript = "\n".join(f"{m['role']}: {m['content']}" for m in messages[:-1])
    text = local_llm.generate(
        system, (f"Conversation so far:\n{transcript}\n\n" if transcript else "")
        + f"Current request: {messages[-1]['content']}", max_tokens=config.llm_max_tokens)
    if text:
        return text
    # A configured model that is down was once reported as "not configured",
    # sending people to fix settings that were already right.
    raise HTTPException(503, _PRIVATE if private else
                        _NO_ANSWER if chat_available() else _NOT_ON)


@router.post("/{ds_id}")
def chat(ds_id: str, req: ChatRequest, owner: str = Depends(current_owner),
         _charged: None = Depends(charge("chat"))):
    df = store.get_df(owner, ds_id)
    if df is None:
        raise HTTPException(404, "Dataset not found")
    system = build_chat_system_prompt(df)

    # Carry prior turns so follow-ups ("now split that by region") resolve
    # correctly instead of every message being answered in isolation.
    # Bounded window keeps prompt size predictable.
    history_msgs = [
        {"role": m.role, "content": m.content}
        for m in req.history[-8:]
        if m.role in ("user", "assistant") and m.content.strip()
    ]
    messages = history_msgs + [{"role": "user", "content": req.message}]

    raw = _complete(system, messages)
    parsed = parse_tool_call(raw)
    if not parsed:
        return {"text": "I couldn't work out an analysis for that. Try naming the columns, "
                        "for example \"total amount by region as a bar chart\".",
                "figure": None, "table": None}

    result = dispatch(df, parsed["tool"], parsed["params"],
                      parsed.get("explanation", ""))

    if not result.success:
        return {"text": f"That didn't work: {result.error}", "figure": None, "table": None,
                "tool": parsed["tool"]}

    resp: dict = {
        # The answer from the data when there is one. The model's own line
        # is written before the analysis runs, so it can only announce what
        # is coming ("Here is a chart that will help you understand…").
        "text": (result.text_output or parsed.get("explanation", "")).strip(),
        "figure": None,
        "table": None,
        "tool": parsed["tool"],
    }
    if result.figure is not None:
        resp["figure"] = json.loads(pio.to_json(result.figure))
    if result.dataframe is not None:
        resp["table"] = df_records(result.dataframe, 50)
    return resp
