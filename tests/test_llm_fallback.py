"""Gemini quota fallback: 3.1 -> 3.5 -> 2.5 flash-lite, with a cooldown for exhausted models."""

from __future__ import annotations

import time
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai.chat_models import GoogleModelNotFoundError, GoogleRateLimitError

from vacation_agent import llm as llm_mod
from vacation_agent.llm import FallbackChatGoogle, _cooldown_seconds

PER_MINUTE = (
    "Error calling model 'm' (RESOURCE_EXHAUSTED): 429 RESOURCE_EXHAUSTED. Generate content requests "
    "per minute limit exceeded on Free Tier. Please retry in 23.4s."
)
PER_DAY = "429 RESOURCE_EXHAUSTED. Quota exceeded for metric: ..._requests_per_day, requests per day."


@pytest.fixture
def calls(monkeypatch):
    """Patch the real Gemini request: models in ``exhausted`` answer 429, the others reply."""
    state = {"exhausted": {}, "models": [], "kwargs": []}

    async def fake_agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        state["models"].append(self.model)
        state["kwargs"].append(kwargs)
        if self.model in state["exhausted"]:
            raise GoogleRateLimitError(state["exhausted"][self.model])
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=f"from {self.model}"))])

    monkeypatch.setattr(ChatGoogleGenerativeAI, "_agenerate", fake_agenerate)
    llm_mod.reset_cooldowns()
    yield state
    llm_mod.reset_cooldowns()


def make_llm() -> FallbackChatGoogle:
    return FallbackChatGoogle(
        model="gemini-3.1-flash-lite",
        fallback_models=["gemini-3.5-flash-lite", "gemini-2.5-flash-lite"],
        google_api_key="test-key",
    )


async def test_primary_model_used_when_quota_available(calls):
    out = await make_llm().ainvoke([HumanMessage("hi")])
    assert out.content == "from gemini-3.1-flash-lite"
    assert calls["models"] == ["gemini-3.1-flash-lite"]
    # 429 is not retried in place: it goes straight to the next model
    retry = calls["kwargs"][0]["http_options"]["retry_options"]
    assert 429 not in retry["http_status_codes"]


async def test_falls_back_in_order_and_skips_exhausted_model(calls):
    calls["exhausted"]["gemini-3.1-flash-lite"] = PER_MINUTE
    llm = make_llm()
    out = await llm.ainvoke([HumanMessage("hi")])
    assert out.content == "from gemini-3.5-flash-lite"

    calls["exhausted"]["gemini-3.5-flash-lite"] = PER_DAY
    calls["models"].clear()
    out = await llm.ainvoke([HumanMessage("again")])
    assert out.content == "from gemini-2.5-flash-lite"
    # 3.1 is cooling down, so it is not retried before its quota refreshes
    assert calls["models"] == ["gemini-3.5-flash-lite", "gemini-2.5-flash-lite"]


async def test_primary_used_again_after_cooldown(calls, monkeypatch):
    calls["exhausted"]["gemini-3.1-flash-lite"] = PER_MINUTE
    llm = make_llm()
    await llm.ainvoke([HumanMessage("hi")])
    del calls["exhausted"]["gemini-3.1-flash-lite"]
    monkeypatch.setitem(llm_mod._cooldown_until, "gemini-3.1-flash-lite", 0.0)  # cooldown elapsed
    out = await llm.ainvoke([HumanMessage("later")])
    assert out.content == "from gemini-3.1-flash-lite"


async def test_unavailable_model_is_skipped(calls, monkeypatch):
    """A retired model (404) moves on to the next one and is skipped for a day."""

    async def fake_agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        calls["models"].append(self.model)
        if self.model == "gemini-2.5-flash-lite":
            raise GoogleModelNotFoundError("404 NOT_FOUND. no longer available to new users")
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=f"from {self.model}"))])

    monkeypatch.setattr(ChatGoogleGenerativeAI, "_agenerate", fake_agenerate)
    llm = FallbackChatGoogle(
        model="gemini-2.5-flash-lite", fallback_models=["gemini-3.5-flash"], google_api_key="test-key"
    )
    out = await llm.ainvoke([HumanMessage("hi")])
    assert out.content == "from gemini-3.5-flash"
    assert calls["models"] == ["gemini-2.5-flash-lite", "gemini-3.5-flash"]
    assert llm_mod._cooldown_until["gemini-2.5-flash-lite"] - time.time() > 23 * 3600


async def test_raises_when_every_model_is_exhausted(calls):
    for m in ("gemini-3.1-flash-lite", "gemini-3.5-flash-lite", "gemini-2.5-flash-lite"):
        calls["exhausted"][m] = PER_MINUTE
    with pytest.raises(GoogleRateLimitError):
        await make_llm().ainvoke([HumanMessage("hi")])
    assert len(calls["models"]) == 3


def test_cooldown_uses_retry_delay_or_pacific_midnight():
    assert _cooldown_seconds(Exception(PER_MINUTE), 0.0) == pytest.approx(24.4)
    assert _cooldown_seconds(Exception("429 RESOURCE_EXHAUSTED"), 0.0) == 60.0

    pacific = ZoneInfo("America/Los_Angeles")
    now = datetime(2026, 11, 29, 22, 0, tzinfo=pacific).timestamp()
    assert _cooldown_seconds(Exception(PER_DAY), now) == pytest.approx(2 * 3600)
