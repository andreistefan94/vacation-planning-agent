"""LLM factory (Gemini) with quota fallback. Tests swap the model via ``set_llm``.

Free-tier quotas are per model, so the factory returns a ``FallbackChatGoogle`` that tries
``GEMINI_MODEL`` first and then each of ``GEMINI_FALLBACK_MODELS`` in order. A model that answers
429 (RESOURCE_EXHAUSTED) is skipped until its quota is expected to refresh: the server's retry
delay (about a minute) for per-minute limits, the next midnight Pacific time for daily limits.
A model that is not available to the key (404, e.g. retired for new users) is skipped for a day,
and one that stays overloaded (5xx after the in-place retries) for a short while.
"""

from __future__ import annotations

import logging
import re
import time
from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from langchain_core.language_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai.chat_models import GoogleAPIError, GoogleModelNotFoundError, GoogleRateLimitError
from pydantic import Field

from vacation_agent.config import get_settings

log = logging.getLogger(__name__)

_llm: BaseChatModel | None = None

# model name -> epoch seconds until which the model is skipped (its quota is exhausted)
_cooldown_until: dict[str, float] = {}

_DEFAULT_COOLDOWN_S = 60.0
_NOT_FOUND_COOLDOWN_S = 24 * 3600.0
_OVERLOADED_COOLDOWN_S = 30.0
# Errors that move the request to the next model instead of failing it.
_FALLBACK_ERRORS = (GoogleRateLimitError, GoogleModelNotFoundError, GoogleAPIError)
# Retry transient errors in place, but not 429: a quota error goes straight to the next model.
_RETRY_HTTP_OPTIONS = {
    "retry_options": {"attempts": 3, "http_status_codes": [408, 500, 502, 503, 504]},
}


def _cooldown_seconds(error: Exception, now: float) -> float:
    """How long a model should be skipped after this error."""
    if isinstance(error, GoogleModelNotFoundError):
        return _NOT_FOUND_COOLDOWN_S
    if isinstance(error, GoogleAPIError):
        return _OVERLOADED_COOLDOWN_S
    msg = str(error)
    if re.search(r"per ?day", msg, re.IGNORECASE):
        # Daily quotas reset at midnight Pacific time.
        pacific = ZoneInfo("America/Los_Angeles")
        local = datetime.fromtimestamp(now, pacific)
        midnight = datetime.combine(local.date() + timedelta(days=1), datetime.min.time(), pacific)
        return max(midnight.timestamp() - now, _DEFAULT_COOLDOWN_S)
    match = re.search(r"retry in ([\d.]+)\s*s", msg, re.IGNORECASE) or re.search(
        r"retryDelay['\"]?:\s*['\"](\d+(?:\.\d+)?)s", msg
    )
    if match:
        return float(match.group(1)) + 1.0
    return _DEFAULT_COOLDOWN_S


def reset_cooldowns() -> None:
    _cooldown_until.clear()


class FallbackChatGoogle(ChatGoogleGenerativeAI):
    """Gemini chat model that moves to the next model when a model's quota is exhausted.

    ``bind_tools`` / ``with_structured_output`` are inherited unchanged; only the request is
    re-sent with another model name, so every model gets its own model-specific request rules.
    """

    fallback_models: list[str] = Field(default_factory=list)

    def _candidates(self) -> list[str]:
        """Available models in priority order, then the cooled-down ones (soonest first)."""
        chain = list(dict.fromkeys([self.model, *self.fallback_models]))
        now = time.time()
        ready = [m for m in chain if _cooldown_until.get(m, 0.0) <= now]
        cooling = sorted((m for m in chain if m not in ready), key=lambda m: _cooldown_until[m])
        return ready + cooling

    def _for_model(self, model: str) -> ChatGoogleGenerativeAI:
        return self if model == self.model else self.model_copy(update={"model": model})

    def _on_error(self, model: str, error: Exception, remaining: list[str]) -> None:
        now = time.time()
        wait = _cooldown_seconds(error, now)
        _cooldown_until[model] = now + wait
        reason = {
            GoogleRateLimitError: "quota exhausted",
            GoogleModelNotFoundError: "model not available",
        }.get(type(error), "server error")
        nxt = f"switching to {remaining[0]}" if remaining else "no model left"
        log.warning("Gemini %s for %s (skipped for %.0fs); %s", reason, model, wait, nxt)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs: Any):
        kwargs.setdefault("http_options", _RETRY_HTTP_OPTIONS)
        candidates = self._candidates()
        for i, model in enumerate(candidates):
            try:
                return ChatGoogleGenerativeAI._generate(self._for_model(model), messages, stop, run_manager, **kwargs)
            except _FALLBACK_ERRORS as e:
                self._on_error(model, e, candidates[i + 1 :])
                if i == len(candidates) - 1:
                    raise
        raise RuntimeError("no Gemini model configured")  # pragma: no cover - chain is never empty

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs: Any):
        kwargs.setdefault("http_options", _RETRY_HTTP_OPTIONS)
        candidates = self._candidates()
        for i, model in enumerate(candidates):
            try:
                return await ChatGoogleGenerativeAI._agenerate(
                    self._for_model(model), messages, stop, run_manager, **kwargs
                )
            except _FALLBACK_ERRORS as e:
                self._on_error(model, e, candidates[i + 1 :])
                if i == len(candidates) - 1:
                    raise
        raise RuntimeError("no Gemini model configured")  # pragma: no cover - chain is never empty


def get_llm() -> BaseChatModel:
    global _llm
    if _llm is None:
        s = get_settings()
        _llm = FallbackChatGoogle(
            model=s.gemini_model,
            fallback_models=s.gemini_fallback_model_list,
            temperature=s.llm_temperature,
            google_api_key=s.google_api_key or None,
            max_retries=s.llm_max_retries,
            timeout=s.llm_timeout_s,
        )
    return _llm


def set_llm(llm: BaseChatModel | None) -> None:
    global _llm
    _llm = llm


def text_of(content: Any) -> str:
    """Message content as plain text (Gemini may return a list of parts)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return str(content)
