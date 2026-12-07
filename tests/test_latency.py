"""Latency bounds: a resumed turn must not wait on slow LLM calls (the judge's runner times out at 60 s)."""

from __future__ import annotations

import asyncio
import time
from datetime import date

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from vacation_agent.conversation import quick_decision
from vacation_agent.graph import orchestrator
from vacation_agent.graph import planning as P
from vacation_agent.graph.search import tool_loop
from vacation_agent.llm import set_llm


class SlowLLM(BaseChatModel):
    """Answers only after ``delay`` seconds, like a Gemini latency spike."""

    delay: float = 5.0

    @property
    def _llm_type(self) -> str:
        return "slow"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        raise NotImplementedError

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        await asyncio.sleep(self.delay)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="late"))])

    def bind_tools(self, tools, **kwargs):
        return self


OPTIONS = ["Rome (IT)", "Milan (IT)", "Venice (IT)"]


@pytest.mark.parametrize(
    ("answer", "action", "index"),
    [
        ("Aleg prima variantă propusă.", "select", 0),
        ("a doua", "select", 1),
        ("Varianta 3, te rog", "select", 2),
        ("Da, aprob.", "approve", None),
        ("Da, accept depășirea bugetului, continuă.", "approve", None),
    ],
)
def test_unambiguous_answers_are_decided_in_code(answer, action, index):
    decision = quick_decision(answer, OPTIONS)
    assert decision is not None
    assert (decision.action, decision.option_index) == (action, index)


@pytest.mark.parametrize(
    "answer",
    [
        "Nu, nu adăuga nimic în calendar.",  # negation: may mean "approve without calendar"
        "Prima, dar pe 20 decembrie",  # pick + modification
        "Aleg prima variantă dar cu alt hotel",
        "nu prima, a doua",
        "Da, dar cu buget de 3000 EUR",
        "Vreau ceva mai ieftin",
    ],
)
def test_nuanced_answers_go_to_the_llm(answer):
    assert quick_decision(answer, OPTIONS) is None


async def test_resume_with_ordinal_answer_skips_the_llm(monkeypatch):
    async def no_llm(*args, **kwargs):
        raise AssertionError("the LLM must not be called for an unambiguous answer")

    monkeypatch.setattr(orchestrator, "interpret_decision", no_llm)
    payload = {"kind": "destination", "question": "Pe care îl alegeți?", "options": OPTIONS}
    decision = await orchestrator.decide("Aleg prima variantă propusă.", payload)
    assert (decision.action, decision.option_index) == ("select", 0)


async def test_search_loop_stops_at_its_time_budget():
    set_llm(SlowLLM(delay=5))
    started = time.monotonic()
    run = await tool_loop("system", "task", {}, budget_s=0.2)
    assert time.monotonic() - started < 2
    assert run.llm_failed and not run.calls  # the required searches then run deterministically


async def test_itinerary_falls_back_to_template_when_llm_is_slow(monkeypatch):
    from vacation_agent.config import get_settings

    monkeypatch.setattr(get_settings(), "itinerary_llm_budget_s", 0.2)
    set_llm(SlowLLM(delay=5))
    flight = {
        "flight_number": "XX1",
        "departure_at": "2026-12-18T09:00:00",
        "arrival_at": "2026-12-18T11:00:00",
        "total_price": 300.0,
        "price_per_person": 150.0,
    }
    variant = {
        "outbound": flight,
        "inbound": {**flight, "departure_at": "2026-12-21T12:00:00", "arrival_at": "2026-12-21T14:00:00"},
        "hotel": {"name": "Hotel Test", "total_price": 400.0, "price_per_night": 133.33},
    }
    started = time.monotonic()
    programme = await P.generate_program(
        variant, {"adults": 2}, None, [], [], date(2026, 12, 18), date(2026, 12, 21), "Rome"
    )
    assert time.monotonic() - started < 2
    assert programme.attempts == 3 and "Hotel Test" in programme.text  # deterministic template
