"""Trip search: flights, hotels, weather and guide passages for one destination and period.

One bounded tool-calling loop: the LLM selects the searches (with arguments) and ``execute_tools``
runs them, in parallel when the model issues several calls in one step. Afterwards every search
the plan needs and the model skipped is run deterministically, so the result never depends on the
model's choices:

- flights in both directions (retried with ±1 day if a direction has no offers);
- the hotel list for the city, then prices/availability for up to ``MAX_HOTEL_IDS`` hotels;
- the weather forecast and two guide lookups for the daily programme.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool

from vacation_agent.config import get_settings
from vacation_agent.llm import get_llm, text_of
from vacation_agent.rag.retriever import RAG_TOOLS
from vacation_agent.tools.runner import ToolRequest, execute_tools
from vacation_agent.tools.travel import (
    MAX_HOTEL_IDS,
    hotel_offers_tool,
    list_hotels_tool,
    search_flights_tool,
    weather_tool,
)

log = logging.getLogger(__name__)

AGENT = "search"
SEARCH_TOOLS: dict[str, BaseTool] = {
    t.name: t for t in (search_flights_tool, list_hotels_tool, hotel_offers_tool, weather_tool)
} | RAG_TOOLS

SYSTEM = f"""You run the searches for a vacation plan. Use only the codes, dates and coordinates given.
Step 1, all in parallel:
- search_flights for the outbound flight (origin -> destination on the departure date) AND for the
  return flight (destination -> origin on the return date);
- list_hotels_in_city for the destination city code;
- get_weather_forecast for the destination coordinates and the start date;
- search_travel_guide 2-3 times for the destination city, with English queries that help plan the days
  (main sights and districts; getting around / from the airport; family tips if children travel).
Step 2: get_hotel_offers for up to {MAX_HOTEL_IDS} of the returned hotel ids, with the exact dates and guests.
If a flight search returns no offers, retry it once with the day before or after.
Never make up hotel ids. Prices, opening hours and weather never come from the guides.
When done, answer with one short sentence (no invented prices)."""

ROOM_RANK = {"STANDARD": 0, "SUPERIOR": 1, "DELUXE": 2, "SUITE": 3}


@dataclass
class ToolCallRecord:
    name: str
    args: dict[str, Any]
    result: Any


@dataclass
class ToolLoopRun:
    messages: list[BaseMessage] = field(default_factory=list)
    calls: list[ToolCallRecord] = field(default_factory=list)
    final_text: str = ""
    llm_failed: bool = False
    agent: str = AGENT

    async def run_requests(self, requests: list[ToolRequest], tools: dict[str, BaseTool], thought: str = ""):
        batch = await execute_tools(requests, tools, agent=self.agent, thought=thought)
        self.messages.extend(batch.messages)
        for req in requests:
            self.calls.append(ToolCallRecord(req.name, req.args, batch.results[req.id]))
        return batch


async def tool_loop(
    system: str,
    task: str,
    tools: dict[str, BaseTool],
    max_steps: int = 4,
    budget_s: float | None = None,
    agent: str = AGENT,
) -> ToolLoopRun:
    """Let the LLM select tool calls; LLM steps share a time budget (tool batches are never cut off).

    When the budget runs out the loop stops like an LLM failure, and the caller's deterministic
    guarantees take over (required searches, default variants, the itinerary template).
    """
    run = ToolLoopRun(agent=agent)
    try:
        llm = get_llm().bind_tools(list(tools.values()))
    except Exception:  # noqa: BLE001 - e.g. a fake model without tool support
        run.llm_failed = True
        return run
    budget = get_settings().search_llm_budget_s if budget_s is None else budget_s
    deadline = time.monotonic() + budget
    convo: list[BaseMessage] = [SystemMessage(content=system), HumanMessage(content=task)]
    for _ in range(max_steps):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            log.warning("%s: LLM time budget (%.0fs) used up; continuing deterministically", agent, budget)
            run.llm_failed = True
            break
        try:
            ai = await asyncio.wait_for(llm.ainvoke(convo), timeout=remaining)
        except TimeoutError:
            log.warning("%s: LLM step exceeded the %.0fs budget; continuing deterministically", agent, budget)
            run.llm_failed = True
            break
        except Exception:  # noqa: BLE001
            log.exception("%s LLM call failed", agent)
            run.llm_failed = True
            break
        if not getattr(ai, "tool_calls", None):
            run.final_text = text_of(ai.content)
            break
        requests = [
            ToolRequest(name=tc["name"], args=tc.get("args") or {}, **({"id": tc["id"]} if tc.get("id") else {}))
            for tc in ai.tool_calls
        ]
        batch = await run.run_requests(requests, tools, thought=text_of(ai.content))
        # Feed back the model's own message (keeps provider metadata such as thought signatures)
        # and the final result of each call (after any retry).
        convo.append(ai)
        convo.extend(
            ToolMessage(
                content=json.dumps(batch.results[r.id], ensure_ascii=False, default=str)[:6000],
                tool_call_id=r.id,
                name=r.name,
            )
            for r in requests
        )
    return run


# ------------------------------------------------------------------ result extraction


def _ok_results(run: ToolLoopRun, name: str):
    for call in run.calls:
        if call.name == name and isinstance(call.result, dict) and call.result.get("ok"):
            yield call


def _flight_offers(run: ToolLoopRun, origin: str, destination: str) -> list[dict[str, Any]]:
    offers: dict[str, dict[str, Any]] = {}
    for call in _ok_results(run, "search_flights"):
        if (
            str(call.args.get("origin_iata", "")).upper() == origin
            and str(call.args.get("destination_iata", "")).upper() == destination
        ):
            for o in call.result.get("offers", []):
                offers[f"{o['flight_number']}|{o['departure_at']}"] = o
    return sorted(offers.values(), key=lambda o: o["total_price"])


def _hotels(run: ToolLoopRun) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    hotels = {h["hotel_id"]: h for c in _ok_results(run, "list_hotels_in_city") for h in c.result.get("hotels", [])}
    offers = {o["hotel_id"]: o for c in _ok_results(run, "get_hotel_offers") for o in c.result.get("offers", [])}
    return list(hotels.values()), list(offers.values())


def _weather(run: ToolLoopRun) -> dict[str, Any] | None:
    return next((c.result for c in _ok_results(run, "get_weather_forecast")), None)


def _guide(run: ToolLoopRun) -> list[dict[str, Any]]:
    passages = {
        (r["section"], r["text"][:80]): r
        for c in _ok_results(run, "search_travel_guide")
        for r in c.result.get("results", [])
    }
    return list(passages.values())


def _errors(run: ToolLoopRun, name: str) -> list[str]:
    return [
        str(c.result.get("error"))
        for c in run.calls
        if c.name == name and isinstance(c.result, dict) and c.result.get("ok") is False
    ]


# ------------------------------------------------------------------ search


@dataclass
class SearchResult:
    transport: dict[str, Any]  # status, outbound, inbound, notes
    accommodation: dict[str, Any]  # status, offers (available only), hotels_checked, notes
    activities: dict[str, Any]  # weather, guide, notes
    messages: list[BaseMessage]


async def run_search(
    origin: dict[str, Any],
    dest: dict[str, Any],
    start: date,
    end: date,
    adults: int,
    children: int,
    constraints: list[str],
) -> SearchResult:
    o_iata, d_iata, city = origin["iata"].upper(), dest["iata"].upper(), dest["city_name"]
    run = await tool_loop(
        SYSTEM,
        f"origin={o_iata}, destination={d_iata} ({city}), departure_date={start}, return_date={end}, "
        f"adults={adults}, children={children}, latitude={dest['latitude']}, longitude={dest['longitude']}\n"
        f"Traveller preferences: {'; '.join(constraints) or 'none'}",
        SEARCH_TOOLS,
    )

    def flights(o: str, d: str, day: date) -> ToolRequest:
        args = {"origin_iata": o, "destination_iata": d, "departure_date": str(day), "adults": adults}
        return ToolRequest("search_flights", {**args, "children": children})

    # Guarantee 1: every independent search the model skipped, in one parallel batch.
    required: list[ToolRequest] = []
    if not _flight_offers(run, o_iata, d_iata):
        required.append(flights(o_iata, d_iata, start))
    if not _flight_offers(run, d_iata, o_iata):
        required.append(flights(d_iata, o_iata, end))
    if not _hotels(run)[0]:
        required.append(ToolRequest("list_hotels_in_city", {"city_code": d_iata}))
    if _weather(run) is None:
        weather_args = {"latitude": dest["latitude"], "longitude": dest["longitude"], "start_date": str(start)}
        required.append(ToolRequest("get_weather_forecast", weather_args))
    if not any(c.name == "search_travel_guide" for c in run.calls):
        required.append(
            ToolRequest("search_travel_guide", {"query": "main sights and districts to visit", "city": city})
        )
        required.append(
            ToolRequest("search_travel_guide", {"query": "getting around and from the airport", "city": city})
        )
    if required:
        await run.run_requests(required, SEARCH_TOOLS, thought="Required searches (deterministic).")

    # Guarantee 2: prices/availability (needs the hotel ids) and ±1 day for a direction without flights.
    follow_up: list[ToolRequest] = []
    hotels, offers = _hotels(run)
    if hotels and not offers:
        follow_up.append(
            ToolRequest(
                "get_hotel_offers",
                {
                    "hotel_ids": [h["hotel_id"] for h in hotels[:MAX_HOTEL_IDS]],
                    "check_in_date": str(start),
                    "check_out_date": str(end),
                    "adults": adults,
                    "children": children,
                },
            )
        )
    shifted = False
    if not _flight_offers(run, o_iata, d_iata):
        follow_up.append(flights(o_iata, d_iata, start - timedelta(days=1)))
        shifted = True
    if not _flight_offers(run, d_iata, o_iata):
        follow_up.append(flights(d_iata, o_iata, end + timedelta(days=1)))
        shifted = True
    if follow_up:
        await run.run_requests(follow_up, SEARCH_TOOLS, thought="Hotel prices and flight fallbacks (deterministic).")

    # Transport
    outbound, inbound = _flight_offers(run, o_iata, d_iata), _flight_offers(run, d_iata, o_iata)
    t_notes = []
    if shifted:
        t_notes.append("Pentru cel puțin un sens nu existau zboruri în data exactă; am căutat cu o zi diferență.")
    t_status = "ok" if outbound and inbound else "partial" if outbound or inbound else "failed"
    if t_status == "failed" and _errors(run, "search_flights"):
        t_notes.append("Serviciul de zboruri a returnat erori: " + "; ".join(_errors(run, "search_flights")[:2]))

    # Accommodation: availability must be verified before an option can be used in a variant.
    _, offers = _hotels(run)
    available = sorted((o for o in offers if o.get("available")), key=lambda o: o["total_price"])
    a_notes = []
    if offers and not available:
        a_notes.append("Niciunul dintre hotelurile verificate nu are disponibilitate pe aceste date.")
    if any("breakfast" in c.lower() or "mic dejun" in c.lower() for c in constraints):
        a_notes.append("Serviciul de cazare nu indică dacă micul dejun este inclus; trebuie verificat la hotel.")
    for o in available:
        o["room_rank"] = ROOM_RANK.get(o.get("room_type", ""), 0)

    # Activities material (the programme itself is written once a variant is chosen)
    weather, guide = _weather(run), _guide(run)
    act_notes = []
    if weather is None:
        act_notes.append("Prognoza meteo nu este disponibilă momentan.")
    if not guide:
        act_notes.append("Ghidurile turistice disponibile nu conțin informații pentru această destinație.")

    return SearchResult(
        transport={"status": t_status, "outbound": outbound, "inbound": inbound, "notes": t_notes},
        accommodation={
            "status": "ok" if available else "failed",
            "offers": available,
            "hotels_checked": len(offers),
            "notes": a_notes,
        },
        activities={"weather": weather, "guide": guide[:8], "notes": act_notes},
        messages=run.messages,
    )
