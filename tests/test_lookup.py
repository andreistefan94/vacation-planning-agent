"""Direct questions (weather, calendar, prices) answered with tools, without the planning flow or HITL."""

from __future__ import annotations

from datetime import date

import httpx
import pytest
from langgraph.checkpoint.memory import MemorySaver

from vacation_agent.api.app import ChatService, create_app
from vacation_agent.conversation import TurnAnalysis
from vacation_agent.graph import orchestrator
from vacation_agent.graph.orchestrator import build_graph
from vacation_agent.graph.state import TripRequest


@pytest.fixture
async def api(monkeypatch, travel_api, fake_llm):
    monkeypatch.setattr(orchestrator, "today", lambda: date(2026, 11, 11))
    app = create_app(ChatService(build_graph(MemorySaver())))
    app.state.service = ChatService(build_graph(MemorySaver()))
    travel_api.router.route(host="testserver").pass_through()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        yield client


async def chat(client, message, conversation_id=None, user_id="u1"):
    r = await client.post("/chat", json={"user_id": user_id, "conversation_id": conversation_id, "message": message})
    assert r.status_code == 200, r.text
    return r.json()


async def history(client, cid):
    return (await client.get(f"/conversations/{cid}")).json()["messages"]


def tool_names(messages) -> list[str]:
    return [tc["name"] for m in messages for tc in m["tool_calls"]]


async def test_weather_question_uses_only_the_forecast(api, fake_llm):
    fake_llm.analyses = {
        "vremea": TurnAnalysis(
            trip=TripRequest(start_date="2027-01-04", end_date="2027-01-08"),
            intents=["weather_question", "guide_question"],
            guide_question_en="weather in January",
            lookup_cities_en=["Rome"],
        )
    }
    r = await chat(api, "Cum va fi vremea la Roma între 4 și 8 ianuarie 2027? Ce haine să iau?")
    assert r["status"] == "completed"
    assert "04.01.2027" in r["reply"] and "08.01.2027" in r["reply"] and "°C" in r["reply"]
    assert "09.01.2027" not in r["reply"]  # filtered to the asked dates
    assert "bagaj" in r["reply"] and "umbrelă" in r["reply"]  # 8 mm on one day
    names = tool_names(await history(api, r["conversation_id"]))
    assert "get_weather_forecast" in names
    assert not any("flight" in n or "hotel" in n or n == "search_travel_guide" for n in names)


async def test_calendar_conflict_reported_with_events_and_nothing_written(api, fake_llm, travel_api):
    travel_api.calendar_events = [
        {"summary": "Conferință", "start": {"date": "2026-12-01"}, "end": {"date": "2026-12-18"}},
    ]
    fake_llm.analyses = {
        "calendar": TurnAnalysis(
            trip=TripRequest(destination_city_en="Paris", start_date="2026-12-10", end_date="2026-12-14"),
            intents=["calendar_check", "plan_trip"],
        )
    }
    r = await chat(api, "Aș vrea să plec la Paris între 10 și 14 decembrie 2026. Verifică în calendarul meu.")
    assert r["status"] == "completed"
    assert "ocupat" in r["reply"] and "Conferință" in r["reply"]
    assert "18.12.2026 – 22.12.2026" in r["reply"]  # first free 5-day window the calendar shows
    assert travel_api.inserted == []
    history_msgs = await history(api, r["conversation_id"])
    calls = [m["tool_calls"] for m in history_msgs if m["tool_calls"]][-1]
    assert [c["name"] for c in calls] == ["check_calendar_availability"] * 2  # one parallel batch


async def test_free_calendar_reported_as_free(api, fake_llm, travel_api):
    fake_llm.analyses = {
        "calendar": TurnAnalysis(
            trip=TripRequest(start_date="2026-12-20", end_date="2026-12-22"), intents=["calendar_check"]
        )
    }
    r = await chat(api, "Sunt liber în calendar între 20 și 22 decembrie?")
    assert "Sunteți liber" in r["reply"] and travel_api.inserted == []


async def test_round_trip_flights_and_hotels_with_prices_and_budget(api, fake_llm):
    fake_llm.analyses = {
        "Caută": TurnAnalysis(
            trip=TripRequest(
                destination_city_en="Rome",
                origin_city_en="Chisinau",
                start_date="2026-12-18",
                end_date="2026-12-23",
                adults=2,
                budget=1200,
            ),
            intents=["price_lookup", "plan_trip"],
            lookup_items=["flights", "hotels"],
        )
    }
    r = await chat(api, "Caută-mi zboruri KIV - Roma 18-23 decembrie și hoteluri, 2 adulți, buget 1200 EUR.")
    assert r["status"] == "completed"  # no clarification about anything, no HITL
    reply = r["reply"]
    assert "Zbor dus KIV→ROM" in reply and "Zbor întors ROM→KIV" in reply
    # cheapest legs 240 + 240 (120/person x 2), cheapest hotel 50/night x 5 nights x 1 room = 250
    assert "Total cu cele mai ieftine opțiuni: 730.00 EUR" in reply
    assert "vă rămân 470.00 EUR" in reply
    msgs = await history(api, r["conversation_id"])
    names = tool_names(msgs)
    assert names.count("search_flights") == 2 and "get_hotel_offers" in names and "calculate_budget" in names
    parallel = next(m for m in msgs if any(tc["name"] == "search_flights" for tc in m["tool_calls"]))
    assert {tc["name"] for tc in parallel["tool_calls"]} == {"search_flights", "list_hotels_in_city"}


async def test_two_city_comparison_runs_in_parallel_and_names_the_cheaper(api, fake_llm, travel_api):
    fake_llm.analyses = {
        "Compară": TurnAnalysis(
            trip=TripRequest(origin_city_en="Chisinau", start_date="2027-03-13", end_date="2027-03-16", adults=2),
            intents=["price_lookup"],
            lookup_cities_en=["Rome", "Paris"],
            lookup_items=["flights", "hotels"],
        )
    }
    r = await chat(api, "Compară Roma și Paris, 13-16 martie 2027, 2 adulți, din Chișinău.")
    assert "**Rome**" in r["reply"] and "**Paris**" in r["reply"] and "Comparație" in r["reply"]
    msgs = await history(api, r["conversation_id"])
    batch = next(m for m in msgs if any(tc["name"] == "search_flights" for tc in m["tool_calls"]))
    assert [tc["name"] for tc in batch["tool_calls"]].count("search_flights") == 4  # 2 cities x 2 legs, at once


async def test_unknown_destination_is_reported_without_prices(api, fake_llm):
    fake_llm.analyses = {
        "Ushuaia": TurnAnalysis(
            trip=TripRequest(destination_city_en="Ushuaia", origin_city_en="Chisinau", start_date="2027-02-15"),
            intents=["price_lookup"],
            lookup_items=["flights"],
        )
    }
    r = await chat(api, "Vreau un zbor din Chișinău spre Ushuaia pe 15 februarie 2027. Cât costă?")
    assert r["status"] == "completed"
    assert "Nu am găsit „Ushuaia”" in r["reply"] and "EUR" not in r["reply"]
    names = tool_names(await history(api, r["conversation_id"]))
    assert "resolve_location" in names and "search_flights" not in names


async def test_one_way_flight_question_searches_one_leg(api, fake_llm):
    fake_llm.analyses = {
        "zbor": TurnAnalysis(
            trip=TripRequest(destination_city_en="Rome", origin_city_en="Chisinau", start_date="2026-12-18"),
            intents=["price_lookup"],
            lookup_items=["flights"],
        )
    }
    r = await chat(api, "Cât costă un zbor din Chișinău spre Roma pe 18 decembrie?")
    assert "doar dus" in r["reply"] and "1 adult" in r["reply"]
    assert tool_names(await history(api, r["conversation_id"])).count("search_flights") == 1


async def test_incomplete_lookup_continues_with_the_next_message(api, fake_llm):
    fake_llm.analyses = {
        "vremea": TurnAnalysis(trip=TripRequest(), intents=["weather_question"], lookup_cities_en=["Rome"]),
        "ianuarie": TurnAnalysis(trip=TripRequest(start_date="2027-01-04", end_date="2027-01-05"), intents=["other"]),
    }
    r1 = await chat(api, "Cum va fi vremea la Roma?")
    assert r1["status"] == "completed" and "datele" in r1["reply"]
    r2 = await chat(api, "Pe 4-5 ianuarie 2027", r1["conversation_id"])
    assert "04.01.2027" in r2["reply"] and "°C" in r2["reply"]


async def test_plan_without_budget_goes_straight_to_variants(api, fake_llm):
    fake_llm.analyses = {
        "Roma": TurnAnalysis(
            trip=TripRequest(
                destination="Roma",
                destination_kind="city",
                destination_city_en="Rome",
                origin_city_en="Chisinau",
                start_date="2026-12-18",
                end_date="2026-12-22",
                adults=1,
            ),
            intents=["plan_trip"],
        )
    }
    r = await chat(api, "Planifică-mi Roma 18-22 decembrie, un adult, din Chișinău.")
    assert r["status"] == "awaiting_approval"  # variants offered, no question about the budget
    assert r["pending_approval"]["question"] == "Care variantă vă convine?"
    assert "Nu ați indicat un buget" in r["reply"] and "Total estimat" in r["reply"]
