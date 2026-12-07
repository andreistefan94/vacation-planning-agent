"""Agentic variant composition and itinerary writing: the LLM chooses, code validates and falls back."""

from __future__ import annotations

import json
from datetime import date

from langchain_core.messages import AIMessage

from vacation_agent.graph import planning as P
from vacation_agent.graph.variants import compose_variants

START, END = date(2026, 12, 18), date(2026, 12, 25)


def _f(num, price, direct=True, duration="PT2H"):
    return {
        "flight_number": num,
        "origin": "KIV",
        "destination": "ROM",
        "departure_at": "2026-12-18T09:00:00",
        "arrival_at": "2026-12-18T11:00:00",
        "duration": duration,
        "stops": 0 if direct else 1,
        "direct": direct,
        "price_per_person": price / 2,
        "travellers": 2,
        "total_price": price,
        "currency": "EUR",
    }


def _h(hid, price, room="STANDARD", rank=0, available=True):
    return {
        "hotel_id": hid,
        "name": f"Hotel {hid}",
        "available": available,
        "room_type": room,
        "price_per_night": price / 7,
        "nights": 7,
        "rooms": 1,
        "total_price": price,
        "currency": "EUR",
        "room_rank": rank,
    }


# Pool ids: flights and hotels are numbered by ascending price (O1 = A2, O2 = A1; H1 = HA, H2 = HB, H3 = HC).
OUT = [_f("A1", 300), _f("A2", 200, duration="PT4H")]
INN = [_f("B1", 250)]
HOTELS = [_h("HA", 500), _h("HB", 700, "SUPERIOR", 1), _h("HC", 1400, "SUITE", 3), _h("HX", 100, available=False)]


def _call(name, args, cid):
    return {"name": name, "args": args, "id": cid, "type": "tool_call"}


def _final(proposals):
    return AIMessage(content=json.dumps(proposals))


async def _compose(**kw):
    args = dict(prefer_direct=False, rejected=[], budget=1500.0, adults=2, children=0, preferences=[])
    args.update(kw)
    return await compose_variants(OUT, INN, HOTELS, start=START, end=END, **args)


async def test_llm_proposals_are_validated_and_priced_by_the_budget_tool(fake_llm):
    fake_llm.tool_turns["calculate_budget"] = [
        AIMessage(
            content="",
            tool_calls=[
                _call("calculate_budget", {"flight_total": 450, "hotel_total": 500, "budget": 1500}, "llm_b1"),
            ],
        ),
        _final(
            [
                {"outbound": "O1", "inbound": "I1", "hotel": "H1", "label": "Economic", "rationale": "cel mai ieftin"},
                {"outbound": "O2", "inbound": "I1", "hotel": "H3", "label": "Lux", "rationale": "o cină costă 99 EUR"},
                {"outbound": "O7", "inbound": "I1", "hotel": "H2", "label": "Inventat", "rationale": "id inexistent"},
            ]
        ),
    ]
    out = await _compose()

    assert out.proposed_by_llm
    assert [(v["outbound"]["flight_number"], v["hotel"]["hotel_id"]) for v in out.variants] == [
        ("A2", "HA"),
        ("A1", "HC"),
    ]  # the invented id O7 is dropped; cheapest first
    assert [v["total"] for v in out.variants] == [950.0, 1950.0]
    assert out.variants[1]["within_budget"] is False
    # The invented amount in the model's rationale never reaches the user.
    assert "99" not in out.variants[1]["rationale"] and out.variants[1]["label"] == "Varianta 2"

    calls = [tc for m in out.messages for tc in getattr(m, "tool_calls", [])]
    # The model's own check is reused; only the unchecked variant is priced by code.
    assert [c["id"] for c in calls] == ["llm_b1", "call_budget_V2"]
    assert all(c["name"] == "calculate_budget" for c in calls)


async def test_rejected_and_unavailable_proposals_fall_back_to_the_deterministic_variants(fake_llm):
    rejected = P.signature({"outbound": OUT[1], "inbound": INN[0], "hotel": HOTELS[0]})
    fake_llm.tool_turns["calculate_budget"] = [
        _final(
            [
                {"outbound": "O1", "inbound": "I1", "hotel": "H1", "label": "Din nou", "rationale": "respinsă"},
                {"outbound": "O1", "inbound": "I1", "hotel": "H4", "label": "Indisponibil", "rationale": "HX"},
            ]
        )
    ]
    out = await _compose(rejected=[rejected])

    assert not out.proposed_by_llm  # 0 valid proposals: H4 does not exist (HX is unavailable), O1|I1|H1 rejected
    assert rejected not in {v["signature"] for v in out.variants}
    assert all(v["hotel"]["available"] for v in out.variants)
    assert out.variants and all(v["total"] is not None for v in out.variants)


async def test_without_a_json_answer_the_default_variants_are_used(fake_llm):
    out = await _compose()  # unscripted model: answers free text, no tool calls
    assert not out.proposed_by_llm
    assert {v["label"] for v in out.variants} == {"Economic", "Echilibrat", "Confort"}
    calls = [tc for m in out.messages for tc in getattr(m, "tool_calls", [])]
    assert len(calls) == len(out.variants) and all(c["name"] == "calculate_budget" for c in calls)


async def test_direct_flight_preference_limits_the_offers_shown_to_the_model(fake_llm):
    out_flights = [_f("A1", 300), _f("A2", 200, direct=False)]
    fake_llm.tool_turns["calculate_budget"] = [
        _final(
            [
                {"outbound": "O1", "inbound": "I1", "hotel": "H1", "label": "Direct", "rationale": "zbor direct"},
                {"outbound": "O2", "inbound": "I1", "hotel": "H2", "label": "Escală", "rationale": "nu există"},
                {"outbound": "O1", "inbound": "I1", "hotel": "H2", "label": "Superior", "rationale": "cameră mai bună"},
            ]
        )
    ]
    out = await compose_variants(
        out_flights,
        INN,
        HOTELS,
        prefer_direct=True,
        rejected=[],
        budget=None,
        adults=2,
        children=0,
        preferences=["zboruri directe"],
        start=START,
        end=END,
    )
    assert out.proposed_by_llm and not out.direct_unmet
    assert all(v["outbound"]["direct"] for v in out.variants)  # O2 is not in the pool: only A1 is direct
    assert len(out.variants) == 2


async def test_itinerary_writer_looks_up_more_guide_passages_and_cites_them(fake_llm, monkeypatch):
    from vacation_agent.rag import retriever

    queries = []

    async def fake_guide(query, city=None):
        queries.append((query, city))
        return {
            "ok": True,
            "results": [
                {"text": "Vatican Museums are great on rainy days.", "city": "Rome", "section": "See > Museums"}
            ],
        }

    monkeypatch.setattr(retriever, "search_travel_guide", fake_guide)
    fake_llm.tool_turns["search_travel_guide"] = [
        AIMessage(
            content="",
            tool_calls=[_call("search_travel_guide", {"query": "museums for a rainy day", "city": "Paris"}, "g1")],
        ),
        AIMessage(content="- Ziua 1: sosire și centru [1].\n- Ziua 2: ploaie, muzeele Vaticanului [2]."),
    ]
    variant = {
        "outbound": {**_f("A1", 300)},
        "inbound": {**_f("B1", 250), "departure_at": "2026-12-25T12:00:00"},
        "hotel": _h("HA", 500),
    }
    guide = [{"text": "Rome centre walk.", "city": "Rome", "section": "See"}]
    programme = await P.generate_program(variant, {"adults": 2}, None, guide, [], START, END, "Rome")

    assert programme.attempts == 1 and "[2]" in programme.text
    assert queries == [("museums for a rainy day", "Rome")]  # always filtered on the trip's city
    assert [g["section"] for g in programme.guide] == ["See", "See > Museums"]
    assert len(guide) == 1  # the state's list is not mutated
    calls = [tc for m in programme.messages for tc in getattr(m, "tool_calls", [])]
    assert [c["name"] for c in calls] == ["search_travel_guide"]
    assert "See > Museums" in P.sources_block(programme.guide)
