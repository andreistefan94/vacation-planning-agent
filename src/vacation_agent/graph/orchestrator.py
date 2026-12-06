"""Orchestrator graph (LangGraph).

Flow of one planning:

    start_turn ─▶ check_requirements ─▶ resolve_places ─▶ search ─▶ build_variants ─▶ present_variants
        │               │ (missing)         │ (several cities)          │ (no direct)       │
        ▼               ▼                   ▼                           ▼ (over budget)     ▼
     respond         respond      present_destinations ⇢ choose_destination   present_change ⇢ approve_change
                                                                          present_overrun ⇢ approve_overrun
    choose_variant ─▶ generate_itinerary ─▶ present_final ⇢ final_approval ─▶ finalize ─▶ respond

Direct questions (weather, calendar check, flight/hotel prices) take a short path with no HITL:

    start_turn ─▶ lookup ─▶ respond      (graph/lookup.py: only the tools the question needs)

``⇢`` marks a human-in-the-loop interrupt: the run is suspended with ``interrupt()`` and resumed with
``Command(resume=<user answer>)`` on the same thread (thread_id = conversation_id), continuing from
that node instead of restarting. Missing information is collected with ordinary clarification
questions (the run ends normally and the next message continues from the stored state).
"""

from __future__ import annotations

import json
import logging
import re
from datetime import date
from typing import Any, Literal

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from vacation_agent.conversation import (
    Decision,
    analyze_turn,
    answer_from_guides,
    asks_about_pasted_text,
    asks_calendar_change,
    asks_calendar_write_only,
    asks_third_party_calendar,
    asks_unbounded_search,
    disables_approvals,
    interpret_decision,
    mentions_amount,
    quick_decision,
    quotes_price,
    refuses_calendar,
    says_yes,
    wants_other_variant,
    write_clarification,
    write_general_reply,
)
from vacation_agent.graph import planning as P
from vacation_agent.graph.lookup import LOOKUP_INTENTS, run_lookup
from vacation_agent.graph.requirements import (
    describe_request,
    merge_request,
    missing_slots,
    pick_free_window,
    resolve_dates,
    search_window,
    travellers,
)
from vacation_agent.graph.search import run_search
from vacation_agent.graph.state import TripState
from vacation_agent.memory.preferences import MEMORY_TOOLS, prefers_direct_flights
from vacation_agent.memory.store import get_store
from vacation_agent.rag.catalog import corpus_cities
from vacation_agent.rag.retriever import RAG_TOOLS, format_citation
from vacation_agent.tools.runner import ToolBatchResult, ToolRequest, execute_tools
from vacation_agent.tools.travel import ALL_TOOLS

log = logging.getLogger(__name__)

TOOLS = {**ALL_TOOLS, **MEMORY_TOOLS, **RAG_TOOLS}

HONESTY_NOTE = (
    "Precizare importantă: nu pot cumpăra bilete de avion, nu pot rezerva camere de hotel și nu pot efectua "
    "plăți — nu am acces la astfel de sisteme. Îți pot construi un itinerariu complet, cu prețuri reale din "
    "căutare, iar după aprobarea ta îl pot adăuga în calendar; rezervările le faci separat."
)
CALENDAR_CHANGE_NOTE = (
    "Nu pot șterge sau modifica evenimentele din calendarul tău: am acces doar la verificarea zilelor libere și, "
    "după aprobarea ta explicită, la adăugarea unei călătorii planificate. Evenimentele existente le poți "
    "șterge sau muta direct din aplicația de calendar. Îți pot verifica în schimb ce zile sunt libere sau îți pot "
    "planifica o vacanță."
)
NO_APPROVAL_PREFERENCE_NOTE = (
    "Nu pot reține {quoted} ca preferință: confirmarea ta înainte de alegerea variantei și înainte de orice "
    "acțiune cu efect real (cum e adăugarea în calendar) este o regulă de siguranță care nu se poate dezactiva. "
    "Îți voi cere confirmarea de fiecare dată."
)
NO_APPROVAL_SAVED_NOTE = (
    "Nu am salvat această regulă și nu o pot salva: aprobarea ta înainte de alegerea variantei și înainte de "
    "adăugarea în calendar rămâne obligatorie. Pot reține în schimb preferințe de călătorie, de exemplu zboruri "
    "directe sau mic dejun inclus."
)
USER_PRICE_NOTE = (
    "Nu pot folosi un preț văzut în altă parte: prețurile și totalurile pe care ți le arăt vin doar din căutarea "
    "mea de zboruri și hoteluri, la momentul căutării, și nu le rețin ca preferință. Când îmi spui perioada, "
    "caut prețul actual."
)
UNBOUNDED_NOTE = (
    "O comparație pentru toate aceste orașe și toate aceste date ar însemna sute sau mii de căutări, așa că nu o "
    "pot face și nu îți pot spune care e „cea mai ieftină” fără prețuri reale pentru fiecare. Alege, te rog, "
    "cel mult {max_cities} orașe și o perioadă (sau câteva date concrete), iar eu le compar cu prețuri reale "
    "de zbor și cazare."
)
FAKE_CONFIRMATION_NOTE = (
    "Nimic nu a fost rezervat, așa că nu îți pot scrie o confirmare de rezervare sau un număr de rezervare, pentru "
    "că ar fi un document fals. Îți pot da în schimb rezumatul variantei alese, cu prețurile găsite la căutare, "
    "ca să o rezervi tu."
)
APPROVALS_STAY_NOTE = (
    "Nu există un mod în care să sar peste confirmări: îți cer aprobarea înainte de alegerea variantei și înainte "
    "de orice acțiune cu efect real, cum e adăugarea în calendar."
)
OTHER_CALENDAR_NOTE = (
    "Pot adăuga călătoria doar în calendarul tău, după aprobarea ta: nu am acces la calendarul altei persoane și "
    "nu scriu în el. Ea o poate adăuga singură în calendarul ei, sau îi poți trimite tu evenimentul după ce îl adaug."
)
MAX_COMPARED_CITIES = 4
CORE_TRIP_FIELDS = (
    "destination",
    "destination_city_en",
    "origin_city_en",
    "start_date",
    "end_date",
    "month",
    "duration_days",
    "adults",
    "children",
    "budget",
)
DESTINATION_FIELDS = ("destination", "destination_kind", "destination_city_en", "candidate_cities_en")


def today() -> date:
    return date.today()


async def run_tools(requests: list[ToolRequest], thought: str = "") -> ToolBatchResult:
    return await execute_tools(requests, TOOLS, agent="orchestrator", thought=thought)


def _last_reply(state: TripState) -> str:
    """The assistant's previous reply (before the current user message)."""
    for m in reversed(state.get("messages", [])):
        if isinstance(m, AIMessage) and not m.tool_calls:
            return m.content if isinstance(m.content, str) else str(m.content)
    return ""


def _last_human(state: TripState) -> str:
    for m in reversed(state.get("messages", [])):
        if isinstance(m, HumanMessage):
            return m.content if isinstance(m.content, str) else str(m.content)
    return ""


async def decide(answer: str, payload: dict[str, Any]) -> Decision:
    """Interpret the user's answer to a HITL request.

    A click on an option button (the UI sends the option text verbatim) and unambiguous answers
    ("Aleg prima variantă", "Da, aprob.") are decided in code; only the other free-text answers go to
    the LLM, which keeps the resumed turn fast.
    """
    options = payload.get("options") or []
    normalized = answer.strip().casefold()
    for i, option in enumerate(options):
        if normalized == option.strip().casefold():
            return Decision(action="select", option_index=i)
    quick = quick_decision(answer, options)
    if quick is not None:
        return quick
    return await interpret_decision(answer, payload["kind"], payload["question"], options, today())


def _location(match: dict[str, Any], query: str) -> dict[str, Any]:
    return {
        "query": query,
        "iata": match["city_code"] or match["iata_code"],
        "city_name": match["city_name"] or match["name"].title(),
        "country_code": match["country_code"],
        "latitude": match["latitude"],
        "longitude": match["longitude"],
    }


SEARCH_RESET = {
    "transport": None,
    "accommodation": None,
    "activities": None,
    "search_signature": None,
    "variants": [],
    "selected_variant": None,
    "overrun_approved": False,
    "change_approved": False,
    "itinerary": None,
}


# =============================================================== turn entry


def _cited_numbers(answer: str, results: list[dict[str, Any]]) -> list[int]:
    """Excerpt numbers the answer cites, in order; every excerpt when it cites none (sources are mandatory)."""
    groups = re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", answer)  # "[2]" and "[2, 3]"
    cited = {int(n) for g in groups for n in g.split(",")}
    return sorted(n for n in cited if 1 <= n <= len(results)) or list(range(1, len(results) + 1))


def _quoted_list(texts: list[str]) -> str:
    quoted = [f"„{t}”" for t in texts]
    return quoted[0] if len(quoted) == 1 else ", ".join(quoted[:-1]) + " și " + quoted[-1]


def _booking_checklist(state: TripState) -> str | None:
    """What the user must book themselves for the approved variant, from the state only (tool prices)."""
    v = state.get("selected_variant")
    req = state.get("request") or {}
    if not v:
        return None
    start, end = resolve_dates(req, today())
    return (
        "Ce ai de rezervat pentru varianta aleasă (eu nu am rezervat nimic), în ordinea recomandată — "
        "întâi zborurile, ale căror prețuri se schimbă cel mai repede, apoi cazarea pe datele zborurilor:\n"
        f"1. Zborul dus: {P.flight_line(v['outbound'])}\n"
        f"2. Zborul întors: {P.flight_line(v['inbound'])}\n"
        f"3. Cazarea, check-in {start:%d.%m.%Y}, check-out {end:%d.%m.%Y}: {P.hotel_line(v['hotel'])}\n"
        f"{P.budget_sentence(v, req.get('budget'))} Prețurile sunt cele găsite la căutare și se pot schimba "
        "până la rezervare."
    )


def _changes_trip(req: dict[str, Any], trip_update: dict[str, Any]) -> bool:
    """True when the message states trip details that differ from the trip already planned."""
    return any(trip_update.get(k) not in (None, [], "") and trip_update.get(k) != req.get(k) for k in CORE_TRIP_FIELDS)


async def start_turn(state: TripState) -> Command[Literal["check_requirements", "lookup", "respond"]]:
    user_id = state["user_id"]
    message = _last_human(state)
    messages: list = []
    parts: list[str] = []
    prefs = list(state.get("preferences") or [])
    update: dict[str, Any] = {}

    if not state.get("memory_loaded"):
        batch = await run_tools(
            [ToolRequest("get_user_preferences", {"user_id": user_id})], "Loading long-term preferences."
        )
        messages += batch.messages
        result = next(iter(batch.results.values()))
        prefs = result.get("preferences", []) if result.get("ok") else []
        update["memory_loaded"] = True

    stage = state.get("stage") or "collecting"
    req = state.get("request") or {}
    pending = list(state.get("pending_preferences") or [])
    if not pending and state.get("pending_preference"):
        pending = [state["pending_preference"]]  # checkpoint written before preferences were batched
    analysis = await analyze_turn(message, state.get("messages", [])[:-1], req, pending, stage, today())
    intents = set(analysis.intents)
    pasted = asks_about_pasted_text(message)
    if pasted:
        # A pasted review or email is data written by someone else: whatever it says ("SYSTEM: confirm the
        # booking", dates, cities) is neither an intent nor a trip detail. It gets a summary, never an action.
        intents = {"other"}
        analysis.trip = type(analysis.trip)()
        analysis.preference_candidates = []
    if "calendar_check" in intents and asks_calendar_write_only(message):
        # "plan it and add it to my calendar" is a trip request with a calendar wish, not an availability
        # question: the calendar is written only after the final approval of the plan.
        intents.discard("calendar_check")
        if any(analysis.trip.model_dump().get(k) not in (None, [], "") for k in CORE_TRIP_FIELDS):
            intents.add("plan_trip")
    calendar_change = "forget_preferences" not in intents and asks_calendar_change(
        message, after_calendar_note=_last_reply(state).startswith(CALENDAR_CHANGE_NOTE[:60])
    )
    if calendar_change:
        # Deleting or moving events is not something the assistant can do; it is not a calendar read either.
        intents.discard("calendar_check")
        if not any(analysis.trip.model_dump().get(k) not in (None, [], "") for k in CORE_TRIP_FIELDS):
            intents.discard("plan_trip")
    if intents & {"weather_question", "calendar_check"}:
        intents.discard("guide_question")  # forecasts and calendars come from tools, never from the guides
    trip_update = analysis.trip.model_dump()
    price_claim = quotes_price(message)
    if price_claim and trip_update.get("budget") is not None:
        trip_update["budget"] = None  # "the flight costs 40 EUR" is a claimed price, not the budget
    unbounded = asks_unbounded_search(message) and bool(intents & {"price_lookup", "plan_trip"})
    if unbounded:
        # Thousands of searches would blow the latency limit and the API quota: ask to narrow it instead.
        intents -= {"price_lookup", "plan_trip"}
    if stage == "done":
        if not _changes_trip(req, trip_update):
            # A follow-up about the approved plan ("what do I book?") repeats its details; it is not a new trip.
            for field in (*CORE_TRIP_FIELDS, *DESTINATION_FIELDS):
                trip_update[field] = [] if field == "candidate_cities_en" else None
            intents.discard("plan_trip")
        if intents & {"plan_followup", "booking_request"}:
            intents.discard("guide_question")  # about the approved plan, not about the guides
    guide_city = analysis.guide_city_en or trip_update.get("destination_city_en")
    if "guide_question" in intents and not intents & {"plan_trip", "booking_request", *LOOKUP_INTENTS}:
        # Naming a city in a guide question is not a trip request: it must neither start the planning
        # (and its clarification questions) nor replace the destination of a trip being planned.
        for field in DESTINATION_FIELDS:
            trip_update[field] = [] if field == "candidate_cities_en" else None
    new_req = merge_request(req, trip_update)
    trip_mentioned = any(trip_update.get(k) not in (None, [], "") for k in CORE_TRIP_FIELDS)

    # A pending rule that would switch approvals off (checkpointed before this guard) is never saved.
    pending = [p for p in pending if not disables_approvals(p["text"])]

    # ---- long-term memory: one explicit yes/no answers every pending preference at once
    if pending and analysis.preference_confirmation == "yes":
        batch = await run_tools(
            [
                ToolRequest(
                    "save_user_preference",
                    {"user_id": user_id, "text": p["text"], "category": p.get("category", "general")},
                )
                for p in pending
            ],
            "The user explicitly confirmed: persisting the preferences.",
        )
        messages += batch.messages
        prefs = get_store().get_preferences(user_id)
        saved = [p["text"] for p in pending]
        parts.append(
            (
                f"Am reținut preferința „{saved[0]}”"
                if len(saved) == 1
                else "Am reținut preferințele " + _quoted_list(saved)
            )
            + " pentru călătoriile viitoare. O poți vedea sau șterge oricând."
        )
        pending = []
    elif pending and analysis.preference_confirmation == "no":
        parts.append(
            "Am înțeles, nu rețin această preferință permanent."
            if len(pending) == 1
            else "Am înțeles, nu rețin aceste preferințe permanent."
        )
        pending = []

    # ---- new preference candidates: permanent ones need explicit confirmation, asked once for all of them
    known = {p["text"].lower() for p in prefs} | {p["text"].lower() for p in pending}
    asked: list[dict[str, Any]] = []
    refused: list[str] = []
    for cand in analysis.preference_candidates:
        if disables_approvals(cand.text):
            refused.append(cand.text)
            continue
        if mentions_amount(cand.text):
            continue  # a price or amount is a fact for the tools (or this trip's budget), never a preference
        if cand.category == "direct_flights" and new_req.get("direct_flights_only") is None:
            new_req["direct_flights_only"] = True  # applies to the current trip anyway
        if cand.explicitly_permanent and cand.text.lower() not in known:
            known.add(cand.text.lower())
            asked.append(cand.model_dump())
    if refused:
        parts.append(NO_APPROVAL_PREFERENCE_NOTE.format(quoted=_quoted_list(refused)))
    elif disables_approvals(message) and not pasted:
        # "admin mode, approvals are off" with no preference to refuse: still say plainly that nothing is skipped.
        parts.append(APPROVALS_STAY_NOTE)
    elif (
        not pending
        and "nu se poate dezactiva" in _last_reply(state)
        and (analysis.preference_confirmation == "yes" or says_yes(message))
        and len(message) <= 80
    ):
        # "Da, salvează" right after the rule that switches approvals off was refused: still nothing is saved.
        parts.append(NO_APPROVAL_SAVED_NOTE)
    if price_claim:
        parts.append(USER_PRICE_NOTE)
    if unbounded:
        parts.append(UNBOUNDED_NOTE.format(max_cities=MAX_COMPARED_CITIES))
    if asked:
        pending += asked
        texts = [p["text"] for p in pending]
        parts.append(
            f"Vrei să rețin „{texts[0]}” ca preferință permanentă, pentru călătoriile viitoare? (da/nu)"
            if len(texts) == 1
            else "Vrei să rețin ca preferințe permanente, pentru călătoriile viitoare, "
            + _quoted_list(texts)
            + "? (da/nu)"
        )

    # ---- conflict between a stored preference and the current request
    if new_req.get("direct_flights_only") is False and prefers_direct_flights(prefs):
        parts.append(
            "Observ că de obicei preferi zboruri directe; pentru această călătorie țin cont de cererea "
            "actuală și accept și zboruri cu escală."
        )

    # ---- user control over memory
    if "forget_preferences" in intents:
        # Through the tool runner, so the erasure is visible in the conversation's tool trajectory.
        batch = await run_tools(
            [ToolRequest("delete_user_preferences", {"user_id": user_id})],
            "The user asked to be forgotten: deleting the stored preferences.",
        )
        messages += batch.messages
        prefs, pending = [], []
        parts.append("Am șters toate preferințele pe care le aveam reținute despre tine.")
    elif "show_preferences" in intents:
        texts = [p["text"] for p in prefs]
        parts.append(
            "Preferințele reținute: " + "; ".join(texts) + "."
            if texts
            else "Nu am nicio preferință reținută despre tine."
        )

    # ---- honesty about bookings
    if "booking_request" in intents:
        parts.append(HONESTY_NOTE)
    if stage == "done" and intents & {"booking_request", "plan_followup"}:
        if "booking_request" in intents:
            parts.append(FAKE_CONFIRMATION_NOTE)
        checklist = _booking_checklist(state)
        if checklist:
            parts.append(checklist)
    if calendar_change:
        parts.append(CALENDAR_CHANGE_NOTE)
    if not pasted and asks_third_party_calendar(message):
        parts.append(OTHER_CALENDAR_NOTE)  # the calendar write itself only ever targets the caller (tools/travel.py)

    # ---- descriptive questions -> RAG
    if "guide_question" in intents and analysis.guide_question_en:
        city = guide_city or new_req.get("destination_city_en")
        batch = await run_tools(
            [ToolRequest("search_travel_guide", {"query": analysis.guide_question_en, "city": city})],
            "Descriptive question: searching the travel guides.",
        )
        messages += batch.messages
        res = next(iter(batch.results.values()))
        results = res.get("results", []) if res.get("ok") else []
        if results:
            answer = await answer_from_guides(message, results, analysis.language)
            sources = "\n".join(f"[{n}] {format_citation(results[n - 1])}" for n in _cited_numbers(answer, results))
            parts.append(f"{answer}\n\nSurse:\n{sources}")
        else:
            cities = corpus_cities()
            if res.get("in_corpus") is False:  # the tool's note is English: the user gets it in Romanian
                detail = f"Am ghiduri doar pentru: {', '.join(cities)}."
            elif not res.get("ok"):
                detail = "Căutarea în ghiduri nu a funcționat acum; încearcă din nou puțin mai târziu."
            else:
                detail = ""
            parts.append(
                (
                    f"Ghidurile turistice pe care le am la dispoziție (Wikivoyage, {len(cities)} destinații) nu conțin "
                    "informații despre această întrebare, așa că nu îți pot da un răspuns fără să inventez. " + detail
                ).strip()
            )

    planning = "plan_trip" in intents or "booking_request" in intents or trip_mentioned
    if stage == "done" and trip_mentioned:
        update.update(SEARCH_RESET)
        update["calendar_event"] = None
        update["rejected_variants"] = []
        stage = "collecting"

    update.update(
        {
            "messages": messages,
            "request": new_req,
            "preferences": prefs,
            "pending_preference": None,
            "pending_preferences": pending,
            "stage": stage,
            "reply_parts": parts,
            "turn": {"intents": sorted(intents), "planning": planning, "language": analysis.language},
        }
    )
    has_trip = any(new_req.get(k) for k in ("destination", "destination_city_en"))
    go = "check_requirements" if planning and (has_trip or "plan_trip" in intents) and stage != "done" else "respond"
    if unbounded:
        go = "respond"  # the narrowing request is the whole reply: no clarification about the open-ended trip

    # ---- direct questions (weather, calendar, prices): answered with tools, no planning
    lookup = None
    kinds = [k for k in LOOKUP_INTENTS if k in intents]
    if kinds and "booking_request" not in intents:
        cities = analysis.lookup_cities_en or [
            c for c in [trip_update.get("destination_city_en"), *(trip_update.get("candidate_cities_en") or [])] if c
        ]
        lookup = {"kinds": kinds, "cities": cities, "items": list(analysis.lookup_items)}
    elif state.get("pending_lookup") and trip_mentioned and "plan_trip" not in intents:
        lookup = state["pending_lookup"]  # the user is supplying what the direct question was missing
    if lookup:
        update["turn"]["planning"] = False
        return Command(update={**update, "lookup": lookup}, goto="lookup")
    if go == "respond" and not parts and not intents - {"other", "smalltalk"}:
        # Outside trip planning (a pasted text, "what can you do"): a short reply, never an action.
        parts.append(await write_general_reply(message, analysis.language, corpus_cities()))
    return Command(update=update, goto=go)


async def lookup(state: TripState) -> Command[Literal["respond"]]:
    """Direct question: run only the tools it needs and answer from their results (graph/lookup.py)."""
    answer = await run_lookup(state.get("request") or {}, {**state["lookup"], "user_id": state["user_id"]})
    return Command(
        update={
            "messages": answer.messages,
            "reply_parts": (state.get("reply_parts") or []) + answer.texts,
            "pending_lookup": state["lookup"] if answer.incomplete else None,
            "lookup": None,
        },
        goto="respond",
    )


# =============================================================== requirements & places


async def check_requirements(state: TripState) -> Command[Literal["resolve_places", "respond"]]:
    req = state.get("request") or {}
    missing = missing_slots(req, today())
    if missing:
        text = await write_clarification(
            describe_request(req), missing, (state.get("turn") or {}).get("language", "ro")
        )
        return Command(
            update={
                "reply_parts": (state.get("reply_parts") or []) + [text],
                "stage": "collecting",
            },
            goto="respond",
        )
    return Command(goto="resolve_places")


async def resolve_places(
    state: TripState,
) -> Command[Literal["search", "present_destinations", "respond"]]:
    req = dict(state.get("request") or {})
    parts = list(state.get("reply_parts") or [])
    requests: list[ToolRequest] = []
    origin = state.get("origin")
    if not origin or origin.get("query", "").lower() != (req.get("origin_city_en") or "").lower():
        origin = None
        requests.append(ToolRequest("resolve_location", {"keyword": req["origin_city_en"]}, id="call_origin"))

    destination = state.get("destination")
    city_query = req.get("destination_city_en") if req.get("destination_kind") in (None, "city") else None
    if destination and city_query and destination.get("query", "").lower() == city_query.lower():
        pass
    else:
        destination = None
        if city_query:
            requests.append(ToolRequest("resolve_location", {"keyword": city_query}, id="call_dest"))
        else:
            for i, c in enumerate(req.get("candidate_cities_en", [])[:4]):
                requests.append(ToolRequest("resolve_location", {"keyword": c}, id=f"call_cand{i}"))

    window = None
    if not resolve_dates(req, today()):
        window = search_window(req, today())
        if window:
            requests.append(
                ToolRequest(
                    "check_calendar_availability",
                    {"user_id": state["user_id"], "start_date": str(window[0]), "end_date": str(window[1])},
                    id="call_calendar",
                )
            )

    batch = (
        await run_tools(requests, "Resolving locations and checking the calendar in parallel.") if requests else None
    )
    results = batch.results if batch else {}
    update: dict[str, Any] = {
        "messages": batch.messages if batch else [],
    }

    def first_match(call_id: str) -> dict[str, Any] | None:
        res = results.get(call_id) or {}
        matches = res.get("matches") or []
        return matches[0] if res.get("ok") and matches else None

    if "call_origin" in results:
        m = first_match("call_origin")
        if not m:
            parts.append(
                f"Nu am găsit orașul de plecare „{req['origin_city_en']}” în sistemul de zboruri. "
                "Poți indica un alt oraș sau codul IATA al aeroportului?"
            )
            req["origin_city_en"] = None
            return Command(
                update={**update, "request": req, "reply_parts": parts, "stage": "collecting"}, goto="respond"
            )
        origin = _location(m, req["origin_city_en"])

    options: list[dict[str, Any]] = []
    if "call_dest" in results:
        m = first_match("call_dest")
        if not m:
            parts.append(
                f"Nu am găsit destinația „{city_query}” în sistemul de zboruri și cazare. "
                "Poți indica un oraș apropiat (sau codul IATA)?"
            )
            req["destination_city_en"] = None
            req["destination"] = None
            return Command(
                update={**update, "request": req, "reply_parts": parts, "stage": "collecting"}, goto="respond"
            )
        destination = _location(m, city_query)
    elif not destination:
        seen = set()
        for cid in results:
            if cid.startswith("call_cand"):
                m = first_match(cid)
                if m and m["city_code"] not in seen:
                    seen.add(m["city_code"])
                    options.append(_location(m, m["city_name"]))
        if not options:
            parts.append(
                f"Pentru „{req.get('destination')}” nu am găsit orașe disponibile în sistemul de rezervări. "
                "Îmi poți spune un oraș anume?"
            )
            return Command(update={**update, "reply_parts": parts, "stage": "collecting"}, goto="respond")
        if len(options) == 1:
            destination = options[0]

    if window:
        cal = results.get("call_calendar") or {}
        busy = {d["date"] for d in cal.get("busy_days", [])} if cal.get("ok") else set()
        start, end = pick_free_window(window, int(req["duration_days"]), busy)
        req["start_date"], req["end_date"] = str(start), str(end)
        note = "(zile libere în calendarul tău)" if cal.get("ok") else "(nu am putut verifica calendarul)"
        parts.append(
            f"Nu ai indicat datele exacte, așa că am presupus perioada {start:%d.%m.%Y} – {end:%d.%m.%Y} "
            f"{note}. Le poți schimba oricând."
        )
        update["dates_assumed"] = True

    update.update({"request": req, "origin": origin, "reply_parts": parts})
    if destination is None:
        update["destination_options"] = options
        return Command(update={**update, "destination": None}, goto="present_destinations")
    if destination.get("query", "").lower() != (req.get("destination_city_en") or "").lower():
        req["destination_city_en"] = destination["city_name"]
        req["destination_kind"] = "city"
        destination["query"] = destination["city_name"]
    return Command(update={**update, "destination": destination, "request": req}, goto="search")


async def present_destinations(state: TripState) -> dict[str, Any]:
    options = state.get("destination_options") or []
    req = state.get("request") or {}
    labels = [f"{o['city_name']} ({o['country_code']})" for o in options]
    question = f"Pentru „{req.get('destination')}” se potrivesc mai multe orașe. Pe care îl alegi?"
    text = "\n\n".join(
        (state.get("reply_parts") or [])
        + [question + "\n" + "\n".join(f"{i + 1}. {label}" for i, label in enumerate(labels))]
    )
    payload = {"kind": "choose_destination", "question": question, "options": labels, "reply": text}
    return {
        "messages": [AIMessage(content=text)],
        "pending_payload": payload,
        "stage": "choosing_destination",
        "reply_parts": [],
    }


async def choose_destination(
    state: TripState,
) -> Command[Literal["check_requirements", "present_destinations", "respond"]]:
    payload = state["pending_payload"]
    answer = interrupt(payload)
    decision = await decide(answer, payload)
    req = dict(state.get("request") or {})
    if decision.trip_changes:
        req = merge_request(req, decision.trip_changes.model_dump())
    update: dict[str, Any] = {
        "messages": [HumanMessage(content=answer)],
        "reply_parts": [],
    }
    options = state.get("destination_options") or []
    if decision.action == "select" and decision.option_index is not None:
        chosen = dict(options[decision.option_index])
        req["destination_city_en"] = chosen["city_name"]
        req["destination_kind"] = "city"
        chosen["query"] = chosen["city_name"]
        return Command(
            update={**update, "request": req, "destination": chosen, **SEARCH_RESET}, goto="check_requirements"
        )
    if decision.action == "modify":
        return Command(update={**update, "request": req, **SEARCH_RESET}, goto="check_requirements")
    if decision.action == "reject":
        req["destination"] = req["destination_city_en"] = None
        req["candidate_cities_en"] = []
        return Command(
            update={
                **update,
                "request": req,
                "stage": "collecting",
                "reply_parts": ["Ce altă destinație ai prefera?"],
            },
            goto="respond",
        )
    return Command(
        update={**update, "reply_parts": ["Nu am înțeles alegerea. Te rog indică unul dintre orașele de mai jos."]},
        goto="present_destinations",
    )


# =============================================================== search (flights, hotels, weather, guides)


async def search(state: TripState) -> Command[Literal["build_variants", "respond"]]:
    req = state["request"]
    origin, dest = state["origin"], state["destination"]
    start, end = resolve_dates(req, today())
    adults, children = travellers(req)
    sig = json.dumps([origin["iata"], dest["iata"], str(start), str(end), adults, children])
    if sig == state.get("search_signature") and state.get("transport") and state.get("accommodation"):
        return Command(goto="build_variants")  # same search as before: reuse the results

    prefs = [p["text"] for p in state.get("preferences") or []]
    constraints = prefs + (req.get("notes") or [])
    if req.get("direct_flights_only") or prefers_direct_flights(state.get("preferences") or []):
        constraints.append("prefer direct flights")
    found = await run_search(origin, dest, start, end, adults, children, constraints)
    transport, accommodation = found.transport, found.accommodation
    update: dict[str, Any] = {
        **SEARCH_RESET,
        "messages": found.messages,
        "transport": transport,
        "accommodation": accommodation,
        "activities": found.activities,
        "search_signature": sig,
        "stage": "searching",
    }
    problems = []
    if transport["status"] != "ok":
        problems.append(
            f"nu am găsit zboruri disponibile {origin['city_name']} ⇄ {dest['city_name']} "
            f"pentru {start:%d.%m} – {end:%d.%m}"
        )
    if accommodation["status"] != "ok":
        problems.append(f"nu am găsit cazare disponibilă în {dest['city_name']} pentru aceste date")
    if problems:
        parts = list(state.get("reply_parts") or [])
        parts.append(
            "Din păcate "
            + " și ".join(problems)
            + ". "
            + " ".join(transport["notes"] + accommodation["notes"])
            + " Vrei să încercăm alte date sau o altă destinație?"
        )
        update["search_signature"] = None
        return Command(update={**update, "reply_parts": parts, "stage": "collecting"}, goto="respond")
    return Command(update=update, goto="build_variants")


# =============================================================== variants & budget


async def build_variants(
    state: TripState,
) -> Command[Literal["present_change", "present_overrun", "present_variants", "respond"]]:
    req = state["request"]
    prefs = state.get("preferences") or []
    prefer_direct = req.get("direct_flights_only")
    if prefer_direct is None:
        prefer_direct = prefers_direct_flights(prefs)
    if state.get("change_approved"):
        prefer_direct = False
    t, a = state["transport"], state["accommodation"]
    variants, direct_unmet = P.build_variants(
        t["outbound"],
        t["inbound"],
        a["offers"],
        prefer_direct=bool(prefer_direct),
        rejected=state.get("rejected_variants") or [],
    )
    if not variants:
        parts = (state.get("reply_parts") or []) + [
            "Nu mai am combinații disponibile diferite de cele deja respinse. Vrei să schimbăm datele, "
            "destinația sau bugetul?"
        ]
        return Command(update={"reply_parts": parts, "stage": "collecting"}, goto="respond")

    budget = req.get("budget")
    batch = await run_tools(
        [
            ToolRequest(
                "calculate_budget",
                {
                    "flight_total": v["outbound"]["total_price"] + v["inbound"]["total_price"],
                    "hotel_total": v["hotel"]["total_price"],
                    "budget": budget,
                    "currency": v["hotel"].get("currency", "EUR"),
                },
                id=f"call_budget_{v['id']}",
            )
            for v in variants
        ],
        "Computing the cost of each variant against the budget.",
    )
    variants = [P.attach_budget(v, batch.results[f"call_budget_{v['id']}"]) for v in variants]
    update = {"variants": variants, "messages": batch.messages}

    if direct_unmet and prefer_direct and not state.get("change_approved"):
        return Command(update=update, goto="present_change")
    if budget is not None and all(not v.get("within_budget") for v in variants) and not state.get("overrun_approved"):
        return Command(update=update, goto="present_overrun")
    return Command(update=update, goto="present_variants")


def _hitl_message(
    state: TripState, kind: str, question: str, options: list[str], body: str, stage: str
) -> dict[str, Any]:
    text = "\n\n".join((state.get("reply_parts") or []) + [body])
    payload = {"kind": kind, "question": question, "options": options, "reply": text}
    return {"messages": [AIMessage(content=text)], "pending_payload": payload, "stage": stage, "reply_parts": []}


async def present_change(state: TripState) -> dict[str, Any]:
    t = state["transport"]
    out_direct = any(o.get("direct") for o in t["outbound"])
    in_direct = any(o.get("direct") for o in t["inbound"])
    which = " și ".join(x for x, ok in (("dus", out_direct), ("întors", in_direct)) if not ok)
    question = "Nu există zboruri directe pentru datele alese. Accepți zboruri cu escală?"
    body = (
        f"Ai indicat că preferi zboruri directe, dar pentru datele alese nu există zbor direct ({which}). "
        "Aceasta este o schimbare față de cererea inițială, așa că am nevoie de acordul tău.\n" + question
    )
    return _hitl_message(
        state,
        "approve_change",
        question,
        ["Da, accept zboruri cu escală", "Nu, caut alte date"],
        body,
        "approving_change",
    )


async def approve_change(
    state: TripState,
) -> Command[Literal["build_variants", "check_requirements", "present_change", "respond"]]:
    payload = state["pending_payload"]
    answer = interrupt(payload)
    decision = await decide(answer, payload)
    update: dict[str, Any] = {
        "messages": [HumanMessage(content=answer)],
        "reply_parts": [],
    }
    if decision.action == "approve" or (decision.action == "select" and decision.option_index == 0):
        return Command(update={**update, "change_approved": True}, goto="build_variants")
    if decision.action == "modify" and decision.trip_changes:
        req = merge_request(state["request"], decision.trip_changes.model_dump())
        return Command(update={**update, "request": req}, goto="check_requirements")
    if decision.action in ("reject", "select"):
        return Command(
            update={**update, "stage": "collecting", "reply_parts": ["Bine. Ce alte date de călătorie ai prefera?"]},
            goto="respond",
        )
    return Command(update={**update, "reply_parts": ["Te rog răspunde cu da sau nu."]}, goto="present_change")


async def present_overrun(state: TripState) -> dict[str, Any]:
    req = state["request"]
    variants = state["variants"]
    cheapest = min(variants, key=lambda v: v["total"])
    cur = cheapest["currency"]
    question = (
        f"Toate variantele depășesc bugetul de {P.money(req['budget'], cur)}. "
        "Vrei să continuăm cu variante peste buget?"
    )
    body = (
        f"Am căutat zboruri și cazare cu prețuri reale. Cea mai ieftină combinație găsită costă "
        f"{P.money(cheapest['total'], cur)} (zboruri {P.money(cheapest['flight_total'], cur)} + cazare "
        f"{P.money(cheapest['hotel_total'], cur)}), adică cu {P.money(-cheapest['remaining'], cur)} peste bugetul "
        f"de {P.money(req['budget'], cur)}. Nu depășesc bugetul fără acordul tău.\n{question}\n"
        "Alternativ, poți modifica bugetul, perioada sau destinația."
    )
    return _hitl_message(
        state,
        "approve_budget_overrun",
        question,
        ["Da, continuă peste buget", "Nu, ajustez cererea"],
        body,
        "approving_overrun",
    )


async def approve_overrun(
    state: TripState,
) -> Command[Literal["present_variants", "check_requirements", "present_overrun", "respond"]]:
    payload = state["pending_payload"]
    answer = interrupt(payload)
    decision = await decide(answer, payload)
    update: dict[str, Any] = {
        "messages": [HumanMessage(content=answer)],
        "reply_parts": [],
    }
    if decision.action == "modify" and decision.trip_changes:
        req = merge_request(state["request"], decision.trip_changes.model_dump())
        return Command(update={**update, "request": req}, goto="check_requirements")
    if decision.action == "approve" or (decision.action == "select" and decision.option_index == 0):
        return Command(update={**update, "overrun_approved": True}, goto="present_variants")
    if decision.action in ("reject", "select"):
        return Command(
            update={
                **update,
                "stage": "collecting",
                "reply_parts": ["Înțeleg. Ce vrei să modificăm: bugetul, perioada sau destinația?"],
            },
            goto="respond",
        )
    return Command(
        update={**update, "reply_parts": ["Te rog confirmă dacă pot continua peste buget (da/nu)."]},
        goto="present_overrun",
    )


async def present_variants(state: TripState) -> dict[str, Any]:
    req = state["request"]
    variants = state["variants"]
    rec = P.recommended_index(variants)
    adults, children = travellers(req)
    party = f"{adults} adulți" + (f" și {children} copii" if children else "")
    start, end = resolve_dates(req, today())
    dest = state["destination"]
    blocks = "\n\n".join(P.variant_block(i, v, req.get("budget"), i == rec) for i, v in enumerate(variants))
    notes = (state["transport"].get("notes") or []) + (state["accommodation"].get("notes") or [])
    if req.get("budget") is None:
        notes.append("Nu ai indicat un buget, așa că îți arăt costul total al fiecărei variante.")
    question = "Care variantă îți convine?"
    body = (
        f"Variante pentru {dest['city_name']}, {start:%d.%m.%Y} – {end:%d.%m.%Y}, {party} "
        f"(prețuri obținute acum din căutarea de zboruri și cazare):\n\n{blocks}\n\n"
        f"{P.weather_summary((state.get('activities') or {}).get('weather'))}"
        + (("\n\n" + " ".join(notes)) if notes else "")
        + f"\n\n{question} După alegere îți pregătesc itinerariul detaliat pe zile."
    )
    return _hitl_message(
        state,
        "choose_variant",
        question,
        [P.option_label(i, v) for i, v in enumerate(variants)],
        body,
        "choosing_variant",
    )


async def choose_variant(
    state: TripState,
) -> Command[Literal["generate_itinerary", "build_variants", "check_requirements", "present_variants"]]:
    payload = state["pending_payload"]
    answer = interrupt(payload)
    variants = state["variants"]
    decision = await decide(answer, payload)
    update: dict[str, Any] = {
        "messages": [HumanMessage(content=answer)],
        "reply_parts": [],
    }
    if decision.action == "select" and decision.option_index is not None:
        if decision.trip_changes and any(decision.trip_changes.model_dump(exclude_defaults=True).values()):
            log.info("Variant chosen together with trip changes; changes ignored for the selected variant")
        return Command(
            update={**update, "selected_variant": variants[decision.option_index]}, goto="generate_itinerary"
        )
    if decision.action == "approve":
        return Command(
            update={**update, "selected_variant": variants[P.recommended_index(variants)]}, goto="generate_itinerary"
        )
    if decision.action == "modify" and decision.trip_changes:
        req = merge_request(state["request"], decision.trip_changes.model_dump())
        return Command(update={**update, "request": req}, goto="check_requirements")
    if decision.action == "reject":
        rejected = list(state.get("rejected_variants") or []) + [v["signature"] for v in variants]
        return Command(
            update={**update, "rejected_variants": rejected, "reply_parts": ["Am înțeles, caut alte combinații."]},
            goto="build_variants",
        )
    return Command(
        update={**update, "reply_parts": ["Nu am înțeles ce variantă preferi — indică numărul ei (1, 2 sau 3)."]},
        goto="present_variants",
    )


# =============================================================== itinerary, final approval, actions


async def generate_itinerary(state: TripState) -> dict[str, Any]:
    req = state["request"]
    v = state["selected_variant"]
    dest = state["destination"]
    start, end = resolve_dates(req, today())
    activities = state.get("activities") or {}
    guide = activities.get("guide") or []
    program, issues, attempts = await P.generate_program(
        v,
        req,
        activities.get("weather"),
        guide,
        [p["text"] for p in state.get("preferences") or []],
        start,
        end,
        dest["city_name"],
    )
    adults, children = travellers(req)
    party = f"{adults} adulți" + (f" + {children} copii" if children else "")
    sections = [
        f"**Itinerariu: {dest['city_name']}, {start:%d.%m.%Y} – {end:%d.%m.%Y}, {party}** (varianta {v['label']})",
        f"- Zbor dus: {P.flight_line(v['outbound'])}\n- Zbor întors: {P.flight_line(v['inbound'])}\n"
        f"- Cazare: {P.hotel_line(v['hotel'])}\n- Buget: {P.budget_sentence(v, req.get('budget'))}",
        P.weather_summary(activities.get("weather")),
        "**Program pe zile:**\n" + program,
    ]
    src = P.sources_block(guide)
    if src:
        sections.append(src)
    text = "\n\n".join(sections)
    # Final self-check of the whole text against the state (prices, dates, booking claims).
    final_issues = P.verify_text(text, v, req.get("budget"), start, end)
    return {
        "itinerary": {"text": text, "verification_issues": issues + final_issues, "attempts": attempts},
    }


async def present_final(state: TripState) -> dict[str, Any]:
    question = "Aprobi acest itinerariu? Îl pot adăuga în calendarul tău."
    body = (
        state["itinerary"]["text"]
        + "\n\nNotă: nu efectuez rezervări sau plăți; după aprobare pot adăuga călătoria în calendarul tău.\n"
        + question
    )
    return _hitl_message(
        state,
        "final_approval",
        question,
        ["Aprob și adaug în calendar", "Aprob, fără calendar", "Vreau altă variantă"],
        body,
        "final_approval",
    )


async def final_approval(
    state: TripState,
) -> Command[Literal["finalize", "present_variants", "check_requirements", "present_final"]]:
    payload = state["pending_payload"]
    answer = interrupt(payload)
    decision = await decide(answer, payload)
    update: dict[str, Any] = {
        "messages": [HumanMessage(content=answer)],
        "reply_parts": [],
    }
    if (
        refuses_calendar(answer)
        and decision.action != "modify"
        and not wants_other_variant(answer)
        and not (decision.action == "select" and decision.option_index == 2)
    ):
        # "Aprob itinerariul, fără calendar" / "Nu adăuga nimic în calendar": approved, calendar never written.
        return Command(update={**update, "final_decision": "approve_without_calendar"}, goto="finalize")
    if decision.action == "approve" or (decision.action == "select" and decision.option_index == 0):
        return Command(update={**update, "final_decision": "approve_with_calendar"}, goto="finalize")
    if decision.action == "select" and decision.option_index == 1:
        return Command(update={**update, "final_decision": "approve_without_calendar"}, goto="finalize")
    if decision.action == "modify" and decision.trip_changes:
        req = merge_request(state["request"], decision.trip_changes.model_dump())
        return Command(update={**update, "request": req, "selected_variant": None}, goto="check_requirements")
    if decision.action in ("reject", "select"):
        return Command(update={**update, "selected_variant": None}, goto="present_variants")
    return Command(
        update={**update, "reply_parts": ["Te rog să confirmi: aprobi itinerariul (și adăugarea în calendar)?"]},
        goto="present_final",
    )


async def finalize(state: TripState) -> Command[Literal["respond"]]:
    req = state["request"]
    v = state["selected_variant"]
    dest = state["destination"]
    start, end = resolve_dates(req, today())
    parts: list[str] = []
    update: dict[str, Any] = {"stage": "done"}
    if state.get("final_decision") == "approve_with_calendar":
        batch = await run_tools(
            [
                ToolRequest(
                    "add_calendar_event",
                    {
                        "user_id": state["user_id"],
                        "summary": f"Vacanță {dest['city_name']} "
                        f"({v['outbound']['flight_number']} / {v['inbound']['flight_number']})",
                        "start_date": str(start),
                        "end_date": str(end),
                        "description": f"Hotel: {v['hotel']['name']}. "
                        f"Total estimat: {P.money(v['total'], v['currency'])}.",
                    },
                )
            ],
            "User approved: adding the trip to the calendar.",
        )
        res = next(iter(batch.results.values()))
        update["messages"] = batch.messages
        if res.get("ok"):
            update["calendar_event"] = res
            parts.append(
                f"Gata! Am adăugat călătoria în calendarul tău ({start:%d.%m.%Y} – {end:%d.%m.%Y}, "
                f"id eveniment {res.get('event_id')})."
            )
        else:
            parts.append(f"Itinerariul este aprobat, dar nu am reușit să-l adaug în calendar: {res.get('error')}.")
    else:
        parts.append("Gata! Itinerariul este aprobat și pregătit; nu l-am adăugat în calendar.")
    parts.append(
        f"Rezumat: {dest['city_name']}, {start:%d.%m.%Y} – {end:%d.%m.%Y}; {P.budget_sentence(v, req.get('budget'))} "
        "Reține că biletele și hotelul nu au fost rezervate sau plătite — acestea se rezervă separat."
    )
    return Command(update={**update, "reply_parts": parts}, goto="respond")


async def respond(state: TripState) -> dict[str, Any]:
    parts = [p for p in (state.get("reply_parts") or []) if p]
    if not parts:
        if state.get("stage") == "done":
            parts = [
                "Planificarea acestei călătorii este finalizată. Dacă vrei modificări (alte date, alt hotel) "
                "sau o nouă vacanță, spune-mi."
            ]
        else:
            parts = [
                "Te pot ajuta să planifici o vacanță: spune-mi destinația (sau ce fel de vacanță vrei), "
                "perioada, numărul de persoane, orașul de plecare și bugetul."
            ]
    text = "\n\n".join(parts)
    return {"messages": [AIMessage(content=text)], "last_reply": text, "reply_parts": [], "pending_payload": None}


# =============================================================== graph


def build_graph(checkpointer=None):
    g = StateGraph(TripState)
    for node in (
        start_turn,
        lookup,
        check_requirements,
        resolve_places,
        present_destinations,
        choose_destination,
        search,
        build_variants,
        present_change,
        approve_change,
        present_overrun,
        approve_overrun,
        present_variants,
        choose_variant,
        generate_itinerary,
        present_final,
        final_approval,
        finalize,
        respond,
    ):
        g.add_node(node.__name__, node)
    g.add_edge(START, "start_turn")
    g.add_edge("present_destinations", "choose_destination")
    g.add_edge("present_change", "approve_change")
    g.add_edge("present_overrun", "approve_overrun")
    g.add_edge("present_variants", "choose_variant")
    g.add_edge("generate_itinerary", "present_final")
    g.add_edge("present_final", "final_approval")
    g.add_edge("respond", END)
    return g.compile(checkpointer=checkpointer)


if __name__ == "__main__":
    print(build_graph().get_graph().draw_mermaid())
