"""Direct answers to single questions, with tools, without planning a whole vacation.

Three kinds of question get here from ``start_turn`` (intents set by the conversation layer):
- ``weather_question``: resolve the city, then the forecast tool, filtered to the asked dates;
- ``calendar_check``: the calendar for the asked dates plus the next weeks (in parallel), to report the
  busy days by name and a nearby window the calendar shows as free. Nothing is written to the calendar;
- ``price_lookup``: flights (one-way, or both legs: each mock offer is a single one-way leg) and/or hotels
  for one or more cities, all independent searches in parallel, totals from ``calculate_budget``.

Replies are written by code from the tool results, so every number shown comes from a tool. There is
no HITL here: nothing is decided or executed on the user's behalf.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

from vacation_agent.graph import planning as P
from vacation_agent.graph.requirements import travellers
from vacation_agent.tools.runner import ToolBatchResult, ToolRequest, execute_tools
from vacation_agent.tools.travel import ALL_TOOLS, MAX_HOTEL_IDS

LOOKUP_INTENTS = ("calendar_check", "weather_question", "price_lookup")
CALENDAR_LOOKAHEAD_DAYS = 28
SHOWN_OFFERS = 3
MAX_LOOKUP_CITIES = 4  # cities compared in one price lookup (each one costs several searches)


async def _run(requests: list[ToolRequest], thought: str) -> ToolBatchResult:
    return await execute_tools(requests, ALL_TOOLS, agent="orchestrator", thought=thought)


def _date(value: Any) -> date | None:
    try:
        return date.fromisoformat(str(value)) if value else None
    except ValueError:
        return None


def lookup_dates(req: dict[str, Any]) -> tuple[date | None, date | None]:
    start, end = _date(req.get("start_date")), _date(req.get("end_date"))
    if start and not end and req.get("duration_days"):
        end = start + timedelta(days=int(req["duration_days"]))
    return start, end


def _first_match(result: dict[str, Any] | None) -> dict[str, Any] | None:
    result = result or {}
    matches = result.get("matches") or []
    return matches[0] if result.get("ok") and matches else None


def _d(day: date) -> str:
    return f"{day:%d.%m.%Y}"


class Answer:
    def __init__(self) -> None:
        self.texts: list[str] = []
        self.messages: list = []
        self.incomplete = False

    def add(self, batch: ToolBatchResult) -> dict[str, Any]:
        self.messages += batch.messages
        return batch.results


# ------------------------------------------------------------------ calendar


def _first_free_run(start: date, end: date, length: int, busy: set[str]) -> tuple[date, date] | None:
    day = start
    while day + timedelta(days=length - 1) <= end:
        span = [day + timedelta(days=i) for i in range(length)]
        if not any(str(d) in busy for d in span):
            return span[0], span[-1]
        day += timedelta(days=1)
    return None


async def answer_calendar(req: dict[str, Any], lk: dict[str, Any], out: Answer) -> None:
    start, end = lookup_dates(req)
    if not start:
        out.incomplete = True
        out.texts.append("Pentru ce date să verific calendarul? Spune-mi ziua de început și cea de sfârșit.")
        return
    end = end or start
    length = (end - start).days + 1
    after = (end + timedelta(days=1), end + timedelta(days=CALENDAR_LOOKAHEAD_DAYS))
    results = out.add(
        await _run(
            [
                ToolRequest(
                    "check_calendar_availability",
                    {"user_id": lk["user_id"], "start_date": str(start), "end_date": str(end)},
                    id="call_cal_requested",
                ),
                ToolRequest(
                    "check_calendar_availability",
                    {"user_id": lk["user_id"], "start_date": str(after[0]), "end_date": str(after[1])},
                    id="call_cal_after",
                ),
            ],
            "Checking the calendar for the requested dates and the following weeks, in parallel.",
        )
    )
    asked = results["call_cal_requested"]
    if not asked.get("ok"):
        out.texts.append(
            f"Nu am putut verifica calendarul acum ({asked.get('error')}). Încearcă din nou puțin mai târziu."
        )
        return
    period = f"{_d(start)} – {_d(end)}"
    busy_days = asked.get("busy_days") or []
    if not busy_days:
        out.texts.append(
            f"Ești liber în perioada {period}: calendarul nu are niciun eveniment programat în aceste zile. "
            "Nu am modificat nimic în calendar."
        )
        return
    lines = [f"- {_d(date.fromisoformat(b['date']))}: {b['summary']}" for b in busy_days[:6]]
    if len(busy_days) > 6:
        lines.append(f"- … și încă {len(busy_days) - 6} zile ocupate")
    text = (
        f"Nu ești liber în perioada {period}: ești ocupat în {len(busy_days)} din cele {length} zile, "
        "conform evenimentelor programate în calendar:\n" + "\n".join(lines)
    )
    nxt = results["call_cal_after"]
    if nxt.get("ok"):
        free = _first_free_run(after[0], after[1], length, {b["date"] for b in nxt.get("busy_days") or []})
        text += (
            f"\n\nPrima perioadă de {length} zile liberă în calendar după aceste date: {_d(free[0])} – {_d(free[1])}."
            if free
            else f"\n\nÎn următoarele {CALENDAR_LOOKAHEAD_DAYS} de zile nu am găsit {length} zile libere consecutive."
        )
    out.texts.append(text + "\n\nNu am modificat nimic în calendar.")


# ------------------------------------------------------------------ weather


def packing_advice(days: list[dict[str, Any]]) -> str:
    tmin = min(d["t_min"] for d in days)
    tmax = max(d["t_max"] for d in days)
    rainy = any(d["precipitation_mm"] >= 2 for d in days)
    if tmin < 5:
        clothes = "haine groase: geacă de iarnă, pulover, fular, căciulă și mănuși"
    elif tmin < 12:
        clothes = "o geacă sau un palton și pulovere pentru diminețile și serile răcoroase"
    elif tmax < 24:
        clothes = "haine în straturi: tricouri, un pulover subțire sau o jachetă ușoară"
    else:
        clothes = "haine lejere și de vară, plus protecție solară"
    extra = "; și o umbrelă sau o geacă impermeabilă, pentru zilele cu ploaie" if rainy else ""
    return f"Ce să pui în bagaj, după această prognoză: {clothes}{extra}."


async def answer_weather(req: dict[str, Any], lk: dict[str, Any], out: Answer) -> None:
    cities = lk.get("cities") or [c for c in [req.get("destination_city_en")] if c]
    start, end = lookup_dates(req)
    if not cities or not start:
        out.incomplete = True
        need = [w for w, ok in (("orașul", cities), ("datele", start)) if not ok]
        out.texts.append(f"Pentru prognoza meteo am nevoie de {' și '.join(need)}. Mi le poți spune?")
        return
    city = cities[0]
    end = end or start + timedelta(days=6)
    loc = _first_match(
        out.add(await _run([ToolRequest("resolve_location", {"keyword": city}, id="call_loc")], "Resolving the city."))[
            "call_loc"
        ]
    )
    if not loc:
        out.texts.append(f"Nu am găsit orașul „{city}” în serviciul de localizare, așa că nu pot obține prognoza.")
        return
    res = out.add(
        await _run(
            [
                ToolRequest(
                    "get_weather_forecast",
                    {"latitude": loc["latitude"], "longitude": loc["longitude"], "start_date": str(start)},
                    id="call_weather",
                )
            ],
            "Weather question: getting the forecast.",
        )
    )["call_weather"]
    name = loc["city_name"] or city
    if not res.get("ok"):
        out.texts.append(
            f"Serviciul meteo nu a răspuns acum ({res.get('error')}); nu îți pot da prognoza pentru {name}."
        )
        return
    days = [d for d in res.get("days") or [] if start <= date.fromisoformat(d["date"]) <= end]
    if not days:
        out.texts.append(f"Serviciul meteo nu are încă prognoză pentru {name} în perioada {_d(start)} – {_d(end)}.")
        return
    lines = [
        f"- {_d(date.fromisoformat(d['date']))}: între {d['t_min']:.0f}°C și {d['t_max']:.0f}°C, "
        f"{d['precipitation_mm']:.0f} mm precipitații"
        for d in days
    ]
    out.texts.append(
        f"Prognoza meteo pentru {name}, {_d(start)} – {_d(end)} (din serviciul de prognoză):\n"
        + "\n".join(lines)
        + "\n\n"
        + packing_advice(days)
    )


# ------------------------------------------------------------------ prices


async def answer_prices(req: dict[str, Any], lk: dict[str, Any], out: Answer) -> None:
    cities = list(dict.fromkeys(lk.get("cities") or [c for c in [req.get("destination_city_en")] if c]))
    items = set(lk.get("items") or ["flights"])
    start, end = lookup_dates(req)
    origin_name = req.get("origin_city_en")
    need = []
    if not cities:
        need.append("destinația")
    if "flights" in items and not origin_name:
        need.append("orașul de plecare")
    if not start:
        need.append("data plecării")
    if "hotels" in items and start and not end:
        need.append("data întoarcerii (pentru nopțile de cazare)")
    if need:
        out.incomplete = True
        out.texts.append(f"Ca să caut prețurile am nevoie de: {', '.join(need)}. Mi le poți spune?")
        return
    if len(cities) > MAX_LOOKUP_CITIES:
        # Each city costs several searches: a long list would blow the latency limit and the API quota.
        out.texts.append(
            f"Pot compara cel mult {MAX_LOOKUP_CITIES} orașe odată (ai cerut {len(cities)}). "
            "Spune-mi care te interesează cel mai mult și le compar cu prețuri reale."
        )
        return
    adults, children = travellers(req)
    party = (f"{adults} adulți" if adults > 1 else "1 adult") + (f" și {children} copii" if children else "")

    # 1) locations, in parallel
    loc_requests = [ToolRequest("resolve_location", {"keyword": c}, id=f"call_city{i}") for i, c in enumerate(cities)]
    if "flights" in items:
        loc_requests.append(ToolRequest("resolve_location", {"keyword": origin_name}, id="call_origin"))
    res = out.add(await _run(loc_requests, "Resolving the departure city and the destinations in parallel."))
    origin = _first_match(res.get("call_origin")) if "flights" in items else None
    if "flights" in items and not origin:
        out.texts.append(
            f"Nu am găsit orașul de plecare „{origin_name}” în sistemul de zboruri. Îmi poți da alt oraș sau codul "
            "IATA al aeroportului?"
        )
        return
    found: list[tuple[str, dict[str, Any]]] = []
    for i, c in enumerate(cities):
        m = _first_match(res.get(f"call_city{i}"))
        if m:
            found.append((c, m))
        else:
            out.texts.append(
                f"Nu am găsit „{c}” în sistemul de zboruri și cazare: căutarea locației nu a întors niciun rezultat, "
                f"deci nu am zboruri sau prețuri pentru {c} și nu îți pot da un preț fără să-l inventez. "
                "Pot căuta în schimb pentru un oraș mare din apropiere sau pentru alt aeroport (de exemplu capitala "
                "țării) — spune-mi pe care îl preferi."
            )
    if not found:
        return

    # 2) flights (both legs) and hotel lists for every city, all in parallel
    searches: list[ToolRequest] = []
    for i, (_, m) in enumerate(found):
        code = m["city_code"] or m["iata_code"]
        if "flights" in items:
            searches.append(
                ToolRequest(
                    "search_flights",
                    {
                        "origin_iata": origin["city_code"] or origin["iata_code"],
                        "destination_iata": code,
                        "departure_date": str(start),
                        "adults": adults,
                        "children": children,
                    },
                    id=f"call_out{i}",
                )
            )
            if end:
                searches.append(
                    ToolRequest(
                        "search_flights",
                        {
                            "origin_iata": code,
                            "destination_iata": origin["city_code"] or origin["iata_code"],
                            "departure_date": str(end),
                            "adults": adults,
                            "children": children,
                        },
                        id=f"call_back{i}",
                    )
                )
        if "hotels" in items:
            searches.append(ToolRequest("list_hotels_in_city", {"city_code": code}, id=f"call_hotels{i}"))
    res = out.add(
        await _run(searches, "Searching flights (each leg separately) and hotels for every city in parallel.")
    )

    # 3) hotel prices/availability, in parallel
    if "hotels" in items:
        offer_requests = []
        for i in range(len(found)):
            hotels = (res.get(f"call_hotels{i}") or {}).get("hotels") or []
            if hotels:
                offer_requests.append(
                    ToolRequest(
                        "get_hotel_offers",
                        {
                            "hotel_ids": [h["hotel_id"] for h in hotels[:MAX_HOTEL_IDS]],
                            "check_in_date": str(start),
                            "check_out_date": str(end),
                            "adults": adults,
                            "children": children,
                        },
                        id=f"call_offers{i}",
                    )
                )
        if offer_requests:
            res.update(out.add(await _run(offer_requests, "Checking hotel prices and availability in parallel.")))

    # 4) totals with the budget tool
    def offers(call_id: str) -> list[dict[str, Any]]:
        r = res.get(call_id) or {}
        return (r.get("offers") or []) if r.get("ok") else []

    per_city = []
    budget_requests = []
    for i, (query, m) in enumerate(found):
        out_f = offers(f"call_out{i}")
        back_f = offers(f"call_back{i}")
        hotels = sorted((o for o in offers(f"call_offers{i}") if o.get("available")), key=lambda o: o["total_price"])
        per_city.append((query, m, out_f, back_f, hotels))
        complete = ("flights" not in items or (out_f and (back_f or not end))) and ("hotels" not in items or hotels)
        if complete:
            budget_requests.append(
                ToolRequest(
                    "calculate_budget",
                    {
                        "flight_total": (out_f[0]["total_price"] if out_f else 0)
                        + (back_f[0]["total_price"] if back_f else 0),
                        "hotel_total": hotels[0]["total_price"] if hotels else 0,
                        "budget": req.get("budget"),
                        "currency": (hotels or out_f)[0].get("currency", "EUR"),
                    },
                    id=f"call_total{i}",
                )
            )
    totals = out.add(await _run(budget_requests, "Computing the totals.")) if budget_requests else {}

    # 5) the reply
    ranked = []
    period = f"{_d(start)} – {_d(end)}" if end else f"{_d(start)} (doar dus)"
    for i, (query, m, out_f, back_f, hotels) in enumerate(per_city):
        name = m["city_name"] or query
        block = [f"**{name}** ({m['city_code'] or m['iata_code']}), {period}, {party}:"]
        if "flights" in items:
            o_code, d_code = origin["city_code"] or origin["iata_code"], m["city_code"] or m["iata_code"]
            block.append(_flights_block(f"Zbor dus {o_code}→{d_code}, {_d(start)}", out_f))
            if end:
                block.append(_flights_block(f"Zbor întors {d_code}→{o_code}, {_d(end)}", back_f))
        if "hotels" in items:
            if hotels:
                block.append(
                    f"Cazare — cele mai ieftine hoteluri disponibile ({len(hotels)} cu disponibilitate):\n"
                    + "\n".join(f"  - {P.hotel_line(h)}" for h in hotels[:SHOWN_OFFERS])
                )
            else:
                block.append("Cazare: nu am găsit hoteluri disponibile pentru aceste date.")
        t = totals.get(f"call_total{i}")
        if t and t.get("ok"):
            cur = t.get("currency", "EUR")
            what = " + ".join(
                x
                for x, ok in (
                    (f"zboruri {P.money(t['flight_total'], cur)}", "flights" in items),
                    (f"cazare {P.money(t['hotel_total'], cur)}", "hotels" in items),
                )
                if ok
            )
            line = f"Total cu cele mai ieftine opțiuni: {P.money(t['total'], cur)} ({what})."
            if t.get("budget") is not None:
                line += (
                    f" Din bugetul de {P.money(t['budget'], cur)} îți rămân {P.money(t['remaining'], cur)}."
                    if t.get("within_budget")
                    else f" Depășește bugetul de {P.money(t['budget'], cur)} cu {P.money(-t['remaining'], cur)}."
                )
            block.append(line)
            ranked.append((t["total"], name, cur))
        out.texts.append("\n".join(block))
    if len(ranked) >= 2:
        ranked.sort()
        others = ", ".join(f"{n} ({P.money(x, c)})" for x, n, c in ranked[1:])
        out.texts.append(
            f"Comparație: cel mai ieftin în total iese {ranked[0][1]} ({P.money(ranked[0][0], ranked[0][2])}), "
            f"față de {others}."
        )
    notes = ["Sunt prețurile întoarse acum de căutare."]
    if "flights" in items:
        notes.append("La zboruri, prețul este pentru toți călătorii (în paranteză, prețul pe persoană).")
    if "hotels" in items:
        notes.append("La hoteluri, totalul acoperă toate nopțile și camerele necesare.")
    if not req.get("adults"):
        notes.append("Nu ai precizat numărul de călători, așa că am căutat pentru 1 adult.")
    notes.append("Nu efectuez rezervări sau plăți.")
    out.texts.append(" ".join(notes))


def _flights_block(title: str, offers: list[dict[str, Any]]) -> str:
    if not offers:
        return f"{title}: nu am găsit niciun zbor disponibil."
    lines = "\n".join(f"  - {P.flight_line(f)}" for f in offers[:SHOWN_OFFERS])
    return f"{title} — cele mai ieftine din {len(offers)} oferte:\n{lines}"


HANDLERS = {
    "calendar_check": answer_calendar,
    "weather_question": answer_weather,
    "price_lookup": answer_prices,
}


async def run_lookup(req: dict[str, Any], lk: dict[str, Any]) -> Answer:
    out = Answer()
    for kind in lk.get("kinds") or []:
        await HANDLERS[kind](req, lk, out)
    return out
