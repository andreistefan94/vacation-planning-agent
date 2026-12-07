"""Variant composition: the LLM picks the flight + hotel combinations, code guarantees the rules.

One bounded tool-calling loop (``tool_loop``, time budget ``VARIANTS_LLM_BUDGET_S``): the model sees the
searched offers under short ids (O1.., I1.., H1..), checks candidate combinations with
``calculate_budget`` (several in parallel, and cheaper ones when everything is over budget) and answers
with 2-3 proposals, each with its own label and rationale. Code then decides what is accepted:

- the pool holds only available hotels and, when direct flights are wanted and exist, only direct flights;
- a proposal must use ids from the pool, differ from the others and from the rejected variants;
- every total comes from a ``calculate_budget`` result; a proposal the model did not check (or checked
  with other numbers) is checked by code, so the trajectory always holds the tool call behind a price;
- a label or rationale with an amount, a date or a booking claim is replaced by a neutral one;
- fewer than two valid proposals (or a failed / late model) -> the deterministic ``planning.build_variants``.

The HITL routing that depends on the result (direct flight missing, every variant over budget) stays in
the orchestrator.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from langchain_core.messages import BaseMessage

from vacation_agent.config import get_settings
from vacation_agent.graph import planning as P
from vacation_agent.graph.search import ToolLoopRun, tool_loop
from vacation_agent.tools.runner import ToolRequest
from vacation_agent.tools.travel import budget_tool

log = logging.getLogger(__name__)

AGENT = "variants"
VARIANT_TOOLS = {budget_tool.name: budget_tool}
MAX_POOL_FLIGHTS = 6
MAX_VARIANTS = 3
LABEL_MAX = 24
RATIONALE_MAX = 160

SYSTEM = """You compose the vacation variants the traveller will choose from.
Each variant is one outbound flight + one return flight + one hotel, referenced ONLY by the ids in the
offers (O*, I*, H*). Never invent ids, prices or offers.

1. Pick 3 candidate combinations that are really different for this traveller (for example the cheapest,
   the best value, the most comfortable: shorter flights or a better room), taking the preferences into account.
2. Check them with calculate_budget, all in parallel: flight_total = the outbound total_price + the return
   total_price (both already cover all travellers), hotel_total = the hotel's total_price (whole stay),
   and the budget and currency given in the task.
3. If a budget is given and every candidate is over it, check cheaper combinations once before answering.

Then answer with ONLY a JSON array (no other text, no markdown), 2 or 3 items, cheapest first:
[{"outbound": "O1", "inbound": "I1", "hotel": "H1", "label": "...", "rationale": "..."}]
label: 1-2 words in Romanian (e.g. "Economic", "Echilibrat", "Confort", "Familie").
rationale: one short Romanian phrase saying why this variant suits the traveller. No prices, amounts,
dates or booking claims in label or rationale."""


@dataclass
class Pool:
    outbound: dict[str, dict[str, Any]] = field(default_factory=dict)
    inbound: dict[str, dict[str, Any]] = field(default_factory=dict)
    hotels: dict[str, dict[str, Any]] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return bool(self.outbound and self.inbound and self.hotels)


@dataclass
class ComposedVariants:
    variants: list[dict[str, Any]]  # budget attached, ids V1.., cheapest first
    direct_unmet: bool
    messages: list[BaseMessage]
    proposed_by_llm: bool


def _shortlist(offers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The cheapest offers plus the fastest one, so a comfort variant stays possible."""
    by_price = sorted(offers, key=lambda f: f["total_price"])
    picked = by_price[:MAX_POOL_FLIGHTS]
    if offers:
        fastest = min(offers, key=lambda f: (P.iso_minutes(f["duration"]), f["total_price"]))
        if fastest not in picked:
            picked = picked[: MAX_POOL_FLIGHTS - 1] + [fastest]
    return picked


def build_pool(
    outbound: list[dict[str, Any]], inbound: list[dict[str, Any]], hotels: list[dict[str, Any]], prefer_direct: bool
) -> tuple[Pool, bool]:
    """Usable offers under short ids, and whether the direct-flight preference could NOT be met."""
    out, out_unmet = P.select_flights(outbound, prefer_direct)
    inn, in_unmet = P.select_flights(inbound, prefer_direct)
    available = sorted((h for h in hotels if h.get("available")), key=lambda h: h["total_price"])
    pool = Pool(
        outbound={f"O{i + 1}": f for i, f in enumerate(_shortlist(out))},
        inbound={f"I{i + 1}": f for i, f in enumerate(_shortlist(inn))},
        hotels={f"H{i + 1}": h for i, h in enumerate(available)},
    )
    return pool, out_unmet or in_unmet


def _flight_view(fid: str, f: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": fid,
        "flight": f["flight_number"],
        "departure": f["departure_at"],
        "arrival": f["arrival_at"],
        "duration_min": P.iso_minutes(f["duration"]),
        "stops": f.get("stops", 0),
        "total_price": f["total_price"],
    }


def _hotel_view(hid: str, h: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": hid,
        "name": h["name"],
        "room": h.get("room_type", ""),
        "nights": h.get("nights"),
        "rooms": h.get("rooms"),
        "total_price": h["total_price"],
    }


def _task(
    pool: Pool,
    *,
    budget: float | None,
    currency: str,
    adults: int,
    children: int,
    preferences: list[str],
    rejected: list[str],
) -> str:
    offers = {
        "outbound_flights": [_flight_view(k, f) for k, f in pool.outbound.items()],
        "return_flights": [_flight_view(k, f) for k, f in pool.inbound.items()],
        "hotels": [_hotel_view(k, h) for k, h in pool.hotels.items()],
    }
    return (
        f"Travellers: {adults} adults, {children} children. "
        f"Budget: {budget if budget is not None else 'none (pass budget=null)'} {currency}.\n"
        f"Preferences: {'; '.join(preferences) or 'none'}\n"
        f"Combinations the traveller already rejected (flight|flight|hotel_id), do not propose them again: "
        f"{', '.join(rejected) or 'none'}\n"
        f"Offers:\n{json.dumps(offers, ensure_ascii=False)}"
    )


def parse_proposals(text: str) -> list[dict[str, Any]]:
    """The JSON array of the model's final answer (tolerates a markdown fence or a sentence around it)."""
    match = re.search(r"\[.*\]", text or "", re.S)
    if not match:
        return []
    try:
        data = json.loads(match.group(0))
    except ValueError:
        return []
    return [p for p in data if isinstance(p, dict)] if isinstance(data, list) else []


def validate_proposals(proposals: list[dict[str, Any]], pool: Pool, rejected: list[str]) -> list[dict[str, Any]]:
    """Proposals that use pool ids, differ from each other and from the rejected ones (budget not yet attached)."""
    seen = set(rejected)
    variants: list[dict[str, Any]] = []
    for p in proposals:
        fo = pool.outbound.get(str(p.get("outbound", "")).strip())
        fi = pool.inbound.get(str(p.get("inbound", "")).strip())
        h = pool.hotels.get(str(p.get("hotel", "")).strip())
        if not (fo and fi and h):
            log.info("variants: proposal %s dropped (id not in the offers)", p)
            continue
        v = {
            "label": str(p.get("label") or "").strip()[:LABEL_MAX],
            "rationale": str(p.get("rationale") or "").strip()[:RATIONALE_MAX],
            "outbound": fo,
            "inbound": fi,
            "hotel": h,
        }
        sig = P.signature(v)
        if sig in seen:
            log.info("variants: proposal %s dropped (duplicate or rejected)", sig)
            continue
        seen.add(sig)
        v["signature"] = sig
        variants.append(v)
        if len(variants) == MAX_VARIANTS:
            break
    return variants


def _budget_args(v: dict[str, Any], budget: float | None) -> dict[str, Any]:
    return {
        "flight_total": v["outbound"]["total_price"] + v["inbound"]["total_price"],
        "hotel_total": v["hotel"]["total_price"],
        "budget": budget,
        "currency": v["hotel"].get("currency", "EUR"),
    }


def _close(a: Any, b: float | None) -> bool:
    if a is None or b is None:
        return a is None and b is None
    try:
        return abs(float(a) - float(b)) <= 0.01
    except (TypeError, ValueError):
        return False


def _checked_budget(run: ToolLoopRun, args: dict[str, Any]) -> dict[str, Any] | None:
    """A calculate_budget result the model already obtained for exactly these numbers."""
    for call in run.calls:
        res = call.result
        if call.name != "calculate_budget" or not (isinstance(res, dict) and res.get("ok")):
            continue
        if all(_close(call.args.get(k), args[k]) for k in ("flight_total", "hotel_total", "budget")):
            return res
    return None


def _clean_text(v: dict[str, Any], budget: float | None, start: date, end: date, i: int) -> None:
    """Keep the model's label/rationale only if they hold no invented amount, date or booking claim."""
    issues = P.verify_text(f"{v['label']} {v['rationale']}", v, budget, start, end)
    if issues or re.search(r"\d", v["label"]) or not v["label"]:
        v["label"] = f"Varianta {i + 1}"
    if issues or not v["rationale"]:
        v["rationale"] = "combinație disponibilă de zboruri și cazare"


async def compose_variants(
    outbound: list[dict[str, Any]],
    inbound: list[dict[str, Any]],
    hotels: list[dict[str, Any]],
    *,
    prefer_direct: bool,
    rejected: list[str],
    budget: float | None,
    adults: int,
    children: int,
    preferences: list[str],
    start: date,
    end: date,
) -> ComposedVariants:
    pool, direct_unmet = build_pool(outbound, inbound, hotels, prefer_direct)
    if not pool:
        return ComposedVariants([], direct_unmet, [], False)

    currency = next(iter(pool.hotels.values())).get("currency", "EUR")
    run = await tool_loop(
        SYSTEM,
        _task(
            pool,
            budget=budget,
            currency=currency,
            adults=adults,
            children=children,
            preferences=preferences,
            rejected=rejected,
        ),
        VARIANT_TOOLS,
        max_steps=4,
        budget_s=get_settings().variants_llm_budget_s,
        agent=AGENT,
    )
    variants = [] if run.llm_failed else validate_proposals(parse_proposals(run.final_text), pool, rejected)
    proposed_by_llm = len(variants) >= 2
    if not proposed_by_llm:
        fallback, _ = P.build_variants(outbound, inbound, hotels, prefer_direct=prefer_direct, rejected=rejected)
        if fallback or not variants:
            variants = fallback
        log.info("variants: using the deterministic variants (%d)", len(variants))
    for i, v in enumerate(variants):
        v["id"] = f"V{i + 1}"

    # Every total comes from a calculate_budget result: the model's own check when it used these exact numbers,
    # otherwise a call made here (visible in the trajectory like the model's).
    results: dict[str, dict[str, Any]] = {}
    missing: list[ToolRequest] = []
    for v in variants:
        args = _budget_args(v, budget)
        found = _checked_budget(run, args)
        if found is not None:
            results[v["id"]] = found
        else:
            missing.append(ToolRequest("calculate_budget", args, id=f"call_budget_{v['id']}"))
    if missing:
        batch = await run.run_requests(missing, VARIANT_TOOLS, thought="Computing the cost of each variant.")
        results.update({r.id.removeprefix("call_budget_"): batch.results[r.id] for r in missing})

    variants = [P.attach_budget(v, results[v["id"]]) for v in variants]
    variants.sort(key=lambda v: v["total"] if v.get("total") is not None else float("inf"))
    for i, v in enumerate(variants):
        v["id"] = f"V{i + 1}"
        if proposed_by_llm:
            _clean_text(v, budget, start, end, i)
    return ComposedVariants(variants, direct_unmet, run.messages, proposed_by_llm)
