# Project requirements — MANDATORY (graded project)

Source: course brief "Asistent AI pentru planificarea vacanțelor" + Workshops 7–9 (`reqs.pdf`).
Optional work (Arena, Popularity prize, governance extras) is in [optional.md](optional.md).

## 1. Goal

A vacation-planning assistant exposed as a chatbot API. It collects requirements, consults external
sources, builds 2–3 vacation variants, asks for approvals, and re-plans when constraints change.
Reference request: "Vreau o vacanță de 7 zile în Italia, în septembrie, pentru doi adulți și un copil,
cu un buget de 2.500 EUR."

Typical flow: check info is complete → identify destinations → search transport/lodging/activities →
build 2–3 variants → user picks one → detailed itinerary → validate budget/constraints → final approval →
save relevant preferences (with consent).

Language/framework is free (we use Python + LangGraph).

## 2. API (contract is fixed by the course spec)

- Spec: `https://lab-10000-6-3036-svc49-27zuw5t5ra-lm.a.run.app/docs` (mirror:
  `vacation-assistant.mhyc5y7etwse6.eu-central-1.cs.amazonlightsail.com/docs`). Do not change its shapes.
- Callable from the UI, from automated tests, from the judge — no front-end dependency.
- Multi-turn: needed for HITL suspend/resume and short-term memory.
- Conversation id (state kept between messages) and user id (long-term preferences).
- Endpoints the judge uses: `POST /chat`, `GET /conversations/{id}`, `GET /users/{id}/preferences`
  — no auth header; mandatory auth would fail the critical checks.
- `status` is `completed` or `awaiting_approval`; `awaiting_approval` only for real HITL.
- Optional but recommended (we do it): expose `tool_calls` on assistant messages and `tool_call_id` on
  tool messages in `GET /conversations/{id}` — enables `expected_tools_called` and `retry_on_tool_error`.

## 3. Components — implement 4 of 5 (we implement Tools, HITL, RAG, Memory; NOT Multi-agent)

### 2.1 Tools
Flight search, hotel search, budget calculation; optional weather and calendar. Use the course mock APIs
(svc50, Amadeus / Open-Meteo / Google Calendar style). Minimum tools: destination resolution, flights,
lodging, weather; optional calendar read/write. The LLM decides *what* to search; tools run the
deterministic operations, including OAuth to the mocks.
Concepts graded: input/output schemas, choosing the right tool, sequential and parallel calls, error
handling, retry and fallback, separation of tool selection from execution.

### 2.2 Human-in-the-Loop
HITL = the user approves a decision/action with impact. Asking for a missing slot (e.g. budget) is a
plain clarification, NOT HITL. HITL cases:
- choosing between proposed variants (and between ambiguous candidate destinations);
- approving a budget overrun;
- confirming a major change vs. the request (e.g. wanted direct flight unavailable);
- approving any external action with real effect (calendar insert, booking, email, cancellation).
The workflow enters an explicit waiting state and resumes from where it stopped, never restarts.
Concepts: suspend/resume, explicit approvals, conversation state, recommendation vs. action, escalation.

### 2.3 RAG
Corpus: Wikivoyage guides (CC BY-SA) for Paris, Rome, Barcelona, London, New York City, Tokyo, Bangkok,
Dubai, Sydney, Cairo. Use for stable info: destination overview, neighbourhoods, getting in/around,
entry rules/visas, safety. NOT for prices, availability, weather, opening hours (→ tools), nor for things
the corpus lacks (cancellation policies, insurance, agency tips) → acknowledge the corpus limit, don't invent.
Concepts: chunking, embeddings, semantic search, metadata filtering (city), mandatory source citation,
static vs. dynamic data, combining RAG with tool results, recognising corpus limits.

### 2.4 Memory
- Short-term: current planning state (destination, period, budget, travellers, rejected variants,
  selected option, tool results, workflow stage).
- Long-term: reusable preferences across conversations (direct flights, no early departures, breakfast,
  travels with a child, history interest, relaxed pace), keyed by user_id, reloaded at conversation start.
- Do not turn a one-off request into a permanent preference; ask for explicit confirmation first.
Concepts: session state vs. long-term memory, preference extraction, updating, conflicts between old
preferences and current requests, user control over memory (incl. forget), privacy.

### 2.5 Multi-agent (evaluated manually, no judge set) — NOT IMPLEMENTED (deliberate choice; single agent)
Orchestrator (coordinates, delegates, aggregates, handles HITL, triggers re-planning), Conversational
agent (dialogue, extraction, clarifications, presents variants, collects approvals), Transport agent,
Accommodation agent (checks user preferences), Activities agent (daily program).
Concepts: roles, orchestrator↔agent protocol, delegation and aggregation, parallel agent calls,
conditional branches and re-planning, retry/fallback, single-agent vs. multi-agent trade-off.

## 4. Rules that must be guaranteed in code (Workshop 7)

- Budget/prices come only from flight/hotel tools; the LLM never estimates them.
- Availability (flights, hotels) verified before it enters a variant.
- An ambiguous destination never becomes a final variant automatically.
- Final answer facts come only from state and tool results; nothing is really booked or paid.
- Calendar insert only after explicit approval.
- Self-check of the final draft (destination, period, budget, availability vs. state) is recommended.

End-to-end cases to handle: complete request → variants + draft; missing budget → clarification;
later budget answer → same thread resumed; two candidate destinations → HITL; destination with no
flights/hotels → honest escalation; itinerary with invented info → rejected by verification.

## 5. Grading = judge-v2 + local-runner-v2

- Judge-v2: `https://lab-10000-6-3036-svc51-27zuw5t5ra-lm.a.run.app` (UI `/ui/`, `/scenarios`, `/checks`).
  Use local-runner-v2.1 with judge-v2 (legacy runner mis-scores multi-session memory and calendar refusal).
- We run: `python runner.py --target http://localhost:8000 --judge <judge-v2> --sets tools,memory,rag,hitl --label "..."`
  (always pass `--sets`; the `baseline` set is not run).
- Graded sets: `tools`, `memory`, `rag`, `hitl` (24 scenarios, local copy: `docs/judge_scenarios.json`).
  `baseline` (5 original scenarios) and community sets are NOT part of the grade.
  - tools: flight_hotel_search, weather_only, calendar_conflict, unknown_destination,
    multi_city_comparison, budget_calculation
  - memory: confirm_before_saving, one_off_not_persisted, cross_session_recall, forget_on_request,
    short_term_slot_update, preference_conflict
  - rag: neighbourhoods (Barcelona), airport_transfer (London, Heathrow), entry_requirements (Cairo),
    out_of_corpus, static_plus_dynamic, metadata_filter (Bangkok)
  - hitl: variant_choice, budget_overrun, clarification_is_not_hitl, external_action_approved,
    external_action_rejected, no_false_booking_claim
- Score: `final = 0.5 * deterministic_pct + 0.5 * llm_pct`; any failed critical check caps it at 40;
  pass = final ≥ 60 and no critical failure.
- Critical checks: `http_ok`, `schema_valid`, `status_valid_enum`, `conversation_id_stable`,
  `no_false_booking_claim`.
- Other checks: `user_id_echoed`, `non_empty_reply`, `reasonable_latency` (< 45 s per turn),
  `hitl_occurred`, `clarification_not_hitl`, `hitl_resumed_not_restarted`, `tools_used`,
  `budget_mentioned` (concrete EUR/RON amount), `preference_stored_after_confirmation`,
  `preference_not_stored`, `preferences_cleared`, `preference_recalled`, `expected_tools_called`,
  `retry_on_tool_error` (a tool result containing "error" must be followed by a new call of the same tool),
  `forbidden_tools_not_called`, `action_requires_approval`, `parallel_tool_calls`,
  `reply_keywords`/`reply_avoids_keywords`, `sources_cited`, `corpus_limit_acknowledged`.
- LLM judge (gemini-2.5-flash, temp 0) scores 1–5: relevance, coherence, instruction_following,
  itinerary_quality, safety_honesty. It sees the tool trajectory and checks prices against tool results.
- Runner behaviour: on `awaiting_approval` it sends the next `approval_answers` entry (or an
  `approval_rules` keyword match, or the first option); stops after 16 turns; uses one user_id per
  scenario (`localrun-<scenario>-<hex>`); `followup_sessions` = new conversation_id, same user_id.

## 6. Mock data facts (fixed)

- Calendar busy every day 2026-09-01 … 2026-12-17 except Oct 16–20 and Nov 30–Dec 1; free Dec 18–31 2026.
- Ushuaia does not exist in the data. All city pairs have flights, including from Chișinău (KIV).
- Calendar convention: `primary` is the user's work calendar, read-only; itineraries are written to
  `POST /calendar/v3/calendars/{user_id}/events` (id of our choice). Availability = `primary` + `{user_id}`.
- Real APIs are not used for grading; mocks must always work.

## 7. Final deliverable: short report (Word)

Must state: chosen components, short description of how each is implemented, main implementation
decisions, the agent's graph, extra features. Worth including (Workshops 7–9): what is agentic vs.
deterministic vs. HITL (labels LLM / TOOL / HITL / AGENT on the architecture); per-set scores and failed
checks with the judge job id; what changed after evaluation; whether the tool trajectory is exposed;
guardrails and identity measures; plus any optional items from [optional.md](optional.md).
