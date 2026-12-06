# vacation-planning-agent

AI vacation-planning assistant, exposed as a conversational HTTP API (course final project).

It collects the trip requirements and searches the course's mock travel APIs (flights, hotels, weather,
calendar). It builds up to three variants with tool-computed prices and asks for approval before every
decision with consequences. It answers destination questions from Wikivoyage guides, with citations, and
remembers user preferences across conversations, but only after the user explicitly agrees.

Stack: Python 3.11+, FastAPI, LangGraph (SQLite checkpoints, `interrupt()`), Google Gemini through LangChain,
Chroma with Gemini embeddings, SQLite long-term memory, LangSmith tracing, PDM and Docker.

## Components

The brief asks for 4 of 5 components. This project implements these four:

| Component | What it does | Code |
|---|---|---|
| Tools | 13 tools with Pydantic input schemas, each returning `{"ok": bool, ...}`. The LLM chooses the searches; a single runner executes them in parallel batches, retries once, and records every call in the history. | `tools/`, `graph/search.py`, `graph/lookup.py` |
| Human-in-the-Loop | LangGraph `interrupt()` before each decision with consequences: destination choice, accepting flights with stops, budget overrun, variant choice, final approval (calendar insert). Resumes with `Command(resume=...)`. | `graph/orchestrator.py`, `api/app.py` |
| RAG | Wikivoyage guides for 10 cities, chunked by section and embedded with Gemini `gemini-embedding-001` (the index ships as a snapshot, so the server runs no model). Retrieval is filtered by city with a relevance threshold. Answers cite revision permalinks, and the agent says so when a city or topic is outside the corpus. | `rag/` |
| Memory | Short-term: the checkpointed `TripState` per conversation. Long-term: preferences per `user_id` in SQLite, saved only after an explicit "yes"; users can list or erase them, in chat or through the API. | `graph/state.py`, `memory/` |

Multi-agent is deliberately **not** implemented. The system is a single agent: one graph, one bounded
tool-calling search loop, no specialist sub-agents.

## Architecture

![Agent graph](docs/agent_graph.png)

- `start_turn` analyses the message with structured output (intents and trip slots). It also handles
  preference confirmation, "forget me", booking requests (refused honestly) and guide questions (RAG).
- Direct questions (weather, calendar, prices) take the short path `start_turn -> lookup -> respond`.
  Only the needed tools run, in parallel, and the reply is written by code from their results.
- Planning: `check_requirements` (missing slots get a plain clarification, not HITL) → `resolve_places` →
  `search` → `build_variants` (totals from `calculate_budget`) → HITL nodes → `generate_itinerary`
  (checked by `verify_text`) → `final_approval` → `finalize` (calendar insert only after approval).
- `search` is the only agentic loop: the LLM picks the searches under a time budget. Code then runs every
  required search the model skipped (both flight legs with a ±1 day fallback, hotel list then offers,
  weather, guide).
- `present_*` nodes write the question and options; the following `choose_*`/`approve_*` node calls
  `interrupt()` and interprets the answer as select / approve / reject / modify / unclear. A "modify"
  answer re-plans through `check_requirements`.
- The LLM (`llm.py`) falls back through a chain of Gemini models on 429 / 404 / 5xx errors.

The mermaid version of the graph is in [docs/graph.md](docs/graph.md) (`pdm run graph`).
The project rules (tool-grounded prices, booking honesty, HITL, tests) are in
[.specify/memory/constitution.md](.specify/memory/constitution.md).

## Quick start

```bash
pip install pdm            # once
pdm install                # .venv with runtime + dev dependencies
cp .env.example .env       # set GOOGLE_API_KEY (everything else has defaults)
pdm run ingest --from-snapshot   # load the committed RAG index (rag_index/) into Chroma, no API call
pdm run serve              # http://localhost:8000 (chat UI) and http://localhost:8000/docs
```

Docker (the image bakes in the RAG index from rag_index/, with no API call; keys are injected at runtime):

```bash
docker build -t vacation-agent .
docker run -p 8000:8000 --env-file .env vacation-agent
```

Several instances (the Devmind live deployment): set `DATABASE_URL` to a shared Postgres (e.g. Neon) in the
runtime environment, so every instance sees every conversation and preference, and set `CORPUS_REFRESH_DAYS=0`.

## API

| Endpoint | Purpose |
|---|---|
| `POST /chat` | One turn: `{user_id, conversation_id?, message}`. Returns `status` `completed` or `awaiting_approval` (with `pending_approval`) |
| `GET /conversations/{id}` | Full history, with `tool_calls` on assistant messages and `tool_call_id` on tool messages |
| `GET /users/{id}/conversations` | Conversation index of a user |
| `GET` / `DELETE /users/{id}/preferences` | Read or erase long-term preferences |
| `GET /health` | Liveness, plus the state of the background corpus refresh |

A conversation is bound to the `user_id` that started it; another user gets 403.

## Configuration

Settings are layered like Spring profiles, strongest first:

1. real environment variables: on the deploy platform, only the secrets (`GOOGLE_API_KEY`, `DATABASE_URL`,
   `LANGSMITH_API_KEY`, `LANGSMITH_AGENT_ID`, `WIKIMEDIA_CONTACT`);
2. `.env`: the same secrets locally, never committed (see [.env.example](.env.example));
3. `config/<APP_ENV>.env`: committed, non-secret settings of the profile. `APP_ENV` defaults to `local`
   ([config/local.env](config/local.env)); the Docker image sets `prod` ([config/prod.env](config/prod.env));
4. the defaults in `src/vacation_agent/config.py`.

Any setting can be overridden at a higher level; an unknown `APP_ENV` stops startup. `GET /health` shows the
active profile. The main settings:

- `GOOGLE_API_KEY`, `GEMINI_MODEL`, `GEMINI_FALLBACK_MODELS`.
- Latency bounds: `LLM_TIMEOUT_S`, `SEARCH_LLM_BUDGET_S`, `ITINERARY_LLM_BUDGET_S` (the judge flags turns over 45 s).
- `MOCK_API_BASE_URL` and `MOCK_API_FALLBACK_URL` (mirror), OAuth client id and secret.
- `DATA_DIR` holds the checkpoints, long-term memory and the Chroma index.
- `DATABASE_URL` (optional): Postgres for checkpoints, preferences and the conversation index instead of SQLite;
  required when several instances serve the API. Startup fails if it is set but unreachable.
- `EMBEDDING_MODEL`, `EMBEDDING_DIMENSIONS`, `RAG_TOP_K`, `RAG_MAX_DISTANCE`, `RAG_RUNNER_UP_MARGIN`.
- `WIKIMEDIA_CONTACT` is required by Wikimedia's robot policy for `fetch-corpus` and the background refresh.
  `CORPUS_REFRESH_DAYS` defaults to 120; 0 disables the refresh.
- LangSmith: `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY`, plus either `LANGSMITH_AGENT_ID` with
  `LANGSMITH_AGENT_ENVIRONMENT`, or `LANGSMITH_PROJECT`. Never set both: the SDK then drops every trace.
  Each turn appears as `chat_turn` or `resume_turn`, with `conversation_id`/`user_id` metadata.

## RAG corpus

`resources/corpus/` holds one JSON file per city: Paris, Rome, Barcelona, London, New York City, Tokyo,
Bangkok, Dubai, Sydney, Cairo. The guides come from Wikivoyage under CC BY-SA.

The city list is not in the code: the searchable cities are the guide files present in `CORPUS_DIR`
(`rag/catalog.py`). To add a city, add its Wikivoyage URL to `CORPUS_PAGES`, then run `fetch-corpus` and
`ingest`. Every non-empty section is indexed, however short (a one-line pointer such as Cairo's "for visa
requirements, see the Egypt article" is the guide's whole answer).

```bash
pdm run fetch-corpus [--force]     # download the guides (needs WIKIMEDIA_CONTACT)
pdm run ingest [--reset]           # chunk + embed with Gemini, write rag_index/ (commit it; --reset after a model change)
pdm run refresh-corpus [--force]   # re-download + re-index only the guides whose revision changed (updates rag_index/)
pdm run calibrate-rag              # check RAG_MAX_DISTANCE against the index (after a corpus/model change)
```

The API server also runs the refresh in the background every `CORPUS_REFRESH_DAYS`. New chunks are added
before stale ones are deleted, so searches never see a gap.

## Tests and evaluation

```bash
pdm run test     # 64 offline tests (~30 s): fake LLM, respx-mocked travel API, no keys needed
pdm run lint     # ruff
```

Course evaluation uses local-runner-v2.1 with judge-v2, on the four graded sets only (no `baseline`):

```bash
python runner.py --target http://localhost:8000 \
  --judge https://lab-10000-6-3036-svc51-27zuw5t5ra-lm.a.run.app \
  --sets tools,memory,rag,hitl --label "<name>"
```

Latest full run (job `264ea76867ec`, 2026-12-05): **96.2 / pass**. Per set: tools 100.0, hitl 97.3,
memory 95.3, rag 92.2. No critical check failed. A local copy of the 24 scenarios is in
[docs/judge_scenarios.json](docs/judge_scenarios.json).

## Project layout

```
src/vacation_agent/
  api/         FastAPI app, request/response schemas, history serialisation
  graph/       orchestrator (StateGraph), search loop, direct lookups, planning rules, requirements, state
  tools/       mock-API client (OAuth, retry, mirror fallback), travel tools, tool runner
  memory/      SQLite store (preferences, conversation index) and preference tools
  rag/         corpus fetch, ingest, index snapshot, retriever, Gemini embeddings, background refresh
  conversation.py   turn analysis, HITL answer interpretation, clarifications, guide answers
  llm.py            Gemini with a model fallback chain
tests/         offline test suite
docs/          graph, judge scenarios, requirement summaries
resources/     course material: Wikivoyage corpus and chat UI
```

## Limitations

- No booking or payment exists in the mock APIs. The assistant says so plainly and never claims a
  reservation; the only real side effect is the calendar insert.
- Weather comes from the mock by default (`TOOLS_BACKEND=real` switches weather to Open-Meteo).
- The guide corpus covers only the 10 cities above. For other cities the assistant reports the limit
  instead of answering from general knowledge.
