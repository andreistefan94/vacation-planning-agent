# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

The non-negotiable project rules (language, tool-grounded prices, booking honesty, HITL, tool
execution, contracts, tests) are in the constitution, imported here:

@.specify/memory/constitution.md

The course brief is summarised in two files. The mandatory (graded) scope is imported here. The optional
scope (Arena, Popularity prize, guardrails, identity, governance extras) is in
`docs/requirements/optional.md`; read it only when working on those.

@docs/requirements/mandatory.md

## Project

Course final project: AI vacation-planning assistant exposed as a conversational HTTP API. It implements 4 of
the brief's 5 components: Tools, Human-in-the-Loop, RAG and Memory. Multi-agent is deliberately NOT implemented:
it is a single agent (one graph, one tool-calling search loop, no specialist sub-agents). Do not reintroduce
specialist agents or an orchestrator/agent protocol.

External contracts:
- Assistant API spec: `https://lab-10000-6-3036-svc49-27zuw5t5ra-lm.a.run.app/openapi.json`
- Mock travel APIs (Amadeus / Open-Meteo / Google Calendar style): `.../svc50.../docs`.
- Judge + scenarios: judge-v2 `https://lab-10000-6-3036-svc51-27zuw5t5ra-lm.a.run.app/scenarios` (use it with
  local-runner-v2; the legacy judge svc48 and legacy runner mis-score multi-session memory scenarios). It checks `hitl_occurred`, `hitl_resumed_not_restarted`,
  `tools_used`, `expected_tools_called`, `budget_mentioned`, `retry_on_tool_error`,
  `preference_stored_after_confirmation`, `no_false_booking_claim`.
  A local copy of the 24 official scenarios (tools, memory, rag, hitl), with their user messages, approval
  answers, rubrics and checks, is in `docs/judge_scenarios.json`. Use it when changing behaviour the judge scores.
  Run only these four sets (`--sets tools,memory,rag,hitl`); the `baseline` set is not used.
- `resources/` holds course-provided material: `corpus/` (Wikivoyage guides), plus the UI and the local runner.

Mock API quirks the code relies on:
- Flight `grandTotal` is per traveller.
- Hotel `price.total` is per night per room.
- `/reference-data/locations` needs an exact English city name or an IATA code.
- Missing parameters return 200 with empty data.

## Commands (PDM)

```
pdm install                      # create .venv and install deps (incl. dev group)
pdm run serve                    # uvicorn with reload on :8000
pdm run test                     # pytest (all tests are offline: fake LLM + respx-mocked HTTP)
pdm run pytest tests/test_api_flows.py::test_full_trip_with_hitl_choices_and_calendar   # single test
pdm run lint / pdm run fmt       # ruff check / ruff format
pdm run fetch-corpus [--force]   # download the CORPUS_PAGES guides (default: the 10 course cities) as resources/corpus/<city>.json
                                 # (needs WIKIMEDIA_CONTACT in .env - Wikimedia robot policy)
pdm run ingest [--reset]         # chunk + embed resources/corpus into Chroma with Gemini (~45 s, needs
                                 # GOOGLE_API_KEY) and write the committed snapshot rag_index/*.json.gz
pdm run ingest --from-snapshot   # load rag_index/ into Chroma with no API call (what the image build runs)
pdm run refresh-corpus [--force] # download + re-index only guides whose Wikivoyage revision changed
pdm run calibrate-rag            # distances of standard relevant/unrelated probes vs RAG_MAX_DISTANCE
pdm run graph                    # print the LangGraph as mermaid
docker build -t vacation-agent . && docker run -p 8000:8000 --env-file .env vacation-agent
```

If `pdm` is not on PATH, use `python -m pdm ...` (system Python). With `.venv` activated, PDM is not
available; run modules directly instead, e.g. `python -m vacation_agent.rag.ingest`, `python -m pytest`.

The corpus format is one JSON file per city: `{city, title, url, license, revision_id, retrieved_at,
sections: [{heading, path, level, text}]}`. `path` (e.g. "Get in > By plane") becomes the chunk's `section`
metadata, which is used in citations.

Configuration is layered like Spring profiles (`config.py`), strongest first: real environment variables (the
secrets, on the deploy platform), `.env` (local secrets, never committed, see `.env.example`),
`config/<APP_ENV>.env` (committed, non-secret; `APP_ENV` defaults to `local`, the image sets `prod`), then the
defaults in `Settings`. Never put a secret in `config/` (a test checks it). An unknown `APP_ENV` stops startup.
`DATA_DIR` holds the checkpoints, long-term memory and Chroma index (all SQLite or local files).

## Architecture

### Request path
`api/app.py` `ChatService.chat`, thread_id = conversation_id:
- If the thread has a pending `interrupt`, it resumes with `Command(resume=message)`.
- Otherwise it invokes the graph with a new `HumanMessage`.
- When the run stops on an interrupt, the payload `{kind, question, options, reply}` becomes
  `pending_approval` and `reply`. Otherwise `reply` is `state.last_reply`.

### Graph
`graph/orchestrator.py` is a LangGraph `StateGraph`. Routing uses `Command(goto=...)` returned from
nodes. The module docstring contains the flow diagram.
- `start_turn` loads long-term preferences on the first turn, runs the turn analysis
  (`conversation.py`, structured output), merges slots into `request`, and handles
  preference confirmation, booking honesty and RAG questions.
- HITL nodes follow the pattern `present_*` then `choose_*`/`approve_*`: the `present_*` node writes
  the AIMessage and `pending_payload`; the next node calls `interrupt()` and interprets the answer
  with `interpret_decision` (select, approve, reject, modify, unclear).
- `search` calls `graph/search.run_search`: one bounded tool-calling loop (`tool_loop`, time budget
  `SEARCH_LLM_BUDGET_S`) where the LLM picks flight, hotel, weather and guide searches, then code runs every
  required search it skipped (both flight legs with a ±1 day fallback, hotel list then offers, weather, guide)
  in parallel batches. Results go to `transport` / `accommodation` / `activities` in the state.
- `build_variants` calls `graph/variants.compose_variants`: a second bounded tool loop (`VARIANTS_LLM_BUDGET_S`)
  where the LLM picks 2-3 flight+hotel combinations from the searched offers (short ids O*/I*/H*), checks them
  with `calculate_budget` and writes their label and rationale. Code keeps only proposals with pool ids
  (available hotels; direct flights only when wanted and found), not rejected, distinct; prices every total with
  `calculate_budget` (reusing the model's call when its numbers match); neutralises a label/rationale that fails
  `verify_text`; and falls back to `planning.build_variants` below two valid proposals. HITL routing stays in code.
- `generate_itinerary`: `planning.generate_program` is a bounded tool loop too; the writer may call
  `search_travel_guide` (always filtered on the trip city, results numbered `cite_as` to continue the [n]
  citations), then `verify_text`, one regeneration, and the template.
- Business rules live in `graph/planning.py` and `graph/requirements.py`; `verify_text` checks the
  generated itinerary.
- Direct questions skip planning: intents `weather_question`, `calendar_check` and `price_lookup` route
  `start_turn -> lookup -> respond` (`graph/lookup.py`). It runs only the tools the question needs (searches
  for several cities and both flight legs in one parallel batch), totals via `calculate_budget`, and writes
  the reply in code. No HITL, never writes the calendar. A lookup missing details is kept as
  `pending_lookup` and completed by the next message.
- The budget is optional: without one, plans show tool-computed totals and no overrun approval is asked.

### LLM
- `llm.get_llm()` returns `FallbackChatGoogle`: it tries `GEMINI_MODEL`, then each of `GEMINI_FALLBACK_MODELS`
  (comma-separated) in order. A model that answers 429 is skipped until its quota refreshes (the server's retry
  delay, or the next midnight Pacific time for daily limits). A 429 is not retried in place. A 404 (model
  retired for new keys, e.g. `gemini-2.5-flash-lite`) skips the model for a day; a persistent 5xx for 30s.

### Tools
- `tools/travel.py` holds the tools; `tools/client.py` handles OAuth token, tenacity retry and
  mirror fallback; `tools/runner.execute_tools` runs them.

### Memory and RAG
- **Short-term memory:** the checkpointed `TripState` (`graph/state.py`).
- **Long-term memory:** `memory/store.py` (SQLite: preferences per user_id, conversation index).
- **Shared state for live:** the Devmind platform runs the image as several instances with no scaling setting,
  so local SQLite splits conversations between them. When `DATABASE_URL` is set (Neon Postgres, runtime env
  only), `memory/checkpointer.open_checkpointer` uses `AsyncPostgresSaver` on a checked pool and `get_store()`
  returns `memory/pg_store.PostgresMemoryStore` (same interface). Without it, SQLite in `DATA_DIR`. A set but
  unreachable database stops startup (`DatabaseUnavailable`, URL never logged); never fall back to SQLite.
  Postgres tests in `tests/test_storage.py` run only with `TEST_DATABASE_URL` (local `postgres:16` container).
  On Windows psycopg async needs a `SelectorEventLoop` (the tests set it; the image runs on Linux).
- **RAG:** `rag/ingest.py` splits on section headings, then by size, with `city/section/source_url/license`
  metadata. Embeddings come from `rag/embeddings.py`: Gemini `gemini-embedding-001` through the API (same
  `GOOGLE_API_KEY` as the LLM), 768 dimensions (`EMBEDDING_DIMENSIONS`), task types RETRIEVAL_DOCUMENT /
  RETRIEVAL_QUERY, L2-normalized in the wrapper, retried `EMBEDDING_ATTEMPTS` times. The client is created on
  the first embedding call, so opening the index needs no key. No model runs in the server: the former local
  sentence-transformers model with torch took ~750 MiB and got the 1 GiB live instances killed (idle RSS
  ~830 MiB before, ~180 MiB now). Each model and size gets its own Chroma collection
  (`Settings.collection_name`), so changing either requires `ingest --reset`.
- **Index snapshot:** the image build has no API key, so it cannot embed the corpus. `pdm run ingest` writes
  `rag_index/<collection>.json.gz` (chunks, metadata, float32 vectors, the guide revisions it was built from;
  reproducible bytes) and the image loads it with `ingest --from-snapshot`, without any API call. Commit the
  snapshot after every `ingest`; `refresh-corpus` re-exports it when guides changed. A snapshot whose
  revisions differ from `resources/corpus` is refused, and `test_committed_snapshot_matches_the_corpus` fails.
- Every non-empty section becomes a chunk, however short; only a splitter's short tail is appended to the
  previous piece. Do not merge short sections into neighbours: it dilutes their embedding (measured with
  `calibrate-rag` on the former local model: Cairo's visa pointer fell from distance 0.10 to 0.28).
- The covered cities come from the corpus files (`rag/catalog.py`: `corpus_catalog`, `canonical_city`), never
  from a list in the code. `CORPUS_PAGES` only says what `fetch-corpus` downloads; `CITY_ALIASES` only adds
  spellings (Romanian exonyms).
- `rag/retriever.py` filters by city and takes the `RAG_TOP_K` (6) nearest chunks; `relevant_hits` then
  applies `RAG_MAX_DISTANCE` (0.33) to the best chunk only (over it: the guides do not answer) and keeps the
  runners-up within `RAG_RUNNER_UP_MARGIN` (0.04) of the best. Gemini puts a city's passages in a narrow band
  (official questions' best at 0.24-0.32, Paris cancellation/insurance from 0.336), so a fixed cut-off per
  chunk would drop runners-up such as Heathrow Express (4th-5th for airport_transfer) on a small rewording.
  Check with `pdm run calibrate-rag` after changing the corpus or the embedding model.
- Custom judge scenario sets (community format) live in `docs/scenario_sets/`; validate them with
  `POST <judge-v2>/scenario-sets/validate` (dry run, publishes nothing).

The corpus updates itself:
- The API server starts `rag/refresh.refresh_loop` as a background task. It runs every
  `CORPUS_REFRESH_DAYS` (default 120, about 4 months; 0 disables it) and needs `WIKIMEDIA_CONTACT`.
- Each run makes one revision check for all 10 pages, then re-downloads and re-indexes only the changed
  cities.
- Chunk ids are `city|rev<id>|n`. New chunks are added before the stale ones are deleted.
- State is kept in `DATA_DIR/corpus_refresh.json` and exposed in `GET /health`. The image seeds it at build
  (`refresh --seed`), so a fresh container never re-indexes at startup; live uses `CORPUS_REFRESH_DAYS=0`.
- Citations use the revision permalink (`...index.php?title=X&oldid=<revision_id>`).

### Tracing (LangSmith)
- `config.get_settings()` exports `.env` and the profile file with `load_dotenv()` (real env first), so the
  `LANGSMITH_*` variables reach LangChain. `config/prod.env` sets `LANGSMITH_AGENT_ENVIRONMENT=prod`, `local.env` `local`.
- `ChatService.chat` names each run `chat_turn`/`resume_turn` and attaches `conversation_id`/`user_id` metadata.
  Each graph node (e.g. `search`) appears as a child run, with its LLM and tool calls nested under it.

### Tests
- `tests/conftest.py` defines `FakeLLM`: structured outputs are scripted by substring of the user
  message, and `bind_tools` makes no tool calls, so the deterministic plans run, unless `tool_turns[<tool name>]`
  scripts the AIMessages of a loop that binds that tool (see `tests/test_variants.py`). It also forces
  tracing off.
- `MockTravelApi` (respx) mirrors the mock API's response shapes.
