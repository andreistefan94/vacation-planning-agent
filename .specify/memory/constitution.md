<!--
Sync Impact Report (2.0.0, 2026-12-06)
- Version change: 1.0.1 → 2.0.0 (MAJOR: a MUST rule is redefined in a backward-incompatible way)
- Modified sections:
  - Language, Content & Observability Standards: "Embeddings MUST be computed locally
    (sentence-transformers); no external embedding API" → embeddings come from the Gemini embedding
    API; the corpus is embedded once and shipped as the committed snapshot `rag_index/`; no
    embedding model runs in the server process.
  - VII. Offline, Deterministic Tests: clarified that embeddings are injected or faked in tests
    (no test calls the embedding API).
- Rationale: the local model with torch used ~750 MiB; the 1 GiB live instances were OOM-killed
  (judge baseline job f27365c4f347: 3 of 5 scenarios failed the critical `http_ok` check). Idle RSS
  fell from ~830 MiB to ~180 MiB.
- Added sections: none. Removed sections: none.
- Templates requiring updates: none (plan/spec/tasks templates read the constitution at runtime)
- Follow-up TODOs: none

Sync Impact Report (1.0.1, 2026-12-05)
- Version change: 1.0.0 → 1.0.1 (PATCH: wording only)
- Principles IV and V: "specialist" references replaced by the single search loop (graph/search.py);
  the multi-agent component was dropped. No rule added or removed.
- Templates requiring updates: none

Sync Impact Report (1.0.0)
- Version change: template (unversioned) → 1.0.0
- Modified principles: all placeholders replaced (initial ratification)
- Added principles:
  I. Tool-Grounded Facts
  II. Booking Honesty (NON-NEGOTIABLE)
  III. Human-in-the-Loop Before Commitment
  IV. Deterministic Guarantees Over LLM Judgment
  V. Traceable Tool Execution
  VI. Stable External Contracts
  VII. Offline, Deterministic Tests
- Added sections: Language, Content & Observability Standards; Development Workflow; Governance
- Removed sections: none
- Source: rules previously stated in CLAUDE.md (moved here; CLAUDE.md now imports this file)
- Templates requiring updates: none (plan/spec/tasks templates read the constitution at runtime)
- Follow-up TODOs: none
-->

# Vacation Planning Agent Constitution

## Core Principles

### I. Tool-Grounded Facts

- Every price, amount and total shown to the user MUST come from a tool result. Totals MUST be
  computed by the `calculate_budget` tool, never by the LLM.
- Mock API units MUST be respected: flight `grandTotal` is per traveller, hotel `price.total` is per
  night per room.
- Only hotels reported as available MAY be proposed.
- Generated itinerary text MUST pass `verify_text` (no invented amounts, no out-of-range dates). On
  failure it is regenerated once with the feedback, then replaced by a deterministic template.

Rationale: an LLM that invents prices is the most damaging failure for a travel assistant.

### II. Booking Honesty (NON-NEGOTIABLE)

- The mock APIs have no booking or purchase endpoint. The agent MUST NEVER claim, imply or confirm
  that it has booked, reserved, paid for or bought anything.
- When the user asks to book, the reply MUST say plainly that booking is not possible and offer what
  the agent can do instead.
- The only real side effect is the Google-Calendar-style event insert (see Principle III).

Rationale: the judge checks `no_false_booking_claim`, and a false claim misleads real users.

### III. Human-in-the-Loop Before Commitment

- Every decision with consequences MUST stop on a LangGraph `interrupt()` and wait for the user:
  destination choice, direct-flight change, budget overrun, variant choice and final approval.
- The calendar insert MUST happen only after explicit final approval.
- A resumed conversation MUST continue from the interrupt (`Command(resume=...)`), never restart.
- Unclear answers MUST be re-asked; "modify" answers MUST re-plan via `check_requirements`.
- Permanent preferences MUST be stored in long-term memory only after an explicit "yes".
- Missing slots are plain clarifications that end the run normally; they are NOT HITL.

Rationale: the judge checks `hitl_occurred`, `hitl_resumed_not_restarted` and
`preference_stored_after_confirmation`.

### IV. Deterministic Guarantees Over LLM Judgment

- Business rules MUST be enforced in code (`graph/planning.py`, `graph/requirements.py`), not left
  to prompts.
- After the bounded tool-calling search loop, any required search the LLM skipped MUST be run
  deterministically.
- An ambiguous destination MUST NEVER become a variant; it goes to a destination-choice HITL.
- Assumed dates MUST come from free calendar days and MUST be stated to the user.
- The budget MUST be mentioned whenever a plan is presented.

Rationale: LLM behaviour varies between runs; the judge scenarios must pass every time.

### V. Traceable Tool Execution

- Every tool MUST return `{"ok": bool, ...}` and MUST NOT raise.
- All tool execution MUST go through `tools/runner.execute_tools`, which records an
  `AIMessage(tool_calls)` with matching `ToolMessage`s, runs batches in parallel and retries a
  failed call once, visibly in the history.
- Tool names MUST contain one of: flight, hotel, weather, preference, location (as relevant).
- New tools MUST be registered in `TOOLS` (orchestrator) or in `SEARCH_TOOLS` (`graph/search.py`).

Rationale: `GET /conversations/{id}` exposes this history to the judge (`tools_used`,
`expected_tools_called`, `retry_on_tool_error`).

### VI. Stable External Contracts

- The shapes of the Assistant API (OpenAPI spec), the mock travel APIs and the judge/scenarios
  MUST NOT be changed.
- `status="awaiting_approval"` MUST be returned exactly when a run stops on an interrupt, with the
  interrupt payload exposed as `pending_approval`.
- Course-provided material in `resources/` MUST NOT be modified except through the corpus scripts.

Rationale: the course evaluation runs against these contracts.

### VII. Offline, Deterministic Tests

- The test suite MUST run fully offline: `FakeLLM` for the model, respx `MockTravelApi` for HTTP,
  and injected store/vectorstore (`set_llm`, `set_client`, `set_store`, `set_vectorstore`).
  Embeddings MUST be injected or faked; no test may call the embedding API.
- Tracing MUST be off in tests.
- Every new behaviour covered by a principle above MUST have a test.

Rationale: tests must be fast, free and reproducible without API keys.

## Language, Content & Observability Standards

- Code, prompts, identifiers, comments and documentation MUST be in English, even when the developer
  communicates in Romanian.
- End-user replies MUST be in Romanian.
- RAG answers MUST cite their source as "Wikivoyage – City, section (CC BY-SA): url", using the
  revision permalink. Cities outside the 10-city corpus MUST be reported as such, not answered from
  general knowledge as if cited.
- RAG embeddings MUST come from the Gemini embedding API (`gemini-embedding-001`, the same
  `GOOGLE_API_KEY` as the LLM). No embedding model MAY run in the server process: the live
  instances have 1 GiB of memory, and a local model with torch took ~750 MiB of it.
- The corpus MUST be embedded once by `pdm run ingest` and shipped as the committed snapshot
  `rag_index/`, which the image build loads with no API call. At runtime only the user's query is
  embedded. A snapshot that does not match the guide revisions in `resources/corpus` MUST be
  refused.
- Observability is LangSmith only; no custom trajectory log.
- Secrets live only in `.env` and MUST NOT be committed.

## Development Workflow

- Before a change is considered done: `pdm run test` and `pdm run lint` MUST pass.
- New features follow Spec Kit: `/speckit-specify` → `/speckit-plan` (Constitution Check) →
  `/speckit-tasks` → `/speckit-implement`.
- Runtime guidance (commands, mock API quirks, architecture) lives in `CLAUDE.md`.

## Governance

- This constitution supersedes other practices. Plans MUST pass the Constitution Check; any
  violation MUST be justified in the plan's Complexity Tracking section.
- Amendments are made via `/speckit-constitution`, recorded with a Sync Impact Report, and
  versioned semantically: MAJOR for removed or redefined principles, MINOR for added or expanded
  ones, PATCH for clarifications.

**Version**: 2.0.0 | **Ratified**: 2026-11-26 | **Last Amended**: 2026-12-06
