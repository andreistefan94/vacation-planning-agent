# Implementation Plan: Shared Conversation State for the Live Deployment

**Branch**: `main` (spec dir `001-shared-live-state`) | **Date**: 2026-12-05 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `specs/001-shared-live-state/spec.md`

## Summary

The live service runs as several instances, each with its own SQLite files, so conversations and preferences
split between instances (judge job `fce6d8fb6236`, probe 6/30 reads 404). When `DATABASE_URL` is set, the app
keeps LangGraph checkpoints in Postgres (`AsyncPostgresSaver` on a checked connection pool) and the
preference/conversation store in Postgres (`PostgresMemoryStore`, same interface as `MemoryStore`). Without it,
SQLite stays. An unreachable database stops startup. The image also gets a build-time `corpus_refresh.json` so a
fresh container never re-indexes the guides at startup, and the lifespan warms the embedding model.

## Technical Context

**Language/Version**: Python 3.12 (image `python:3.12-slim`; project supports 3.11–3.13)

**Primary Dependencies**: FastAPI, LangGraph (+ `langgraph-checkpoint-sqlite`, new `langgraph-checkpoint-postgres`),
new `psycopg[binary,pool]` 3.x, Chroma, sentence-transformers

**Storage**: SQLite in `DATA_DIR` (default) or Postgres (Neon, free tier) when `DATABASE_URL` is set; Chroma
index stays in the image

**Testing**: pytest offline (FakeLLM, respx); Postgres contract tests run only when `TEST_DATABASE_URL` is set
(local Docker `postgres:16`), skipped otherwise

**Target Platform**: Linux container on the Devmind platform (Cloud Run, several instances, no scaling settings)

**Project Type**: web service (conversational HTTP API)

**Performance Goals**: every judge turn < 45 s, including the first turn of a fresh instance; store calls add
only tens of ms per turn

**Constraints**: API contract unchanged; secrets only at runtime; tests offline; Neon closes idle connections
(compute auto-suspend) and its pooled endpoint is PgBouncer in transaction mode

**Scale/Scope**: course evaluation (judge runs up to 3 scenarios in parallel) plus group trials; a few instances

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

| Principle | Impact | Status |
|---|---|---|
| I. Tool-grounded facts | Not touched | Pass |
| II. Booking honesty | Not touched | Pass |
| III. HITL before commitment | Fix restores resume-from-interrupt across instances; consent rule unchanged (same store API) | Pass |
| IV. Deterministic guarantees | Not touched | Pass |
| V. Traceable tool execution | Tool messages live in checkpoints; Postgres keeps them identically | Pass |
| VI. Stable external contracts | No API/schema change; `/health` unchanged and never shows `DATABASE_URL` | Pass |
| VII. Offline deterministic tests | Default backend stays SQLite; selection and seed tested offline; PG tests opt-in | Pass |
| Language/content standards | English code/docs; secrets in `.env`/platform only | Pass |
| Workflow | `pdm run test` + `pdm run lint` before done; CLAUDE.md updated | Pass |

Post-design re-check: Pass (no new violations; no Complexity Tracking entries).

## Project Structure

### Documentation (this feature)

```text
specs/001-shared-live-state/
├── plan.md
├── research.md
├── data-model.md
├── quickstart.md
├── contracts/runtime-config.md
└── tasks.md
```

### Source Code (repository root)

```text
src/vacation_agent/
├── config.py                 # + database_url, pg_pool_max
├── api/app.py                # lifespan: open_checkpointer(), open store eagerly, warm-up
├── memory/
│   ├── store.py              # get_store() picks SQLite or Postgres
│   ├── pg_store.py           # NEW PostgresMemoryStore (same interface)
│   └── checkpointer.py       # NEW open_checkpointer(settings) -> SQLite / Postgres saver
└── rag/refresh.py            # + seed_state(), CLI --seed
Dockerfile                    # RUN python -m vacation_agent.rag.refresh --seed after ingest
tests/
├── test_storage.py           # NEW backend selection, fail-fast, store contract (PG opt-in)
└── test_refresh.py           # + seed state => no refresh at startup
```

**Structure Decision**: single project, existing layout; storage backends sit in `memory/` next to the
current store.

## Complexity Tracking

No violations.
