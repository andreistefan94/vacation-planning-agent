# Tasks: Shared Conversation State for the Live Deployment

**Input**: [plan.md](plan.md), [spec.md](spec.md), [research.md](research.md), [data-model.md](data-model.md)

## Phase 1: Setup

- [x] T001 Add `langgraph-checkpoint-postgres` and `psycopg[binary,pool]` to `pyproject.toml`, relock (`pdm.lock`)
- [x] T002 Add `database_url` and `pg_pool_max` settings in `src/vacation_agent/config.py`

## Phase 2: User Story 1 + 2 — shared conversations and preferences (P1)

- [x] T003 [US2] `PostgresMemoryStore` with the `MemoryStore` interface in `src/vacation_agent/memory/pg_store.py`
- [x] T004 [US2] `get_store()` picks Postgres when `DATABASE_URL` is set, in `src/vacation_agent/memory/store.py`
- [x] T005 [US1] `open_checkpointer(settings)` (SQLite or pooled `AsyncPostgresSaver`, fail fast) in
  `src/vacation_agent/memory/checkpointer.py`
- [x] T006 [US1] Use `open_checkpointer` in the lifespan and open the store eagerly, in `src/vacation_agent/api/app.py`
- [x] T007 [P] [US1/US2] Tests: backend selection, no SQLite fallback when the DB is unreachable, store contract
  on SQLite (+ Postgres when `TEST_DATABASE_URL` is set), cross-instance resume on Postgres, in `tests/test_storage.py`

## Phase 3: User Story 3 — fresh instance within the latency limit (P2)

- [x] T008 [US3] `seed_state()` + `--seed` CLI in `src/vacation_agent/rag/refresh.py`
- [x] T009 [US3] Run the seed after ingest in `Dockerfile`
- [x] T010 [US3] Warm up the embedding model in the lifespan, `src/vacation_agent/api/app.py`
- [x] T011 [P] [US3] Test: seeded state → no refresh at startup, in `tests/test_refresh.py`

## Phase 4: User Story 4 + polish

- [x] T012 [US4] `pdm run test` and `pdm run lint` pass with no database configured
- [x] T013 Document `DATABASE_URL`, `PG_POOL_MAX` and live settings in `.env.example`, `CLAUDE.md`, `README.md`
- [x] T014 Quickstart steps 2–4 locally (Docker Postgres, two containers, fresh-container logs)
- [ ] T015 Rebuild image + zip in `dist/`; live validation (quickstart step 5) after the user uploads
