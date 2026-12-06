# Quickstart: Validate Shared Conversation State

## 1. Offline suite (no database)

```
pdm run test
pdm run lint
```

Expected: all pass; Postgres contract tests are skipped.

## 2. Postgres contract tests (local Docker)

```
docker run -d --name va-pg -e POSTGRES_PASSWORD=pg -p 55432:5432 postgres:16
TEST_DATABASE_URL=postgresql://postgres:pg@localhost:55432/postgres pdm run pytest tests/test_storage.py
```

Expected: the store contract tests run against both SQLite and Postgres and pass.

## 3. Two instances, one database

Build the image, then run two containers on the same `DATABASE_URL` (local Postgres above, from containers use
`host.docker.internal:55432`) on ports 8001 and 8002 with the usual `.env`.

1. `POST :8001/chat` with a full trip request until `status=awaiting_approval`.
2. Send the approval answer to `POST :8002/chat` with the same `conversation_id`.
3. Expected: the reply continues the plan (no question about destination/dates); `GET :8001/conversations/{id}`
   and `:8002` return the same messages; `GET /users/{id}/preferences` matches on both ports.

## 4. Fresh-container startup

`docker run` the image and read the logs: no "Corpus refresh: ... updated" lines at startup; "Next corpus
refresh at" is ~120 days away (or "disabled" with `CORPUS_REFRESH_DAYS=0`).

## 5. Live

After uploading the image (platform env: `DATABASE_URL`, `CORPUS_REFRESH_DAYS=0`):

1. Probe: one conversation, 30 parallel `GET /conversations/{id}` → 30 × 200.
2. Live judge job with sets tools, memory, rag, hitl → within 5 points of local, hitl ≥ 90, no turn ≥ 45 s.
