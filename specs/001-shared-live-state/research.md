# Research: Shared Conversation State for the Live Deployment

## R1. Why live loses state

- Decision: treat it as multi-instance state split, not a code bug.
- Rationale: live probe (one conversation, 30 parallel `GET /conversations/{id}`) returned 404 six times;
  sequential reads all succeeded. The platform (Devmind, Cloud Run) offers no instance limit.
- Alternatives considered: session affinity (the judge runner does not keep cookies); limiting instances
  (no setting on the platform).

## R2. Shared store technology

- Decision: hosted Postgres (Neon free tier), selected by `DATABASE_URL`.
- Rationale: LangGraph has an official async Postgres checkpointer; one database also holds preferences and the
  conversation index; the user already created it and set the variable on the platform.
- Alternatives considered: Redis (the LangGraph Redis saver needs RedisJSON/RediSearch, not on free hosted
  tiers); SQLite on a network filesystem (unsafe locking); object storage (no transactional checkpoint saver).

## R3. Checkpointer connection handling

- Decision: `AsyncPostgresSaver(conn=AsyncConnectionPool(...))` with `kwargs={"autocommit": True,
  "prepare_threshold": 0, "row_factory": dict_row}`, `check=AsyncConnectionPool.check_connection`,
  opened with `await pool.open(wait=True, timeout=30)`, then `await saver.setup()`.
- Rationale: `from_conn_string` keeps one connection, which breaks when Neon suspends compute and closes it;
  the pool checks connections before lending them. `prepare_threshold=0` makes it work behind Neon's PgBouncer
  pooled endpoint. `open(wait=True)` raises if the database is unreachable: startup fails visibly (FR-005).
- Alternatives considered: single connection (stale after suspend); retry wrapper around a single connection
  (more code, same result).

## R4. Preference and conversation store on Postgres

- Decision: `PostgresMemoryStore` with the same public methods as `MemoryStore`, sync psycopg on a
  `ConnectionPool` (checked, autocommit off, one transaction per method); `get_store()` chooses it when
  `DATABASE_URL` is set.
- Rationale: callers (`app.py`, `orchestrator.py`, `preferences.py`) are sync today; keeping the interface
  avoids touching them. Calls are a few ms–tens of ms.
- SQL mapping: `?` → `%s`; `INTEGER PRIMARY KEY AUTOINCREMENT` → `BIGINT GENERATED ALWAYS AS IDENTITY`;
  `INSERT OR IGNORE` → `ON CONFLICT DO NOTHING`; timestamps stay ISO text (same output format).
- Alternatives considered: LangGraph `BaseStore` (`PostgresStore`) — different data model and API, would change
  every caller and the consent logic.

## R5. Cold start and the corpus refresh

- Decision: `python -m vacation_agent.rag.refresh --seed` at image build writes `DATA_DIR/corpus_refresh.json`
  (`status: ok`, `last_run` = build time, `revisions` = revisions of the baked guides). Recommend
  `CORPUS_REFRESH_DAYS=0` on live. Lifespan runs one `embed_query` after opening the index.
- Rationale: without the file, `refresh_loop` runs at once on each fresh container, downloads guides and
  re-indexes (seen locally: Barcelona and London re-indexed at startup), burning CPU while the first requests
  wait, which can also trigger more scale-out.
- Alternatives considered: disabling refresh in code for containers (loses the feature for long-lived
  deployments).

## R6. Secret handling

- Decision: `database_url` is a plain settings field never logged; error messages say "database unreachable"
  with the host only; `/health` unchanged.
- Rationale: FR-008.
