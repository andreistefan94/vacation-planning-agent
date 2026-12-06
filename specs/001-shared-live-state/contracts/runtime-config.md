# Contract: Runtime Configuration

The HTTP API contract (course OpenAPI spec) is unchanged. This feature only adds runtime configuration.

| Variable | Default | Meaning |
|---|---|---|
| `DATABASE_URL` | empty | Postgres connection string (e.g. Neon `postgresql://user:pass@host/db?sslmode=require`). Empty: SQLite in `DATA_DIR`. Set: checkpoints, preferences and the conversation index live in Postgres. Never baked into the image. |
| `PG_POOL_MAX` | `10` | Maximum connections per instance for each pool (checkpointer and store). |
| `CORPUS_REFRESH_DAYS` | `120` | Unchanged; recommended `0` on live. |

Behaviour:

- `DATABASE_URL` set and database unreachable at startup → the process exits with a logged error; it never falls
  back to SQLite.
- The URL (with password) never appears in logs, errors or `GET /health`.
- Tables are created automatically on first start (idempotent).
