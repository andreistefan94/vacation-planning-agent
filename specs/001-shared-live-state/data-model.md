# Data Model: Shared Conversation State

## Conversation state (checkpoints)

Owned by LangGraph. SQLite: `DATA_DIR/checkpoints.sqlite`. Postgres: tables created by
`AsyncPostgresSaver.setup()` (`checkpoints`, `checkpoint_blobs`, `checkpoint_writes`, `checkpoint_migrations`).
Key: `thread_id` = `conversation_id`. Content unchanged (`TripState`: messages incl. tool calls, pending
interrupt, planning slots, tool results).

## preferences

| Column | SQLite | Postgres | Rule |
|---|---|---|---|
| id | INTEGER PK AUTOINCREMENT | BIGINT GENERATED ALWAYS AS IDENTITY PK | insertion order |
| user_id | TEXT NOT NULL | TEXT NOT NULL | |
| text | TEXT NOT NULL | TEXT NOT NULL | trimmed, non-empty; UNIQUE(user_id, text) |
| category | TEXT DEFAULT 'general' | same | a new non-general preference replaces older ones of the same category |
| created_at | TEXT (ISO UTC) | TEXT (ISO UTC) | |

Written only after explicit consent (unchanged logic in `memory/preferences.py`).

## conversations (index)

| Column | Type (both) | Rule |
|---|---|---|
| conversation_id | TEXT PK | |
| user_id | TEXT NOT NULL | owner; other users get 403 |
| started_at | TEXT (ISO UTC) | set on first message |
| last_message_at | TEXT (ISO UTC) | updated each turn |
| preview | TEXT DEFAULT '' | first 80 chars of the first message |

Index `(user_id, last_message_at)`.

## Guide refresh state (`DATA_DIR/corpus_refresh.json`, per instance)

`{last_run: ISO, status: "ok"|"failed", changed: [city], revisions: {city: int}, seeded?: true}`.
Seeded at build; the next refresh is due `last_run + CORPUS_REFRESH_DAYS` (never at startup).
