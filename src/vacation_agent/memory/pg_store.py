"""Long-term memory and conversation index in Postgres: same interface as ``store.MemoryStore``.

Used when ``DATABASE_URL`` is set, so every instance of the live service reads and writes the same
preferences and conversation owners. Each method runs in one transaction on a checked connection pool
(Neon closes idle connections when its compute suspends).
"""

from __future__ import annotations

import logging

from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from vacation_agent.memory.checkpointer import DatabaseUnavailable, database_host
from vacation_agent.memory.store import now_iso

log = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS preferences (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    user_id TEXT NOT NULL,
    text TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT 'general',
    created_at TEXT NOT NULL,
    UNIQUE(user_id, text)
);
CREATE TABLE IF NOT EXISTS conversations (
    conversation_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    started_at TEXT NOT NULL,
    last_message_at TEXT NOT NULL,
    preview TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_conv_user ON conversations(user_id, last_message_at);
"""


class PostgresMemoryStore:
    def __init__(self, url: str, max_size: int = 10, timeout: float = 30.0):
        self._pool = ConnectionPool(
            url,
            min_size=1,
            max_size=max_size,
            kwargs={"prepare_threshold": 0, "row_factory": dict_row},  # works behind Neon's PgBouncer
            check=ConnectionPool.check_connection,
            open=False,
            name="memory-store",
        )
        try:
            self._pool.open(wait=True, timeout=timeout)
        except Exception as exc:
            self._pool.close()
            host = database_host(url)
            log.error("Database unreachable (%s): %s", host, type(exc).__name__)
            raise DatabaseUnavailable(f"DATABASE_URL is set but the database at {host} is unreachable") from None
        with self._pool.connection() as conn:
            for statement in _SCHEMA.split(";"):  # one statement per execute (extended protocol)
                if statement.strip():
                    conn.execute(statement)
        log.info("Preferences and conversation index: Postgres at %s", database_host(url))

    def close(self) -> None:
        self._pool.close()

    # ---------------- preferences
    def get_preferences(self, user_id: str) -> list[dict]:
        with self._pool.connection() as conn:
            rows = conn.execute(
                "SELECT text, category, created_at FROM preferences WHERE user_id=%s ORDER BY id", (user_id,)
            ).fetchall()
        return [dict(r) for r in rows]

    def preference_texts(self, user_id: str) -> list[str]:
        return [p["text"] for p in self.get_preferences(user_id)]

    def add_preference(self, user_id: str, text: str, category: str = "general") -> bool:
        """Add a preference. A newer preference of the same category replaces the older one."""
        text = text.strip()
        if not text:
            return False
        with self._pool.connection() as conn:
            if category != "general":
                conn.execute(
                    "DELETE FROM preferences WHERE user_id=%s AND category=%s AND text<>%s",
                    (user_id, category, text),
                )
            cur = conn.execute(
                """INSERT INTO preferences(user_id, text, category, created_at) VALUES (%s,%s,%s,%s)
                   ON CONFLICT (user_id, text) DO NOTHING""",
                (user_id, text, category, now_iso()),
            )
            return cur.rowcount > 0

    def remove_preference(self, user_id: str, text: str) -> bool:
        with self._pool.connection() as conn:
            cur = conn.execute("DELETE FROM preferences WHERE user_id=%s AND text=%s", (user_id, text))
            return cur.rowcount > 0

    def clear_preferences(self, user_id: str) -> int:
        with self._pool.connection() as conn:
            cur = conn.execute("DELETE FROM preferences WHERE user_id=%s", (user_id,))
            return cur.rowcount

    # ---------------- conversation index
    def touch_conversation(self, conversation_id: str, user_id: str, first_message: str) -> None:
        now = now_iso()
        with self._pool.connection() as conn:
            conn.execute(
                """INSERT INTO conversations(conversation_id, user_id, started_at, last_message_at, preview)
                   VALUES (%s,%s,%s,%s,%s)
                   ON CONFLICT (conversation_id) DO UPDATE SET last_message_at=excluded.last_message_at""",
                (conversation_id, user_id, now, now, first_message[:80]),
            )

    def conversation_owner(self, conversation_id: str) -> str | None:
        with self._pool.connection() as conn:
            row = conn.execute(
                "SELECT user_id FROM conversations WHERE conversation_id=%s", (conversation_id,)
            ).fetchone()
        return row["user_id"] if row else None

    def list_conversations(self, user_id: str) -> list[dict]:
        with self._pool.connection() as conn:
            rows = conn.execute(
                """SELECT conversation_id, started_at, last_message_at, preview FROM conversations
                   WHERE user_id=%s ORDER BY last_message_at DESC""",
                (user_id,),
            ).fetchall()
        return [dict(r) for r in rows]
