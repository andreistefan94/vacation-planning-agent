"""LangGraph checkpointer (short-term memory): SQLite in DATA_DIR, or Postgres when DATABASE_URL is set.

The live service runs several instances; with a local SQLite file a follow-up request that reaches another
instance finds no conversation, so a HITL resume would restart. Postgres makes every instance see every
conversation. If DATABASE_URL is set but the database cannot be reached, startup fails: falling back to
SQLite would silently bring the lost-state bug back.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from langgraph.checkpoint.base import BaseCheckpointSaver

from vacation_agent.config import Settings

log = logging.getLogger(__name__)


class DatabaseUnavailable(RuntimeError):
    """DATABASE_URL is set but the database cannot be reached (message never contains the URL)."""


def database_host(url: str) -> str:
    """Host of a connection string, for logs and errors (never the full URL: it holds the password)."""
    try:
        from psycopg.conninfo import conninfo_to_dict

        return str(conninfo_to_dict(url).get("host") or "?")
    except Exception:  # noqa: BLE001 - a malformed URL must not leak through the error path
        return "?"


@asynccontextmanager
async def open_checkpointer(settings: Settings, timeout: float = 30.0) -> AsyncIterator[BaseCheckpointSaver]:
    if not settings.database_url:
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

        async with AsyncSqliteSaver.from_conn_string(str(settings.checkpoint_db)) as saver:
            log.info("Checkpoints: SQLite %s", settings.checkpoint_db)
            yield saver
        return

    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
    from psycopg.rows import dict_row
    from psycopg_pool import AsyncConnectionPool

    host = database_host(settings.database_url)
    pool = AsyncConnectionPool(
        settings.database_url,
        min_size=1,
        max_size=settings.pg_pool_max,
        # autocommit + dict rows are required by AsyncPostgresSaver; no prepared statements behind PgBouncer.
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        check=AsyncConnectionPool.check_connection,  # Neon closes idle connections when compute suspends
        open=False,
        name="checkpointer",
    )
    try:
        await pool.open(wait=True, timeout=timeout)
    except Exception as exc:
        await pool.close()
        log.error("Database unreachable (%s): %s", host, type(exc).__name__)
        raise DatabaseUnavailable(f"DATABASE_URL is set but the database at {host} is unreachable") from None
    saver = AsyncPostgresSaver(pool)
    try:
        await saver.setup()  # creates/migrates the checkpoint tables (idempotent)
    except BaseException:
        await pool.close()
        raise
    log.info("Checkpoints: Postgres at %s", host)
    try:
        yield saver
    finally:
        await pool.close()
