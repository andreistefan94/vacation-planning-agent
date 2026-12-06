"""Storage backends: SQLite by default, Postgres when DATABASE_URL is set (live runs several instances).

Postgres tests run only when TEST_DATABASE_URL points to a disposable database, e.g.
``docker run -d -e POSTGRES_PASSWORD=pg -p 55432:5432 postgres:16`` and
``TEST_DATABASE_URL=postgresql://postgres:pg@localhost:55432/postgres``. Otherwise they are skipped.
"""

from __future__ import annotations

import asyncio
import os
import sys
import uuid
from contextlib import AsyncExitStack
from datetime import date

import httpx
import pytest

from vacation_agent.api.app import ChatService, create_app
from vacation_agent.config import get_settings
from vacation_agent.conversation import Decision, TurnAnalysis
from vacation_agent.graph import orchestrator
from vacation_agent.graph.orchestrator import build_graph
from vacation_agent.graph.state import TripRequest
from vacation_agent.memory import store as store_mod
from vacation_agent.memory.checkpointer import DatabaseUnavailable, database_host, open_checkpointer
from vacation_agent.memory.store import MemoryStore, get_store


@pytest.fixture
def event_loop_policy():
    """psycopg's async mode cannot run on Windows' default ProactorEventLoop (the image runs on Linux)."""
    if sys.platform == "win32":
        return asyncio.WindowsSelectorEventLoopPolicy()
    return asyncio.DefaultEventLoopPolicy()


PG_URL = os.environ.get("TEST_DATABASE_URL", "")
needs_pg = pytest.mark.skipif(not PG_URL, reason="set TEST_DATABASE_URL to run Postgres tests")
# Nothing listens on port 1: the connection is refused at once, without network access.
UNREACHABLE = "postgresql://agent:s3cret-pass@127.0.0.1:1/vacation"


# ------------------------------------------------------------------ backend selection


def test_without_database_url_the_store_is_sqlite_in_data_dir(tmp_path):
    store = get_store()
    assert isinstance(store, MemoryStore)
    assert (tmp_path / "memory.sqlite").exists()


def test_with_database_url_the_store_is_postgres(monkeypatch):
    from vacation_agent.memory import pg_store

    opened: list[tuple[str, int]] = []

    class FakePgStore:
        def __init__(self, url: str, max_size: int = 10):
            opened.append((url, max_size))

    monkeypatch.setattr(pg_store, "PostgresMemoryStore", FakePgStore)
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@db.example/x")
    monkeypatch.setenv("PG_POOL_MAX", "4")
    get_settings.cache_clear()
    assert isinstance(get_store(), FakePgStore)
    assert opened == [("postgresql://u:p@db.example/x", 4)]


async def test_without_database_url_checkpoints_are_sqlite(tmp_path):
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    async with open_checkpointer(get_settings()) as saver:
        assert isinstance(saver, AsyncSqliteSaver)
    assert (tmp_path / "checkpoints.sqlite").exists()


async def test_unreachable_database_stops_startup_without_leaking_the_url(monkeypatch, tmp_path):
    monkeypatch.setenv("DATABASE_URL", UNREACHABLE)
    get_settings.cache_clear()
    with pytest.raises(DatabaseUnavailable) as err:
        async with open_checkpointer(get_settings(), timeout=2):
            pass
    assert "127.0.0.1" in str(err.value) and "s3cret" not in str(err.value)
    assert not (tmp_path / "checkpoints.sqlite").exists()  # no silent fallback to SQLite


def test_unreachable_database_store_fails_without_leaking_the_url():
    from vacation_agent.memory.pg_store import PostgresMemoryStore

    with pytest.raises(DatabaseUnavailable) as err:
        PostgresMemoryStore(UNREACHABLE, timeout=2)
    assert "s3cret" not in str(err.value)


def test_database_host_never_returns_the_password():
    assert database_host(UNREACHABLE) == "127.0.0.1"
    assert database_host("not a url ::") == "?"


# ------------------------------------------------------------------ store contract (both backends)


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=needs_pg)])
def memory_store(request, tmp_path):
    if request.param == "sqlite":
        yield MemoryStore(tmp_path / "contract.sqlite")
        return
    from vacation_agent.memory.pg_store import PostgresMemoryStore

    store = PostgresMemoryStore(PG_URL, max_size=2)
    yield store
    store.close()


def test_store_contract(memory_store):
    user = f"u-{uuid.uuid4().hex[:8]}"
    assert memory_store.preference_texts(user) == []
    assert memory_store.add_preference(user, "zboruri directe", "flights")
    assert not memory_store.add_preference(user, "zboruri directe", "flights")  # duplicate ignored
    assert not memory_store.add_preference(user, "   ")
    assert memory_store.add_preference(user, "cu escală", "flights")  # same category replaces the older one
    assert memory_store.add_preference(user, "mic dejun inclus")
    assert memory_store.preference_texts(user) == ["cu escală", "mic dejun inclus"]
    assert memory_store.get_preferences(user)[0]["category"] == "flights"
    assert memory_store.remove_preference(user, "mic dejun inclus")
    assert memory_store.clear_preferences(user) == 1
    assert memory_store.preference_texts(user) == []

    conv = f"c-{uuid.uuid4().hex}"
    assert memory_store.conversation_owner(conv) is None
    memory_store.touch_conversation(conv, user, "x" * 100)
    memory_store.touch_conversation(conv, user, "second message is not the preview")
    assert memory_store.conversation_owner(conv) == user
    (listed,) = memory_store.list_conversations(user)
    assert listed["conversation_id"] == conv and listed["preview"] == "x" * 80
    assert listed["last_message_at"] >= listed["started_at"]


# ------------------------------------------------------------------ two instances, one database


PARIS = TurnAnalysis(
    trip=TripRequest(
        destination="Paris",
        destination_kind="city",
        destination_city_en="Paris",
        origin_city_en="Chisinau",
        start_date="2027-02-09",
        end_date="2027-02-14",
        adults=2,
        budget=300,
    ),
    intents=["plan_trip"],
)


@pytest.mark.parametrize("backend", ["sqlite", pytest.param("postgres", marks=needs_pg)])
async def test_hitl_resumes_on_another_instance(backend, monkeypatch, travel_api, fake_llm):
    """Instance A asks for the budget-overrun approval; the answer reaches instance B, which resumes it."""
    if backend == "postgres":
        monkeypatch.setenv("DATABASE_URL", PG_URL)
        get_settings.cache_clear()
    monkeypatch.setattr(orchestrator, "today", lambda: date(2026, 11, 11))
    travel_api.flight_price = (400.0, 380.0)
    travel_api.router.route(host="testserver").pass_through()
    fake_llm.analyses = {"Paris": PARIS}
    fake_llm.decisions = {"continuă": Decision(action="approve")}

    async with AsyncExitStack() as stack:
        clients = []
        for _ in range(2):  # two instances: each opens its own checkpointer on the same database
            saver = await stack.enter_async_context(open_checkpointer(get_settings()))
            app = create_app(ChatService(build_graph(saver)))
            app.state.service = ChatService(build_graph(saver))  # ASGITransport does not run the lifespan
            transport = httpx.ASGITransport(app=app)
            clients.append(
                await stack.enter_async_context(httpx.AsyncClient(transport=transport, base_url="http://testserver"))
            )
        a, b = clients
        user = f"u-{uuid.uuid4().hex[:8]}"

        r1 = (await a.post("/chat", json={"user_id": user, "message": "5 zile la Paris, buget 300 EUR"})).json()
        assert r1["status"] == "awaiting_approval"
        cid = r1["conversation_id"]

        r2 = await b.post("/chat", json={"user_id": user, "conversation_id": cid, "message": "Da, continuă"})
        assert r2.status_code == 200, r2.text
        assert r2.json()["status"] == "awaiting_approval" and "DEPĂȘEȘTE" in r2.json()["reply"]  # resumed

        history_a = (await a.get(f"/conversations/{cid}")).json()["messages"]
        history_b = (await b.get(f"/conversations/{cid}")).json()["messages"]
        assert history_a == history_b and len(history_a) > 2

        other = await b.post("/chat", json={"user_id": "intruder", "conversation_id": cid, "message": "hi"})
        assert other.status_code == 403  # still bound to its user on every instance
    if store_mod._store is not None and hasattr(store_mod._store, "close"):
        store_mod._store.close()
