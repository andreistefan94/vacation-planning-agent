"""Descriptive (guide) questions are answered from the corpus, without starting the trip planning."""

from __future__ import annotations

import httpx
import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langgraph.checkpoint.memory import MemorySaver

from vacation_agent.api.app import ChatService, create_app
from vacation_agent.config import get_settings
from vacation_agent.conversation import TurnAnalysis
from vacation_agent.graph.orchestrator import build_graph
from vacation_agent.graph.state import TripRequest
from vacation_agent.rag import retriever

URL = "https://en.wikivoyage.org/w/index.php?title=Barcelona&oldid=1"


@pytest.fixture
async def api(monkeypatch, tmp_path, fake_llm):
    from langchain_chroma import Chroma

    store = Chroma(
        collection_name="test_guides",
        embedding_function=DeterministicFakeEmbedding(size=32),
        persist_directory=str(tmp_path / "chroma"),
        collection_metadata={"hnsw:space": "cosine"},
    )
    store.add_documents(
        [
            Document(
                page_content="Barcelona – Sleep\nCiutat Vella is lively; Eixample and Gràcia are calmer.",
                metadata={"city": "Barcelona", "section": "Sleep", "source_url": URL, "license": "CC BY-SA"},
            )
        ]
    )
    retriever.set_vectorstore(store)
    monkeypatch.setattr(retriever, "index_size", lambda: 1)
    monkeypatch.setattr(get_settings(), "rag_max_distance", 2.0)
    service = ChatService(build_graph(MemorySaver()))
    app = create_app(service)
    app.state.service = service  # the lifespan does not run under ASGITransport
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        client.service = service  # type: ignore[attr-defined]
        yield client


async def chat(client, message, conversation_id=None):
    r = await client.post("/chat", json={"user_id": "u1", "conversation_id": conversation_id, "message": message})
    assert r.status_code == 200, r.text
    return r.json()


async def guide_calls(client, cid):
    msgs = (await client.get(f"/conversations/{cid}")).json()["messages"]
    return [tc for m in msgs for tc in m["tool_calls"] if tc["name"] == "search_travel_guide"]


async def test_guide_question_naming_a_city_does_not_start_planning(api, fake_llm):
    fake_llm.text = "Ciutat Vella este animată, iar Eixample și Gràcia sunt mai liniștite [1]."
    fake_llm.analyses = {
        "cartiere": TurnAnalysis(
            trip=TripRequest(destination="Barcelona", destination_kind="city", destination_city_en="Barcelona"),
            intents=["guide_question"],
            guide_question_en="where to stay: districts and neighbourhoods",
        )
    }
    r = await chat(api, "În ce cartiere din Barcelona îmi recomanzi să stau?")
    assert r["status"] == "completed"
    assert "Eixample" in r["reply"] and "Wikivoyage – Barcelona" in r["reply"]
    # the fake LLM writes the same text for every prompt: a trip clarification would repeat it
    assert r["reply"].count(fake_llm.text) == 1
    calls = await guide_calls(api, r["conversation_id"])
    assert calls[0]["args"]["city"] == "Barcelona"  # city kept for the metadata filter


async def test_guide_question_keeps_the_destination_being_planned(api, fake_llm):
    fake_llm.analyses = {
        "Roma": TurnAnalysis(
            trip=TripRequest(destination="Roma", destination_kind="city", destination_city_en="Rome"),
            intents=["plan_trip"],
        ),
        "cartiere": TurnAnalysis(
            trip=TripRequest(destination_city_en="Barcelona"),
            intents=["guide_question"],
            guide_question_en="where to stay: districts and neighbourhoods",
            guide_city_en="Barcelona",
        ),
    }
    r1 = await chat(api, "Vreau o vacanță la Roma.")
    r2 = await chat(api, "Apropo, în ce cartiere din Barcelona se stă bine?", r1["conversation_id"])
    assert "Wikivoyage – Barcelona" in r2["reply"]
    state = await api.service.graph.aget_state({"configurable": {"thread_id": r1["conversation_id"]}})
    assert state.values["request"]["destination_city_en"] == "Rome"


async def test_city_outside_the_corpus_is_reported_in_romanian(api, fake_llm):
    fake_llm.analyses = {
        "Atena": TurnAnalysis(
            trip=TripRequest(),
            intents=["guide_question"],
            guide_question_en="Athens: main sights",
            guide_city_en="Athens",
        )
    }
    r = await chat(api, "Ce obiective merită văzute în Atena?")
    assert "nu conțin" in r["reply"] and "Am ghiduri doar pentru:" in r["reply"] and "Barcelona" in r["reply"]
    assert "not covered" not in r["reply"]  # the tool's English note is not shown to the user
