"""Gemini embeddings wrapper, the RAG distance filter and the committed index snapshot (all offline)."""

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

from vacation_agent import config
from vacation_agent.config import get_settings
from vacation_agent.rag import embeddings, retriever, snapshot
from vacation_agent.rag.embeddings import GeminiEmbeddings
from vacation_agent.rag.ingest import build_index, chunk_documents, chunk_id, load_corpus


class FlakyClient:
    """Stands in for GoogleGenerativeAIEmbeddings: unnormalized vectors, and the first call fails (a 429)."""

    def __init__(self, failures: int = 1):
        self.failures = failures
        self.calls = 0

    def _maybe_fail(self):
        self.calls += 1
        if self.calls <= self.failures:
            raise RuntimeError("429 RESOURCE_EXHAUSTED")

    def embed_documents(self, texts):
        self._maybe_fail()
        return [[3.0, 4.0] for _ in texts]

    def embed_query(self, text):
        self._maybe_fail()
        return [0.0, 2.0]


def test_gemini_vectors_are_normalized_and_a_failed_request_is_retried():
    client = FlakyClient(failures=1)
    emb = GeminiEmbeddings("gemini-embedding-001", 2, attempts=3, client=client)
    assert emb.embed_query("q") == pytest.approx([0.0, 1.0])  # unit length for cosine distance
    assert client.calls == 2  # the 429 was retried
    assert emb.embed_documents(["a", "b"]) == [pytest.approx([0.6, 0.8])] * 2
    assert emb.embed_documents([]) == []


def test_gemini_embedding_errors_surface_after_the_last_attempt():
    emb = GeminiEmbeddings("gemini-embedding-001", 2, attempts=2, client=FlakyClient(failures=5))
    with pytest.raises(RuntimeError, match="429"):  # search_travel_guide turns this into {"ok": False, ...}
        emb.embed_query("q")


def test_opening_the_index_needs_no_api_key(monkeypatch, tmp_path):
    """The image build loads the snapshot into Chroma with no GOOGLE_API_KEY: only an embedding call needs it."""
    from langchain_chroma import Chroma

    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    emb = GeminiEmbeddings("gemini-embedding-001", 768)
    store = Chroma(collection_name="no_key", embedding_function=emb, persist_directory=str(tmp_path))
    assert store._collection.count() == 0


def test_no_local_embedding_model_is_configured():
    s = config.Settings()
    assert s.embedding_model.startswith("gemini-embedding")
    assert s.collection_name == f"wikivoyage-gemini-embedding-001-{s.embedding_dimensions}"


def test_threshold_decides_on_the_best_passage_and_keeps_close_runners_up():
    hits = [("best", 0.30), ("runner-up", 0.329), ("close", 0.335), ("far", 0.36)]
    kept = [doc for doc, _ in retriever.relevant_hits(hits, max_distance=0.33, margin=0.04)]
    assert kept == ["best", "runner-up", "close"]  # 0.335 is over the threshold but close to the best
    assert retriever.relevant_hits([("x", 0.34), ("y", 0.35)], max_distance=0.33, margin=0.04) == []
    assert retriever.relevant_hits([], max_distance=0.33, margin=0.04) == []


def _guide(city: str, revision: int) -> dict:
    return {
        "city": city,
        "title": city,
        "url": f"https://en.wikivoyage.org/wiki/{city}",
        "license": "CC BY-SA 4.0",
        "revision_id": revision,
        "retrieved_at": "2026-12-01T00:00:00Z",
        "sections": [
            {"heading": "Get in", "path": "Get in", "level": 2, "text": f"Trains reach {city} every hour. " * 5},
            {"heading": "See", "path": "See", "level": 2, "text": f"The old town of {city} is the main sight. " * 5},
        ],
    }


@pytest.fixture
def local_index(tmp_path, monkeypatch):
    """A Chroma index in tmp_path built with fake embeddings, as get_vectorstore() builds the real one."""
    import json

    corpus = tmp_path / "corpus"
    corpus.mkdir()
    for city, rev in (("Rome", 11), ("Paris", 22)):
        (corpus / f"{city.lower()}.json").write_text(json.dumps(_guide(city, rev)), encoding="utf-8")
    s = get_settings()
    monkeypatch.setattr(s, "data_dir", tmp_path / "data")
    monkeypatch.setattr(s, "rag_snapshot_dir", tmp_path / "rag_index")
    monkeypatch.setattr(embeddings, "get_embeddings", lambda: DeterministicFakeEmbedding(size=16))
    monkeypatch.setattr(retriever, "_vectorstore", None)
    build_index(corpus, reset=True)
    return corpus


def test_snapshot_round_trip_rebuilds_the_index_without_embedding(local_index, monkeypatch):
    before = retriever.get_vectorstore()._collection.get(include=["embeddings", "documents", "metadatas"])
    assert snapshot.export_snapshot(corpus=local_index) == len(before["ids"]) > 0

    def no_api(*_a, **_k):
        raise AssertionError("loading the snapshot must not compute any embedding")

    monkeypatch.setattr(DeterministicFakeEmbedding, "embed_documents", no_api)
    assert snapshot.load_snapshot(corpus=local_index) == len(before["ids"])

    after = retriever.get_vectorstore()._collection.get(include=["embeddings", "documents", "metadatas"])
    assert sorted(after["ids"]) == sorted(before["ids"])
    by_id = dict(zip(after["ids"], after["embeddings"], strict=True))
    for i, vec in zip(before["ids"], before["embeddings"], strict=True):
        assert list(by_id[i]) == pytest.approx(list(vec), abs=1e-6)
    assert {m["city"] for m in after["metadatas"]} == {"Rome", "Paris"}


def test_stale_snapshot_is_refused(local_index):
    import json

    snapshot.export_snapshot(corpus=local_index)
    (local_index / "rome.json").write_text(json.dumps(_guide("Rome", 12)), encoding="utf-8")  # newer revision
    with pytest.raises(snapshot.SnapshotError, match="re-run `pdm run ingest --reset`"):
        snapshot.load_snapshot(corpus=local_index)


def test_snapshot_of_another_model_is_refused(local_index, monkeypatch):
    snapshot.export_snapshot(corpus=local_index)
    path = get_settings().rag_snapshot_file
    monkeypatch.setattr(get_settings(), "embedding_dimensions", 1536)  # another collection now
    with pytest.raises(snapshot.SnapshotError):
        snapshot.read_snapshot(path)


def test_committed_snapshot_matches_the_corpus():
    """The image loads rag_index/ instead of embedding: it must hold exactly the chunks of resources/corpus."""
    s = config.Settings()
    payload = snapshot.read_snapshot(s.rag_snapshot_dir / f"{s.collection_name}.json.gz")
    snapshot.check_matches_corpus(payload, s.corpus_dir)
    expected = []
    for doc in load_corpus(s.corpus_dir):
        expected += [chunk_id(doc.city, doc.revision_id, n) for n in range(len(chunk_documents([doc])))]
    assert sorted(payload["ids"]) == sorted(expected)
    assert snapshot.vectors_of(payload).shape == (len(expected), s.embedding_dimensions)
