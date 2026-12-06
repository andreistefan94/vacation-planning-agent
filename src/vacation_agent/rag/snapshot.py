"""Snapshot of the RAG index (chunks, metadata and vectors) in one committed file.

The guide chunks are embedded with the Gemini API, which needs GOOGLE_API_KEY. The deploy platform gives the key
to the running container only, not to the image build, so the image cannot embed the corpus itself:
``pdm run ingest`` writes this snapshot next to the Chroma index, and the image build loads it into Chroma with
no API call (``python -m vacation_agent.rag.ingest --from-snapshot``).

The file is gzip-compressed JSON; the vectors are base64 float32 rows. ``corpus_revisions`` records which
revision of each guide was embedded, so a stale snapshot (guides re-downloaded but not re-indexed) is refused.
"""

from __future__ import annotations

import base64
import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np

from vacation_agent.config import get_settings

FORMAT_VERSION = 1


class SnapshotError(RuntimeError):
    """The snapshot is missing, was made with another embedding model, or does not match the corpus."""


def corpus_revisions(corpus: Path) -> dict[str, int]:
    from vacation_agent.rag.ingest import load_corpus

    return {doc.city: doc.revision_id for doc in load_corpus(corpus)}


def export_snapshot(path: Path | None = None, corpus: Path | None = None) -> int:
    """Write the whole current collection to ``path``. Returns the number of chunks written."""
    from vacation_agent.rag.retriever import get_vectorstore

    s = get_settings()
    path = path or s.rag_snapshot_file
    data = get_vectorstore()._collection.get(include=["embeddings", "documents", "metadatas"])  # noqa: SLF001
    order = sorted(range(len(data["ids"])), key=lambda i: data["ids"][i])  # stable file for stable git diffs
    vectors = np.asarray([data["embeddings"][i] for i in order], dtype=np.float32)
    payload = {
        "format": FORMAT_VERSION,
        "collection": s.collection_name,
        "model": s.embedding_model,
        "dimensions": int(vectors.shape[1]) if len(order) else s.embedding_dimensions,  # the vectors' own width
        "corpus_revisions": corpus_revisions(corpus or s.corpus_dir),
        "ids": [data["ids"][i] for i in order],
        "documents": [data["documents"][i] for i in order],
        "metadatas": [data["metadatas"][i] for i in order],
        "vectors": base64.b64encode(vectors.tobytes()).decode("ascii"),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    with open(path, "wb") as fh, gzip.GzipFile(fileobj=fh, mode="wb", mtime=0) as gz:  # mtime=0: reproducible
        gz.write(raw)
    return len(order)


def read_snapshot(path: Path | None = None) -> dict[str, Any]:
    s = get_settings()
    path = path or s.rag_snapshot_file
    if not path.is_file():
        raise SnapshotError(f"No RAG snapshot at {path}: run `pdm run ingest --reset` (needs GOOGLE_API_KEY).")
    payload = json.loads(gzip.decompress(path.read_bytes()))
    if payload.get("format") != FORMAT_VERSION or payload.get("collection") != s.collection_name:
        raise SnapshotError(
            f"{path} holds collection {payload.get('collection')!r}, expected {s.collection_name!r}: "
            "re-run `pdm run ingest --reset`."
        )
    return payload


def check_matches_corpus(payload: dict[str, Any], corpus: Path) -> None:
    expected = corpus_revisions(corpus)
    if payload["corpus_revisions"] != expected:
        raise SnapshotError(
            "The RAG snapshot was made from other guide revisions than resources/corpus "
            f"(snapshot {payload['corpus_revisions']}, corpus {expected}): re-run `pdm run ingest --reset`."
        )


def vectors_of(payload: dict[str, Any]) -> np.ndarray:
    flat = np.frombuffer(base64.b64decode(payload["vectors"]), dtype=np.float32)
    return flat.reshape(len(payload["ids"]), payload["dimensions"])


def load_snapshot(path: Path | None = None, corpus: Path | None = None, batch: int = 500) -> int:
    """Replace the collection with the snapshot's chunks (no embedding call). Returns the number of chunks."""
    from vacation_agent.rag.retriever import get_vectorstore, reset_vectorstore

    payload = read_snapshot(path)
    check_matches_corpus(payload, corpus or get_settings().corpus_dir)
    vectors = vectors_of(payload)
    reset_vectorstore()
    collection = get_vectorstore()._collection  # noqa: SLF001
    for i in range(0, len(payload["ids"]), batch):
        collection.add(
            ids=payload["ids"][i : i + batch],
            embeddings=vectors[i : i + batch].tolist(),
            documents=payload["documents"][i : i + batch],
            metadatas=payload["metadatas"][i : i + batch],
        )
    return len(payload["ids"])
