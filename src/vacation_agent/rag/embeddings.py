"""Embedding model for RAG: a local sentence-transformers model (no API calls)."""

from __future__ import annotations

import logging
from functools import lru_cache

from langchain_core.embeddings import Embeddings

from vacation_agent.config import get_settings

log = logging.getLogger(__name__)


class SentenceTransformerEmbeddings(Embeddings):
    """LangChain wrapper over a local sentence-transformers model (runs on CPU).

    Vectors are L2-normalized, so cosine distance in Chroma is well-behaved.
    """

    def __init__(self, model_name: str, batch_size: int = 32):
        from sentence_transformers import SentenceTransformer

        log.info("Loading embedding model %s", model_name)
        self.model = SentenceTransformer(model_name, device="cpu")
        self.batch_size = batch_size

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(
            texts, batch_size=self.batch_size, normalize_embeddings=True, show_progress_bar=len(texts) > 200
        )
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.model.encode(text, normalize_embeddings=True).tolist()


@lru_cache
def get_embeddings() -> Embeddings:
    return SentenceTransformerEmbeddings(get_settings().embedding_model)
