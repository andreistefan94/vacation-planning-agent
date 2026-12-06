"""Embedding model for RAG: Gemini embeddings through the API (no model in the server's memory).

The server used to run a local sentence-transformers model; with torch it took ~750 MiB of the live instances'
1 GiB and got them killed. Now only the user's question is embedded at runtime (one small request); the guide
chunks are embedded once by ``pdm run ingest`` and shipped as a snapshot (``rag/snapshot.py``).
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any

import numpy as np
from langchain_core.embeddings import Embeddings
from tenacity import Retrying, stop_after_attempt, wait_exponential

from vacation_agent.config import get_settings

log = logging.getLogger(__name__)


class GeminiEmbeddings(Embeddings):
    """Gemini embeddings with retry and L2-normalized vectors.

    Documents use the RETRIEVAL_DOCUMENT task type and queries RETRIEVAL_QUERY (the client's defaults).
    Reduced-size Gemini vectors are not unit length, so they are normalized here for cosine distance.
    """

    def __init__(self, model: str, dimensions: int, api_key: str = "", attempts: int = 3, client: Any = None):
        self.model = model
        self.dimensions = dimensions
        self.api_key = api_key
        self.attempts = max(1, attempts)
        self._client = client

    @property
    def client(self) -> Any:
        """Created on the first embedding call: opening the index (image build, /health) needs no API key."""
        if self._client is None:
            from langchain_google_genai import GoogleGenerativeAIEmbeddings

            kwargs = {"google_api_key": self.api_key} if self.api_key else {}
            self._client = GoogleGenerativeAIEmbeddings(
                model=self.model, output_dimensionality=self.dimensions, **kwargs
            )
        return self._client

    def _retrying(self) -> Retrying:
        return Retrying(
            stop=stop_after_attempt(self.attempts), wait=wait_exponential(multiplier=0.5, max=4), reraise=True
        )

    @staticmethod
    def _normalize(vectors) -> list[list[float]]:
        matrix = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return (matrix / np.maximum(norms, 1e-12)).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return self._normalize(self._retrying()(self.client.embed_documents, texts))

    def embed_query(self, text: str) -> list[float]:
        return self._normalize([self._retrying()(self.client.embed_query, text)])[0]


@lru_cache
def get_embeddings() -> Embeddings:
    s = get_settings()
    log.info("Embeddings: %s (%d dimensions, Gemini API)", s.embedding_model, s.embedding_dimensions)
    return GeminiEmbeddings(
        s.embedding_model, s.embedding_dimensions, api_key=s.google_api_key, attempts=s.embedding_attempts
    )
