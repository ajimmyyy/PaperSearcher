"""Embedding helpers and in-memory corpus storage."""

from __future__ import annotations

import logging
import math
from typing import Protocol

from .models import PaperRecord


class Embedder(Protocol):
    def embed_query(self, text: str) -> list[float]:
        ...


class OllamaEmbeddingProvider:
    """Thin wrapper around langchain_ollama.OllamaEmbeddings."""

    def __init__(self, model_name: str = "nomic-embed-text"):
        self.model_name = model_name
        self._embedder = None

    def embed_query(self, text: str) -> list[float]:
        if self._embedder is None:
            try:
                from langchain_ollama import OllamaEmbeddings
            except ImportError as exc:
                raise RuntimeError(
                    "Install langchain-ollama to use Ollama embeddings."
                ) from exc
            self._embedder = OllamaEmbeddings(model=self.model_name)
        return self._embedder.embed_query(text)


class IndexStore:
    """In-memory corpus with lazy embedding cache."""

    def __init__(self, embedder: Embedder | None = None):
        self.papers: list[PaperRecord] = []
        self.embedder = embedder
        self._paper_embeddings: dict[str, list[float]] = {}
        self._query_embeddings: dict[str, list[float]] = {}
        self.logger = logging.getLogger(__name__)

    def load(self, papers: list[PaperRecord]) -> None:
        self.papers = papers
        self._paper_embeddings.clear()

    def embedding_score(self, paper: PaperRecord, query: str) -> float:
        if self.embedder is None:
            return 0.0
        try:
            query_vec = self._query_embeddings.get(query)
            if query_vec is None:
                query_vec = self.embedder.embed_query(query)
                self._query_embeddings[query] = query_vec

            paper_vec = self._paper_embeddings.get(paper.id)
            if paper_vec is None:
                paper_vec = self.embedder.embed_query(
                    paper.searchable_text(include_note=False)
                )
                self._paper_embeddings[paper.id] = paper_vec

            return _cosine(query_vec, paper_vec)
        except Exception as exc:
            self.logger.warning("Embedding score failed for %s: %s", paper.title, exc)
            return 0.0


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return max(0.0, min(1.0, dot / (norm_a * norm_b)))
