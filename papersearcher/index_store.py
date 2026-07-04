"""Embedding helpers and in-memory corpus storage."""

from __future__ import annotations

import logging
import math
from typing import Protocol

from .defaults import DEFAULT_EMBED_MODEL
from .models import PaperRecord


class Embedder(Protocol):
    def embed_query(self, text: str) -> list[float]:
        ...


class OllamaEmbeddingProvider:
    """Thin wrapper around langchain_ollama.OllamaEmbeddings."""

    def __init__(self, model_name: str = DEFAULT_EMBED_MODEL):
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

    FIELD_WEIGHTS = {
        "title": 0.40,
        "keywords": 0.35,
        "abstract": 0.20,
        "note": 0.05,
    }

    def __init__(
        self,
        embedder: Embedder | None = None,
        embedding_mode: str = "compact",
    ):
        self.papers: list[PaperRecord] = []
        self.embedder = embedder
        self.embedding_mode = embedding_mode
        self._paper_embeddings: dict[str, list[float]] = {}
        self._field_embeddings: dict[tuple[str, str], list[float]] = {}
        self._query_embeddings: dict[str, list[float]] = {}
        self.logger = logging.getLogger(__name__)

    def load(self, papers: list[PaperRecord]) -> None:
        self.papers = papers
        self._paper_embeddings.clear()
        self._field_embeddings.clear()

    def embedding_score(self, paper: PaperRecord, query: str) -> float:
        if self.embedder is None:
            return 0.0
        try:
            query_vec = self._query_embedding(query)
            if self.embedding_mode == "field-aware":
                return self._field_aware_score(paper, query_vec)
            return self._compact_score(paper, query_vec)
        except Exception as exc:
            self.logger.warning("Embedding score failed for %s: %s", paper.title, exc)
            return 0.0

    def _query_embedding(self, query: str) -> list[float]:
        query_vec = self._query_embeddings.get(query)
        if query_vec is None:
            query_vec = self.embedder.embed_query(query)
            self._query_embeddings[query] = query_vec
        return query_vec

    def _compact_score(self, paper: PaperRecord, query_vec: list[float]) -> float:
        paper_vec = self._paper_embeddings.get(paper.id)
        if paper_vec is None:
            paper_vec = self.embedder.embed_query(_compact_embedding_text(paper))
            self._paper_embeddings[paper.id] = paper_vec
        return _cosine(query_vec, paper_vec)

    def _field_aware_score(self, paper: PaperRecord, query_vec: list[float]) -> float:
        weighted_sum = 0.0
        weight_total = 0.0
        for field_name, text in _embedding_fields(paper):
            weight = self.FIELD_WEIGHTS[field_name]
            field_vec = self._field_embedding(paper, field_name, text)
            weighted_sum += weight * _cosine(query_vec, field_vec)
            weight_total += weight
        if weight_total == 0:
            return 0.0
        return weighted_sum / weight_total

    def _field_embedding(
        self,
        paper: PaperRecord,
        field_name: str,
        text: str,
    ) -> list[float]:
        key = (paper.id, field_name)
        field_vec = self._field_embeddings.get(key)
        if field_vec is None:
            field_vec = self.embedder.embed_query(text)
            self._field_embeddings[key] = field_vec
        return field_vec


def _compact_embedding_text(paper: PaperRecord) -> str:
    """MVP paper text: one short embedding per paper."""
    parts = [
        paper.title,
        " ".join(paper.keywords),
        paper.area or "",
        paper.abstract or "",
    ]
    return "\n".join(part for part in parts if part)


def _embedding_fields(paper: PaperRecord) -> list[tuple[str, str]]:
    """Field-aware embedding inputs, ordered by expected signal density."""
    fields = [
        ("title", paper.title),
        ("keywords", " ".join(paper.keywords)),
        ("abstract", paper.abstract or ""),
        ("note", paper.note_text or ""),
    ]
    return [(name, text.strip()) for name, text in fields if text and text.strip()]


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return max(0.0, min(1.0, dot / (norm_a * norm_b)))
