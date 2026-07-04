"""Ranking utilities."""

from __future__ import annotations

from .models import SearchResult


class Ranker:
    """Combine retrieval and LLM signals into a final score."""

    def score(self, result: SearchResult, use_llm: bool = True) -> float:
        if use_llm:
            return (
                0.45 * result.embedding_score
                + 0.40 * result.llm_confidence
                + 0.15 * result.keyword_score
            )
        return 0.75 * result.keyword_score + 0.25 * result.embedding_score
