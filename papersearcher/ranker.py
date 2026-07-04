"""Ranking utilities."""

from __future__ import annotations

from .models import SearchResult


class Ranker:
    """Combine retrieval and LLM signals into a final score."""

    def score(self, result: SearchResult, use_llm: bool = True) -> float:
        if use_llm:
            return (
                0.55 * result.reranker_score
                + 0.25 * result.llm_confidence
                + 0.20 * result.keyword_score
            )
        return 0.70 * result.reranker_score + 0.30 * result.keyword_score
