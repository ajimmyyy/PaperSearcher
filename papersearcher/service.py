"""Main PaperSearcher service."""

from __future__ import annotations

import logging

from .data_sources import MarkdownPaperSource
from .index_store import IndexStore, OllamaEmbeddingProvider
from .models import (
    CorpusStats,
    SearchRequest,
    SearchResponse,
    SearchResult,
    SourceConfig,
)
from .ollama_filter import LlmDecision, OllamaFilter
from .query_parser import QueryParser
from .ranker import Ranker
from .retriever import Retriever, normalize_score


class PaperSearcher:
    """Coordinate corpus loading, retrieval, Ollama filtering, and ranking."""

    def __init__(
        self,
        llm_model_name: str = "gemma3:4b",
        embed_model_name: str | None = "nomic-embed-text",
        use_embeddings: bool = True,
    ):
        self.logger = logging.getLogger(__name__)
        self.parser = QueryParser()
        self.retriever = Retriever(self.parser)
        self.ranker = Ranker()
        embedder = (
            OllamaEmbeddingProvider(embed_model_name)
            if use_embeddings and embed_model_name
            else None
        )
        self.index = IndexStore(embedder=embedder)
        self.ollama_filter = OllamaFilter(model_name=llm_model_name)
        self.stats = CorpusStats(total_papers=0, source="")

    def load_corpus(self, source_config: SourceConfig | None = None) -> CorpusStats:
        """Load papers from a configured source into memory."""
        source_config = source_config or SourceConfig()
        source = MarkdownPaperSource(source_config)
        papers, stats = source.load()
        self.index.load(papers)
        self.stats = stats
        return stats

    def search(self, request: SearchRequest) -> SearchResponse:
        """Run a complete search request."""
        if not self.index.papers:
            self.load_corpus()

        parsed = self.parser.parse(request.query)
        candidates = self.retriever.retrieve(self.index.papers, request, parsed)
        max_keyword = max((c.keyword_score for c in candidates), default=0.0)
        results: list[SearchResult] = []

        use_llm = request.use_llm
        if use_llm and not self.ollama_filter.is_available():
            self.logger.warning("Falling back to retrieval-only search.")
            use_llm = False

        for candidate in candidates:
            paper = candidate.paper
            embedding_score = self.index.embedding_score(paper, request.query)
            keyword_score = normalize_score(candidate.keyword_score, max_keyword)
            decision = (
                self.ollama_filter.judge(request.query, paper)
                if use_llm
                else LlmDecision(decision="SKIPPED", confidence=0.0)
            )

            if use_llm and not decision.accepted:
                continue

            result = SearchResult(
                paper=paper,
                score=0.0,
                embedding_score=embedding_score,
                keyword_score=keyword_score,
                llm_confidence=decision.confidence,
                llm_decision=decision.decision,
                reason=decision.reason,
                matched_concepts=decision.matched_concepts,
            )
            result.score = self.ranker.score(result, use_llm=use_llm)
            if result.score >= request.threshold:
                results.append(result)

        results.sort(key=lambda item: item.score, reverse=True)
        return SearchResponse(
            query=request.query,
            total_papers=len(self.index.papers),
            candidates=len(candidates),
            results=results[: max(1, request.top_k)],
        )

    def explain(self, paper_id: str, query: str) -> LlmDecision:
        """Run an LLM explanation for one loaded paper."""
        for paper in self.index.papers:
            if paper.id == paper_id:
                return self.ollama_filter.judge(query, paper)
        raise KeyError(f"Paper not found: {paper_id}")
