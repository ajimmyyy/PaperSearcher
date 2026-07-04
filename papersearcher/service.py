"""Main PaperSearcher service."""

from __future__ import annotations

import logging

from .data_sources import MarkdownPaperSource
from .defaults import DEFAULT_EMBED_MODEL, DEFAULT_LLM_MODEL, DEFAULT_RERANKER_MODEL
from .index_store import IndexStore, OllamaEmbeddingProvider
from .models import (
    CorpusStats,
    PaperRecord,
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
        llm_model_name: str = DEFAULT_LLM_MODEL,
        embed_model_name: str | None = DEFAULT_EMBED_MODEL,
        reranker_model_name: str | None = DEFAULT_RERANKER_MODEL,
        use_embeddings: bool = True,
        embedding_mode: str = "compact",
    ):
        self.logger = logging.getLogger(__name__)
        self.reranker_model_name = reranker_model_name
        self.parser = QueryParser()
        self.retriever = Retriever(self.parser)
        self.ranker = Ranker()
        embedder = (
            OllamaEmbeddingProvider(embed_model_name)
            if use_embeddings and embed_model_name
            else None
        )
        self.index = IndexStore(embedder=embedder, embedding_mode=embedding_mode)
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

    def load_records(self, papers: list[PaperRecord], stats: CorpusStats) -> None:
        """Load an already parsed corpus into this searcher."""
        self.index.load(papers)
        self.stats = stats

    def search(self, request: SearchRequest) -> SearchResponse:
        """Run a complete search request."""
        if not self.index.papers:
            self.load_corpus()

        parsed = self.parser.parse(request.query)
        candidates = self.retriever.retrieve(self.index.papers, request, parsed)
        max_keyword = max((c.keyword_score for c in candidates), default=0.0)

        scored_candidates = []
        for candidate in candidates:
            embedding_raw = self.index.embedding_score(candidate.paper, request.query)
            keyword_score = normalize_score(candidate.keyword_score, max_keyword)
            scored_candidates.append((candidate, embedding_raw, keyword_score))

        embedding_values = [item[1] for item in scored_candidates]
        embedding_norms = _normalize_scores(embedding_values)

        ranked_inputs = []
        for idx, (candidate, embedding_raw, keyword_score) in enumerate(scored_candidates):
            embedding_score = embedding_norms[idx]
            reranker_score = (
                0.75 * embedding_score + 0.25 * keyword_score
                if request.use_reranker
                else keyword_score
            )
            ranked_inputs.append(
                {
                    "candidate": candidate,
                    "embedding_raw": embedding_raw,
                    "embedding_score": embedding_score,
                    "keyword_score": keyword_score,
                    "reranker_score": reranker_score,
                }
            )

        ranked_inputs.sort(key=lambda item: item["reranker_score"], reverse=True)
        if request.use_reranker:
            ranked_inputs = ranked_inputs[: max(1, request.rerank_k)]

        use_llm = request.use_llm
        if use_llm and not self.ollama_filter.is_available():
            self.logger.warning("Falling back to retrieval-only search.")
            use_llm = False

        llm_limit = max(1, request.llm_filter_k) if use_llm else len(ranked_inputs)
        results: list[SearchResult] = []

        for item in ranked_inputs[:llm_limit]:
            candidate = item["candidate"]
            paper = candidate.paper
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
                embedding_score=item["embedding_score"],
                keyword_score=item["keyword_score"],
                reranker_score=item["reranker_score"],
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


def _normalize_scores(values: list[float]) -> list[float]:
    """Per-query min-max normalization for narrow cosine ranges."""
    if not values:
        return []
    low = min(values)
    high = max(values)
    if high <= low:
        return [0.0 for _ in values]
    return [(value - low) / (high - low) for value in values]
