"""Main PaperSearcher service."""

from __future__ import annotations

from collections.abc import Callable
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
from .reranker import OllamaReranker
from .retriever import Retriever, normalize_score

ProgressCallback = Callable[[dict[str, object]], None]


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
        self.reranker = (
            OllamaReranker(reranker_model_name) if reranker_model_name else None
        )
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
        if self.reranker is not None:
            self.reranker.clear_cache()
        self.stats = stats
        return stats

    def load_records(self, papers: list[PaperRecord], stats: CorpusStats) -> None:
        """Load an already parsed corpus into this searcher."""
        self.index.load(papers)
        if self.reranker is not None:
            self.reranker.clear_cache()
        self.stats = stats

    def search(
        self,
        request: SearchRequest,
        progress_callback: ProgressCallback | None = None,
    ) -> SearchResponse:
        """Run a complete search request."""
        if not self.index.papers:
            self.load_corpus()

        _emit(
            progress_callback,
            stage="start",
            message="開始解析查詢",
            current=0,
            total=len(self.index.papers),
            kept=len(self.index.papers),
            percent=0.0,
        )
        parsed = self.parser.parse(request.query)
        candidates = self.retriever.retrieve(self.index.papers, request, parsed)
        max_keyword = max((c.keyword_score for c in candidates), default=0.0)
        _emit(
            progress_callback,
            stage="retrieval",
            message="第一階段召回完成",
            current=len(self.index.papers),
            total=len(self.index.papers),
            kept=len(candidates),
            percent=0.20,
        )

        scored_candidates = []
        total_candidates = len(candidates)
        for idx, candidate in enumerate(candidates, start=1):
            embedding_raw = self.index.embedding_score(candidate.paper, request.query)
            keyword_score = normalize_score(candidate.keyword_score, max_keyword)
            scored_candidates.append((candidate, embedding_raw, keyword_score))
            if _should_report(idx, total_candidates):
                _emit(
                    progress_callback,
                    stage="scoring",
                    message="正在計算候選分數",
                    current=idx,
                    total=total_candidates,
                    kept=len(scored_candidates),
                    percent=0.20 + 0.35 * _ratio(idx, total_candidates),
                )

        embedding_values = [item[1] for item in scored_candidates]
        embedding_norms = _normalize_scores(embedding_values)

        ranked_inputs = []
        for idx, (candidate, embedding_raw, keyword_score) in enumerate(scored_candidates):
            embedding_score = embedding_norms[idx]
            reranker_score = self._reranker_score(
                request.query,
                candidate.paper,
                keyword_score,
                request.use_reranker,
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
            if request.use_reranker and _should_report(idx, total_candidates):
                _emit(
                    progress_callback,
                    stage="rerank",
                    message="Reranker ??摰?",
                    current=idx,
                    total=total_candidates,
                    kept=len(ranked_inputs),
                    percent=0.55 + 0.05 * _ratio(idx, total_candidates),
                )

        ranked_inputs.sort(key=lambda item: item["reranker_score"], reverse=True)
        before_rerank_cut = len(ranked_inputs)
        if request.use_reranker:
            ranked_inputs = ranked_inputs[: max(1, request.rerank_k)]
        _emit(
            progress_callback,
            stage="rerank",
            message="Reranker 重排完成",
            current=before_rerank_cut,
            total=before_rerank_cut,
            kept=len(ranked_inputs),
            percent=0.60,
        )

        use_llm = request.use_llm
        if use_llm and not self.ollama_filter.is_available():
            self.logger.warning("Falling back to retrieval-only search.")
            use_llm = False
            _emit(
                progress_callback,
                stage="llm_unavailable",
                message="Ollama 無法使用，改用 retrieval-only 搜尋",
                current=0,
                total=0,
                kept=len(ranked_inputs),
                percent=0.65,
            )

        llm_limit = max(1, request.llm_filter_k) if use_llm else len(ranked_inputs)
        validation_inputs = ranked_inputs[:llm_limit]
        results: list[SearchResult] = []
        rejected_results: list[SearchResult] = []

        for idx, item in enumerate(validation_inputs, start=1):
            candidate = item["candidate"]
            paper = candidate.paper
            decision = (
                self.ollama_filter.judge(request.query, paper)
                if use_llm
                else LlmDecision(decision="SKIPPED", confidence=0.0)
            )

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
            if use_llm and not decision.accepted:
                rejected_results.append(result)
            elif result.score >= request.threshold:
                results.append(result)
            if _should_report(idx, len(validation_inputs)):
                _emit(
                    progress_callback,
                    stage="llm_validation" if use_llm else "final_filter",
                    message="正在驗證並套用分數門檻",
                    current=idx,
                    total=len(validation_inputs),
                    kept=len(results),
                    percent=0.65 + 0.30 * _ratio(idx, len(validation_inputs)),
                )

        results.sort(key=lambda item: item.score, reverse=True)
        rejected_results.sort(key=lambda item: item.score, reverse=True)
        final_results = results[: max(1, request.top_k)]
        _emit(
            progress_callback,
            stage="complete",
            message="搜尋完成",
            current=len(validation_inputs),
            total=len(validation_inputs),
            kept=len(final_results),
            percent=1.0,
            final_results=len(final_results),
        )
        return SearchResponse(
            query=request.query,
            total_papers=len(self.index.papers),
            candidates=len(candidates),
            results=final_results,
            rejected_results=rejected_results,
        )

    def _reranker_score(
        self,
        query: str,
        paper: PaperRecord,
        keyword_score: float,
        use_reranker: bool,
    ) -> float:
        if not use_reranker or self.reranker is None:
            return keyword_score
        score = self.reranker.score(query, paper)
        if score <= 0:
            return keyword_score
        return score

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


def _emit(callback: ProgressCallback | None, **event: object) -> None:
    if callback is not None:
        callback(event)


def _ratio(current: int, total: int) -> float:
    if total <= 0:
        return 1.0
    return min(1.0, max(0.0, current / total))


def _should_report(current: int, total: int) -> bool:
    if total <= 0:
        return True
    return current == total or current == 1 or current % 10 == 0
