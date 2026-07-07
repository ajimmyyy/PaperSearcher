"""Main PaperSearcher service."""

from __future__ import annotations

from collections.abc import Callable
import logging
from time import perf_counter

from .data_sources import MarkdownPaperSource
from .defaults import DEFAULT_EMBED_MODEL, DEFAULT_LLM_MODEL, DEFAULT_RERANKER_MODEL
from .logging_config import configure_logging
from .index_store import IndexStore, OllamaEmbeddingProvider
from .models import (
    CorpusStats,
    PaperRecord,
    SearchAspect,
    SearchRequest,
    SearchResponse,
    SearchResult,
    SourceConfig,
)
from .ollama_filter import LlmDecision, OllamaFilter
from .query_expander import OllamaQueryExpander
from .query_parser import QueryParser
from .ranker import Ranker
from .reranker import OllamaReranker
from .retriever import Candidate, Retriever, normalize_score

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
        configure_logging()
        self.logger = logging.getLogger(__name__)
        self.reranker_model_name = reranker_model_name
        self.logger.info(
            "initializing PaperSearcher llm_model=%s embed_model=%s reranker_model=%s use_embeddings=%s embedding_mode=%s",
            llm_model_name,
            embed_model_name,
            reranker_model_name,
            use_embeddings,
            embedding_mode,
        )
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
        self.query_expander = OllamaQueryExpander(model_name=llm_model_name)
        self.stats = CorpusStats(total_papers=0, source="")

    def load_corpus(self, source_config: SourceConfig | None = None) -> CorpusStats:
        """Load papers from a configured source into memory."""
        started = perf_counter()
        source_config = source_config or SourceConfig()
        self.logger.info(
            "loading corpus docs_dir=%s include_note_text=%s max_files=%s use_jsonl_cache=%s rebuild_cache=%s num_workers=%s",
            source_config.docs_dir,
            source_config.include_note_text,
            source_config.max_files,
            source_config.use_jsonl_cache,
            source_config.rebuild_cache,
            source_config.num_workers,
        )
        source = MarkdownPaperSource(source_config)
        papers, stats = source.load()
        self.index.load(papers)
        if self.reranker is not None:
            self.reranker.clear_cache()
        self.stats = stats
        self.logger.info(
            "corpus loaded total_papers=%d conferences=%d areas=%d source=%s elapsed_ms=%d",
            stats.total_papers,
            len(stats.conferences),
            len(stats.areas),
            stats.source,
            int((perf_counter() - started) * 1000),
        )
        return stats

    def load_records(self, papers: list[PaperRecord], stats: CorpusStats) -> None:
        """Load an already parsed corpus into this searcher."""
        started = perf_counter()
        self.logger.info(
            "loading provided records papers=%d stats_total=%d source=%s",
            len(papers),
            stats.total_papers,
            stats.source,
        )
        self.index.load(papers)
        if self.reranker is not None:
            self.reranker.clear_cache()
        self.stats = stats
        self.logger.info(
            "provided records loaded papers=%d elapsed_ms=%d",
            len(self.index.papers),
            int((perf_counter() - started) * 1000),
        )

    def search(
        self,
        request: SearchRequest,
        progress_callback: ProgressCallback | None = None,
    ) -> SearchResponse:
        """Run a complete search request."""
        started = perf_counter()
        if not self.index.papers:
            self.load_corpus()

        self.logger.info(
            "search start query=%r total_papers=%d conferences=%s years=%s areas=%s candidate_k=%d rerank_k=%d llm_filter_k=%d top_k=%d threshold=%.4f require_abstract=%s use_reranker=%s use_llm=%s use_query_expansion=%s query_expansion_k=%d",
            _truncate(request.query, 300),
            len(self.index.papers),
            request.conferences,
            request.years,
            request.areas,
            request.candidate_k,
            request.rerank_k,
            request.llm_filter_k,
            request.top_k,
            request.threshold,
            request.require_abstract,
            request.use_reranker,
            request.use_llm,
            request.use_query_expansion,
            request.query_expansion_k,
        )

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
        self.logger.info(
            "query parsed soft_terms=%d positive_terms=%d negative_terms=%d positive_groups=%d negative_groups=%d retrieval_terms=%d",
            len(parsed.soft_terms),
            len(parsed.positive_terms),
            len(parsed.negative_terms),
            len(parsed.positive_groups),
            len(parsed.negative_groups),
            len(parsed.retrieval_terms),
        )

        search_aspects: list[SearchAspect] = []
        if request.use_query_expansion:
            _emit(
                progress_callback,
                stage="query_expansion",
                message="Generating search aspects",
                current=0,
                total=max(1, request.query_expansion_k),
                kept=0,
                percent=0.08,
            )
            search_aspects = self.query_expander.expand(
                request.query,
                limit=request.query_expansion_k,
            )
            _emit(
                progress_callback,
                stage="query_expansion",
                message="Search aspects ready",
                current=len(search_aspects),
                total=max(1, request.query_expansion_k),
                kept=len(search_aspects),
                percent=0.12,
            )

        retrieval_queries = _retrieval_queries(request.query, search_aspects)
        all_candidates: list[Candidate] = []
        for query_text, query_weight in retrieval_queries:
            all_candidates.extend(
                self.retriever.retrieve(
                    self.index.papers,
                    request,
                    parsed,
                    query_text=query_text,
                    query_weight=query_weight,
                )
            )
        candidates = _merge_candidates(all_candidates, request.candidate_k)
        max_keyword = max((c.keyword_score for c in candidates), default=0.0)
        self.logger.info(
            "retrieval complete total_papers=%d retrieval_queries=%d raw_candidates=%d candidates=%d candidate_k=%d max_keyword=%.4f aspects=%d",
            len(self.index.papers),
            len(retrieval_queries),
            len(all_candidates),
            len(candidates),
            request.candidate_k,
            max_keyword,
            len(search_aspects),
        )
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
            embedding_query = candidate.matched_query or request.query
            embedding_raw = self.index.embedding_score(candidate.paper, embedding_query)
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
        self.logger.info(
            "candidate scoring complete candidates=%d embeddings_enabled=%s embedding_min=%.4f embedding_max=%.4f",
            len(scored_candidates),
            self.index.embedder is not None,
            min(embedding_values, default=0.0),
            max(embedding_values, default=0.0),
        )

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
                    message="Reranker 正在重排候選論文",
                    current=idx,
                    total=total_candidates,
                    kept=len(ranked_inputs),
                    percent=0.55 + 0.05 * _ratio(idx, total_candidates),
                )

        ranked_inputs.sort(key=lambda item: item["reranker_score"], reverse=True)
        before_rerank_cut = len(ranked_inputs)
        if request.use_reranker:
            ranked_inputs = ranked_inputs[: max(1, request.rerank_k)]
        self.logger.info(
            "rerank complete before=%d kept=%d use_reranker=%s reranker_model=%s",
            before_rerank_cut,
            len(ranked_inputs),
            request.use_reranker,
            self.reranker_model_name,
        )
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
        self.logger.info(
            "validation prepared use_llm=%s ranked_inputs=%d validation_inputs=%d llm_filter_k=%d",
            use_llm,
            len(ranked_inputs),
            len(validation_inputs),
            request.llm_filter_k,
        )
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
                self.logger.info(
                    "paper rejected paper_id=%s score=%.4f reranker=%.4f keyword=%.4f embedding=%.4f llm_confidence=%.4f decision=%s",
                    paper.id,
                    result.score,
                    result.reranker_score,
                    result.keyword_score,
                    result.embedding_score,
                    result.llm_confidence,
                    result.llm_decision,
                )
            elif result.score >= request.threshold:
                results.append(result)
                self.logger.info(
                    "paper accepted paper_id=%s score=%.4f reranker=%.4f keyword=%.4f embedding=%.4f llm_confidence=%.4f decision=%s",
                    paper.id,
                    result.score,
                    result.reranker_score,
                    result.keyword_score,
                    result.embedding_score,
                    result.llm_confidence,
                    result.llm_decision,
                )
            else:
                self.logger.info(
                    "paper below threshold paper_id=%s score=%.4f threshold=%.4f reranker=%.4f keyword=%.4f embedding=%.4f decision=%s",
                    paper.id,
                    result.score,
                    request.threshold,
                    result.reranker_score,
                    result.keyword_score,
                    result.embedding_score,
                    result.llm_decision,
                )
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
        self.logger.info(
            "search complete query=%r candidates=%d validation_inputs=%d accepted=%d rejected=%d returned=%d top_k=%d elapsed_ms=%d",
            _truncate(request.query, 300),
            len(candidates),
            len(validation_inputs),
            len(results),
            len(rejected_results),
            len(final_results),
            request.top_k,
            int((perf_counter() - started) * 1000),
        )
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
            search_aspects=search_aspects,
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


def _retrieval_queries(
    query: str,
    aspects: list[SearchAspect],
) -> list[tuple[str, float]]:
    queries: list[tuple[str, float]] = [(query.strip(), 1.0)]
    seen = {query.strip().lower()}
    for aspect in aspects:
        aspect_query = aspect.query.strip()
        if not aspect_query:
            continue
        key = aspect_query.lower()
        if key in seen:
            continue
        seen.add(key)
        queries.append((aspect_query, max(0.4, min(0.9, aspect.weight))))
    return queries


def _merge_candidates(candidates: list[Candidate], candidate_k: int) -> list[Candidate]:
    merged: dict[str, Candidate] = {}
    for candidate in candidates:
        current = merged.get(candidate.paper.id)
        if current is None or candidate.keyword_score > current.keyword_score:
            merged[candidate.paper.id] = candidate
            continue
        if current is not None and candidate.keyword_score > 0:
            current.keyword_score = max(
                current.keyword_score,
                0.85 * current.keyword_score + 0.15 * candidate.keyword_score,
            )
    output = list(merged.values())
    output.sort(key=lambda item: item.keyword_score, reverse=True)
    return output[: max(1, candidate_k)]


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


def _truncate(value: str, limit: int) -> str:
    text = value.replace("\n", "\\n")
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."
