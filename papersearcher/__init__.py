"""Core package for the Ollama-driven paper searcher."""

from .defaults import DEFAULT_EMBED_MODEL, DEFAULT_LLM_MODEL, DEFAULT_RERANKER_MODEL
from .models import (
    CorpusStats,
    PaperRecord,
    SearchAspect,
    SearchRequest,
    SearchResponse,
    SearchResult,
    SourceConfig,
)
from .service import PaperSearcher

__all__ = [
    "CorpusStats",
    "DEFAULT_EMBED_MODEL",
    "DEFAULT_LLM_MODEL",
    "DEFAULT_RERANKER_MODEL",
    "PaperRecord",
    "PaperSearcher",
    "SearchRequest",
    "SearchAspect",
    "SearchResponse",
    "SearchResult",
    "SourceConfig",
]
