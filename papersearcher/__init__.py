"""Core package for the Ollama-driven paper searcher."""

from .models import (
    CorpusStats,
    PaperRecord,
    SearchRequest,
    SearchResponse,
    SearchResult,
    SourceConfig,
)
from .service import PaperSearcher

__all__ = [
    "CorpusStats",
    "PaperRecord",
    "PaperSearcher",
    "SearchRequest",
    "SearchResponse",
    "SearchResult",
    "SourceConfig",
]
