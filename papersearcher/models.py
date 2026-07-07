"""Shared data models for papersearcher."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class SourceConfig:
    """Configuration for loading a local paper corpus."""

    docs_dir: str = "plugins/docs"
    include_note_text: bool = False
    max_files: int | None = None
    cache_dir: str = "data/cache"
    use_jsonl_cache: bool = True
    rebuild_cache: bool = False
    num_workers: int = 8


@dataclass(slots=True)
class CorpusStats:
    """Summary returned after loading a corpus."""

    total_papers: int
    source: str
    conferences: list[str] = field(default_factory=list)
    areas: list[str] = field(default_factory=list)


@dataclass(slots=True)
class PaperRecord:
    """Normalized paper metadata used by the search pipeline."""

    id: str
    title: str
    abstract: str | None = None
    note_text: str | None = None
    conference: str | None = None
    year: int | None = None
    area: str | None = None
    keywords: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    url: str | None = None
    code_url: str | None = None
    local_path: str | None = None

    @property
    def has_abstract(self) -> bool:
        return bool(self.abstract and self.abstract.strip())

    def searchable_text(self, include_note: bool = False) -> str:
        """Return compact text used for retrieval and LLM filtering."""
        parts = [
            self.title,
            self.conference or "",
            str(self.year or ""),
            self.area or "",
            " ".join(self.keywords),
            " ".join(self.tags),
            self.abstract or "",
        ]
        if include_note and self.note_text:
            parts.append(self.note_text)
        return "\n".join(p for p in parts if p)

    def summary_for_llm(self, max_chars: int = 2200) -> str:
        """Return the shortest useful body text for an LLM decision."""
        text = self.abstract or self.note_text or ""
        text = text.strip()
        if len(text) <= max_chars:
            return text
        return text[: max_chars - 3].rstrip() + "..."


@dataclass(slots=True)
class SearchAspect:
    """LLM-generated retrieval facet used only for first-pass recall."""

    name: str
    query: str
    keywords: list[str] = field(default_factory=list)
    weight: float = 0.7


@dataclass(slots=True)
class SearchRequest:
    """Input to PaperSearcher.search."""

    query: str
    conferences: list[str] | None = None
    years: list[int] | None = None
    areas: list[str] | None = None
    top_k: int = 30
    candidate_k: int = 200
    rerank_k: int = 80
    llm_filter_k: int = 20
    threshold: float = 0.5
    require_abstract: bool = False
    explain: bool = True
    use_reranker: bool = True
    use_llm: bool = True
    use_query_expansion: bool = False
    query_expansion_k: int = 4


@dataclass(slots=True)
class SearchResult:
    """Single ranked paper result."""

    paper: PaperRecord
    score: float
    embedding_score: float = 0.0
    keyword_score: float = 0.0
    reranker_score: float = 0.0
    llm_confidence: float = 0.0
    llm_decision: str = "SKIPPED"
    reason: str = ""
    matched_concepts: list[str] = field(default_factory=list)


@dataclass(slots=True)
class SearchResponse:
    """Search output returned to the app layer."""

    query: str
    total_papers: int
    candidates: int
    results: list[SearchResult]
    rejected_results: list[SearchResult] = field(default_factory=list)
    search_aspects: list[SearchAspect] = field(default_factory=list)
