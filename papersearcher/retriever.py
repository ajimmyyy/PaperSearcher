"""Candidate retrieval using metadata and lightweight lexical scoring."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
import re

from .models import PaperRecord, SearchRequest
from .query_parser import ParsedQuery, QueryParser


@dataclass(slots=True)
class Candidate:
    paper: PaperRecord
    keyword_score: float
    embedding_score: float = 0.0
    matched_query: str = ""
    query_weight: float = 1.0


class Retriever:
    """Return likely candidates before expensive LLM filtering."""

    def __init__(self, parser: QueryParser | None = None):
        self.parser = parser or QueryParser()
        self.logger = logging.getLogger(__name__)

    def retrieve(
        self,
        papers: list[PaperRecord],
        request: SearchRequest,
        parsed: ParsedQuery | None = None,
        query_text: str | None = None,
        query_weight: float = 1.0,
    ) -> list[Candidate]:
        hard_parsed = parsed or self.parser.parse(request.query)
        retrieval_query = (query_text or request.query).strip()
        retrieval_parsed = (
            hard_parsed
            if retrieval_query == request.query.strip()
            else self.parser.parse(retrieval_query)
        )
        candidates = []
        metadata_dropped = 0
        abstract_dropped = 0
        hard_query_dropped = 0
        keyword_dropped = 0
        for paper in papers:
            if not self._metadata_match(paper, request):
                metadata_dropped += 1
                continue
            if request.require_abstract and not paper.has_abstract:
                abstract_dropped += 1
                continue
            if not self._hard_match(paper, hard_parsed):
                hard_query_dropped += 1
                continue
            score = self._keyword_score(paper, retrieval_parsed) * query_weight
            if score <= 0 and retrieval_parsed.retrieval_terms:
                keyword_dropped += 1
                continue
            candidates.append(
                Candidate(
                    paper=paper,
                    keyword_score=score,
                    matched_query=retrieval_query,
                    query_weight=query_weight,
                )
            )

        candidates.sort(key=lambda item: item.keyword_score, reverse=True)
        kept = candidates[: max(1, request.candidate_k)]
        self.logger.info(
            "retriever complete query=%r weight=%.3f total=%d kept_before_cut=%d kept=%d metadata_dropped=%d abstract_dropped=%d hard_query_dropped=%d keyword_dropped=%d candidate_k=%d",
            _truncate(retrieval_query, 160),
            query_weight,
            len(papers),
            len(candidates),
            len(kept),
            metadata_dropped,
            abstract_dropped,
            hard_query_dropped,
            keyword_dropped,
            request.candidate_k,
        )
        return kept

    def _metadata_match(self, paper: PaperRecord, request: SearchRequest) -> bool:
        if request.conferences:
            wanted = {c.lower() for c in request.conferences}
            conf = (paper.conference or "").lower()
            if not any(item in conf for item in wanted):
                return False
        if request.years and paper.year not in set(request.years):
            return False
        if request.areas:
            wanted = {a.lower().replace("_", " ") for a in request.areas}
            area = (paper.area or "").lower().replace("_", " ")
            if area not in wanted and not any(item in area for item in wanted):
                return False
        return True

    def _hard_match(self, paper: PaperRecord, parsed: ParsedQuery) -> bool:
        text = paper.searchable_text(include_note=False).lower()
        for term in parsed.negative_terms:
            if _contains_term(text, term):
                return False
        for group in parsed.negative_groups:
            if any(_contains_term(text, term) for term in group):
                return False
        for term in parsed.positive_terms:
            if not _contains_term(text, term):
                return False
        for group in parsed.positive_groups:
            if not any(_contains_term(text, term) for term in group):
                return False
        return True

    def _keyword_score(self, paper: PaperRecord, parsed: ParsedQuery) -> float:
        fields = {
            "title": paper.title,
            "keywords": " ".join(paper.keywords),
            "tags": " ".join(paper.tags),
            "area": paper.area or "",
            "abstract": paper.abstract or "",
        }
        terms = parsed.retrieval_terms
        if not terms:
            return 0.1

        score = 0.0
        matched = 0
        for term in terms:
            term_score = 0.0
            if _contains_term(fields["title"].lower(), term):
                term_score = max(term_score, 4.0)
            if _contains_term(fields["keywords"].lower(), term):
                term_score = max(term_score, 3.0)
            if _contains_term(fields["tags"].lower(), term):
                term_score = max(term_score, 2.0)
            if _contains_term(fields["area"].lower(), term):
                term_score = max(term_score, 2.0)
            if _contains_term(fields["abstract"].lower(), term):
                term_score = max(term_score, 1.0)
            if term_score:
                matched += 1
                score += term_score

        coverage = matched / len(terms)
        return score * (0.4 + 0.6 * coverage)


def _contains_term(text: str, term: str) -> bool:
    term = term.lower().strip()
    if not term:
        return False
    if re.search(r"[\s\-/]", term):
        return term in text
    return re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", text) is not None


def normalize_score(value: float, max_value: float) -> float:
    if max_value <= 0:
        return 0.0
    return min(1.0, math.log1p(value) / math.log1p(max_value))


def _truncate(value: str, limit: int) -> str:
    text = value.replace("\n", "\\n")
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."
