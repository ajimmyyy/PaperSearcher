"""Ollama-backed reranking for candidate papers."""

from __future__ import annotations

import json
import logging
import re
from time import perf_counter

from .defaults import DEFAULT_RERANKER_MODEL
from .models import PaperRecord


class OllamaReranker:
    """Score query-paper relevance with a local Ollama reranker model."""

    def __init__(self, model_name: str = DEFAULT_RERANKER_MODEL, temperature: float = 0):
        self.model_name = model_name
        self.temperature = temperature
        self.logger = logging.getLogger(__name__)
        self._chain = None
        self._cache: dict[tuple[str, str], float] = {}

    def clear_cache(self) -> None:
        self.logger.info("reranker cache cleared model=%s entries=%d", self.model_name, len(self._cache))
        self._cache.clear()

    def score(self, query: str, paper: PaperRecord) -> float:
        """Return a normalized relevance score in the 0.0-1.0 range."""
        key = (query, paper.id)
        cached = self._cache.get(key)
        if cached is not None:
            self.logger.debug(
                "reranker cache hit model=%s paper_id=%s score=%.4f",
                self.model_name,
                paper.id,
                cached,
            )
            return cached

        started = perf_counter()
        payload = {
            "query": query,
            "title": paper.title,
            "venue": " ".join(
                part
                for part in [paper.conference, str(paper.year or "")]
                if part
            ),
            "area": paper.area or "",
            "keywords": ", ".join(paper.keywords),
            "summary": paper.summary_for_llm(max_chars=1600),
        }
        self.logger.info(
            "reranker request model=%s paper_id=%s title=%r query=%r summary_chars=%d",
            self.model_name,
            paper.id,
            _truncate(paper.title, 120),
            _truncate(query, 160),
            len(payload["summary"]),
        )
        try:
            chain = self._ensure_chain()
            raw = chain.invoke(payload)
            score = _parse_score(str(raw))
            self.logger.info(
                "reranker response model=%s paper_id=%s score=%.4f elapsed_ms=%d raw=%r",
                self.model_name,
                paper.id,
                score,
                int((perf_counter() - started) * 1000),
                _truncate(str(raw), 500),
            )
        except Exception as exc:
            self.logger.exception(
                "reranker error model=%s paper_id=%s title=%r elapsed_ms=%d",
                self.model_name,
                paper.id,
                _truncate(paper.title, 120),
                int((perf_counter() - started) * 1000),
            )
            score = 0.0

        self._cache[key] = score
        return score

    def _ensure_chain(self):
        if self._chain is not None:
            return self._chain

        try:
            from langchain_core.output_parsers import StrOutputParser
            from langchain_core.prompts import ChatPromptTemplate
            from langchain_ollama import ChatOllama
        except ImportError as exc:
            raise RuntimeError(
                "Install langchain-ollama and langchain-core to use Ollama reranking."
            ) from exc

        system_prompt = """
You are a strict research paper reranker.
Score how relevant the paper is to the user's research need.

Rules:
- Use semantic relevance, not only exact keyword overlap.
- Respect explicit must-have and must-not constraints in the query.
- Return only compact JSON: {{"score": number}}
- The score must be between 0.0 and 1.0.
"""
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", system_prompt),
                (
                    "user",
                    "User need:\n{query}\n\n"
                    "Paper:\n"
                    "Title: {title}\n"
                    "Venue: {venue}\n"
                    "Area: {area}\n"
                    "Keywords: {keywords}\n"
                    "Abstract or TL;DR: {summary}",
                ),
            ]
        )
        llm = ChatOllama(model=self.model_name, temperature=self.temperature)
        self._chain = prompt | llm | StrOutputParser()
        return self._chain


def _parse_score(raw: str) -> float:
    text = raw.strip()
    json_text = _extract_json(text)
    if json_text:
        try:
            data = json.loads(json_text)
            return _clamp_score(float(data.get("score", 0.0)))
        except (TypeError, ValueError, json.JSONDecodeError):
            pass

    match = re.search(r"(?:score\s*[:=]\s*)?([01](?:\.\d+)?)", text, re.IGNORECASE)
    if match:
        try:
            return _clamp_score(float(match.group(1)))
        except ValueError:
            pass
    return 0.0


def _extract_json(text: str) -> str | None:
    if text.startswith("{") and text.endswith("}"):
        return text
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    return match.group(0) if match else None


def _clamp_score(value: float) -> float:
    return max(0.0, min(1.0, value))


def _truncate(value: str, limit: int) -> str:
    text = value.replace("\n", "\\n")
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."
