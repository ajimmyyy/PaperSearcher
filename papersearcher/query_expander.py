"""LLM-backed query aspect generation for first-pass recall."""

from __future__ import annotations

import json
import logging
import re
from time import perf_counter

from .defaults import DEFAULT_LLM_MODEL
from .models import SearchAspect


class OllamaQueryExpander:
    """Generate a small set of retrieval aspects from a user query."""

    def __init__(self, model_name: str = DEFAULT_LLM_MODEL, temperature: float = 0):
        self.model_name = model_name
        self.temperature = temperature
        self.logger = logging.getLogger(__name__)
        self._chain = None
        self._cache: dict[tuple[str, int], list[SearchAspect]] = {}

    def expand(self, query: str, limit: int = 4) -> list[SearchAspect]:
        """Return up to ``limit`` focused search aspects, or an empty list."""
        query = query.strip()
        limit = max(0, min(8, limit))
        if not query or limit <= 0:
            return []

        key = (query, limit)
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        started = perf_counter()
        self.logger.info(
            "query expansion request model=%s limit=%d query=%r",
            self.model_name,
            limit,
            _truncate(query, 240),
        )
        try:
            chain = self._ensure_chain()
            raw = chain.invoke({"query": query, "limit": limit})
            aspects = _parse_aspects(str(raw), limit)
            self.logger.info(
                "query expansion response model=%s aspects=%d elapsed_ms=%d raw=%r",
                self.model_name,
                len(aspects),
                int((perf_counter() - started) * 1000),
                _truncate(str(raw), 700),
            )
        except Exception:
            self.logger.exception(
                "query expansion failed model=%s elapsed_ms=%d",
                self.model_name,
                int((perf_counter() - started) * 1000),
            )
            aspects = []

        self._cache[key] = aspects
        return aspects

    def _ensure_chain(self):
        if self._chain is not None:
            return self._chain

        try:
            from langchain_core.output_parsers import StrOutputParser
            from langchain_core.prompts import ChatPromptTemplate
            from langchain_ollama import ChatOllama
        except ImportError as exc:
            raise RuntimeError(
                "Install langchain-ollama and langchain-core to use query expansion."
            ) from exc

        system_prompt = """
You generate focused retrieval aspects for academic paper search.

Rules:
- Keep the user's original intent narrow and faithful.
- Produce only distinct aspects that would help first-pass recall.
- Do not add unrelated domains or unsupported assumptions.
- Return only compact JSON with key "search_aspects".
- "search_aspects" must be an array of objects:
  name: short label
  query: concise retrieval query
  keywords: array of important terms
  weight: number from 0.4 to 0.9
"""
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", system_prompt),
                (
                    "user",
                    "User query:\n{query}\n\n"
                    "Generate at most {limit} search aspects for first-pass recall.",
                ),
            ]
        )
        llm = ChatOllama(model=self.model_name, temperature=self.temperature)
        self._chain = prompt | llm | StrOutputParser()
        return self._chain


def _parse_aspects(raw: str, limit: int) -> list[SearchAspect]:
    json_text = _extract_json(raw.strip())
    if not json_text:
        return []
    try:
        data = json.loads(json_text)
    except json.JSONDecodeError:
        return []

    items = data.get("search_aspects", data if isinstance(data, list) else [])
    if not isinstance(items, list):
        return []

    aspects: list[SearchAspect] = []
    seen_queries: set[str] = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        query = str(item.get("query", "")).strip()
        if not query:
            continue
        key = query.lower()
        if key in seen_queries:
            continue
        seen_queries.add(key)
        keywords = item.get("keywords", [])
        if not isinstance(keywords, list):
            keywords = []
        try:
            weight = float(item.get("weight", 0.7))
        except (TypeError, ValueError):
            weight = 0.7
        aspects.append(
            SearchAspect(
                name=str(item.get("name", query)).strip() or query,
                query=query,
                keywords=[str(keyword).strip() for keyword in keywords if str(keyword).strip()],
                weight=max(0.4, min(0.9, weight)),
            )
        )
        if len(aspects) >= limit:
            break
    return aspects


def _extract_json(text: str) -> str | None:
    if text.startswith("{") and text.endswith("}"):
        return text
    if text.startswith("[") and text.endswith("]"):
        return text
    match = re.search(r"(\{.*\}|\[.*\])", text, flags=re.DOTALL)
    return match.group(0) if match else None


def _truncate(value: str, limit: int) -> str:
    text = value.replace("\n", "\\n")
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."
