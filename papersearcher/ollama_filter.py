"""Ollama-backed semantic filtering."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
import re
from time import perf_counter

from .defaults import DEFAULT_LLM_MODEL
from .models import PaperRecord


@dataclass(slots=True)
class LlmDecision:
    decision: str
    confidence: float = 0.0
    reason: str = ""
    matched_concepts: list[str] = field(default_factory=list)

    @property
    def accepted(self) -> bool:
        return self.decision.upper() == "YES"


class OllamaFilter:
    """Use a local Ollama chat model to decide semantic relevance."""

    def __init__(self, model_name: str = DEFAULT_LLM_MODEL, temperature: float = 0):
        self.model_name = model_name
        self.temperature = temperature
        self.logger = logging.getLogger(__name__)
        self._chain = None

    def is_available(self) -> bool:
        try:
            self._ensure_chain()
            self.logger.info("ollama filter available model=%s", self.model_name)
            return True
        except Exception as exc:
            self.logger.warning("ollama filter unavailable model=%s error=%s", self.model_name, exc)
            return False

    def judge(self, query: str, paper: PaperRecord) -> LlmDecision:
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
            "summary": paper.summary_for_llm(),
        }
        self.logger.info(
            "llm filter request model=%s paper_id=%s title=%r query=%r summary_chars=%d",
            self.model_name,
            paper.id,
            _truncate(paper.title, 120),
            _truncate(query, 160),
            len(payload["summary"]),
        )
        try:
            chain = self._ensure_chain()
            raw = chain.invoke(payload)
            decision = _parse_decision(str(raw))
            self.logger.info(
                "llm filter response model=%s paper_id=%s decision=%s confidence=%.4f elapsed_ms=%d raw=%r",
                self.model_name,
                paper.id,
                decision.decision,
                decision.confidence,
                int((perf_counter() - started) * 1000),
                _truncate(str(raw), 700),
            )
            return decision
        except Exception as exc:
            self.logger.exception(
                "llm filter error model=%s paper_id=%s title=%r elapsed_ms=%d",
                self.model_name,
                paper.id,
                _truncate(paper.title, 120),
                int((perf_counter() - started) * 1000),
            )
            return LlmDecision(
                decision="NO",
                confidence=0.0,
                reason="LLM filtering failed.",
            )

    def _ensure_chain(self):
        if self._chain is not None:
            return self._chain

        try:
            from langchain_core.output_parsers import StrOutputParser
            from langchain_core.prompts import ChatPromptTemplate
            from langchain_ollama import ChatOllama
        except ImportError as exc:
            raise RuntimeError(
                "Install langchain-ollama and langchain-core to use Ollama filtering."
            ) from exc

        system_prompt = """
You are a strict research paper filter assistant.
Decide whether the paper matches the user's research need.

Rules:
- Respect explicit must-have and must-not constraints.
- Use semantic meaning, not exact keyword matching.
- If the match is weak, ambiguous, or information is insufficient, use NO.
- Return only valid compact JSON with these keys:
  decision: "YES" or "NO"
  confidence: number from 0.0 to 1.0
  reason: one short sentence
  matched_concepts: array of short strings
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


def _parse_decision(raw: str) -> LlmDecision:
    text = raw.strip()
    json_text = _extract_json(text)
    if json_text:
        try:
            data = json.loads(json_text)
            decision = str(data.get("decision", "NO")).upper()
            confidence = float(data.get("confidence", 0.0))
            reason = str(data.get("reason", "")).strip()
            concepts = data.get("matched_concepts", [])
            if not isinstance(concepts, list):
                concepts = []
            return LlmDecision(
                decision="YES" if decision == "YES" else "NO",
                confidence=max(0.0, min(1.0, confidence)),
                reason=reason,
                matched_concepts=[str(item) for item in concepts],
            )
        except (TypeError, ValueError, json.JSONDecodeError):
            pass

    upper = text.upper()
    if "YES" in upper and "NO" not in upper:
        return LlmDecision(decision="YES", confidence=0.7, reason="")
    return LlmDecision(decision="NO", confidence=0.0, reason="")


def _extract_json(text: str) -> str | None:
    if text.startswith("{") and text.endswith("}"):
        return text
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    return match.group(0) if match else None


def _truncate(value: str, limit: int) -> str:
    text = value.replace("\n", "\\n")
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."
