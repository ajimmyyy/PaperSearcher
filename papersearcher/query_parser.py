"""Rule-based query parsing for the MVP search pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
import re


@dataclass(slots=True)
class ParsedQuery:
    raw: str
    positive_terms: list[str] = field(default_factory=list)
    negative_terms: list[str] = field(default_factory=list)
    soft_terms: list[str] = field(default_factory=list)
    positive_groups: list[list[str]] = field(default_factory=list)
    negative_groups: list[list[str]] = field(default_factory=list)

    @property
    def retrieval_terms(self) -> list[str]:
        terms = list(self.soft_terms)
        terms.extend(self.positive_terms)
        for group in self.positive_groups:
            terms.extend(group)
        return _dedupe([t for t in terms if t])


class QueryParser:
    """Parse natural text plus simple +term, -term, and [A, B] syntax."""

    _GROUP_RE = re.compile(r"(?P<prefix>[+-]?)\[(?P<body>[^\]]+)\]")
    _SIGNED_TERM_RE = re.compile(r"(?<!\S)(?P<prefix>[+-])(?P<term>[\w][\w\-_/]*)")
    _TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_\-/.]{1,}")

    def parse(self, query: str) -> ParsedQuery:
        parsed = ParsedQuery(raw=query.strip())
        consumed_spans: list[tuple[int, int]] = []

        for match in self._GROUP_RE.finditer(query):
            prefix = match.group("prefix")
            group = _split_group(match.group("body"))
            if not group:
                continue
            if prefix == "-":
                parsed.negative_groups.append(group)
            else:
                parsed.positive_groups.append(group)
            consumed_spans.append(match.span())

        for match in self._SIGNED_TERM_RE.finditer(query):
            if _inside_any(match.span(), consumed_spans):
                continue
            term = _clean_term(match.group("term"))
            if not term:
                continue
            if match.group("prefix") == "+":
                parsed.positive_terms.append(term)
            else:
                parsed.negative_terms.append(term)
            consumed_spans.append(match.span())

        remaining = _blank_spans(query, consumed_spans)
        parsed.soft_terms = _dedupe(
            _clean_term(token) for token in self._TOKEN_RE.findall(remaining)
        )
        parsed.positive_terms = _dedupe(parsed.positive_terms)
        parsed.negative_terms = _dedupe(parsed.negative_terms)
        return parsed


def _split_group(body: str) -> list[str]:
    return _dedupe(_clean_term(part) for part in re.split(r"[,;/|]", body))


def _clean_term(term: str) -> str:
    return term.strip().strip("\"'`.,:;(){}").lower()


def _dedupe(items) -> list[str]:
    seen = set()
    output = []
    for item in items:
        if not item or item in seen:
            continue
        seen.add(item)
        output.append(item)
    return output


def _inside_any(span: tuple[int, int], spans: list[tuple[int, int]]) -> bool:
    start, end = span
    return any(start >= s and end <= e for s, e in spans)


def _blank_spans(text: str, spans: list[tuple[int, int]]) -> str:
    chars = list(text)
    for start, end in spans:
        for idx in range(start, end):
            chars[idx] = " "
    return "".join(chars)
