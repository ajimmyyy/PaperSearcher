"""Load paper records from MkDocs-style Markdown notes."""

from __future__ import annotations

from pathlib import Path
import re

from papersearcher.models import CorpusStats, PaperRecord, SourceConfig


class MarkdownPaperSource:
    """Read paper notes from a plugins/docs-like directory."""

    _KEY_VALUE_RE = re.compile(r"^\*\*(?P<key>[^*]+)\*\*:\s*(?P<value>.+?)\s*$")
    _HEADING_RE = re.compile(r"^#\s+(?P<title>.+?)\s*$", re.MULTILINE)

    def __init__(self, config: SourceConfig):
        self.config = config
        self.docs_dir = Path(config.docs_dir)

    def load(self) -> tuple[list[PaperRecord], CorpusStats]:
        if not self.docs_dir.exists():
            raise FileNotFoundError(f"Docs directory not found: {self.docs_dir}")

        papers: list[PaperRecord] = []
        conferences: set[str] = set()
        areas: set[str] = set()

        for path in sorted(self.docs_dir.rglob("*.md")):
            if self.config.max_files and len(papers) >= self.config.max_files:
                break
            if path.name.lower() == "index.md" or path.name.lower() == "search.md":
                continue
            rel = path.relative_to(self.docs_dir)
            if len(rel.parts) < 3:
                continue

            try:
                content = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                content = path.read_text(encoding="utf-8", errors="replace")

            record = self._parse_record(path, rel, content)
            if not record.title:
                continue
            papers.append(record)
            if record.conference:
                conferences.add(record.conference)
            if record.area:
                areas.add(record.area)

        stats = CorpusStats(
            total_papers=len(papers),
            source=str(self.docs_dir),
            conferences=sorted(conferences),
            areas=sorted(areas),
        )
        return papers, stats

    def _parse_record(self, path: Path, rel: Path, content: str) -> PaperRecord:
        meta, body = _split_frontmatter(content)
        title = _first_string(meta.get("title")) or self._heading_title(body)
        title = _strip_paper_note_prefix(title)

        kv = self._metadata_block(body)
        conference = _first_string(kv.get("conference")) or rel.parts[0]
        year = _year_from_conference(conference)
        area = _first_string(kv.get("area")) or rel.parts[1].replace("_", " ")
        keywords = _split_csv(_first_string(kv.get("keywords")))
        tags = _as_list(meta.get("tags"))
        abstract = _section_text(body, "TL;DR") or _section_text(body, "Abstract")
        url = _markdown_link_url(_first_string(kv.get("paper")))
        code_url = _markdown_link_url(_first_string(kv.get("code")))

        return PaperRecord(
            id=rel.with_suffix("").as_posix(),
            title=title,
            abstract=abstract,
            note_text=body if self.config.include_note_text else None,
            conference=conference,
            year=year,
            area=area,
            keywords=keywords,
            tags=tags,
            url=url,
            code_url=code_url,
            local_path=str(path),
        )

    def _heading_title(self, body: str) -> str:
        match = self._HEADING_RE.search(body)
        return match.group("title").strip() if match else ""

    def _metadata_block(self, body: str) -> dict[str, str]:
        values: dict[str, str] = {}
        for line in body.splitlines()[:40]:
            match = self._KEY_VALUE_RE.match(line.strip())
            if match:
                key = match.group("key").strip().lower()
                values[key] = match.group("value").strip()
        return values


def _split_frontmatter(content: str) -> tuple[dict[str, object], str]:
    if not content.startswith("---"):
        return {}, content
    lines = content.splitlines()
    end_idx = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        return {}, content
    meta = _parse_simple_yaml(lines[1:end_idx])
    body = "\n".join(lines[end_idx + 1 :])
    return meta, body


def _parse_simple_yaml(lines: list[str]) -> dict[str, object]:
    meta: dict[str, object] = {}
    idx = 0
    while idx < len(lines):
        line = lines[idx]
        if not line.strip() or line.lstrip().startswith("#"):
            idx += 1
            continue
        if ":" not in line or line.startswith(" "):
            idx += 1
            continue
        key, raw_value = line.split(":", 1)
        key = key.strip()
        value = raw_value.strip()

        if value in {">-", "|", ">"}:
            block: list[str] = []
            idx += 1
            while idx < len(lines) and (
                lines[idx].startswith(" ") or not lines[idx].strip()
            ):
                block.append(lines[idx].strip())
                idx += 1
            meta[key] = " ".join(part for part in block if part).strip()
            continue

        if value:
            meta[key] = _unquote(value)
            idx += 1
            continue

        items: list[str] = []
        idx += 1
        while idx < len(lines) and lines[idx].startswith("  - "):
            items.append(_unquote(lines[idx][4:].strip()))
            idx += 1
        meta[key] = items if items else ""
    return meta


def _section_text(body: str, heading: str) -> str | None:
    pattern = re.compile(
        rf"^##\s+{re.escape(heading)}\s*\n(?P<text>.*?)(?=^##\s+|\Z)",
        re.MULTILINE | re.DOTALL | re.IGNORECASE,
    )
    match = pattern.search(body)
    if not match:
        return None
    return _clean_markdown(match.group("text"))


def _clean_markdown(text: str) -> str:
    text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"[*_>#-]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _markdown_link_url(value: str | None) -> str | None:
    if not value:
        return None
    match = re.search(r"\((https?://[^)]+)\)", value)
    if match:
        return match.group(1)
    match = re.search(r"https?://\S+", value)
    return match.group(0).rstrip(".,)") if match else None


def _split_csv(value: str | None) -> list[str]:
    if not value:
        return []
    return [part.strip() for part in re.split(r"[,;/]", value) if part.strip()]


def _as_list(value: object) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


def _first_string(value: object) -> str | None:
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, list) and value:
        return str(value[0]).strip() or None
    return None


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value


def _strip_paper_note_prefix(title: str) -> str:
    return re.sub(r"^\[Paper Note\]\s*", "", title).strip()


def _year_from_conference(conference: str | None) -> int | None:
    if not conference:
        return None
    match = re.search(r"(20\d{2})", conference)
    return int(match.group(1)) if match else None
