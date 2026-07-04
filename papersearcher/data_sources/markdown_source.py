"""Load paper records from MkDocs-style Markdown notes."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import re
import time

from papersearcher.models import CorpusStats, PaperRecord, SourceConfig


class MarkdownPaperSource:
    """Read paper notes from a plugins/docs-like directory."""

    CACHE_SCHEMA_VERSION = "v2_path_categories"
    _KEY_VALUE_RE = re.compile(r"^\*\*(?P<key>[^*]+)\*\*:\s*(?P<value>.+?)\s*$")
    _HEADING_RE = re.compile(r"^#\s+(?P<title>.+?)\s*$", re.MULTILINE)

    def __init__(self, config: SourceConfig):
        self.config = config
        self.docs_dir = Path(config.docs_dir)

    def load(self) -> tuple[list[PaperRecord], CorpusStats]:
        if not self.docs_dir.exists():
            raise FileNotFoundError(f"Docs directory not found: {self.docs_dir}")

        cache_path = self._cache_path()
        if self.config.use_jsonl_cache and not self.config.rebuild_cache:
            cached = self._try_load_cache(cache_path)
            if cached is not None:
                return cached

        md_files = self._paper_markdown_files()
        papers = self._load_markdown_files(md_files)
        stats = self._stats(papers, source=str(self.docs_dir))

        if self.config.use_jsonl_cache:
            self._write_cache(cache_path, papers)

        return papers, stats

    def _paper_markdown_files(self) -> list[Path]:
        paths = []
        for path in sorted(self.docs_dir.rglob("*.md")):
            if path.name.lower() == "index.md" or path.name.lower() == "search.md":
                continue
            rel = path.relative_to(self.docs_dir)
            if len(rel.parts) < 3:
                continue
            paths.append(path)
            if self.config.max_files and len(paths) >= self.config.max_files:
                break
        return paths

    def _load_markdown_files(self, paths: list[Path]) -> list[PaperRecord]:
        if self.config.num_workers <= 1:
            records = [self._parse_file(path) for path in paths]
        else:
            with ThreadPoolExecutor(max_workers=self.config.num_workers) as executor:
                records = list(executor.map(self._parse_file, paths))
        return [record for record in records if record and record.title]

    def _parse_file(self, path: Path) -> PaperRecord | None:
        rel = path.relative_to(self.docs_dir)

        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            content = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None

        return self._parse_record(path, rel, content)

    def _stats(self, papers: list[PaperRecord], source: str) -> CorpusStats:
        conferences = {paper.conference for paper in papers if paper.conference}
        areas = {paper.area for paper in papers if paper.area}
        return CorpusStats(
            total_papers=len(papers),
            source=source,
            conferences=sorted(conferences),
            areas=sorted(areas),
        )

    def _cache_path(self) -> Path:
        suffix = "full" if self.config.include_note_text else "meta"
        limit = self.config.max_files if self.config.max_files else "all"
        docs_key = re.sub(r"[^A-Za-z0-9_.-]+", "_", self.docs_dir.as_posix()).strip("_")
        filename = (
            f"papers_{self.CACHE_SCHEMA_VERSION}_{docs_key}_{suffix}_{limit}.jsonl"
        )
        return Path(self.config.cache_dir) / filename

    def _try_load_cache(
        self,
        cache_path: Path,
    ) -> tuple[list[PaperRecord], CorpusStats] | None:
        if not cache_path.exists() or not self._cache_is_fresh(cache_path):
            return None
        papers: list[PaperRecord] = []
        try:
            with cache_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    papers.append(PaperRecord(**json.loads(line)))
        except (OSError, TypeError, json.JSONDecodeError):
            return None
        return papers, self._stats(papers, source=f"{self.docs_dir} (jsonl cache)")

    def _cache_is_fresh(self, cache_path: Path) -> bool:
        cache_mtime = cache_path.stat().st_mtime
        try:
            for path in self._paper_markdown_files():
                if path.stat().st_mtime > cache_mtime:
                    return False
        except OSError:
            return False
        return True

    def _write_cache(self, cache_path: Path, papers: list[PaperRecord]) -> None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_path.with_suffix(cache_path.suffix + f".{int(time.time())}.tmp")
        with tmp_path.open("w", encoding="utf-8") as fh:
            for paper in papers:
                fh.write(json.dumps(asdict(paper), ensure_ascii=False, separators=(",", ":")))
                fh.write("\n")
        tmp_path.replace(cache_path)

    def _parse_record(self, path: Path, rel: Path, content: str) -> PaperRecord:
        meta, body = _split_frontmatter(content)
        title = _first_string(meta.get("title")) or self._heading_title(body)
        title = _strip_paper_note_prefix(title)

        kv = self._metadata_block(body)
        conference = rel.parts[0]
        year = _year_from_conference(conference)
        area = rel.parts[1]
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
