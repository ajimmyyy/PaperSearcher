"""Logging setup for PaperSearcher."""

from __future__ import annotations

import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path


DEFAULT_LOG_FILE = "logs/papersearcher.log"


def configure_logging(
    log_file: str | Path | None = None,
    level: int | str | None = None,
) -> None:
    """Configure package logging once for CLI and Streamlit usage."""
    logger = logging.getLogger("papersearcher")
    if getattr(logger, "_papersearcher_configured", False):
        return

    resolved_level = _resolve_level(level or os.getenv("PAPERSEARCHER_LOG_LEVEL"))
    log_path = Path(log_file or os.getenv("PAPERSEARCHER_LOG_FILE", DEFAULT_LOG_FILE))
    log_path.parent.mkdir(parents=True, exist_ok=True)

    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s [%(name)s] %(message)s"
    )

    file_handler = RotatingFileHandler(
        log_path,
        maxBytes=5_000_000,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    file_handler.setLevel(resolved_level)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    stream_handler.setLevel(resolved_level)

    logger.setLevel(resolved_level)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    logger.propagate = False
    logger._papersearcher_configured = True


def _resolve_level(level: int | str | None) -> int:
    if isinstance(level, int):
        return level
    if isinstance(level, str) and level.strip():
        return getattr(logging, level.strip().upper(), logging.INFO)
    return logging.INFO
