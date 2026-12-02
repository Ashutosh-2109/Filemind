"""Structured logging setup for FileMind backend, API, and indexing workers."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path


def configure_logging(logs_dir: Path | None = None, *, level: int = logging.INFO) -> logging.Logger:
    """Configure root 'filemind' logger cleanly without duplicating handlers."""
    logger = logging.getLogger("filemind")
    logger.setLevel(level)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    has_stream = any(
        isinstance(h, logging.StreamHandler) and not isinstance(h, RotatingFileHandler)
        for h in logger.handlers
    )
    if not has_stream:
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

    if logs_dir is not None:
        logs_dir.mkdir(parents=True, exist_ok=True)
        log_file = (logs_dir / "filemind.log").resolve()
        has_file = any(
            isinstance(h, RotatingFileHandler) and Path(h.baseFilename).resolve() == log_file
            for h in logger.handlers
        )
        if not has_file:
            file_handler = RotatingFileHandler(
                log_file, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
            )
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

    logger.propagate = False
    return logger
