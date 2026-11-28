"""Shared dataclasses for extracted document segments and chunks."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ExtractedSegment:
    """A logical piece of extracted text carrying optional provenance (page, slide, heading)."""

    text: str
    section_label: str | None = None


@dataclass(frozen=True)
class ExtractedDocument:
    """Output of a document extractor; flags 'needs_ocr' explicitly for scanned PDFs."""

    segments: list[ExtractedSegment] = field(default_factory=list)
    status: str = "ok"
    warning: str | None = None


@dataclass(frozen=True)
class DocumentChunk:
    """A bounded chunk ready for FTS5 and dense vector indexing."""

    chunk_index: int
    page_or_section: str | None
    char_start: int
    char_end: int
    text: str
