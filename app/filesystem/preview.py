"""Safe in-app document and PDF page preview extraction behind PathGuard."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from app.core.path_guard import PathGuard
from app.document_processing.extractors import ExtractionError, ExtractorRegistry
from app.document_processing.ocr import ocr_pdf_page, page_has_visual_content


@dataclass(frozen=True)
class DocumentPreview:
    """Extracted text snippet/page preview for display in CLI or UI."""

    path: Path
    filename: str
    section_label: str | None
    content: str
    truncated: bool


def parse_page_number(section_label: str | None) -> int | None:
    """Extract 1-based page number from labels like 'Page 3' or 'Page 3 (OCR)'."""
    if not section_label:
        return None
    match = re.match(r"^page\s+(\d+)(?:\s*\(ocr\))?$", section_label.strip(), flags=re.IGNORECASE)
    return int(match.group(1)) if match else None


def read_document_preview(
    path_guard: PathGuard,
    target: str | Path,
    *,
    section_label: str | None = None,
    max_chars: int = 2000,
    extractors: ExtractorRegistry | None = None,
) -> DocumentPreview:
    """Return a validated preview excerpt (exact PDF page when requested)."""
    validated = path_guard.validate_path(
        target,
        must_exist=True,
        allow_dir=False,
        allow_file=True,
        allow_root_itself=False,
    )
    registry = extractors or ExtractorRegistry()

    page_num = parse_page_number(section_label)
    if validated.suffix.casefold() == ".pdf" and page_num is not None:
        doc = pymupdf.open(validated)
        try:
            if 1 <= page_num <= len(doc):
                page_obj = doc[page_num - 1]
                raw_text = page_obj.get_text("text").strip()
                used_ocr = False
                if not raw_text and registry.enable_ocr and page_has_visual_content(page_obj):
                    raw_text = ocr_pdf_page(page_obj, dpi=registry.ocr_dpi)
                    used_ocr = bool(raw_text)
                truncated = len(raw_text) > max_chars
                return DocumentPreview(
                    path=validated,
                    filename=validated.name,
                    section_label=f"Page {page_num} (OCR)" if used_ocr else f"Page {page_num}",
                    content=raw_text[:max_chars].rstrip() if truncated else raw_text,
                    truncated=truncated,
                )
        finally:
            doc.close()

    if not registry.supports(validated):
        return DocumentPreview(
            path=validated,
            filename=validated.name,
            section_label=section_label,
            content=f"[Preview unavailable for unsupported file type {validated.suffix}]",
            truncated=False,
        )

    try:
        extracted = registry.extract(validated)
    except ExtractionError as exc:
        return DocumentPreview(
            path=validated,
            filename=validated.name,
            section_label=section_label,
            content=f"[Could not preview {validated.name}: {exc}]",
            truncated=False,
        )

    if extracted.status == "needs_ocr" or not extracted.segments:
        msg = extracted.warning or "No extractable text available in document."
        return DocumentPreview(
            path=validated,
            filename=validated.name,
            section_label=section_label,
            content=f"[{msg}]",
            truncated=False,
        )

    chosen = extracted.segments[0]
    if section_label:
        for seg in extracted.segments:
            if seg.section_label and seg.section_label.casefold() == section_label.casefold():
                chosen = seg
                break

    text = chosen.text
    truncated = len(text) > max_chars
    return DocumentPreview(
        path=validated,
        filename=validated.name,
        section_label=chosen.section_label or section_label,
        content=text[:max_chars].rstrip() if truncated else text,
        truncated=truncated,
    )
