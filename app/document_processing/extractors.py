"""Pluggable format extractors for plain text/code, PDF, DOCX, PPTX, and XLSX."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Callable

import docx
import openpyxl
import pptx
import pymupdf
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph

from app.document_processing.models import ExtractedDocument, ExtractedSegment
from app.document_processing.ocr import ocr_pdf_page, page_has_visual_content


class ExtractionError(RuntimeError):
    """Raised when a supported document cannot be parsed safely."""


TEXT_CODE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".txt",
        ".md",
        ".markdown",
        ".rst",
        ".py",
        ".js",
        ".ts",
        ".tsx",
        ".jsx",
        ".json",
        ".yaml",
        ".yml",
        ".toml",
        ".csv",
        ".tsv",
        ".sql",
        ".html",
        ".htm",
        ".css",
        ".xml",
        ".ini",
        ".cfg",
        ".log",
        ".java",
        ".c",
        ".cpp",
        ".h",
        ".hpp",
        ".go",
        ".rs",
        ".sh",
        ".ps1",
    }
)


def _normalize_whitespace(text: str) -> str:
    """Collapse excessive blank lines while preserving paragraph structure."""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _extract_text_file(path: Path) -> ExtractedDocument:
    raw = path.read_bytes()
    if b"\x00" in raw[:8192]:
        raise ExtractionError("File appears to contain binary NUL bytes despite text extension.")

    decoded: str | None = None
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            decoded = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    if decoded is None:
        raise ExtractionError("Unable to decode text file with supported encodings.")

    normalized = _normalize_whitespace(decoded)
    if not normalized:
        return ExtractedDocument(segments=[], status="ok")
    return ExtractedDocument(segments=[ExtractedSegment(text=normalized, section_label=None)])


def _extract_pdf(
    path: Path,
    *,
    enable_ocr: bool = True,
    ocr_dpi: int = 150,
    ocr_max_pages: int = 40,
) -> ExtractedDocument:
    doc = pymupdf.open(path)
    try:
        if doc.needs_pass:
            raise ExtractionError("PDF is password-protected / encrypted.")

        page_count = len(doc)
        segments: list[ExtractedSegment] = []
        ocr_used_pages = 0
        for idx, page in enumerate(doc, start=1):
            text = _normalize_whitespace(page.get_text("text"))
            if text:
                segments.append(ExtractedSegment(text=text, section_label=f"Page {idx}"))
                continue

            if enable_ocr and ocr_used_pages < ocr_max_pages and page_has_visual_content(page):
                ocr_raw = ocr_pdf_page(page, dpi=ocr_dpi)
                ocr_text = _normalize_whitespace(ocr_raw)
                ocr_used_pages += 1
                if ocr_text:
                    segments.append(
                        ExtractedSegment(text=ocr_text, section_label=f"Page {idx} (OCR)")
                    )

        if page_count > 0 and not segments:
            return ExtractedDocument(
                segments=[],
                status="needs_ocr",
                warning="No extractable text found; PDF may be scanned or blank.",
            )
        warning = (
            f"RapidOCR fallback extracted text on {ocr_used_pages} scanned page(s)."
            if ocr_used_pages > 0 and segments
            else None
        )
        return ExtractedDocument(segments=segments, status="ok", warning=warning)
    finally:
        doc.close()


def _format_docx_table(table: Table) -> str:
    lines: list[str] = []
    for row in table.rows:
        cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
        if any(cells):
            lines.append(" | ".join(cells))
    return "\n".join(lines)


def _extract_docx(path: Path) -> ExtractedDocument:
    document = docx.Document(path)
    segments: list[ExtractedSegment] = []
    current_heading: str | None = None
    buffer: list[str] = []

    def flush() -> None:
        text = _normalize_whitespace("\n\n".join(buffer))
        if text:
            segments.append(ExtractedSegment(text=text, section_label=current_heading))
        buffer.clear()

    # Walk body children directly so paragraphs and tables keep true document order.
    for child in document.element.body.iterchildren():
        if isinstance(child, CT_P):
            para = Paragraph(child, document)
            text = para.text.strip()
            if not text:
                continue
            style_name = (para.style.name if para.style else "") or ""
            if style_name.lower().startswith("heading"):
                flush()
                current_heading = text
                buffer.append(text)
            else:
                buffer.append(text)
        elif isinstance(child, CT_Tbl):
            table_text = _format_docx_table(Table(child, document))
            if table_text:
                buffer.append(table_text)

    flush()
    return ExtractedDocument(segments=segments, status="ok")


def _extract_pptx(path: Path) -> ExtractedDocument:
    presentation = pptx.Presentation(path)
    segments: list[ExtractedSegment] = []

    for idx, slide in enumerate(presentation.slides, start=1):
        parts: list[str] = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                txt = shape.text_frame.text.strip()
                if txt:
                    parts.append(txt)
            if shape.has_table:
                for row in shape.table.rows:
                    cells = [c.text.strip() for c in row.cells]
                    if any(cells):
                        parts.append(" | ".join(cells))

        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                parts.append(f"[Speaker Notes]\n{notes}")

        combined = _normalize_whitespace("\n\n".join(parts))
        if combined:
            segments.append(ExtractedSegment(text=combined, section_label=f"Slide {idx}"))

    return ExtractedDocument(segments=segments, status="ok")


def _extract_xlsx(
    path: Path,
    *,
    max_rows_per_sheet: int = 10_000,
    max_cols_per_row: int = 100,
) -> ExtractedDocument:
    # read_only=True streams XML rows instead of materializing huge workbooks in RAM.
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    segments: list[ExtractedSegment] = []
    truncated = False
    try:
        for sheet_name in wb.sheetnames:
            sheet = wb[sheet_name]
            lines: list[str] = []
            for row_idx, row in enumerate(sheet.iter_rows(values_only=True), start=1):
                if row_idx > max_rows_per_sheet:
                    truncated = True
                    break
                trimmed = [
                    "" if val is None else str(val).strip()
                    for val in row[:max_cols_per_row]
                ]
                while trimmed and not trimmed[-1]:
                    trimmed.pop()
                if any(trimmed):
                    lines.append(" | ".join(trimmed))

            combined = _normalize_whitespace("\n".join(lines))
            if combined:
                segments.append(
                    ExtractedSegment(text=combined, section_label=f"Sheet: {sheet_name}")
                )
    finally:
        wb.close()

    warning = (
        f"Spreadsheet truncated at {max_rows_per_sheet} rows per sheet."
        if truncated
        else None
    )
    return ExtractedDocument(segments=segments, status="ok", warning=warning)


ExtractorFn = Callable[[Path], ExtractedDocument]


class ExtractorRegistry:
    """Maps file extensions to safe, local document extractors."""

    def __init__(
        self,
        *,
        enable_ocr: bool = True,
        ocr_dpi: int = 150,
        ocr_max_pages: int = 40,
    ) -> None:
        self.enable_ocr = enable_ocr
        self.ocr_dpi = ocr_dpi
        self.ocr_max_pages = ocr_max_pages
        self._handlers: dict[str, ExtractorFn] = {
            ext: _extract_text_file for ext in TEXT_CODE_EXTENSIONS
        }
        self._handlers[".pdf"] = lambda p: _extract_pdf(
            p,
            enable_ocr=self.enable_ocr,
            ocr_dpi=self.ocr_dpi,
            ocr_max_pages=self.ocr_max_pages,
        )
        self._handlers[".docx"] = _extract_docx
        self._handlers[".pptx"] = _extract_pptx
        self._handlers[".xlsx"] = _extract_xlsx
        self._handlers[".xlsm"] = _extract_xlsx

    @property
    def supported_extensions(self) -> frozenset[str]:
        return frozenset(self._handlers.keys())

    def supports(self, path: Path) -> bool:
        return path.suffix.casefold() in self._handlers

    def extract(self, path: Path) -> ExtractedDocument:
        ext = path.suffix.casefold()
        handler = self._handlers.get(ext)
        if handler is None:
            raise ExtractionError(f"Unsupported file extension: {ext or '<none>'}")
        try:
            return handler(path)
        except ExtractionError:
            raise
        except Exception as exc:
            raise ExtractionError(f"Failed to parse {path.name}: {exc}") from exc
