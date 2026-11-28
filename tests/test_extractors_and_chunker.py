"""Tests for document extractors (PDF, DOCX, PPTX, XLSX, text) and SectionAwareChunker."""

from __future__ import annotations

from pathlib import Path

import docx
import openpyxl
import pptx
import pymupdf
import pytest

from app.document_processing.chunker import SectionAwareChunker
from app.document_processing.extractors import ExtractionError, ExtractorRegistry


def test_extracts_pdf_with_page_labels_and_detects_scanned_pdf(tmp_path: Path) -> None:
    registry = ExtractorRegistry()

    pdf_path = tmp_path / "dbms_lecture.pdf"
    doc = pymupdf.open()
    page1 = doc.new_page()
    page1.insert_text((72, 72), "Relational DBMS systems use B+ trees for fast indexing.")
    page2 = doc.new_page()
    page2.insert_text((72, 72), "Vector databases index high-dimensional embeddings with HNSW.")
    doc.save(pdf_path)
    doc.close()

    extracted = registry.extract(pdf_path)
    assert extracted.status == "ok"
    assert len(extracted.segments) == 2
    assert extracted.segments[0].section_label == "Page 1"
    assert "B+ trees" in extracted.segments[0].text
    assert extracted.segments[1].section_label == "Page 2"
    assert "Vector databases" in extracted.segments[1].text

    scanned_pdf = tmp_path / "scanned.pdf"
    blank_doc = pymupdf.open()
    blank_doc.new_page()
    blank_doc.save(scanned_pdf)
    blank_doc.close()

    scanned = registry.extract(scanned_pdf)
    assert scanned.status == "needs_ocr"
    assert scanned.segments == []


def test_extracts_docx_pptx_and_xlsx_with_section_provenance(tmp_path: Path) -> None:
    registry = ExtractorRegistry()

    # DOCX with headings, paragraph, and table
    docx_path = tmp_path / "notes.docx"
    document = docx.Document()
    document.add_heading("RAG Overview", level=1)
    document.add_paragraph("Hybrid search merges BM25 and dense vectors.")
    tbl = document.add_table(rows=2, cols=2)
    tbl.cell(0, 0).text = "Method"
    tbl.cell(0, 1).text = "Purpose"
    tbl.cell(1, 0).text = "RRF"
    tbl.cell(1, 1).text = "Rank fusion"
    document.save(docx_path)

    ext_docx = registry.extract(docx_path)
    assert ext_docx.status == "ok"
    assert ext_docx.segments[0].section_label == "RAG Overview"
    assert "RRF | Rank fusion" in ext_docx.segments[0].text

    # PPTX with slide text and speaker notes
    pptx_path = tmp_path / "deck.pptx"
    prs = pptx.Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "Embeddings"
    slide.placeholders[1].text = "Cosine similarity compares normalized vectors."
    slide.notes_slide.notes_text_frame.text = "Mention BGE small model."
    prs.save(pptx_path)

    ext_pptx = registry.extract(pptx_path)
    assert ext_pptx.segments[0].section_label == "Slide 1"
    assert "Cosine similarity" in ext_pptx.segments[0].text
    assert "Mention BGE small model." in ext_pptx.segments[0].text

    # XLSX in read-only streaming mode
    xlsx_path = tmp_path / "metrics.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Benchmarks"
    ws.append(["Model", "Dimension"])
    ws.append(["bge-small-en-v1.5", 384])
    wb.save(xlsx_path)

    ext_xlsx = registry.extract(xlsx_path)
    assert ext_xlsx.segments[0].section_label == "Sheet: Benchmarks"
    assert "bge-small-en-v1.5 | 384" in ext_xlsx.segments[0].text


def test_rejects_binary_disguised_as_txt_and_chunks_preserving_sections(tmp_path: Path) -> None:
    registry = ExtractorRegistry()
    bad_txt = tmp_path / "fake.txt"
    bad_txt.write_bytes(b"\x00\x01\x02binarydata")

    with pytest.raises(ExtractionError, match="NUL bytes"):
        registry.extract(bad_txt)

    long_pdf = tmp_path / "long.pdf"
    doc = pymupdf.open()
    for page_num in (1, 2):
        page = doc.new_page()
        repeated = f"Page {page_num} sentence about semantic retrieval. " * 25
        page.insert_textbox(pymupdf.Rect(50, 50, 550, 750), repeated)
    doc.save(long_pdf)
    doc.close()

    extracted = registry.extract(long_pdf)
    chunker = SectionAwareChunker(chunk_size_chars=300, chunk_overlap_chars=50)
    chunks = chunker.chunk_document(extracted)

    assert len(chunks) >= 4
    assert any(c.page_or_section == "Page 1" for c in chunks)
    assert any(c.page_or_section == "Page 2" for c in chunks)
    assert all(len(c.text) <= 300 for c in chunks)
