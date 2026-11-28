"""Tests for SQLite FTS5 BM25 keyword retrieval, filters, stemming, and sanitization."""

from __future__ import annotations

import os
from pathlib import Path

import pymupdf

from app.core.path_guard import PathGuard
from app.indexing.scanner import IncrementalIndexer
from app.indexing.store import IndexStore
from app.retrieval.keyword import FTSKeywordSearcher, sanitize_fts_query


def test_fts5_sanitization_handles_operators_and_punctuation() -> None:
    assert sanitize_fts_query("SHA-256 AND C++ (test?)") == '"SHA" AND "256" AND "AND" AND "C" AND "test"'
    assert sanitize_fts_query("vector OR embeddings", match_mode="any") == '"vector" OR "OR" OR "embeddings"'
    assert sanitize_fts_query("???") == ""


def test_fts5_search_supports_stemming_extension_and_recency_filters(tmp_path: Path) -> None:
    corpus = tmp_path / "docs"
    corpus.mkdir()

    old_md = corpus / "old_notes.md"
    old_md.write_text("Document discussing dense embeddings and cosine similarity.", encoding="utf-8")
    old_ns = 1_600_000_000_000_000_000
    os.utime(old_md, ns=(old_ns, old_ns))

    pdf_path = corpus / "dbms_guide.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "DBMS storage engines optimize B-tree queries and embeddings.")
    doc.save(pdf_path)
    doc.close()

    store = IndexStore(tmp_path / "filemind.db")
    indexer = IncrementalIndexer(store, PathGuard([corpus]))
    indexer.index_all()

    searcher = FTSKeywordSearcher(store)

    # Porter stemming: singular 'embedding' matches 'embeddings'.
    hits = searcher.search("embedding")
    assert len(hits) == 2

    # Extension filter restricts to PDFs only.
    pdf_only = searcher.search("embedding", extensions=[".pdf"])
    assert len(pdf_only) == 1
    assert pdf_only[0].filename == "dbms_guide.pdf"
    assert pdf_only[0].page_or_section == "Page 1"

    # Recency filter excludes old_notes.md.
    recent_only = searcher.search("embedding", modified_after_ns=1_700_000_000_000_000_000)
    assert len(recent_only) == 1
    assert recent_only[0].filename == "dbms_guide.pdf"

    # Punctuation / FTS operator words never crash SQLite FTS5.
    assert searcher.search("DBMS NOT ???") == []
    any_hits = searcher.search("DBMS NOT ???", match_mode="any")
    assert len(any_hits) == 1
    assert any_hits[0].filename == "dbms_guide.pdf"
