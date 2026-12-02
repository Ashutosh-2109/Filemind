"""Milestone 6-8 integration tests: Health Audit drift/telemetry, RapidOCR PDF fallback, and served React bundle."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Sequence

from fastapi.testclient import TestClient
import numpy as np
import pymupdf

from app.api.main import create_app
from app.core.config import (
    FilemindConfig,
    IndexingConfig,
    RetrievalConfig,
    SecurityConfig,
    StorageConfig,
)
from app.core.path_guard import PathGuard
from app.document_processing.extractors import ExtractorRegistry
from app.filesystem.preview import parse_page_number, read_document_preview
from app.indexing.scanner import IncrementalIndexer
from app.indexing.store import IndexStore
from app.retrieval.keyword import FTSKeywordSearcher
from app.services.runtime import FileMindRuntime


class _M68FakeEmbedder:
    model_name = "test-m68-4d"
    dimension = 4

    @staticmethod
    def _encode(text: str) -> np.ndarray:
        low = text.casefold()
        vec = np.array(
            [
                float("rag" in low or "rapidocr" in low or "neural" in low),
                float("dbms" in low or "sql" in low),
                float("health" in low or "audit" in low),
                0.0,
            ],
            dtype=np.float32,
        )
        if np.linalg.norm(vec) == 0.0:
            vec[3] = 1.0
        return vec / np.linalg.norm(vec)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        return np.vstack([self._encode(t) for t in texts])

    def embed_query(self, query: str) -> np.ndarray:
        return self._encode(query)


class _M68OfflineLLM:
    def is_available(self) -> bool:
        return False

    def generate_chat(self, *args: object, **kwargs: object) -> str:
        raise RuntimeError("Offline stub")


def _build_runtime_client(tmp_path: Path, *, timeout_sec: float = 0.0) -> tuple[TestClient, FileMindRuntime]:
    cfg = FilemindConfig(
        project_root=Path(__file__).resolve().parents[1],
        approved_roots=(),
        security=SecurityConfig(read_only=False),
        storage=StorageConfig(
            database_path=tmp_path / "filemind.db",
            vector_store_dir=tmp_path / "vec",
            logs_dir=tmp_path / "logs",
        ),
        indexing=IndexingConfig(per_file_timeout_seconds=timeout_sec),
        retrieval=RetrievalConfig(embedding_model="test-m68-4d", embedding_dim=4),
    )
    runtime = FileMindRuntime(
        cfg,
        local_config_path=tmp_path / "local.yaml",
        enforce_read_only_boot=True,
    )
    runtime.embedder = _M68FakeEmbedder()  # type: ignore[assignment]
    runtime.llm_client = _M68OfflineLLM()  # type: ignore[assignment]
    return TestClient(create_app(runtime=runtime)), runtime


def _make_scanned_image_pdf(dest: Path, text: str) -> None:
    """Render clean vector text to raster PNG and embed inside a zero-text PDF."""
    src_doc = pymupdf.open()
    p = src_doc.new_page(width=600, height=200)
    p.insert_text((36, 95), text, fontsize=28)
    pix = p.get_pixmap(dpi=200, alpha=False)
    png_bytes = pix.tobytes("png")
    src_doc.close()

    img_doc = pymupdf.open()
    page = img_doc.new_page(width=600, height=200)
    page.insert_image(page.rect, stream=io.BytesIO(png_bytes))
    img_doc.save(dest)
    img_doc.close()

    # Double-check the fixture genuinely has zero native text before running OCR tests.
    verify = pymupdf.open(dest)
    assert verify[0].get_text("text").strip() == ""
    verify.close()


def test_health_audit_detects_missing_modified_unindexed_unsupported_and_telemetry(
    tmp_path: Path,
) -> None:
    root = tmp_path / "notes"
    root.mkdir()
    keep_file = root / "keep.md"
    mod_file = root / "modify_me.md"
    del_file = root / "delete_me.md"
    keep_file.write_text("# Keep\nRAG indexing benchmark notes.", encoding="utf-8")
    mod_file.write_text("# Initial\nVersion one text.", encoding="utf-8")
    del_file.write_text("# Delete\nWill be removed cleanly.", encoding="utf-8")
    (root / "tool.exe").write_text("binary placeholder", encoding="utf-8")

    client, runtime = _build_runtime_client(tmp_path)
    try:
        assert client.post("/api/config/roots", json={"path": str(root), "persist": False}).status_code == 200
        assert client.post("/api/indexing/start", json={"force_retry_failed": False}).status_code == 202
        runtime.wait_for_indexing(timeout=15.0)

        # Introduce filesystem drift without re-indexing!
        del_file.unlink()
        mod_file.write_text("# Initial\nVersion two updated content.", encoding="utf-8")
        new_file = root / "unindexed_new.txt"
        new_file.write_text("Brand new note not indexed yet.", encoding="utf-8")

        res = client.get("/api/health/audit?include_drift=true")
        assert res.status_code == 200
        body = res.json()

        assert body["fts_chunk_parity_ok"] is True
        assert body["vector_chunk_parity_ok"] is True

        drift = body["drift"]
        assert drift is not None
        assert drift["sqlite_integrity_ok"] is True
        assert drift["fts_integrity_ok"] is True
        assert str(del_file) in drift["missing_files"]
        assert str(mod_file) in drift["changed_files"]
        assert str(new_file) in drift["unindexed_files"]
        assert ".exe" in drift["unsupported_files"]

        telemetry = body["resources"]
        assert telemetry is not None
        assert telemetry["ram_total_mb"] > 0
        assert telemetry["process_rss_mb"] > 0
        assert telemetry["sqlite_db_bytes"] > 0
        assert telemetry["total_index_storage_bytes"] >= telemetry["sqlite_db_bytes"]

        # Verify audit did not mutate DB or auto-index the new file.
        assert runtime.store.get_file_by_norm_path(str(new_file.resolve()).casefold()) is None

        # Verify runtime timeout config update + chat reset APIs.
        cfg_get = client.get("/api/config/indexing")
        assert cfg_get.status_code == 200
        cfg_upd = client.post(
            "/api/config/indexing",
            json={"per_file_timeout_seconds": 42.5, "max_data_blob_mb": 4},
        )
        assert cfg_upd.status_code == 200
        assert cfg_upd.json()["per_file_timeout_seconds"] == 42.5
        assert cfg_upd.json()["max_data_blob_mb"] == 4

        rst = client.post("/api/chat/reset")
        assert rst.status_code == 200
    finally:
        runtime.shutdown()


def test_rapidocr_extracts_scanned_pdf_and_integrates_with_spawn_indexer_and_preview(
    tmp_path: Path,
) -> None:
    root = tmp_path / "ocr_docs"
    root.mkdir()
    scanned_pdf = root / "scanned_rag_notes.pdf"
    _make_scanned_image_pdf(scanned_pdf, "FILEMIND RAPIDOCR TEST 2026")

    blank_pdf = root / "blank_empty.pdf"
    bdoc = pymupdf.open()
    bdoc.new_page()
    bdoc.save(blank_pdf)
    bdoc.close()

    # 1. With OCR disabled, scanned image PDF reports needs_ocr cleanly.
    no_ocr = ExtractorRegistry(enable_ocr=False).extract(scanned_pdf)
    assert no_ocr.status == "needs_ocr"
    assert no_ocr.segments == []

    # 2. Blank page still stays needs_ocr even with OCR enabled (no spurious hallucinations).
    ocr_reg = ExtractorRegistry(enable_ocr=True, ocr_dpi=200)
    blank_out = ocr_reg.extract(blank_pdf)
    assert blank_out.status == "needs_ocr"

    # 3. Real scanned image PDF extracts text cleanly on CPU via RapidOCR.
    scanned_out = ocr_reg.extract(scanned_pdf)
    assert scanned_out.status == "ok"
    assert len(scanned_out.segments) == 1
    assert scanned_out.segments[0].section_label == "Page 1 (OCR)"
    joined = scanned_out.segments[0].text.upper()
    assert "FILEMIND" in joined and "2026" in joined

    # 4. Works end-to-end inside spawn-isolated IncrementalIndexer + FTS5 + Preview!
    guard = PathGuard([root], allow_drive_roots=False)
    store = IndexStore(tmp_path / "ocr.db")
    indexer = IncrementalIndexer(
        store,
        guard,
        config=IndexingConfig(per_file_timeout_seconds=25.0, enable_ocr_fallback=True, ocr_dpi=200),
    )
    prog = indexer.index_all()
    assert prog.files_indexed == 1
    assert prog.files_needs_ocr == 1  # blank_empty.pdf

    hits = FTSKeywordSearcher(store).search("FILEMIND", limit=5)
    assert len(hits) == 1
    assert hits[0].filename == "scanned_rag_notes.pdf"

    assert parse_page_number("Page 1 (OCR)") == 1
    prev = read_document_preview(guard, scanned_pdf, section_label="Page 1 (OCR)")
    assert "FILEMIND" in prev.content.upper()


def test_fastapi_serves_built_react_index_html_and_full_api_contract(tmp_path: Path) -> None:
    dist_dir = Path(__file__).resolve().parents[1] / "frontend" / "dist"
    assert (dist_dir / "index.html").is_file(), "Expected React production build under frontend/dist"

    root = tmp_path / "workspace"
    root.mkdir()
    (root / "rag_1.md").write_text("# RAG\nRetrieval augmented generation notes.", encoding="utf-8")
    (root / "rag_2.md").write_text("# RAG\nRetrieval augmented generation notes.", encoding="utf-8")
    (root / "sql.md").write_text("# SQL\nB-tree and relational normalization.", encoding="utf-8")

    client, runtime = _build_runtime_client(tmp_path)
    try:
        # Built React dashboard served cleanly from root '/'
        home = client.get("/")
        assert home.status_code == 200
        assert "<title>FileMind" in home.text

        assert client.get("/api/health").status_code == 200
        assert client.post("/api/config/roots", json={"path": str(root), "persist": False}).status_code == 200
        assert client.post("/api/indexing/profile").status_code == 200
        assert client.post("/api/indexing/start", json={}).status_code == 202
        runtime.wait_for_indexing(timeout=15.0)
        assert client.get("/api/indexing/status").status_code == 200

        sr = client.post("/api/search", json={"query": "rag", "limit": 10})
        assert sr.status_code == 200 and len(sr.json()["results"]) == 2

        cr = client.post("/api/chat", json={"message": "Find my notes about SQL"})
        assert cr.status_code == 200 and cr.json()["intent"] == "search"

        dup = client.get("/api/duplicates/exact")
        assert dup.status_code == 200
        assert len(dup.json()["groups"]) == 1
        assert len(dup.json()["groups"][0]["files"]) == 2
        assert dup.json()["total_duplicate_files"] == 1

        top = client.post(
            "/api/topics/discover",
            json={"method": "kmeans", "n_clusters": 2, "use_llm_naming": False},
        )
        assert top.status_code == 200
        assert client.get("/api/topics").status_code == 200
        assert client.get("/api/permissions").status_code == 200
        assert client.get("/api/health/audit").status_code == 200
    finally:
        runtime.shutdown()
