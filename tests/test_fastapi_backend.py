"""Comprehensive contract, security, and workflow tests for FileMind's FastAPI backend (Milestone 2)."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Sequence

from fastapi.testclient import TestClient
import numpy as np
import pytest
import yaml

from app.api.main import create_app
from app.core.config import (
    FilemindConfig,
    IndexingConfig,
    RetrievalConfig,
    SecurityConfig,
    StorageConfig,
)
from app.services.runtime import FileMindRuntime


class _ApiFakeEmbedder:
    model_name = "test-api-4d"
    dimension = 4

    @staticmethod
    def _encode(text: str) -> np.ndarray:
        low = text.casefold()
        vec = np.array(
            [
                float("rag" in low or "retrieval" in low),
                float("dbms" in low or "sql" in low or "btree" in low),
                float("fastapi" in low or "api" in low),
                1.0,
            ],
            dtype=np.float32,
        )
        return vec / np.linalg.norm(vec)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 4), dtype=np.float32)
        return np.vstack([self._encode(t) for t in texts])

    def embed_query(self, query: str) -> np.ndarray:
        return self._encode(query)


class _ApiOfflineLLM:
    def is_available(self) -> bool:
        return False

    def generate_chat(self, *args: object, **kwargs: object) -> str:
        raise RuntimeError("Offline stub")


def _build_test_client(tmp_path: Path) -> tuple[TestClient, FileMindRuntime, Path]:
    local_cfg = tmp_path / "local_settings.yaml"
    cfg = FilemindConfig(
        project_root=Path(__file__).resolve().parents[1],
        approved_roots=(),
        # Intentionally pass read_only=False here to verify FileMindRuntime enforces boot read_only=True!
        security=SecurityConfig(read_only=False),
        storage=StorageConfig(
            database_path=tmp_path / "filemind.db",
            vector_store_dir=tmp_path / "vec",
            logs_dir=tmp_path / "logs",
        ),
        indexing=IndexingConfig(),
        retrieval=RetrievalConfig(embedding_model="test-api-4d", embedding_dim=4),
    )
    runtime = FileMindRuntime(cfg, local_config_path=local_cfg, enforce_read_only_boot=True)
    runtime.embedder = _ApiFakeEmbedder()  # type: ignore[assignment]
    runtime.llm_client = _ApiOfflineLLM()  # type: ignore[assignment]
    app = create_app(runtime=runtime)
    return TestClient(app), runtime, local_cfg


def test_health_boot_read_only_roots_and_invalid_inputs(tmp_path: Path) -> None:
    client, runtime, local_cfg = _build_test_client(tmp_path)
    corpus = tmp_path / "docs"
    corpus.mkdir()
    (corpus / "rag.md").write_text("# RAG\nRetrieval-Augmented Generation notes.", encoding="utf-8")

    try:
        # 1. Boot posture MUST always enforce read_only=True
        h = client.get("/api/health")
        assert h.status_code == 200
        body = h.json()
        assert body["service"] == "FileMind API"
        assert body["read_only"] is True
        assert body["ollama_online"] is False

        # 2. Invalid/outside/drive roots rejected cleanly with 403 / 422
        bad_drive = client.post("/api/config/roots", json={"path": "C:\\", "persist": False})
        assert bad_drive.status_code == 403
        bad_empty = client.post("/api/config/roots", json={"path": "", "persist": False})
        assert bad_empty.status_code == 422

        # 3. Approve valid root -> persisted YAML enforces read_only: true
        ok = client.post("/api/config/roots", json={"path": str(corpus), "persist": True})
        assert ok.status_code == 200
        assert ok.json()["approved_roots"] == [str(corpus.resolve())]
        saved_yaml = yaml.safe_load(local_cfg.read_text(encoding="utf-8"))
        assert saved_yaml["security"]["read_only"] is True

        # 4. Dry-run profile succeeds without indexing
        prof = client.post("/api/indexing/profile")
        assert prof.status_code == 200
        assert prof.json()["supported_files"] == 1
        assert runtime.get_stats().indexed_files == 0

        # 5. Remove root cleans config
        rm = client.delete("/api/config/roots", params={"path": str(corpus), "persist": True})
        assert rm.status_code == 200
        assert rm.json()["approved_roots"] == []
    finally:
        runtime.shutdown()


def test_indexing_search_pagination_chat_preview_open_and_exact_duplicates(tmp_path: Path) -> None:
    client, runtime, _ = _build_test_client(tmp_path)
    corpus = tmp_path / "study"
    corpus.mkdir()

    # Exact duplicate pair with different filenames
    dup_bytes = "RAG combines hybrid FTS5 keyword search with vector similarity.\n"
    (corpus / "rag_original.md").write_text(dup_bytes, encoding="utf-8")
    (corpus / "rag_renamed_copy.md").write_text(dup_bytes, encoding="utf-8")
    # Near-duplicate (must NOT appear in Exact Duplicate Detection!)
    (corpus / "rag_edited_notes.md").write_text(
        dup_bytes + "Extra paragraph about FAISS replacement with NumPy.", encoding="utf-8"
    )
    (corpus / "dbms_sql.txt").write_text("DBMS SQLite WAL and B-trees.", encoding="utf-8")
    (corpus / "fastapi_guide.md").write_text("FastAPI endpoints use Pydantic schemas.", encoding="utf-8")

    opened_targets: list[str] = []

    try:
        client.post("/api/config/roots", json={"path": str(corpus), "persist": False})
        runtime.local_ops._opener = lambda p: opened_targets.append(p)

        start = client.post("/api/indexing/start", json={"force_retry_failed": False})
        assert start.status_code == 202
        snap = runtime.wait_for_indexing(timeout=10.0)
        assert snap.status == "completed"
        assert snap.files_indexed == 5

        st = client.get("/api/indexing/status")
        assert st.status_code == 200
        assert st.json()["stats"]["indexed_files"] == 5

        sse = client.get("/api/indexing/events")
        assert sse.status_code == 200
        assert "data:" in sse.text

        # Search pagination & modes
        s_p1 = client.post("/api/search", json={"query": "RAG", "mode": "hybrid", "limit": 2, "offset": 0})
        assert s_p1.status_code == 200
        assert len(s_p1.json()["results"]) == 2
        s_p2 = client.post("/api/search", json={"query": "RAG", "mode": "hybrid", "limit": 2, "offset": 2})
        assert s_p2.status_code == 200
        assert len(s_p2.json()["results"]) >= 1
        assert s_p1.json()["results"][0]["path"] != s_p2.json()["results"][0]["path"]

        # Preview & OS Open
        target_path = s_p1.json()["results"][0]["path"]
        prev = client.get("/api/files/preview", params={"path": target_path})
        assert prev.status_code == 200
        assert "RAG" in prev.json()["content"]

        bad_prev = client.get("/api/files/preview", params={"path": str(tmp_path / "outside.txt")})
        assert bad_prev.status_code == 403

        opened = client.post("/api/files/open", json={"path": target_path})
        assert opened.status_code == 200
        assert opened.json()["opened"] is True
        assert opened_targets == [str(Path(target_path).resolve())]

        # Async Chat + follow-up open
        c1 = client.post("/api/chat", json={"message": "Find documents about FastAPI"})
        assert c1.status_code == 200
        assert c1.json()["results"][0]["filename"] == "fastapi_guide.md"

        c2 = client.post("/api/chat", json={"message": "Open the first one"})
        assert c2.status_code == 200
        assert len(opened_targets) == 2

        # Exact duplicates ONLY (near-duplicate rag_edited_notes.md excluded!)
        dups = client.get("/api/duplicates/exact")
        assert dups.status_code == 200
        dbody = dups.json()
        assert len(dbody["groups"]) == 1
        dup_names = sorted(f["filename"] for f in dbody["groups"][0]["files"])
        assert dup_names == ["rag_original.md", "rag_renamed_copy.md"]
        assert "mtime_utc" in dbody["groups"][0]["files"][0]
    finally:
        runtime.shutdown()


def test_permissions_write_scopes_combine_and_gated_fs_ops(tmp_path: Path) -> None:
    client, runtime, _ = _build_test_client(tmp_path)
    corpus = tmp_path / "org_docs"
    corpus.mkdir()
    f1 = corpus / "ml_notes.md"
    f2 = corpus / "rag_notes.md"
    f1.write_text("Machine Learning gradient optimization.", encoding="utf-8")
    f2.write_text("RAG vector search architecture.", encoding="utf-8")

    trashed: list[str] = []
    runtime.local_ops._trash_fn = lambda p: trashed.append(p)

    try:
        client.post("/api/config/roots", json={"path": str(corpus), "persist": False})
        client.post("/api/indexing/start")
        runtime.wait_for_indexing(timeout=10.0)
        # Re-bind test trash hook cleanly on current local_ops after configure_roots
        runtime.local_ops._trash_fn = lambda p: trashed.append(p)

        # Discover virtual topics safely in read-only mode
        topics = client.post(
            "/api/topics/discover",
            json={"method": "kmeans", "n_clusters": 2, "use_llm_naming": False},
        )
        assert topics.status_code == 200
        assert len(topics.json()["collections"]) == 2
        assert f1.exists() and f2.exists()

        # Combine & FS operations MUST be blocked in Read-Only mode (403)
        out_md = corpus / "combined_notes.md"
        file_ids = [f["file_id"] for c in topics.json()["collections"] for f in c["files"]]
        blocked_combine = client.post(
            "/api/topics/combine/execute",
            json={
                "file_ids": file_ids,
                "destination_path": str(out_md),
                "output_format": "md",
                "confirm": True,
            },
        )
        assert blocked_combine.status_code == 403

        # Trying to enter Write Mode without confirm_write_activation fails (400)
        bad_mode = client.post(
            "/api/permissions/mode",
            json={"read_only": False, "confirm_write_activation": False},
        )
        assert bad_mode.status_code == 400

        # Enable ONLY combine + copy + rename (leave delete & move disabled!)
        ok_mode = client.post(
            "/api/permissions/mode",
            json={
                "read_only": False,
                "confirm_write_activation": True,
                "scopes": {
                    "allow_combine": True,
                    "allow_copy": True,
                    "allow_rename": True,
                    "allow_delete": False,
                    "allow_move": False,
                },
            },
        )
        assert ok_mode.status_code == 200
        assert ok_mode.json()["read_only"] is False

        # Combine preview & execute across .md and .pdf
        prev_c = client.post(
            "/api/topics/combine/preview",
            json={"file_ids": file_ids, "destination_path": str(out_md), "output_format": "md"},
        )
        assert prev_c.status_code == 200
        assert len(prev_c.json()["source_files"]) == 2

        exec_md = client.post(
            "/api/topics/combine/execute",
            json={
                "file_ids": file_ids,
                "destination_path": str(out_md),
                "output_format": "md",
                "confirm": True,
            },
        )
        assert exec_md.status_code == 200
        assert out_md.is_file()
        assert "gradient optimization" in out_md.read_text(encoding="utf-8")
        assert f1.exists() and f2.exists()  # Original files untouched!

        out_pdf = corpus / "combined_notes.pdf"
        exec_pdf = client.post(
            "/api/topics/combine/execute",
            json={
                "file_ids": file_ids,
                "destination_path": str(out_pdf),
                "output_format": "pdf",
                "confirm": True,
            },
        )
        assert exec_pdf.status_code == 200
        assert out_pdf.is_file() and out_pdf.stat().st_size > 200

        # safe_delete is STILL blocked because delete scope is False!
        blocked_del = client.post(
            "/api/fs/operation",
            json={"operation": "safe_delete", "source_path": str(f1), "reason": "test", "confirm": True},
        )
        assert blocked_del.status_code == 403
        assert trashed == []

        # copy_file succeeds and updates audit log
        backup_path = corpus / "ml_notes_backup.md"
        copied = client.post(
            "/api/fs/operation",
            json={
                "operation": "copy_file",
                "source_path": str(f1),
                "destination_path": str(backup_path),
                "reason": "backup",
                "confirm": True,
            },
        )
        assert copied.status_code == 200
        assert backup_path.is_file()

        # rename_file succeeds via live MCP STDIO while move_file across folders is still blocked (allow_move=False)
        renamed_path = corpus / "ml_notes_renamed.md"
        renamed = client.post(
            "/api/fs/operation",
            json={
                "operation": "rename_file",
                "source_path": str(backup_path),
                "destination_path": str(renamed_path),
                "reason": "rename backup",
                "confirm": True,
            },
        )
        assert renamed.status_code == 200
        assert renamed_path.is_file() and not backup_path.exists()

        blocked_move = client.post(
            "/api/fs/operation",
            json={
                "operation": "move_file",
                "source_path": str(renamed_path),
                "destination_path": str(corpus / "sub" / "ml_notes_renamed.md"),
                "reason": "move across dirs",
                "confirm": True,
            },
        )
        assert blocked_move.status_code == 403

        # Health audit checks parity & logs
        audit_res = client.get("/api/health/audit")
        assert audit_res.status_code == 200
        ab = audit_res.json()
        assert ab["fts_chunk_parity_ok"] is True
        assert ab["vector_chunk_parity_ok"] is True
        assert len(ab["recent_audit"]) >= 3
    finally:
        runtime.shutdown()


def test_remove_all_exact_duplicates_respects_scopes_and_keeps_one(tmp_path: Path) -> None:
    client, runtime, _ = _build_test_client(tmp_path)
    corpus = tmp_path / "dup_docs"
    backup = corpus / "backup"
    backup.mkdir(parents=True)

    f_orig = corpus / "lecture_notes.md"
    f_copy1 = backup / "lecture_notes_copy1.md"
    f_copy2 = backup / "lecture_notes_copy2.md"
    f_unique = corpus / "unique_topic.md"

    payload = "Exact SHA-256 duplicate content for retrieval notes.\n" * 4
    f_orig.write_text(payload, encoding="utf-8")
    f_copy1.write_text(payload, encoding="utf-8")
    f_copy2.write_text(payload, encoding="utf-8")
    f_unique.write_text("Completely different unique content.", encoding="utf-8")

    # Deterministic mtimes so 'oldest' keeps f_orig cleanly
    os.utime(f_orig, (1700000100, 1700000100))
    os.utime(f_copy1, (1700000200, 1700000200))
    os.utime(f_copy2, (1700000300, 1700000300))

    trashed: list[str] = []

    def _fake_trash(path_str: str) -> None:
        trashed.append(path_str)
        Path(path_str).unlink(missing_ok=True)

    runtime.local_ops._trash_fn = _fake_trash

    try:
        assert client.post("/api/config/roots", json={"path": str(corpus), "persist": False}).status_code == 200
        assert client.post("/api/indexing/start", json={"force_retry_failed": False}).status_code == 202
        deadline = time.time() + 15.0
        while time.time() < deadline:
            if not client.get("/api/indexing/status").json()["running"]:
                break
            time.sleep(0.05)

        before = client.get("/api/duplicates/exact").json()
        assert len(before["groups"]) == 1
        assert before["total_duplicate_files"] == 2

        # 1. Blocked in Read-Only mode
        ro_resp = client.post(
            "/api/duplicates/remove-all",
            json={"keep_strategy": "oldest", "confirm": True},
        )
        assert ro_resp.status_code == 403
        assert trashed == []

        # 2. Enable Write Mode WITHOUT allow_delete -> still 403
        assert (
            client.post(
                "/api/permissions/mode",
                json={
                    "read_only": False,
                    "scopes": {"allow_combine": True, "allow_delete": False},
                    "confirm_write_activation": True,
                },
            ).status_code
            == 200
        )
        no_scope = client.post(
            "/api/duplicates/remove-all",
            json={"keep_strategy": "oldest", "confirm": True},
        )
        assert no_scope.status_code == 403
        assert trashed == []

        # 3. Enable allow_delete, but confirm=False -> 403
        assert (
            client.post(
                "/api/permissions/mode",
                json={
                    "read_only": False,
                    "scopes": {"allow_delete": True},
                    "confirm_write_activation": True,
                },
            ).status_code
            == 200
        )
        unconfirmed = client.post(
            "/api/duplicates/remove-all",
            json={"keep_strategy": "oldest", "confirm": False},
        )
        assert unconfirmed.status_code == 403
        assert trashed == []

        # 4. Confirmed batch remove keeps 1 original and trashes ONLY the 2 copies
        res = client.post(
            "/api/duplicates/remove-all",
            json={"keep_strategy": "oldest", "confirm": True},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["removed_count"] == 2
        assert body["failures"] == []
        assert len(body["kept_paths"]) == 1
        assert Path(body["kept_paths"][0]).resolve() == f_orig.resolve()
        assert f_orig.is_file()
        assert not f_copy1.exists() and not f_copy2.exists()
        assert f_unique.is_file()

        after = client.get("/api/duplicates/exact").json()
        assert after["groups"] == []
        assert after["total_duplicate_files"] == 0
    finally:
        runtime.shutdown()
