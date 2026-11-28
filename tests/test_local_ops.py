"""Tests for LocalFilesystemOps (open_document, copy_file, safe_delete)."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.core.approval import ApprovalDecision, ApprovalDeniedError, ApprovalGate
from app.core.audit_log import AuditLogger
from app.core.path_guard import PathGuard, PathSecurityError
from app.filesystem.local_ops import LocalFilesystemOps


def test_open_document_verifies_success_and_failure_honestly(tmp_path: Path) -> None:
    root = tmp_path / "docs"
    root.mkdir()
    note = root / "study.md"
    note.write_text("# RAG", encoding="utf-8")

    opened_paths: list[str] = []
    guard = PathGuard([root])
    logger = AuditLogger(tmp_path / "filemind.db")
    gate = ApprovalGate(logger, read_only=True)

    ops_ok = LocalFilesystemOps(guard, gate, logger, opener=opened_paths.append)
    res_ok = ops_ok.open_document(note)
    assert res_ok.opened is True
    assert opened_paths == [str(note.resolve())]

    def failing_opener(_path: str) -> None:
        raise OSError("No associated PDF viewer")

    ops_fail = LocalFilesystemOps(guard, gate, logger, opener=failing_opener)
    res_fail = ops_fail.open_document(note)
    assert res_fail.opened is False
    assert "Failed to open" in res_fail.message

    entries = logger.list_recent(limit=5)
    assert entries[0].outcome == "failed"
    assert entries[1].outcome == "success"


def test_copy_and_safe_delete_require_approval_and_protect_root(tmp_path: Path) -> None:
    root = tmp_path / "docs"
    root.mkdir()
    src = root / "source.txt"
    dst = root / "copied" / "copy.txt"
    src.write_text("important notes", encoding="utf-8")

    trashed: list[str] = []
    guard = PathGuard([root])
    logger = AuditLogger(tmp_path / "filemind.db")

    # Read-only mode blocks mutations even before calling trash_fn.
    ro_gate = ApprovalGate(logger, read_only=True)
    ro_ops = LocalFilesystemOps(guard, ro_gate, logger, trash_fn=trashed.append)
    with pytest.raises(ApprovalDeniedError):
        ro_ops.copy_file(src, dst, reason="Test copy")
    with pytest.raises(ApprovalDeniedError):
        ro_ops.safe_delete(src, reason="Test delete")
    assert trashed == []

    # Approved mode executes safely and refuses deleting the approved root itself.
    rw_gate = ApprovalGate(
        logger,
        read_only=False,
        approver=lambda _a: ApprovalDecision(approved=True),
    )
    rw_ops = LocalFilesystemOps(guard, rw_gate, logger, trash_fn=trashed.append)

    copied = rw_ops.copy_file(src, dst, reason="Backup note")
    assert copied.read_text(encoding="utf-8") == "important notes"

    with pytest.raises(FileExistsError):
        rw_ops.copy_file(src, dst, reason="Should not silently overwrite")

    with pytest.raises(PathSecurityError, match="approved root directory"):
        rw_ops.safe_delete(root, reason="Never delete root")

    rw_ops.safe_delete(copied, reason="Clean up copy")
    assert trashed == [str(copied)]
