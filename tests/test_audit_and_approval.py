"""Tests for AuditLogger SQLite persistence and fail-closed ApprovalGate."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.core.approval import (
    ApprovalDecision,
    ApprovalDeniedError,
    ApprovalGate,
    PendingAction,
)
from app.core.audit_log import AuditLogger


def test_read_only_blocks_mutation_and_logs_denial(tmp_path: Path) -> None:
    logger = AuditLogger(tmp_path / "filemind.db")
    gate = ApprovalGate(logger, read_only=True)
    action = PendingAction(
        operation="mcp:move_file",
        source_path=str(tmp_path / "a.txt"),
        destination_path=str(tmp_path / "b.txt"),
        reason="Organize topics",
    )

    with pytest.raises(ApprovalDeniedError, match="read-only mode"):
        gate.require_approval(action)

    entries = logger.list_recent(limit=5)
    assert len(entries) == 1
    assert entries[0].approval_status == "denied_read_only"
    assert entries[0].outcome == "blocked"


def test_missing_approver_fails_closed(tmp_path: Path) -> None:
    logger = AuditLogger(tmp_path / "filemind.db")
    gate = ApprovalGate(logger, read_only=False, approver=None)
    action = PendingAction(operation="local:safe_delete", source_path=str(tmp_path / "a.txt"))

    with pytest.raises(ApprovalDeniedError, match="no confirmation handler"):
        gate.require_approval(action)

    entries = logger.list_recent()
    assert entries[0].approval_status == "denied_no_approver"


def test_explicit_rejection_and_approval_audit_trail(tmp_path: Path) -> None:
    logger = AuditLogger(tmp_path / "filemind.db")
    decisions = iter(
        [
            ApprovalDecision(approved=False, note="Not now"),
            ApprovalDecision(approved=True, note="Confirmed in test"),
        ]
    )
    gate = ApprovalGate(logger, read_only=False, approver=lambda _a: next(decisions))
    action = PendingAction(
        operation="mcp:create_directory",
        source_path=str(tmp_path / "RAG"),
        reason="Create topic folder",
    )

    with pytest.raises(ApprovalDeniedError, match="User rejected"):
        gate.require_approval(action)

    decision = gate.require_approval(action)
    assert decision.approved is True
    gate.record_execution(action, decision, succeeded=True)

    entries = logger.list_recent(limit=10)
    assert len(entries) == 2
    assert entries[0].approval_status == "approved"
    assert entries[0].outcome == "success"
    assert entries[1].approval_status == "rejected"
    assert entries[1].outcome == "blocked"
