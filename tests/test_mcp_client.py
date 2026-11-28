"""Live STDIO integration tests against @modelcontextprotocol/server-filesystem@2.4.1."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from app.core.approval import ApprovalDecision, ApprovalDeniedError, ApprovalGate
from app.core.audit_log import AuditLogger
from app.core.config import MCPConfig
from app.core.path_guard import PathGuard, PathSecurityError
from app.mcp.client import FilesystemMCPClient, MCPToolPolicyError

SAMPLE_CORPUS = (
    Path(__file__).resolve().parent / "fixtures" / "sample_corpus"
).resolve()


@pytest.mark.asyncio
async def test_mcp_read_only_handshake_and_inspection(tmp_path: Path) -> None:
    guard = PathGuard([SAMPLE_CORPUS])
    logger = AuditLogger(tmp_path / "filemind.db")
    gate = ApprovalGate(logger, read_only=True)
    client = FilesystemMCPClient(guard, gate, MCPConfig())

    async with client.session() as session:
        tool_names = set(session.tools.keys())
        assert "list_directory" in tool_names
        assert "read_text_file" in tool_names
        assert "get_file_info" in tool_names
        assert "search_files" in tool_names
        assert "list_allowed_directories" in tool_names
        # --read-only must withhold mutating tools from the server's exposed list.
        assert not (tool_names & {"write_file", "edit_file", "create_directory", "move_file", "copy_file"})

        allowed_text = await session.list_allowed_directories()
        assert str(SAMPLE_CORPUS).lower() in allowed_text.lower()

        listing = await session.list_directory(SAMPLE_CORPUS)
        assert "[DIR] notes" in listing
        assert "[DIR] dbms" in listing

        rag_content = await session.read_text_file(SAMPLE_CORPUS / "notes" / "rag_architecture.md")
        assert "Retrieval-Augmented Generation" in rag_content

        matches = await session.search_files(SAMPLE_CORPUS, "**/*.md")
        assert "rag_architecture.md" in matches

        # Outside paths are blocked deterministically before any STDIO IPC call.
        with pytest.raises(PathSecurityError):
            await session.read_text_file(SAMPLE_CORPUS / ".." / ".." / "test_mcp_client.py")

        # Mutating calls remain blocked in read-only mode.
        with pytest.raises(MCPToolPolicyError):
            await session.create_directory(SAMPLE_CORPUS / "unauthorized_dir")


@pytest.mark.asyncio
async def test_mcp_mutating_tools_require_explicit_approval(tmp_path: Path) -> None:
    sandbox = tmp_path / "sandbox"
    shutil.copytree(SAMPLE_CORPUS, sandbox)

    guard = PathGuard([sandbox])
    logger = AuditLogger(tmp_path / "filemind.db")

    allow_flag = {"approved": False}
    gate = ApprovalGate(
        logger,
        read_only=False,
        approver=lambda _action: ApprovalDecision(approved=allow_flag["approved"]),
    )
    client = FilesystemMCPClient(guard, gate, MCPConfig())

    async with client.session() as session:
        assert {"create_directory", "move_file", "copy_file"} <= set(session.tools.keys())

        target_dir = sandbox / "organized_ml"
        with pytest.raises(ApprovalDeniedError):
            await session.create_directory(target_dir, reason="Organize ML notes")
        assert not target_dir.exists()

        allow_flag["approved"] = True
        await session.create_directory(target_dir, reason="Organize ML notes")
        assert target_dir.is_dir()

        src_file = sandbox / "ml" / "gradient_descent.txt"
        copied_file = target_dir / "gradient_descent_copy.txt"
        await session.copy_file(src_file, copied_file, reason="Copy ML doc for test")
        assert copied_file.is_file()

        moved_file = target_dir / "gradient_descent_renamed.txt"
        await session.move_file(copied_file, moved_file, reason="Rename ML doc copy")
        assert moved_file.is_file()
        assert not copied_file.exists()

    recent = logger.list_recent(limit=10)
    assert [entry.operation for entry in recent[:4]] == [
        "mcp:move_file",
        "mcp:copy_file",
        "mcp:create_directory",
        "mcp:create_directory",
    ]
    assert recent[0].outcome == "success"
    assert recent[3].approval_status == "rejected"
