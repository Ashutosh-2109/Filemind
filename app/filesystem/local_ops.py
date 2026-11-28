"""Local filesystem operations not covered by @modelcontextprotocol/server-filesystem.

Specifically implements:
- safe_delete(): Moves files/directories to the Windows Recycle Bin (via send2trash)
  after PathGuard validation and explicit ApprovalGate confirmation.
- open_document(): Launches validated non-executable documents using the OS default
  application (os.startfile on Windows) and verifies launch outcome truthfully.
- copy_file(): Safe non-overwriting local file copy fallback with identical guards.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from send2trash import send2trash

from app.core.approval import ApprovalGate, PendingAction
from app.core.audit_log import AuditLogger
from app.core.path_guard import PathGuard


@dataclass(frozen=True)
class OpenDocumentResult:
    """Truthful outcome of attempting to launch a document in the OS."""

    opened: bool
    path: Path
    message: str
    navigated_to_page: bool = False


OpenerFunc = Callable[[str], None]
TrashFunc = Callable[[str], None]


def _default_os_open(path_str: str) -> None:
    if hasattr(os, "startfile"):
        os.startfile(path_str)  # type: ignore[attr-defined]
        return
    raise OSError("os.startfile is only available on Windows.")


class LocalFilesystemOps:
    """Safe, audited local filesystem actions aligned with PathGuard and ApprovalGate."""

    def __init__(
        self,
        path_guard: PathGuard,
        approval_gate: ApprovalGate,
        audit_logger: AuditLogger,
        *,
        opener: OpenerFunc | None = None,
        trash_fn: TrashFunc | None = None,
    ) -> None:
        self.path_guard = path_guard
        self.approval_gate = approval_gate
        self.audit_logger = audit_logger
        self._opener = opener or _default_os_open
        self._trash_fn = trash_fn or send2trash

    def open_document(
        self,
        target: str | Path,
        *,
        page: int | None = None,
        actor: str = "agent",
    ) -> OpenDocumentResult:
        """Open a validated, non-executable document via Windows default association.

        Never claims success or page-level navigation if not verified.
        """
        validated = self.path_guard.validate_open_target(target)
        try:
            self._opener(str(validated))
        except OSError as exc:
            self.audit_logger.log_event(
                actor=actor,
                operation="local:open_document",
                source_path=validated,
                approval_status="not_required_read",
                outcome="failed",
                details={"error": str(exc), "requested_page": page},
            )
            return OpenDocumentResult(
                opened=False,
                path=validated,
                message=f"Failed to open '{validated.name}': {exc}",
                navigated_to_page=False,
            )

        self.audit_logger.log_event(
            actor=actor,
            operation="local:open_document",
            source_path=validated,
            approval_status="not_required_read",
            outcome="success",
            details={"requested_page": page, "navigated_to_page": False},
        )
        if page is not None:
            msg = (
                f"Opened '{validated.name}' with the default Windows application "
                f"(direct jump to Page {page} is not verified via default shell open; "
                "use the preview snippet below)."
            )
        else:
            msg = f"Opened '{validated.name}' with the default Windows application."

        return OpenDocumentResult(
            opened=True,
            path=validated,
            message=msg,
            navigated_to_page=False,
        )

    def copy_file(
        self,
        source: str | Path,
        destination: str | Path,
        *,
        reason: str = "",
        overwrite: bool = False,
    ) -> Path:
        """Copy a regular file within approved roots after explicit user approval."""
        validated_src = self.path_guard.validate_path(
            source,
            must_exist=True,
            allow_dir=False,
            allow_file=True,
            allow_root_itself=False,
        )
        validated_dst = self.path_guard.validate_path(
            destination,
            must_exist=False,
            allow_dir=False,
            allow_file=True,
            allow_root_itself=False,
        )
        if validated_dst.exists() and not overwrite:
            raise FileExistsError(
                f"Refusing to overwrite existing destination without explicit overwrite=True: {validated_dst}"
            )

        action = PendingAction(
            operation="local:copy_file",
            source_path=str(validated_src),
            destination_path=str(validated_dst),
            reason=reason,
            tool_source="local_ops",
        )
        decision = self.approval_gate.require_approval(action)
        try:
            validated_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(validated_src, validated_dst)
            self.approval_gate.record_execution(action, decision, succeeded=True)
            return validated_dst
        except Exception as exc:
            self.approval_gate.record_execution(
                action, decision, succeeded=False, error=str(exc)
            )
            raise

    def safe_delete(self, target: str | Path, *, reason: str = "") -> Path:
        """Move an approved file or subfolder to the Windows Recycle Bin after confirmation."""
        validated = self.path_guard.validate_path(
            target,
            must_exist=True,
            allow_dir=True,
            allow_file=True,
            allow_root_itself=False,
        )
        action = PendingAction(
            operation="local:safe_delete",
            source_path=str(validated),
            reason=reason,
            tool_source="local_ops",
        )
        decision = self.approval_gate.require_approval(action)
        try:
            self._trash_fn(str(validated))
            self.approval_gate.record_execution(action, decision, succeeded=True)
            return validated
        except Exception as exc:
            self.approval_gate.record_execution(
                action, decision, succeeded=False, error=str(exc)
            )
            raise
