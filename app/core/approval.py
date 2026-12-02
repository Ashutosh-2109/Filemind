"""Human-in-the-loop approval gate and granular write scopes for FileMind."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from app.core.audit_log import AuditLogger


@dataclass(frozen=True)
class WriteScopes:
    """Granular operation permissions active only when read_only is False."""

    create_dir: bool = False
    copy: bool = False
    move: bool = False
    rename: bool = False
    delete: bool = False
    combine: bool = False

    def allows_operation(self, operation: str) -> bool:
        """Map internal/MCP/local operation names to granular permission flags."""
        op = operation.casefold()
        mapping = {
            "mcp:create_directory": self.create_dir,
            "local:create_directory": self.create_dir,
            "mcp:copy_file": self.copy,
            "local:copy_file": self.copy,
            "mcp:move_file": self.move,
            "local:move_file": self.move,
            "mcp:rename_file": self.rename,
            "local:rename_file": self.rename,
            "local:safe_delete": self.delete,
            "local:combine_documents": self.combine,
            "mcp:write_file": self.combine,
        }
        return mapping.get(op, False)


@dataclass(frozen=True)
class PendingAction:
    """Describes a proposed filesystem mutation awaiting explicit confirmation."""

    operation: str
    source_path: str
    destination_path: str | None = None
    reason: str = ""
    tool_source: str = "local_ops"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ApprovalDecision:
    """User or UI approval decision for a PendingAction."""

    approved: bool
    actor: str = "user"
    note: str = ""


ApproverCallback = Callable[[PendingAction], ApprovalDecision]


class ApprovalDeniedError(PermissionError):
    """Raised when a mutating operation is blocked by read-only mode, scope, or rejection."""


class ApprovalGate:
    """Enforces read-only defaults, granular scopes, and confirmation before any mutation."""

    def __init__(
        self,
        audit_logger: AuditLogger,
        *,
        read_only: bool = True,
        approver: ApproverCallback | None = None,
        write_scopes: WriteScopes | None = None,
    ) -> None:
        self.audit_logger = audit_logger
        self.read_only = read_only
        self._approver = approver
        self.write_scopes = write_scopes

    def set_approver(self, approver: ApproverCallback | None) -> None:
        """Attach or replace the interactive confirmation callback."""
        self._approver = approver

    def set_write_scopes(self, scopes: WriteScopes | None) -> None:
        """Update active operation scopes for the current session."""
        self.write_scopes = scopes

    def require_approval(self, action: PendingAction) -> ApprovalDecision:
        """Fail closed unless read_only is False, scope allows it, AND user confirms."""
        if self.read_only:
            self.audit_logger.log_event(
                actor="policy",
                operation=action.operation,
                source_path=action.source_path,
                destination_path=action.destination_path,
                approval_status="denied_read_only",
                outcome="blocked",
                details={"reason": action.reason, "tool_source": action.tool_source},
            )
            raise ApprovalDeniedError(
                f"Blocked '{action.operation}' because Filemind is in read-only mode."
            )

        if self.write_scopes is not None and not self.write_scopes.allows_operation(action.operation):
            self.audit_logger.log_event(
                actor="policy",
                operation=action.operation,
                source_path=action.source_path,
                destination_path=action.destination_path,
                approval_status="denied_scope",
                outcome="blocked",
                details={"reason": action.reason, "tool_source": action.tool_source},
            )
            raise ApprovalDeniedError(
                f"Blocked '{action.operation}' because that permission scope is disabled in Write Mode."
            )

        if self._approver is None:
            self.audit_logger.log_event(
                actor="policy",
                operation=action.operation,
                source_path=action.source_path,
                destination_path=action.destination_path,
                approval_status="denied_no_approver",
                outcome="blocked",
                details={"reason": action.reason, "tool_source": action.tool_source},
            )
            raise ApprovalDeniedError(
                f"Blocked '{action.operation}' because no confirmation handler is registered."
            )

        decision = self._approver(action)
        if not decision.approved:
            self.audit_logger.log_event(
                actor=decision.actor,
                operation=action.operation,
                source_path=action.source_path,
                destination_path=action.destination_path,
                approval_status="rejected",
                outcome="blocked",
                details={
                    "reason": action.reason,
                    "note": decision.note,
                    "tool_source": action.tool_source,
                },
            )
            raise ApprovalDeniedError(
                f"User rejected '{action.operation}' on {action.source_path}."
            )

        return decision

    def record_execution(
        self,
        action: PendingAction,
        decision: ApprovalDecision,
        *,
        succeeded: bool,
        error: str | None = None,
    ) -> int:
        """Record the outcome of an approved mutation into the persistent audit log."""
        details: dict[str, Any] = {
            "reason": action.reason,
            "note": decision.note,
            "tool_source": action.tool_source,
        }
        if error:
            details["error"] = error

        return self.audit_logger.log_event(
            actor=decision.actor,
            operation=action.operation,
            source_path=action.source_path,
            destination_path=action.destination_path,
            approval_status="approved",
            outcome="success" if succeeded else "failed",
            details=details,
        )
