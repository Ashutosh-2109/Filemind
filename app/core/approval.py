"""Human-in-the-loop approval gate for sensitive filesystem operations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from app.core.audit_log import AuditLogger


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
    """Raised when a mutating operation is blocked by read-only mode or user rejection."""


class ApprovalGate:
    """Enforces read-only defaults and explicit confirmation before any mutation."""

    def __init__(
        self,
        audit_logger: AuditLogger,
        *,
        read_only: bool = True,
        approver: ApproverCallback | None = None,
    ) -> None:
        self.audit_logger = audit_logger
        self.read_only = read_only
        self._approver = approver

    def set_approver(self, approver: ApproverCallback | None) -> None:
        """Attach or replace the interactive confirmation callback."""
        self._approver = approver

    def require_approval(self, action: PendingAction) -> ApprovalDecision:
        """Fail closed unless read_only is False AND the approver explicitly approves."""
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
