"""Conversational session state tracking search results, active document, and pending approvals."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from app.core.approval import PendingAction

if TYPE_CHECKING:
    from app.topic_organization.organizer import OrganizationPlan


@dataclass(frozen=True)
class ResultReference:
    """Single item remembered in conversation state (#1, #2, ...) for follow-up commands."""

    rank: int
    file_id: int
    path: str
    filename: str
    ext: str
    page_or_section: str | None
    snippet: str
    score: float
    size_bytes: int
    mtime_ns: int
    matched_sections: tuple[str, ...] = ()


@dataclass
class ConversationState:
    """Holds short-term memory across multi-turn Filemind interactions."""

    max_history_turns: int = 12
    messages: list[dict[str, str]] = field(default_factory=list)
    last_results: list[ResultReference] = field(default_factory=list)
    active_file: ResultReference | None = None
    pending_action: PendingAction | None = None
    pending_action_kind: Literal["mcp_move", "mcp_create_dir", "mcp_copy", "local_delete", "local_copy"] | None = None
    pending_organization_plan: OrganizationPlan | None = None

    def add_turn(self, role: Literal["user", "assistant"], content: str) -> None:
        self.messages.append({"role": role, "content": content})
        max_msgs = self.max_history_turns * 2
        if len(self.messages) > max_msgs:
            self.messages = self.messages[-max_msgs:]

    def resolve_index(self, one_based_index: int) -> ResultReference | None:
        """Look up a 1-based result index (#1 -> index 0) safely."""
        if one_based_index < 1 or one_based_index > len(self.last_results):
            return None
        return self.last_results[one_based_index - 1]
