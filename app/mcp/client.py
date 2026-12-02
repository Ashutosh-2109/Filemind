"""STDIO MCP client for @modelcontextprotocol/server-filesystem with strict policy gating."""

from __future__ import annotations

import shutil
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from app.core.approval import ApprovalGate, PendingAction
from app.core.config import MCPConfig
from app.core.path_guard import PathGuard


class MCPToolPolicyError(PermissionError):
    """Raised when an MCP tool call violates read-only, allowlist, or approval rules."""


class MCPExecutionError(RuntimeError):
    """Raised when the MCP server reports an execution or protocol error."""


# Explicit allowlists derived from inspecting @modelcontextprotocol/server-filesystem@2.4.1.
READ_ONLY_MCP_TOOLS: frozenset[str] = frozenset(
    {
        "read_file",
        "read_text_file",
        "read_media_file",
        "read_multiple_files",
        "list_directory",
        "list_directory_with_sizes",
        "directory_tree",
        "search_files",
        "get_file_info",
        "list_allowed_directories",
    }
)

MUTATING_MCP_TOOLS: frozenset[str] = frozenset(
    {
        "write_file",
        "append_file",
        "edit_file",
        "create_directory",
        "move_file",
        "copy_file",
    }
)


@dataclass(frozen=True)
class MCPToolInfo:
    """Metadata describing a tool discovered via MCP tools/list."""

    name: str
    title: str | None
    description: str
    read_only_hint: bool
    destructive_hint: bool
    input_schema: dict[str, Any]


def _extract_tool_text(call_result: Any) -> str:
    """Extract plain text content blocks from an MCP CallToolResult."""
    parts: list[str] = []
    for item in getattr(call_result, "content", []) or []:
        text = getattr(item, "text", None)
        if text is not None:
            parts.append(str(text))
    return "\n".join(parts)


class FilesystemMCPClient:
    """Wraps @modelcontextprotocol/server-filesystem over STDIO with PathGuard + ApprovalGate."""

    def __init__(
        self,
        path_guard: PathGuard,
        approval_gate: ApprovalGate,
        mcp_config: MCPConfig | None = None,
        *,
        project_root: Path | None = None,
    ) -> None:
        self.path_guard = path_guard
        self.approval_gate = approval_gate
        self.mcp_config = mcp_config or MCPConfig()
        self.project_root = (project_root or Path(__file__).resolve().parents[2]).resolve()
        self._discovered_tools: dict[str, MCPToolInfo] = {}

    @property
    def discovered_tools(self) -> dict[str, MCPToolInfo]:
        """Return tools observed during the most recent MCP session handshake."""
        return dict(self._discovered_tools)

    def build_server_parameters(self) -> StdioServerParameters:
        """Build STDIO server launch arguments confined to PathGuard's approved roots."""
        if not self.path_guard.approved_roots:
            raise MCPToolPolicyError(
                "Cannot launch Filesystem MCP server without at least one approved root."
            )

        local_entrypoint = (
            self.project_root
            / "node_modules"
            / "@modelcontextprotocol"
            / "server-filesystem"
            / "dist"
            / "index.js"
        )

        if self.mcp_config.prefer_local_node_install and local_entrypoint.exists():
            node_bin = shutil.which("node") or "node"
            command = node_bin
            base_args = [str(local_entrypoint)]
        else:
            command = shutil.which(self.mcp_config.command) or self.mcp_config.command
            base_args = list(self.mcp_config.args)

        flags = ["--confine-roots"]
        if self.approval_gate.read_only:
            # Server v2.4.1 withholds all non-read-only tools when --read-only is passed.
            flags.append("--read-only")

        roots = [str(root) for root in self.path_guard.approved_roots]
        return StdioServerParameters(
            command=command,
            args=[*base_args, *flags, *roots],
        )

    @asynccontextmanager
    async def session(self) -> AsyncIterator["MCPConnectedSession"]:
        """Start the MCP server over STDIO, initialize, and inspect available tools."""
        server_params = self.build_server_parameters()
        try:
            async with stdio_client(server_params) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as client_session:
                    await client_session.initialize()
                    listed = await client_session.list_tools()

                    discovered: dict[str, MCPToolInfo] = {}
                    for tool in listed.tools:
                        annotations = getattr(tool, "annotations", None)
                        read_only_hint = bool(
                            getattr(annotations, "read_only_hint", None)
                            if getattr(annotations, "read_only_hint", None) is not None
                            else getattr(annotations, "readOnlyHint", False)
                        )
                        destructive_hint = bool(
                            getattr(annotations, "destructive_hint", None)
                            if getattr(annotations, "destructive_hint", None) is not None
                            else getattr(annotations, "destructiveHint", False)
                        )
                        schema = getattr(tool, "input_schema", None)
                        if schema is None:
                            schema = getattr(tool, "inputSchema", {})
                        discovered[tool.name] = MCPToolInfo(
                            name=tool.name,
                            title=getattr(tool, "title", None),
                            description=getattr(tool, "description", "") or "",
                            read_only_hint=read_only_hint,
                            destructive_hint=destructive_hint,
                            input_schema=dict(schema or {}),
                        )
                    self._discovered_tools = discovered
                    yield MCPConnectedSession(self, client_session, discovered)
        except BaseExceptionGroup as eg:
            leaf: BaseException = eg
            while isinstance(leaf, BaseExceptionGroup) and len(leaf.exceptions) == 1:
                leaf = leaf.exceptions[0]
            raise leaf from None


class MCPConnectedSession:
    """Active policy-enforced wrapper around an initialized MCP ClientSession."""

    def __init__(
        self,
        parent: FilesystemMCPClient,
        session: ClientSession,
        tools: dict[str, MCPToolInfo],
    ) -> None:
        self._parent = parent
        self._session = session
        self.tools = tools

    def _validate_tool_arguments(
        self, tool_name: str, arguments: dict[str, Any]
    ) -> dict[str, Any]:
        """Validate all path arguments deterministically via PathGuard before STDIO IPC."""
        guard = self._parent.path_guard
        cleaned = dict(arguments)

        if tool_name == "list_allowed_directories":
            return cleaned

        if tool_name in {"list_directory", "list_directory_with_sizes", "directory_tree", "search_files"}:
            cleaned["path"] = str(
                guard.validate_path(cleaned["path"], must_exist=True, allow_dir=True, allow_file=False)
            )
            return cleaned

        if tool_name == "get_file_info":
            cleaned["path"] = str(guard.validate_path(cleaned["path"], must_exist=True))
            return cleaned

        if tool_name in {"read_file", "read_text_file", "read_media_file"}:
            cleaned["path"] = str(
                guard.validate_path(cleaned["path"], must_exist=True, allow_dir=False, allow_file=True)
            )
            return cleaned

        if tool_name == "read_multiple_files":
            cleaned["paths"] = [
                str(guard.validate_path(p, must_exist=True, allow_dir=False, allow_file=True))
                for p in cleaned.get("paths", [])
            ]
            return cleaned

        if tool_name in {"write_file", "append_file", "edit_file"}:
            cleaned["path"] = str(
                guard.validate_path(
                    cleaned["path"],
                    must_exist=(tool_name == "edit_file"),
                    allow_dir=False,
                    allow_file=True,
                    allow_root_itself=False,
                )
            )
            return cleaned

        if tool_name == "create_directory":
            cleaned["path"] = str(
                guard.validate_path(
                    cleaned["path"],
                    must_exist=False,
                    allow_dir=True,
                    allow_file=False,
                    allow_root_itself=False,
                )
            )
            return cleaned

        if tool_name in {"move_file", "copy_file"}:
            cleaned["source"] = str(
                guard.validate_path(
                    cleaned["source"],
                    must_exist=True,
                    allow_dir=(tool_name == "move_file"),
                    allow_file=True,
                    allow_root_itself=False,
                )
            )
            cleaned["destination"] = str(
                guard.validate_path(
                    cleaned["destination"],
                    must_exist=False,
                    allow_dir=True,
                    allow_file=True,
                    allow_root_itself=False,
                )
            )
            return cleaned

        raise MCPToolPolicyError(f"Unsupported or unrecognized MCP tool: {tool_name}")

    async def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        *,
        reason: str = "",
        audit_operation: str | None = None,
    ) -> str:
        """Invoke an MCP tool only after allowlist, PathGuard, and ApprovalGate checks."""
        args = dict(arguments or {})

        is_known_read_only = tool_name in READ_ONLY_MCP_TOOLS
        is_known_mutating = tool_name in MUTATING_MCP_TOOLS
        if not (is_known_read_only or is_known_mutating):
            raise MCPToolPolicyError(f"Tool {tool_name!r} is not on Filemind's allowlist.")

        tool_info = self.tools.get(tool_name)
        if tool_info is None:
            raise MCPToolPolicyError(
                f"Tool {tool_name!r} is not exposed by this MCP server session (read-only mode may be active)."
            )

        # Fail closed unless both our allowlist AND the server's annotation confirm read-only.
        is_read_only = is_known_read_only and tool_info.read_only_hint
        validated_args = self._validate_tool_arguments(tool_name, args)

        if not is_read_only:
            src = str(validated_args.get("source") or validated_args.get("path") or "")
            dst = validated_args.get("destination")
            action = PendingAction(
                operation=audit_operation or f"mcp:{tool_name}",
                source_path=src,
                destination_path=str(dst) if dst is not None else None,
                reason=reason,
                tool_source="mcp",
            )
            decision = self._parent.approval_gate.require_approval(action)
            try:
                result = await self._session.call_tool(tool_name, validated_args)
                text = _extract_tool_text(result)
                is_error = bool(
                    getattr(result, "is_error", None)
                    if getattr(result, "is_error", None) is not None
                    else getattr(result, "isError", False)
                )
                if is_error:
                    self._parent.approval_gate.record_execution(
                        action, decision, succeeded=False, error=text
                    )
                    raise MCPExecutionError(f"MCP tool '{tool_name}' failed: {text}")
                self._parent.approval_gate.record_execution(action, decision, succeeded=True)
                return text
            except MCPExecutionError:
                raise
            except Exception as exc:
                self._parent.approval_gate.record_execution(
                    action, decision, succeeded=False, error=str(exc)
                )
                raise

        result = await self._session.call_tool(tool_name, validated_args)
        text = _extract_tool_text(result)
        is_error = bool(
            getattr(result, "is_error", None)
            if getattr(result, "is_error", None) is not None
            else getattr(result, "isError", False)
        )
        if is_error:
            raise MCPExecutionError(f"MCP tool '{tool_name}' failed: {text}")
        return text

    async def list_allowed_directories(self) -> str:
        return await self.call_tool("list_allowed_directories")

    async def list_directory(self, path: str | Path) -> str:
        return await self.call_tool("list_directory", {"path": str(path)})

    async def list_directory_with_sizes(
        self, path: str | Path, *, sort_by: str = "name"
    ) -> str:
        return await self.call_tool(
            "list_directory_with_sizes", {"path": str(path), "sortBy": sort_by}
        )

    async def directory_tree(
        self,
        path: str | Path,
        *,
        depth: int | None = None,
        exclude_patterns: list[str] | None = None,
    ) -> str:
        payload: dict[str, Any] = {"path": str(path)}
        if depth is not None:
            payload["depth"] = depth
        if exclude_patterns is not None:
            payload["excludePatterns"] = exclude_patterns
        return await self.call_tool("directory_tree", payload)

    async def search_files(
        self,
        path: str | Path,
        pattern: str,
        *,
        exclude_patterns: list[str] | None = None,
    ) -> str:
        payload: dict[str, Any] = {"path": str(path), "pattern": pattern}
        if exclude_patterns is not None:
            payload["excludePatterns"] = exclude_patterns
        return await self.call_tool("search_files", payload)

    async def get_file_info(self, path: str | Path) -> str:
        return await self.call_tool("get_file_info", {"path": str(path)})

    async def read_text_file(
        self,
        path: str | Path,
        *,
        head: int | None = None,
        tail: int | None = None,
    ) -> str:
        payload: dict[str, Any] = {"path": str(path)}
        if head is not None:
            payload["head"] = head
        if tail is not None:
            payload["tail"] = tail
        return await self.call_tool("read_text_file", payload)

    async def create_directory(self, path: str | Path, *, reason: str = "") -> str:
        return await self.call_tool("create_directory", {"path": str(path)}, reason=reason)

    async def move_file(
        self,
        source: str | Path,
        destination: str | Path,
        *,
        reason: str = "",
        audit_operation: str | None = None,
    ) -> str:
        return await self.call_tool(
            "move_file",
            {"source": str(source), "destination": str(destination)},
            reason=reason,
            audit_operation=audit_operation,
        )

    async def copy_file(
        self, source: str | Path, destination: str | Path, *, reason: str = ""
    ) -> str:
        return await self.call_tool(
            "copy_file",
            {"source": str(source), "destination": str(destination)},
            reason=reason,
        )
