"""Local Ollama HTTP client using Python standard library (zero extra network deps)."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Protocol, Sequence
from urllib.parse import urlparse

from app.core.config import LLMConfig


class LLMUnavailableError(RuntimeError):
    """Raised when the local Ollama daemon or configured model cannot be reached."""


class LLMClient(Protocol):
    """Protocol for local LLM chat generation (implemented by OllamaClient & test doubles)."""

    def is_available(self) -> bool: ...

    def generate_chat(
        self,
        messages: Sequence[dict[str, str]],
        *,
        json_mode: bool = False,
        temperature: float | None = None,
    ) -> str: ...


def _ensure_loopback_url(base_url: str) -> str:
    """Guard against accidental external/cloud LLM endpoints (local-first invariant)."""
    parsed = urlparse(base_url)
    host = (parsed.hostname or "").casefold()
    if host not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError(
            f"Refusing non-local LLM endpoint {base_url!r}; Filemind requires local inference."
        )
    return base_url.rstrip("/")


class OllamaClient:
    """Talks strictly to a local Ollama server over HTTP JSON (/api/tags, /api/chat)."""

    def __init__(self, config: LLMConfig | None = None) -> None:
        self.config = config or LLMConfig()
        self.base_url = _ensure_loopback_url(self.config.base_url)

    def list_models(self) -> list[str]:
        """Return locally installed Ollama model names, or empty list if unreachable."""
        req = urllib.request.Request(f"{self.base_url}/api/tags", method="GET")
        try:
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (OSError, urllib.error.URLError, json.JSONDecodeError):
            return []
        models = data.get("models") or []
        return [str(m.get("name", "")) for m in models if m.get("name")]

    def is_available(self) -> bool:
        """Return True if local Ollama is reachable and the configured model is pulled."""
        installed = self.list_models()
        if not installed:
            return False
        target = self.config.model.casefold()
        for name in installed:
            norm = name.casefold()
            if norm == target or norm.startswith(f"{target}:"):
                return True
        return False

    def generate_chat(
        self,
        messages: Sequence[dict[str, str]],
        *,
        json_mode: bool = False,
        temperature: float | None = None,
    ) -> str:
        """Send a chat completion request to local Ollama (/api/chat, stream=false)."""
        payload: dict[str, object] = {
            "model": self.config.model,
            "messages": list(messages),
            "stream": False,
            "keep_alive": self.config.keep_alive,
            "options": {
                "temperature": self.config.temperature if temperature is None else temperature,
                "num_ctx": self.config.num_ctx,
            },
        }
        if json_mode:
            payload["format"] = "json"

        raw_body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=raw_body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.config.timeout_seconds) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (OSError, urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise LLMUnavailableError(
                f"Local Ollama request failed ({self.base_url}, model={self.config.model}): {exc}"
            ) from exc

        message = data.get("message") or {}
        content = message.get("content")
        if not isinstance(content, str):
            raise LLMUnavailableError(f"Unexpected Ollama response shape: {data!r}")
        return content.strip()
