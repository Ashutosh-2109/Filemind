"""Tests for document previews, Ollama loopback security, and HTTP JSON payload."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pymupdf
import pytest

from app.agent.llm_client import LLMUnavailableError, OllamaClient
from app.core.config import LLMConfig, load_config
from app.core.path_guard import PathGuard, PathSecurityError
from app.filesystem.preview import parse_page_number, read_document_preview


def test_read_document_preview_extracts_exact_pdf_page_and_guards_paths(tmp_path: Path) -> None:
    root = tmp_path / "docs"
    root.mkdir()
    pdf_path = root / "guide.pdf"

    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((72, 72), "Page one covers B-trees.")
    p2 = doc.new_page()
    p2.insert_text((72, 72), "Page two discusses vector databases and HNSW.")
    doc.save(pdf_path)
    doc.close()

    guard = PathGuard([root])
    assert parse_page_number("Page 2") == 2
    assert parse_page_number("Slide 1") is None

    prev = read_document_preview(guard, pdf_path, section_label="Page 2")
    assert prev.section_label == "Page 2"
    assert "vector databases" in prev.content

    outside = tmp_path / "secret.txt"
    outside.write_text("nope", encoding="utf-8")
    with pytest.raises(PathSecurityError):
        read_document_preview(guard, outside)


def test_ollama_client_enforces_loopback_and_parses_local_chat_api() -> None:
    cfg = load_config()
    assert cfg.llm.model == "qwen2.5:7b"
    assert cfg.llm.num_ctx == 4096

    with pytest.raises(ValueError, match="non-local LLM endpoint"):
        OllamaClient(LLMConfig(base_url="https://api.example.com"))

    captured: dict[str, object] = {}

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/api/tags":
                body = json.dumps({"models": [{"name": "qwen2.5:7b"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            captured["request"] = json.loads(self.rfile.read(length).decode("utf-8"))
            body = json.dumps(
                {"message": {"role": "assistant", "content": "Grounded answer [guide.pdf | Page 2]."}}
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        client = OllamaClient(
            LLMConfig(base_url=f"http://127.0.0.1:{port}", model="qwen2.5:7b", num_ctx=4096)
        )
        assert client.is_available() is True
        reply = client.generate_chat([{"role": "user", "content": "Hello"}])
        assert "Grounded answer" in reply
        req_payload = captured["request"]
        assert isinstance(req_payload, dict)
        assert req_payload["model"] == "qwen2.5:7b"
        assert req_payload["stream"] is False
        assert req_payload["options"]["num_ctx"] == 4096
    finally:
        server.shutdown()
        server.server_close()

    dead_client = OllamaClient(LLMConfig(base_url="http://127.0.0.1:1", timeout_seconds=0.5))
    assert dead_client.is_available() is False
    with pytest.raises(LLMUnavailableError):
        dead_client.generate_chat([{"role": "user", "content": "Ping"}])
