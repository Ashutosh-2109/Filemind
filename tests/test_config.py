"""Tests for YAML configuration loading and safe defaults."""

from __future__ import annotations

from pathlib import Path

from app.core.config import load_config


def test_loads_settings_example_with_safe_defaults() -> None:
    example_cfg = Path(__file__).resolve().parents[1] / "config" / "settings.example.yaml"
    cfg = load_config(example_cfg)
    assert cfg.project_name == "Filemind"
    assert cfg.approved_roots == ()
    assert cfg.security.read_only is True
    assert cfg.security.allow_drive_roots is False
    assert cfg.retrieval.embedding_model == "BAAI/bge-small-en-v1.5"
    assert cfg.retrieval.embedding_dim == 384
    assert cfg.resolve_storage_path(Path("data/filemind.db")).is_absolute()
