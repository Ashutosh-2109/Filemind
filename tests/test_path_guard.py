"""Tests for PathGuard canonicalization, system blocks, and junction/symlink defense."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from app.core.path_guard import PathGuard, PathSecurityError


def test_allows_valid_paths_inside_approved_root(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    notes_dir = root / "notes"
    notes_dir.mkdir(parents=True)
    doc = notes_dir / "rag.md"
    doc.write_text("hello", encoding="utf-8")

    guard = PathGuard([root])

    assert guard.validate_path(doc, must_exist=True, allow_dir=False) == doc.resolve()
    assert guard.validate_path(notes_dir, must_exist=True, allow_file=False) == notes_dir.resolve()
    # Non-existent destination inside approved root is valid when must_exist=False.
    future = notes_dir / "new_file.txt"
    assert guard.validate_path(future, must_exist=False) == future.resolve()


def test_rejects_drive_roots_and_system_ancestry(tmp_path: Path) -> None:
    drive_root = Path(tmp_path.anchor)
    with pytest.raises(PathSecurityError, match="entire drive"):
        PathGuard([drive_root])

    appdata_like = tmp_path / "AppData" / "Local"
    appdata_like.mkdir(parents=True)
    with pytest.raises(PathSecurityError, match="protected directory segment"):
        PathGuard([appdata_like])


def test_blocks_path_traversal_unc_null_and_relative_paths(tmp_path: Path) -> None:
    root = tmp_path / "approved"
    outside = tmp_path / "secret.txt"
    root.mkdir()
    outside.write_text("secret", encoding="utf-8")

    guard = PathGuard([root])

    with pytest.raises(PathSecurityError):
        guard.validate_path(root / ".." / "secret.txt")

    with pytest.raises(PathSecurityError):
        guard.validate_path("relative/path.txt")

    with pytest.raises(PathSecurityError):
        guard.validate_path(r"\\localhost\C$\Windows\win.ini")

    with pytest.raises(PathSecurityError):
        guard.validate_path(str(root / "file\x00.txt"))


def test_blocks_protected_subdirectories_inside_approved_root(tmp_path: Path) -> None:
    root = tmp_path / "approved"
    git_dir = root / ".git"
    git_dir.mkdir(parents=True)
    config_file = git_dir / "config"
    config_file.write_text("[core]", encoding="utf-8")

    guard = PathGuard([root])

    with pytest.raises(PathSecurityError, match="protected directory segment"):
        guard.validate_path(config_file)

    with pytest.raises(PathSecurityError, match="protected directory segment"):
        guard.validate_path(root / "node_modules" / "pkg", must_exist=False)


def test_blocks_windows_junction_escape_outside_approved_root(tmp_path: Path) -> None:
    root = tmp_path / "approved"
    outside = tmp_path / "outside_secret"
    root.mkdir()
    outside.mkdir()
    (outside / "private.txt").write_text("do not read", encoding="utf-8")

    junction = root / "escape_junction"
    proc = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(junction), str(outside)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        pytest.skip(f"Windows junction creation unavailable: {proc.stderr.strip()}")

    guard = PathGuard([root])

    with pytest.raises(PathSecurityError):
        guard.validate_path(junction / "private.txt", must_exist=True)

    with pytest.raises(PathSecurityError):
        guard.validate_path(junction / "new_uncreated.txt", must_exist=False)


def test_validate_open_target_blocks_executables_and_directories(tmp_path: Path) -> None:
    root = tmp_path / "approved"
    root.mkdir()
    pdf_like = root / "notes.pdf"
    exe_file = root / "tool.exe"
    ps1_file = root / "script.ps1"
    pdf_like.write_text("pdf content", encoding="utf-8")
    exe_file.write_bytes(b"MZ")
    ps1_file.write_text("Write-Host hi", encoding="utf-8")

    subdir = root / "subdir"
    subdir.mkdir()
    guard = PathGuard([root])

    assert guard.validate_open_target(pdf_like) == pdf_like.resolve()
    with pytest.raises(PathSecurityError, match="approved root directory"):
        guard.validate_open_target(root)
    with pytest.raises(PathSecurityError, match="Expected a file"):
        guard.validate_open_target(subdir)
    with pytest.raises(PathSecurityError, match="executable or script"):
        guard.validate_open_target(exe_file)
    with pytest.raises(PathSecurityError, match="executable or script"):
        guard.validate_open_target(ps1_file)
