"""Launcher entrypoint for Filemind's native Windows PySide6 Desktop UI (Milestone 8).

Run with:
    .\\.venv\\Scripts\\python.exe -m app.ui.desktop_app
"""

from __future__ import annotations

import argparse
import sys
from typing import Sequence

from PySide6 import QtWidgets

from app.core.config import load_config
from app.ui.desktop.main_window import FilemindMainWindow
from app.ui.desktop.theme import apply_dark_theme
from app.ui.service import WorkspaceService


def build_desktop_app(
    argv: Sequence[str] | None = None,
    *,
    config_path: str | None = None,
    approved_roots_override: Sequence[str] | None = None,
    enable_tray: bool = True,
) -> tuple[QtWidgets.QApplication, FilemindMainWindow]:
    """Construct QApplication, WorkspaceService, and FilemindMainWindow without starting loop."""
    app = QtWidgets.QApplication.instance()
    if app is None or not isinstance(app, QtWidgets.QApplication):
        app = QtWidgets.QApplication(list(argv) if argv is not None else sys.argv)
    apply_dark_theme(app)

    cfg = load_config(config_path)
    service = WorkspaceService(cfg, approved_roots_override=approved_roots_override)
    window = FilemindMainWindow(service, enable_tray=enable_tray)
    return app, window


def main() -> None:
    parser = argparse.ArgumentParser(description="Filemind Native PySide6 Desktop UI")
    parser.add_argument("--config", help="Optional path to YAML config file.")
    parser.add_argument(
        "--root",
        action="append",
        dest="roots",
        help="Optional explicit folder override (repeatable).",
    )
    args = parser.parse_args()

    app, window = build_desktop_app(
        sys.argv,
        config_path=args.config,
        approved_roots_override=args.roots,
    )
    window.show()
    raise SystemExit(app.exec())


if __name__ == "__main__":
    main()
