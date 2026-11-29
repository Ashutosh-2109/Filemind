"""Shared lightweight UI helpers for Filemind's PySide6 desktop panels."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from PySide6 import QtCore, QtWidgets


def format_bytes(num_bytes: int) -> str:
    """Format byte counts concisely for human-readable UI metrics."""
    value = float(max(0, num_bytes))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024.0 or unit == "TB":
            return f"{value:.2f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024.0
    return f"{num_bytes} B"


def configure_readonly_table(
    table: QtWidgets.QTableWidget,
    headers: Sequence[str],
    *,
    stretch_last: bool = True,
) -> None:
    """Apply consistent read-only row-selection properties to a QTableWidget."""
    table.setColumnCount(len(headers))
    table.setHorizontalHeaderLabels(list(headers))
    table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
    table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
    table.setAlternatingRowColors(True)
    table.verticalHeader().setVisible(False)
    header = table.horizontalHeader()
    header.setStretchLastSection(stretch_last)
    header.setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Interactive)


def populate_table(
    table: QtWidgets.QTableWidget,
    rows: Sequence[Sequence[str]],
    *,
    row_data: Sequence[Any] | None = None,
) -> None:
    """Populate rows uniformly into an initialized QTableWidget."""
    table.setRowCount(len(rows))
    for r_idx, row in enumerate(rows):
        for c_idx, text in enumerate(row):
            item = QtWidgets.QTableWidgetItem(text)
            if c_idx == 0 and row_data is not None and r_idx < len(row_data):
                item.setData(QtCore.Qt.ItemDataRole.UserRole, row_data[r_idx])
            table.setItem(r_idx, c_idx, item)
    table.resizeColumnsToContents()
