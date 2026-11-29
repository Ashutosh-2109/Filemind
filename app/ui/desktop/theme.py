"""Dark-slate palette, QSS stylesheet, and icon helper for Filemind PySide6 UI."""

from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets

_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #0f141c;
    color: #e6edf3;
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 10pt;
}
QFrame#SidebarFrame {
    background-color: #151b24;
    border-right: 1px solid #263041;
}
QFrame#CardFrame {
    background-color: #161d27;
    border: 1px solid #263041;
    border-radius: 8px;
}
QFrame#ConfirmBanner {
    background-color: #2a2112;
    border: 1px solid #d29922;
    border-radius: 8px;
}
QLabel#BrandTitle {
    font-size: 16pt;
    font-weight: 700;
    color: #79c0ff;
}
QLabel#MutedLabel {
    color: #8b949e;
    font-size: 9pt;
}
QLabel#SectionTitle {
    font-size: 11.5pt;
    font-weight: 600;
    color: #f0f6fc;
}
QLabel#BadgeSafe {
    background-color: #123320;
    color: #3fb950;
    border: 1px solid #2ea043;
    border-radius: 6px;
    padding: 4px 8px;
    font-weight: 600;
}
QLabel#BadgeWrite {
    background-color: #342610;
    color: #e3b341;
    border: 1px solid #d29922;
    border-radius: 6px;
    padding: 4px 8px;
    font-weight: 600;
}
QLabel#BadgeMuted {
    background-color: #1f2633;
    color: #9fb1c8;
    border: 1px solid #303a4b;
    border-radius: 6px;
    padding: 4px 8px;
}
QPushButton {
    background-color: #212a38;
    color: #e6edf3;
    border: 1px solid #324056;
    border-radius: 6px;
    padding: 6px 12px;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #2a3547;
    border-color: #4f6484;
}
QPushButton:disabled {
    background-color: #181f29;
    color: #5c6775;
    border-color: #232c3a;
}
QPushButton#PrimaryButton {
    background-color: #1f6feb;
    border-color: #388bfd;
    color: #ffffff;
    font-weight: 600;
}
QPushButton#PrimaryButton:hover {
    background-color: #388bfd;
}
QPushButton#DangerButton {
    background-color: #8e2424;
    border-color: #f85149;
    color: #ffffff;
    font-weight: 600;
}
QLineEdit, QTextEdit, QPlainTextEdit, QComboBox, QSpinBox, QListWidget, QTableWidget, QTreeWidget {
    background-color: #0b1017;
    color: #e6edf3;
    border: 1px solid #2b3648;
    border-radius: 6px;
    padding: 5px;
    selection-background-color: #1f6feb;
}
QHeaderView::section {
    background-color: #18202c;
    color: #b7c3d3;
    border: none;
    border-bottom: 1px solid #2b3648;
    border-right: 1px solid #222b3a;
    padding: 6px;
    font-weight: 600;
}
QTabWidget::pane {
    border: 1px solid #263041;
    border-radius: 8px;
    background-color: #121822;
    top: -1px;
}
QTabBar::tab {
    background-color: #161d27;
    color: #9fb1c8;
    border: 1px solid #263041;
    border-bottom: none;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    padding: 8px 14px;
    margin-right: 4px;
}
QTabBar::tab:selected {
    background-color: #1f6feb;
    color: #ffffff;
    font-weight: 600;
}
QProgressBar {
    border: 1px solid #2b3648;
    border-radius: 5px;
    text-align: center;
    background-color: #0b1017;
    min-height: 16px;
}
QProgressBar::chunk {
    background-color: #2ea043;
    border-radius: 4px;
}
QSplitter::handle {
    background-color: #263041;
}
"""


def build_app_icon() -> QtGui.QIcon:
    """Create a crisp deterministic badge icon without external image assets."""
    pixmap = QtGui.QPixmap(64, 64)
    pixmap.fill(QtCore.Qt.GlobalColor.transparent)
    painter = QtGui.QPainter(pixmap)
    painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
    painter.setBrush(QtGui.QColor("#1f6feb"))
    painter.setPen(QtGui.QPen(QtGui.QColor("#79c0ff"), 2))
    painter.drawRoundedRect(4, 4, 56, 56, 14, 14)

    font = QtGui.QFont("Segoe UI", 26, QtGui.QFont.Weight.Bold)
    painter.setFont(font)
    painter.setPen(QtGui.QColor("#ffffff"))
    painter.drawText(pixmap.rect(), QtCore.Qt.AlignmentFlag.AlignCenter, "FM")
    painter.end()
    return QtGui.QIcon(pixmap)


def apply_dark_theme(app: QtWidgets.QApplication) -> None:
    """Apply Filemind dark styling cleanly to the active QApplication."""
    app.setStyle("Fusion")
    app.setStyleSheet(_STYLESHEET)
    app.setWindowIcon(build_app_icon())
