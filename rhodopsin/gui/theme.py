"""Dark, minimal scientific-instrument theme."""

from __future__ import annotations

import pyqtgraph as pg
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

BG = "#0f1216"
PANEL = "#161b22"
PANEL2 = "#1c232c"
LINE = "#2a313b"
TEXT = "#d6dde6"
MUTED = "#8b96a5"
ACCENT = "#4fc3f7"
OK = "#66bb6a"
WARN = "#ffb74d"
BAD = "#ef5350"

SERIES = {
    "intended": "#90a4ae",
    "limited": "#ba68c8",
    "applied": "#ffb74d",
    "recovered": "#4fc3f7",
    "residual": "#e57373",
    "background": "#81c784",
    "red": "#ef5350",
    "green": "#66bb6a",
    "blue": "#42a5f5",
    "luma": "#e0e0e0",
    "measured": "#fff176",
}
PALETTE = ["#4fc3f7", "#ffb74d", "#81c784", "#e57373", "#ba68c8", "#fff176", "#90a4ae", "#f06292"]

STATUS_COLORS = {
    "VERIFIED": OK, "DEGRADED": WARN, "ALIASED": WARN, "NOT DETECTED": BAD, "FAILED": BAD,
    "INCONCLUSIVE": MUTED, "NOT EXPECTED": MUTED,
}

QSS = f"""
* {{ font-family: "Segoe UI", "Inter", "DejaVu Sans", sans-serif; font-size: 9.5pt; }}
QMainWindow, QWidget {{ background: {BG}; color: {TEXT}; }}
QTabWidget::pane {{ border: 1px solid {LINE}; top: -1px; }}
QTabBar::tab {{ background: {BG}; color: {MUTED}; padding: 7px 18px; border: 1px solid transparent;
               text-transform: uppercase; letter-spacing: 1px; font-weight: 600; }}
QTabBar::tab:selected {{ color: {ACCENT}; border-bottom: 2px solid {ACCENT}; }}
QTabBar::tab:hover {{ color: {TEXT}; }}
QGroupBox {{ border: 1px solid {LINE}; border-radius: 3px; margin-top: 14px; padding: 8px 6px 6px 6px;
            background: {PANEL}; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 8px; padding: 0 4px; color: {ACCENT};
                   text-transform: uppercase; letter-spacing: 1px; font-size: 8.5pt; font-weight: 600; }}
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QTextEdit, QListWidget, QTableWidget, QTreeWidget {{
    background: {PANEL2}; border: 1px solid {LINE}; border-radius: 2px; padding: 2px 4px; color: {TEXT};
    selection-background-color: #24425a; }}
QHeaderView::section {{ background: {PANEL2}; color: {MUTED}; border: 0; border-right: 1px solid {LINE};
                       border-bottom: 1px solid {LINE}; padding: 3px 5px; font-weight: 600; }}
QTableWidget {{ gridline-color: {LINE}; }}
QPushButton {{ background: {PANEL2}; border: 1px solid {LINE}; padding: 5px 12px; border-radius: 2px; color: {TEXT}; }}
QPushButton:hover {{ border-color: {ACCENT}; }}
QPushButton:pressed {{ background: #24425a; }}
QPushButton:disabled {{ color: #4b5563; }}
QPushButton#primary {{ background: #12384c; border-color: {ACCENT}; color: #e1f5fe; font-weight: 600; }}
QPushButton#danger {{ background: #4a1416; border-color: {BAD}; color: #ffcdd2; font-weight: 700; }}
QProgressBar {{ border: 1px solid {LINE}; background: {PANEL2}; text-align: center; height: 16px; color: {TEXT}; }}
QProgressBar::chunk {{ background: #1f6f93; }}
QSlider::groove:horizontal {{ height: 4px; background: {LINE}; }}
QSlider::handle:horizontal {{ background: {ACCENT}; width: 10px; margin: -6px 0; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: #1f6f93; }}
QLabel, QCheckBox, QRadioButton {{ background: transparent; }}
QCheckBox::indicator, QRadioButton::indicator {{ width: 12px; height: 12px; border: 1px solid #5b6675;
    background: {PANEL2}; border-radius: 2px; }}
QCheckBox::indicator:hover {{ border-color: {ACCENT}; }}
QRadioButton::indicator {{ border-radius: 7px; }}
QRadioButton::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; }}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; }}
QCheckBox::indicator:disabled {{ background: {BG}; border-color: {LINE}; }}
QPushButton#danger:disabled, QPushButton#primary:disabled {{ background: {PANEL2}; border-color: {LINE}; color: #4b5563; }}
QScrollArea {{ border: 0; }}
QSplitter::handle {{ background: {LINE}; }}
QStatusBar {{ background: {PANEL}; color: {MUTED}; border-top: 1px solid {LINE}; }}
QMenuBar {{ background: {PANEL}; }} QMenuBar::item:selected {{ background: {PANEL2}; }}
QMenu {{ background: {PANEL}; border: 1px solid {LINE}; }} QMenu::item:selected {{ background: #24425a; }}
QToolTip {{ background: {PANEL2}; color: {TEXT}; border: 1px solid {LINE}; }}
QLabel#muted {{ color: {MUTED}; }}
QLabel#heading {{ color: {ACCENT}; font-weight: 600; letter-spacing: 1px; text-transform: uppercase; }}
QLabel#value {{ font-family: Consolas, "DejaVu Sans Mono", monospace; }}
"""


def apply_theme(app: QApplication) -> None:
    app.setStyle("Fusion")
    pal = QPalette()
    for role, col in [
        (QPalette.Window, BG), (QPalette.WindowText, TEXT), (QPalette.Base, PANEL2), (QPalette.AlternateBase, PANEL),
        (QPalette.Text, TEXT), (QPalette.Button, PANEL2), (QPalette.ButtonText, TEXT), (QPalette.Highlight, "#24425a"),
        (QPalette.HighlightedText, "#ffffff"), (QPalette.ToolTipBase, PANEL2), (QPalette.ToolTipText, TEXT),
        (QPalette.PlaceholderText, MUTED),
    ]:
        pal.setColor(role, QColor(col))
    app.setPalette(pal)
    app.setStyleSheet(QSS)
    pg.setConfigOptions(antialias=True, background=PANEL, foreground=MUTED, imageAxisOrder="row-major")


def style_plot(pw: pg.PlotWidget, title: str = "", left: str = "", bottom: str = "") -> pg.PlotWidget:
    pw.showGrid(x=True, y=True, alpha=0.15)
    if title:
        pw.setTitle(f"<span style='color:{TEXT};font-size:9pt'>{title}</span>")
    if left:
        pw.setLabel("left", left)
    if bottom:
        pw.setLabel("bottom", bottom)
    pw.addLegend(offset=(8, 8), labelTextColor=TEXT, brush=pg.mkBrush(15, 18, 22, 200))
    return pw
