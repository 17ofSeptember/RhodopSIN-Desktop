"""Reusable widgets and form helpers."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QHBoxLayout, QLabel, QLineEdit, QSpinBox,
                               QTableWidget, QTableWidgetItem, QWidget)

from . import theme


class FrameView(pg.GraphicsLayoutWidget):
    """Zoom/pan image view for float RGB frames; emits pixel coordinates on click."""

    clicked = Signal(int, int)

    def __init__(self, title: str = "", parent=None):
        super().__init__(parent)
        self.setBackground(theme.PANEL)
        self.vb = self.addViewBox(lockAspect=True, invertY=True, enableMenu=False)
        self.img = pg.ImageItem()
        self.vb.addItem(self.img)
        self.label = pg.TextItem(title, color=theme.MUTED, anchor=(0, 0))
        self.label.setZValue(10)
        self.vb.addItem(self.label, ignoreBounds=True)
        self.marker = pg.ScatterPlotItem(size=12, pen=pg.mkPen(theme.ACCENT, width=2), brush=None, symbol="o")
        self.vb.addItem(self.marker)
        self.overlay = pg.ImageItem()
        self.overlay.setOpacity(0.35)
        self.overlay.setZValue(5)
        self.vb.addItem(self.overlay)
        self.scene().sigMouseClicked.connect(self._click)
        self._shape = None

    def set_title(self, t: str) -> None:
        self.label.setText(t)

    def set_frame(self, rgb: np.ndarray | None, levels=(0.0, 1.0), lut=None) -> None:
        if rgb is None:
            self.img.clear()
            return
        first = self._shape != rgb.shape[:2]
        self._shape = rgb.shape[:2]
        if rgb.ndim == 2:
            self.img.setImage(rgb, levels=levels, autoLevels=False)
            if lut is not None:
                self.img.setLookupTable(lut)
        else:
            self.img.setLookupTable(None)
            self.img.setImage(np.clip(rgb, 0, 1), levels=(0, 1), autoLevels=False)
        if first:
            self.vb.autoRange(padding=0.01)

    def set_overlay(self, mask: np.ndarray | None) -> None:
        if mask is None:
            self.overlay.clear()
            return
        rgba = np.zeros(mask.shape + (4,), np.float32)
        rgba[..., 0] = 0.3
        rgba[..., 1] = 0.75
        rgba[..., 2] = 0.97
        rgba[..., 3] = mask
        self.overlay.setImage(rgba, levels=(0, 1), autoLevels=False)

    def set_marker(self, x: int | None, y: int | None) -> None:
        self.marker.setData([] if x is None else [x + 0.5], [] if y is None else [y + 0.5])

    def _click(self, ev) -> None:
        if self._shape is None:
            return
        p = self.vb.mapSceneToView(ev.scenePos())
        x, y = int(p.x()), int(p.y())
        if 0 <= x < self._shape[1] and 0 <= y < self._shape[0]:
            self.clicked.emit(x, y)


def dspin(lo: float, hi: float, val: float = 0.0, dec: int = 3, step: float = 0.1, suffix: str = "") -> QDoubleSpinBox:
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(dec)
    s.setSingleStep(step)
    s.setValue(val)
    s.setKeyboardTracking(False)
    if suffix:
        s.setSuffix(suffix)
    return s


def ispin(lo: int, hi: int, val: int = 0, suffix: str = "") -> QSpinBox:
    s = QSpinBox()
    s.setRange(lo, hi)
    s.setValue(val)
    s.setKeyboardTracking(False)
    if suffix:
        s.setSuffix(suffix)
    return s


def combo(items, current=None) -> QComboBox:
    c = QComboBox()
    for it in items:
        if isinstance(it, tuple):
            c.addItem(it[1], it[0])
        else:
            c.addItem(str(it), it)
    if current is not None:
        set_combo(c, current)
    return c


def set_combo(c: QComboBox, value) -> None:
    i = c.findData(value)
    if i < 0:
        i = c.findText(str(value))
    if i >= 0:
        c.setCurrentIndex(i)


def muted(text: str) -> QLabel:
    l = QLabel(text)
    l.setObjectName("muted")
    l.setWordWrap(True)
    return l


def heading(text: str) -> QLabel:
    l = QLabel(text)
    l.setObjectName("heading")
    return l


def hrow(*widgets, stretch=True) -> QWidget:
    w = QWidget()
    lay = QHBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    for x in widgets:
        if isinstance(x, str):
            lay.addWidget(QLabel(x))
        else:
            lay.addWidget(x)
    if stretch:
        lay.addStretch(1)
    return w


def fill_table(table: QTableWidget, headers: list[str], rows: list[list], colors: dict | None = None) -> None:
    table.clear()
    table.setColumnCount(len(headers))
    table.setRowCount(len(rows))
    table.setHorizontalHeaderLabels(headers)
    for r, row in enumerate(rows):
        for c, v in enumerate(row):
            if isinstance(v, float):
                txt = "NA" if not np.isfinite(v) else f"{v:.5g}"
            else:
                txt = "NA" if v is None else str(v)
            it = QTableWidgetItem(txt)
            it.setFlags(it.flags() & ~Qt.ItemIsEditable)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            if colors and txt in colors:
                from PySide6.QtGui import QColor
                it.setForeground(QColor(colors[txt]))
            table.setItem(r, c, it)
    table.resizeColumnsToContents()


def check(text: str, value: bool = False) -> QCheckBox:
    c = QCheckBox(text)
    c.setChecked(value)
    return c


def line(text: str = "", placeholder: str = "") -> QLineEdit:
    l = QLineEdit(text)
    if placeholder:
        l.setPlaceholderText(placeholder)
    return l


def heat_lut() -> np.ndarray:
    """Perceptual dark-to-bright colormap for difference heatmaps."""
    cmap = pg.colormap.get("inferno")
    return cmap.getLookupTable(0.0, 1.0, 256)
