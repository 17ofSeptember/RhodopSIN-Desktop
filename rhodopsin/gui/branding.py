"""Qt branding: application icon, splash screen, header bar and About dialog.

All logo artwork has real alpha.  It is drawn only over RhodopSIN's dark surfaces, never over light ones,
because its glow pixels are dark-matted (see rhodopsin/branding.py).
"""

from __future__ import annotations

import os
import sys

from PySide6.QtCore import QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QIcon, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (QApplication, QDialog, QHBoxLayout, QLabel, QPushButton, QSplashScreen, QVBoxLayout,
                               QWidget)

from .. import APP_NAME, __version__
from ..branding import ASSETS, ICON_SIZES, asset
from . import theme

APP_USER_MODEL_ID = "RhodopSIN.ResearchSystem.1"


def set_windows_app_id() -> None:
    """Give the process its own taskbar identity so Windows shows the RhodopSIN icon, not python.exe's."""
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_USER_MODEL_ID)
        except Exception:
            pass


def app_icon() -> QIcon:
    """Multi-resolution icon: the pack's ICO on Windows (hand-tuned small sizes), PNGs elsewhere."""
    icon = QIcon()
    ico = asset("rhodopsin.ico")
    if os.name == "nt" and ico.exists():
        icon = QIcon(str(ico))
    for s in ICON_SIZES:
        p = asset(f"icon_{s}.png")
        if p.exists():
            icon.addFile(str(p), QSize(s, s))
    return icon


def pixmap(name: str, height: int, widget: QWidget | None = None) -> QPixmap:
    """Asset scaled to a logical height, rendered at the screen's device-pixel ratio (crisp on HiDPI)."""
    dpr = widget.devicePixelRatioF() if widget is not None else (QApplication.instance().devicePixelRatio()
                                                                 if QApplication.instance() else 1.0)
    pm = QPixmap(str(asset(name)))
    if pm.isNull():
        return pm
    pm = pm.scaledToHeight(int(round(height * dpr)), Qt.SmoothTransformation)
    pm.setDevicePixelRatio(dpr)
    return pm


# --------------------------------------------------------------------------- splash
def make_splash() -> QSplashScreen:
    """Rounded dark card with the full transparent logo composited onto it (alpha blended by QPainter)."""
    app = QApplication.instance()
    dpr = app.devicePixelRatio() if app else 1.0
    w, h = 460, 470
    canvas = QPixmap(int(w * dpr), int(h * dpr))
    canvas.setDevicePixelRatio(dpr)
    canvas.fill(Qt.transparent)
    p = QPainter(canvas)
    p.setRenderHint(QPainter.Antialiasing)
    p.setRenderHint(QPainter.SmoothPixmapTransform)
    card = QPainterPath()
    card.addRoundedRect(QRectF(0.5, 0.5, w - 1, h - 1), 18, 18)
    g = QLinearGradient(0, 0, 0, h)
    g.setColorAt(0.0, QColor("#141a21"))
    g.setColorAt(1.0, QColor(theme.BG))
    p.fillPath(card, g)
    p.setPen(QPen(QColor(theme.LINE), 1))
    p.drawPath(card)
    logo = QPixmap(str(asset("logo_512.png")))
    if not logo.isNull():
        target = QRectF((w - 360) / 2, 18, 360, 360)
        p.drawPixmap(target, logo, QRectF(logo.rect()))
    p.setPen(QColor(theme.MUTED))
    f = QFont()
    f.setPointSizeF(9.5)
    p.setFont(f)
    p.drawText(QRectF(0, 384, w, 22), Qt.AlignHCenter, "Spectral Video Modulation and Frequency Analysis")
    p.drawText(QRectF(0, 404, w, 22), Qt.AlignHCenter, f"Research System · version {__version__}")
    p.end()
    splash = QSplashScreen(canvas, Qt.WindowStaysOnTopHint)
    splash.setAttribute(Qt.WA_TranslucentBackground)       # rounded corners stay transparent
    return splash


def splash_message(splash: QSplashScreen, text: str) -> None:
    splash.showMessage(text, Qt.AlignHCenter | Qt.AlignBottom, QColor(theme.ACCENT))
    QApplication.processEvents()


# --------------------------------------------------------------------------- header bar
class BrandHeader(QWidget):
    """Slim application header: emblem + wordmark over a dark gradient that the logo glow blends into."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("brandHeader")
        self.setFixedHeight(54)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 4, 14, 4)
        lay.setSpacing(8)
        self.emblem = QLabel()
        self.emblem.setPixmap(pixmap("icon_128.png", 44, self))
        self.wordmark = QLabel()
        self.wordmark.setPixmap(pixmap("wordmark.png", 26, self))
        sub = QLabel("Spectral Video Modulation and Frequency Analysis")
        sub.setObjectName("muted")
        sub.setStyleSheet(f"color: {theme.MUTED}; padding-left: 10px; padding-top: 6px;")
        ver = QLabel(f"v{__version__}")
        ver.setStyleSheet(f"color: {theme.MUTED}; font-family: Consolas, monospace;")
        for x in (self.emblem, self.wordmark, sub):
            x.setAttribute(Qt.WA_TranslucentBackground)
        lay.addWidget(self.emblem)
        lay.addWidget(self.wordmark)
        lay.addWidget(sub, 0, Qt.AlignVCenter)
        lay.addStretch(1)
        lay.addWidget(ver)

    def paintEvent(self, e):
        p = QPainter(self)
        g = QLinearGradient(0, 0, self.width(), 0)
        g.setColorAt(0.0, QColor("#0b0f14"))
        g.setColorAt(0.45, QColor(theme.BG))
        g.setColorAt(1.0, QColor(theme.BG))
        p.fillRect(self.rect(), g)
        p.setPen(QColor(theme.LINE))
        p.drawLine(0, self.height() - 1, self.width(), self.height() - 1)
        p.end()


# --------------------------------------------------------------------------- about
class AboutDialog(QDialog):
    def __init__(self, ffmpeg_line: str = "", parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"About {APP_NAME}")
        self.setStyleSheet(f"QDialog {{ background: {theme.BG}; }}")
        v = QVBoxLayout(self)
        v.setContentsMargins(28, 22, 28, 18)
        logo = QLabel()
        logo.setPixmap(pixmap("logo_512.png", 240, self))
        logo.setAlignment(Qt.AlignHCenter)
        v.addWidget(logo)
        txt = QLabel(f"<div style='text-align:center'><b>{APP_NAME} {__version__}</b><br>"
                     "Spectral video modulation and frequency analysis research system<br><br>"
                     f"<span style='color:{theme.MUTED}'>Personal experimental research instrument. Frequency preset "
                     "names are organisational labels and not evidence of any effect.<br><br>"
                     f"{ffmpeg_line}<br>Python {sys.version.split()[0]}</span></div>")
        txt.setWordWrap(True)
        txt.setMinimumWidth(420)
        v.addWidget(txt)
        b = QPushButton("Close")
        b.clicked.connect(self.accept)
        v.addWidget(b, 0, Qt.AlignHCenter)
