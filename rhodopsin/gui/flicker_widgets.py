"""Custom, visual widgets for the Flicker Designer: an envelope curve editor, a waveform picker and an
animated live preview swatch.  These let a flicker be designed by shape and feel rather than by numbers."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QImage, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QHBoxLayout, QLabel, QSizePolicy, QWidget

from ..core.flicker import WAVE_SHAPES, EnvelopeCurve
from . import theme


# --------------------------------------------------------------------------
class EnvelopeEditor(QWidget):
    """Drag the dots to shape how the flicker swells and fades over the clip.

    Click an empty spot to add a point, drag to move, right-click a point to remove it.  The first and last
    points stay pinned to the start and end of the clip (their height can still change).
    """

    changed = Signal()

    def __init__(self, envelope: EnvelopeCurve | None = None, parent=None):
        super().__init__(parent)
        self.env = envelope or EnvelopeCurve()
        self.setMinimumHeight(170)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMouseTracking(True)
        self._drag = None
        self._playhead = None        # 0..1 position shown during preview
        self._m = 14

    def set_envelope(self, env: EnvelopeCurve):
        self.env = env
        self.update()

    def set_playhead(self, pos: float | None):
        self._playhead = pos
        self.update()

    # -- coordinate mapping --------------------------------------------------
    def _rect(self) -> QRectF:
        m = self._m
        return QRectF(m, m, self.width() - 2 * m, self.height() - 2 * m)

    def _to_px(self, t, v) -> QPointF:
        r = self._rect()
        return QPointF(r.left() + t * r.width(), r.bottom() - v * r.height())

    def _to_data(self, p: QPointF):
        r = self._rect()
        t = (p.x() - r.left()) / max(r.width(), 1)
        v = (r.bottom() - p.y()) / max(r.height(), 1)
        return float(np.clip(t, 0, 1)), float(np.clip(v, 0, 1))

    def _nearest(self, p: QPointF):
        best, bd = None, 16 ** 2
        for i, (t, v) in enumerate(self.env.points):
            pp = self._to_px(t, v)
            d = (pp.x() - p.x()) ** 2 + (pp.y() - p.y()) ** 2
            if d < bd:
                best, bd = i, d
        return best

    # -- interaction ---------------------------------------------------------
    def mousePressEvent(self, e):
        i = self._nearest(e.position())
        if e.button() == Qt.RightButton:
            if i is not None and 0 < i < len(self.env.points) - 1:
                del self.env.points[i]
                self.changed.emit()
                self.update()
            return
        if i is None:
            t, v = self._to_data(e.position())
            self.env.points.append([t, v])
            self.env.points.sort(key=lambda q: q[0])
            self._drag = self.env.points.index([t, v])
        else:
            self._drag = i
        self.update()

    def mouseMoveEvent(self, e):
        if self._drag is None:
            return
        t, v = self._to_data(e.position())
        pts = sorted(range(len(self.env.points)), key=lambda k: self.env.points[k][0])
        is_first = self._drag == pts[0]
        is_last = self._drag == pts[-1]
        if is_first:
            t = 0.0
        elif is_last:
            t = 1.0
        self.env.points[self._drag] = [t, v]
        self.env.points.sort(key=lambda q: q[0])
        self._drag = self.env.points.index([t, v])
        self.changed.emit()
        self.update()

    def mouseReleaseEvent(self, e):
        self._drag = None

    # -- paint ---------------------------------------------------------------
    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = self._rect()
        p.fillRect(self.rect(), QColor(theme.PANEL2))
        p.fillRect(r, QColor("#10151b"))
        p.setPen(QPen(QColor(theme.LINE), 1))
        for f in (0.0, 0.25, 0.5, 0.75, 1.0):
            x = r.left() + f * r.width()
            y = r.bottom() - f * r.height()
            p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
            p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))
        # curve
        g = self.env.sample(160)
        path = QPainterPath()
        for k, val in enumerate(g):
            pt = self._to_px(k / (len(g) - 1), val)
            path.moveTo(pt) if k == 0 else path.lineTo(pt)
        fill = QPainterPath(path)
        fill.lineTo(r.right(), r.bottom())
        fill.lineTo(r.left(), r.bottom())
        fill.closeSubpath()
        grad = QLinearGradient(0, r.top(), 0, r.bottom())
        grad.setColorAt(0, QColor(79, 195, 247, 90))
        grad.setColorAt(1, QColor(79, 195, 247, 12))
        p.fillPath(fill, QBrush(grad))
        p.setPen(QPen(QColor(theme.ACCENT), 2))
        p.drawPath(path)
        if self._playhead is not None:
            x = r.left() + float(np.clip(self._playhead, 0, 1)) * r.width()
            p.setPen(QPen(QColor(theme.WARN), 1, Qt.DashLine))
            p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
        for t, v in self.env.points:
            pt = self._to_px(t, v)
            p.setPen(QPen(QColor(theme.BG), 2))
            p.setBrush(QColor(theme.ACCENT))
            p.drawEllipse(pt, 5, 5)
        p.setPen(QColor(theme.MUTED))
        f = QFont()
        f.setPointSize(8)
        p.setFont(f)
        p.drawText(QRectF(r.left(), r.bottom() + 1, r.width(), 12), Qt.AlignLeft, "start")
        p.drawText(QRectF(r.left(), r.bottom() + 1, r.width(), 12), Qt.AlignRight, "end of clip")
        p.end()


# --------------------------------------------------------------------------
class WaveformPicker(QWidget):
    """A row of clickable cards, each showing the shape of a flicker wave."""

    changed = Signal(str)

    def __init__(self, current="smooth", parent=None):
        super().__init__(parent)
        self.current = current
        self.setFixedHeight(66)
        self._rects = {}
        self.setMouseTracking(True)
        self._hover = None

    def set_current(self, w):
        self.current = w
        self.update()

    def _shape(self, wave, n=48):
        t = np.linspace(0, 1, n)
        ph = 2 * np.pi * 2 * t
        if wave == "smooth" or wave == "breathe":
            y = np.sin(ph) * (np.sin(np.pi * t) if wave == "breathe" else 1)
        elif wave == "soft":
            y = 2 * np.abs(2 * (t * 2 % 1) - 1) - 1
        elif wave == "pulse":
            y = np.sign(np.sin(ph))
        elif wave == "ramp":
            y = 2 * ((t * 2) % 1) - 1
        elif wave == "double":
            y = np.sin(ph) + 0.5 * np.sin(2 * ph + np.pi / 2)
            y = y / np.abs(y).max()
        else:
            y = np.sin(ph)
        return y

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        items = list(WAVE_SHAPES.items())
        n = len(items)
        gap = 6
        cw = (self.width() - gap * (n - 1)) / n
        self._rects = {}
        for i, (wid, (_, _, name)) in enumerate(items):
            x = i * (cw + gap)
            rect = QRectF(x, 0, cw, 66)
            self._rects[wid] = rect
            sel = wid == self.current
            p.setPen(QPen(QColor(theme.ACCENT if sel else theme.LINE), 2 if sel else 1))
            p.setBrush(QColor("#12384c") if sel else QColor(theme.PANEL2))
            p.drawRoundedRect(rect.adjusted(1, 1, -1, -1), 5, 5)
            y = self._shape(wid)
            path = QPainterPath()
            pad = 8
            for k, val in enumerate(y):
                px = rect.left() + pad + (rect.width() - 2 * pad) * k / (len(y) - 1)
                py = rect.top() + 24 + 13 * -val
                path.moveTo(px, py) if k == 0 else path.lineTo(px, py)
            p.setPen(QPen(QColor(theme.ACCENT if sel else theme.MUTED), 1.6))
            p.drawPath(path)
            p.setPen(QColor(theme.TEXT if sel else theme.MUTED))
            f = QFont()
            f.setPointSize(7)
            p.setFont(f)
            p.drawText(QRectF(rect.left(), rect.bottom() - 15, rect.width(), 13), Qt.AlignCenter, name)
        p.end()

    def mousePressEvent(self, e):
        for wid, rect in self._rects.items():
            if rect.contains(e.position()):
                if wid != self.current:
                    self.current = wid
                    self.changed.emit(wid)
                    self.update()
                return


# --------------------------------------------------------------------------
class PreviewSwatch(QWidget):
    """Animated preview of the current flicker on a neutral sample image.

    The effect is amplified for visibility (real export amplitudes are only a few code values); the label
    says so.  The emblem is never shown here - this is just a material sample.
    """

    frame_tick = Signal(float)       # emits the envelope position 0..1

    EXAGGERATION = 14.0

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(190)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._engine = None
        self._base = self._sample_image(220, 124)
        self._span = 4.0
        self._fps = 120.0
        self._t = 0.0
        self._cur = self._base
        self._amp_tag = ""
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(33)

    @staticmethod
    def _sample_image(w, h):
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        xn, yn = xx / w, yy / h
        r = 0.42 + 0.16 * np.cos(2 * np.pi * (xn * 0.6 + 0.1)) + 0.10 * (yn - 0.5)
        g = 0.44 + 0.12 * np.sin(2 * np.pi * (yn * 0.5)) + 0.08 * (xn - 0.5)
        b = 0.48 - 0.14 * (xn - 0.5) + 0.10 * np.cos(2 * np.pi * yn * 0.4)
        base = np.clip(np.stack([r, g, b], -1), 0.08, 0.92).astype(np.float32)
        # a couple of soft blobs for texture
        for cx, cy, rad, col in [(0.3, 0.4, 0.22, 0.14), (0.72, 0.62, 0.26, -0.1)]:
            d = np.exp(-(((xn - cx) ** 2 + (yn - cy) ** 2) / (2 * rad ** 2)))
            base += (col * d)[..., None]
        return np.clip(base, 0.05, 0.95).astype(np.float32)

    def set_preset(self, preset, cap: float):
        """Rebuild the preview engine for a preset (amplitudes exaggerated for visibility)."""
        from ..core.config import ExperimentProfile, Region
        from ..core.modulation import ModulationEngine
        try:
            h, w = self._base.shape[:2]
            self._span = max(2.0, min(6.0, 2.0 + 0.1 * preset.max_rate_hz()))
            oscs, regions = preset.to_oscillators(cap * self.EXAGGERATION, duration=self._span)
            if not oscs:
                self._engine = None
                self._cur = self._base
                self.update()
                return
            prof = ExperimentProfile(oscillators=oscs, regions=[Region()] + regions)
            self._engine = ModulationEngine(prof, h, w, fps=self._fps, duration=self._span)
            self._amp_tag = f"preview amplified ×{self.EXAGGERATION:g}"
            self._t = 0.0
        except Exception:
            self._engine = None
            self._cur = self._base

    def _tick(self):
        if self._engine is None:
            return
        self._t = (self._t + 2.2 / self._fps) % self._span   # ~2.2x real-time so slow envelopes are visible
        try:
            vals = {k: float(s.value[0]) for k, s in self._engine.signals(np.array([self._t])).items()}
            delta = self._engine.frame_delta(self._base, vals)
            self._cur = np.clip(self._base + delta, 0, 1)
        except Exception:
            self._cur = self._base
        self.frame_tick.emit(self._t / self._span)
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        a = np.ascontiguousarray((self._cur * 255).astype(np.uint8))
        img = QImage(a.data, a.shape[1], a.shape[0], a.shape[1] * 3, QImage.Format_RGB888)
        area = self.rect().adjusted(1, 1, -1, -16)
        scaled = img.scaled(area.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        x = area.left() + (area.width() - scaled.width()) // 2
        y = area.top() + (area.height() - scaled.height()) // 2
        p.fillRect(self.rect(), QColor(theme.BG))
        p.drawImage(x, y, scaled)
        p.setPen(QColor(theme.MUTED))
        f = QFont()
        f.setPointSize(8)
        p.setFont(f)
        p.drawText(self.rect().adjusted(4, 0, -4, -1), Qt.AlignBottom | Qt.AlignLeft,
                   "Live preview on a sample image")
        if self._amp_tag:
            p.setPen(QColor(theme.WARN))
            p.drawText(self.rect().adjusted(4, 0, -4, -1), Qt.AlignBottom | Qt.AlignRight, self._amp_tag)
        p.end()
