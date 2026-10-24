"""Video workspace: import, preview, comparison, timeline and audio controls."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (QFileDialog, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QMessageBox, QPushButton,
                               QSlider, QSplitter, QTableWidget, QVBoxLayout, QWidget)

from ..core import colorspace as cs
from ..core.config import AUDIO_MODES
from ..core.media import RandomAccessReader
from ..core.modulation import ModulationEngine
from ..core.preservation import PreservationEngine
from ..core.safety import SAFETY_NOTICE, assess_configuration
from ..core.spatial import build_masks
from . import theme
from .widgets import FrameView, combo, dspin, fill_table, heat_lut, muted, set_combo

log = logging.getLogger(__name__)
VIDEO_EXT = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".mpg", ".mpeg", ".ts", ".wmv"}


class VideoWorkspace(QWidget):
    def __init__(self, state, parent=None):
        super().__init__(parent)
        self.state = state
        self.setAcceptDrops(True)
        self._engine = None
        self._engine_key = None
        self._ack_key = None
        self._export_reader: RandomAccessReader | None = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)

        root = QVBoxLayout(self)
        # --- top bar -----------------------------------------------------
        top = QHBoxLayout()
        self.btn_import = QPushButton("Import video…")
        self.btn_import.setObjectName("primary")
        self.btn_import.clicked.connect(self.import_dialog)
        self.lbl_file = muted("No source loaded — use Import or drag a video file here.")
        self.mode = combo([("side", "Side by side"), ("diff", "Difference (amplified)"), ("split", "Split wipe"),
                           ("toggle", "A/B toggle")])
        self.mode.currentIndexChanged.connect(self.refresh)
        self.diff_gain = dspin(1, 500, 50, 0, 10, " ×")
        self.diff_gain.valueChanged.connect(self.refresh)
        self.mod_source = combo([("live", "Modified: live preview"), ("export", "Modified: exported file")])
        self.mod_source.currentIndexChanged.connect(self._mod_source_changed)
        self.chk_overlay = QPushButton("Show regions")
        self.chk_overlay.setCheckable(True)
        self.chk_overlay.toggled.connect(self.refresh)
        top.addWidget(self.btn_import)
        top.addWidget(self.lbl_file, 1)
        for w in (QLabel("Compare"), self.mode, self.diff_gain, self.mod_source, self.chk_overlay):
            top.addWidget(w)
        root.addLayout(top)

        # --- previews --------------------------------------------------------
        split = QSplitter(Qt.Horizontal)
        self.view_a = FrameView("ORIGINAL")
        self.view_b = FrameView("MODIFIED")
        self.view_a.vb.setXLink(self.view_b.vb)
        self.view_a.vb.setYLink(self.view_b.vb)
        split.addWidget(self.view_a)
        split.addWidget(self.view_b)
        self.split_pos = QSlider(Qt.Horizontal)
        self.split_pos.setRange(0, 100)
        self.split_pos.setValue(50)
        self.split_pos.valueChanged.connect(self.refresh)
        self.toggle_b = False

        # --- transport ---------------------------------------------------------
        tr = QHBoxLayout()
        self.btn_prev = QPushButton("◀ Frame")
        self.btn_next = QPushButton("Frame ▶")
        self.btn_play = QPushButton("▶ Play")
        self.btn_stop = QPushButton("■ STOP  [Esc]")
        self.btn_stop.setObjectName("danger")
        self.btn_ab = QPushButton("A/B")
        self.btn_prev.clicked.connect(lambda: self.step(-1))
        self.btn_next.clicked.connect(lambda: self.step(1))
        self.btn_play.clicked.connect(self.play)
        self.btn_stop.clicked.connect(self.stop)
        self.btn_ab.clicked.connect(self._toggle_ab)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.valueChanged.connect(self._slider)
        self.lbl_time = QLabel("--")
        self.lbl_time.setObjectName("value")
        for w in (self.btn_prev, self.btn_play, self.btn_stop, self.btn_next, self.btn_ab):
            tr.addWidget(w)
        tr.addWidget(self.slider, 1)
        tr.addWidget(self.lbl_time)
        QShortcut(QKeySequence(Qt.Key_Escape), self, activated=self.stop)
        QShortcut(QKeySequence(Qt.Key_Space), self, activated=self._space)
        QShortcut(QKeySequence(Qt.Key_Left), self, activated=lambda: self.step(-1))
        QShortcut(QKeySequence(Qt.Key_Right), self, activated=lambda: self.step(1))

        # --- range + metadata + audio -------------------------------------------------
        rng = QGroupBox("Timeline range")
        rl = QGridLayout(rng)
        self.btn_in = QPushButton("Set IN at cursor")
        self.btn_out = QPushButton("Set OUT at cursor")
        self.btn_clear = QPushButton("Full length")
        self.btn_in.clicked.connect(self._set_in)
        self.btn_out.clicked.connect(self._set_out)
        self.btn_clear.clicked.connect(self._clear_range)
        self.lbl_range = QLabel("--")
        self.lbl_range.setObjectName("value")
        rl.addWidget(self.btn_in, 0, 0)
        rl.addWidget(self.btn_out, 0, 1)
        rl.addWidget(self.btn_clear, 0, 2)
        rl.addWidget(self.lbl_range, 1, 0, 1, 3)
        rl.addWidget(muted("Modulation timestamps start at 0 at the IN point (output timeline)."), 2, 0, 1, 3)

        aud = QGroupBox("Audio")
        al = QGridLayout(aud)
        self.audio_mode = combo(AUDIO_MODES)
        self.audio_mode.currentIndexChanged.connect(self._audio_changed)
        self.audio_br = combo(["96k", "128k", "192k", "256k", "320k"])
        self.audio_br.currentIndexChanged.connect(self._audio_changed)
        self.lbl_audio = muted("--")
        al.addWidget(QLabel("Preservation"), 0, 0)
        al.addWidget(self.audio_mode, 0, 1)
        al.addWidget(QLabel("AAC bitrate"), 1, 0)
        al.addWidget(self.audio_br, 1, 1)
        al.addWidget(self.lbl_audio, 2, 0, 1, 2)
        al.addWidget(muted("auto = stream copy when untrimmed and container-compatible, else AAC re-encode. "
                           "Audio is cut to the same range as the video."), 3, 0, 1, 2)

        meta = QGroupBox("Source metadata")
        ml = QVBoxLayout(meta)
        self.meta = QTableWidget()
        self.meta.verticalHeader().setVisible(False)
        ml.addWidget(self.meta)

        side = QWidget()
        sl = QVBoxLayout(side)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.addWidget(rng)
        sl.addWidget(aud)
        sl.addWidget(meta, 1)
        sl.addWidget(muted(SAFETY_NOTICE))
        side.setMaximumWidth(400)

        main = QSplitter(Qt.Horizontal)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.addWidget(split, 1)
        ll.addWidget(self.split_pos)
        ll.addLayout(tr)
        self.lbl_preview_note = muted("Live preview applies the configured modulation at the output timestamp "
                                      "with stateless preservation limits; the exported file is authoritative.")
        ll.addWidget(self.lbl_preview_note)
        main.addWidget(left)
        main.addWidget(side)
        main.setStretchFactor(0, 4)
        root.addWidget(main, 1)

        state.source_changed.connect(self._on_source)
        state.profile_changed.connect(self._on_profile)
        state.config_edited.connect(self._invalidate)
        state.experiment_loaded.connect(self._on_experiment)
        self._on_profile()

    # ------------------------------------------------------------------ io
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        for u in e.mimeData().urls():
            p = u.toLocalFile()
            if Path(p).suffix.lower() in VIDEO_EXT:
                self.load(p)
                return

    def import_dialog(self):
        p, _ = QFileDialog.getOpenFileName(self, "Import video", "",
                                           "Video files (*.mp4 *.mov *.mkv *.avi *.webm *.m4v *.mpg *.ts);;All files (*)")
        if p:
            self.load(p)

    def load(self, path: str):
        try:
            self.state.load_source(path)
        except Exception as exc:
            QMessageBox.critical(self, "Import failed", str(exc))

    # ------------------------------------------------------------------ state
    def _on_source(self):
        info = self.state.source_info
        if info is None:
            return
        self.lbl_file.setText(f"{info.path}")
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(0, info.frame_count - 1))
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        d = info.to_dict()
        keys = ["width", "height", "fps", "fps_float", "avg_fps", "duration", "frame_count", "codec", "pix_fmt",
                "bit_depth", "color_space", "color_range", "color_transfer", "color_primaries", "is_vfr",
                "timestamp_jitter", "container", "bitrate", "has_audio", "audio_codec", "audio_sample_rate",
                "audio_channels"]
        fill_table(self.meta, ["Property", "Value"], [[k, d.get(k)] for k in keys])
        self.lbl_audio.setText(f"Source audio: {info.audio_codec} {info.audio_sample_rate} Hz, {info.audio_channels} ch"
                               if info.has_audio else "Source has no audio stream.")
        self._invalidate()
        self._update_range()
        self.refresh()

    def _on_profile(self):
        p = self.state.profile
        set_combo(self.audio_mode, p.encoding.audio)
        set_combo(self.audio_br, p.encoding.audio_bitrate)
        self._update_range()
        self._invalidate()

    def _on_experiment(self, ex):
        if self._export_reader is not None:
            self._export_reader.close()
            self._export_reader = None
        try:
            self._export_reader = RandomAccessReader(str(ex["output_video"]), max_width=640)
        except Exception as exc:
            log.warning("Cannot open export for preview: %s", exc)
        self.refresh()

    def _mod_source_changed(self):
        if self.mod_source.currentData() == "export" and self._export_reader is None:
            QMessageBox.information(self, "No export", "Run or open an experiment first.")
            set_combo(self.mod_source, "live")
        self.refresh()

    def _audio_changed(self):
        self.state.profile.encoding.audio = self.audio_mode.currentData()
        self.state.profile.encoding.audio_bitrate = self.audio_br.currentData()
        self.state.edited()

    def _invalidate(self):
        self._engine = None
        self._engine_key = None
        if self.isVisible():
            self.refresh()

    # ------------------------------------------------------------------ range
    def _cursor_time(self) -> float:
        r = self.state.reader
        if r is None:
            return 0.0
        return float(r.ts[min(self.slider.value(), len(r.ts) - 1)])

    def _set_in(self):
        self.state.profile.timeline.start = round(self._cursor_time(), 6)
        self._update_range()
        self.state.edited()

    def _set_out(self):
        t = self._cursor_time()
        if t <= (self.state.profile.timeline.start or 0):
            QMessageBox.warning(self, "Range", "OUT must be after IN.")
            return
        self.state.profile.timeline.end = round(t, 6)
        self._update_range()
        self.state.edited()

    def _clear_range(self):
        self.state.profile.timeline.start = 0.0
        self.state.profile.timeline.end = None
        self._update_range()
        self.state.edited()

    def _update_range(self):
        tl = self.state.profile.timeline
        info = self.state.source_info
        end = tl.end if tl.end is not None else (info.duration if info else None)
        self.lbl_range.setText(f"IN {tl.start:.3f} s   OUT {end:.3f} s   ({end - tl.start:.3f} s)" if end else f"IN {tl.start:.3f} s")

    # ------------------------------------------------------------------ preview
    def _engine_for(self, h, w):
        prof = self.state.profile
        key = (h, w, prof.to_json())
        if self._engine is None or self._engine_key != key:
            info = self.state.source_info
            tl = prof.timeline
            dur = (tl.end if tl.end is not None else info.duration) - tl.start
            fps = float(info.fps)
            self._engine = (ModulationEngine(prof, h, w, fps, dur, build_masks(prof, h, w)),
                            PreservationEngine(prof.preservation, prof.safety, fps))
            self._engine_key = key
        return self._engine

    def _modified(self, src: np.ndarray, t_src: float) -> np.ndarray:
        prof = self.state.profile
        tl = prof.timeline
        t = t_src - tl.start
        end = tl.end if tl.end is not None else self.state.source_info.duration
        if t < 0 or t_src > end:
            return src
        eng, _ = self._engine_for(*src.shape[:2])
        if not eng.oscillators:
            return src
        vals = {k: float(s.value[0]) for k, s in eng.signals(np.array([t])).items()}
        delta = eng.frame_delta(src, vals)
        pe = PreservationEngine(prof.preservation, prof.safety, eng.fps)   # stateless per frame
        d, _ = pe.apply(src, delta, 0)
        out = np.clip(src + d, 0, 1)
        return np.rint(out * 255) / 255

    def refresh(self):
        r = self.state.reader
        if r is None:
            return
        i = self.slider.value()
        try:
            a = r.frame(i)
        except Exception as exc:
            log.warning("Preview decode failed: %s", exc)
            return
        t = float(r.ts[min(i, len(r.ts) - 1)])
        if self.mod_source.currentData() == "export" and self._export_reader is not None and self.state.experiment:
            b = self._export_frame(t, a.shape)
            label_b = "EXPORTED"
        else:
            b = self._modified(a, t)
            label_b = "MODIFIED (live)"
        mode = self.mode.currentData()
        self.split_pos.setVisible(mode == "split")
        self.diff_gain.setVisible(mode == "diff")
        if mode == "diff":
            d = np.abs(b - a).mean(axis=2) * self.diff_gain.value()
            self.view_b.set_frame(np.clip(d, 0, 1), lut=heat_lut())
            label_b = f"|B - A| × {self.diff_gain.value():g}"
        elif mode == "split":
            k = int(a.shape[1] * self.split_pos.value() / 100)
            m = a.copy()
            m[:, k:] = b[:, k:]
            m[:, max(0, k - 1):k + 1] = [0.3, 0.75, 0.97]
            self.view_b.set_frame(m)
            label_b = "SPLIT  A | B"
        elif mode == "toggle":
            self.view_b.set_frame(b if self.toggle_b else a)
            label_b = "B (modified)" if self.toggle_b else "A (original)"
        else:
            self.view_b.set_frame(b)
        self.view_a.set_frame(a)
        self.view_b.set_title(label_b)
        if self.chk_overlay.isChecked():
            masks = build_masks(self.state.profile, a.shape[0], a.shape[1])
            used = {o.region for o in self.state.profile.enabled_oscillators()} or {"full"}
            m = np.zeros(a.shape[:2], np.float32)
            for k in used:
                if k in masks:
                    m = np.maximum(m, masks[k])
            self.view_b.set_overlay(m)
        else:
            self.view_b.set_overlay(None)
        info = self.state.source_info
        self.lbl_time.setText(f"{t:8.3f} s  frame {i}/{info.frame_count - 1}  Y'={cs.luma(a).mean():.3f}")

    def _export_frame(self, t_src: float, shape) -> np.ndarray:
        ex = self.state.experiment
        sig = ex["signals"]
        st = sig["source_times"]
        k = int(np.clip(np.searchsorted(st, t_src + 1e-6) - 1, 0, len(st) - 1))
        f = self._export_reader.frame(k)
        if f.shape[:2] != shape[:2]:
            # different output resolution: nearest-neighbour resize for display only
            yi = (np.arange(shape[0]) * f.shape[0] / shape[0]).astype(int)
            xi = (np.arange(shape[1]) * f.shape[1] / shape[1]).astype(int)
            f = f[yi][:, xi]
        return f

    # ------------------------------------------------------------------ transport
    def _slider(self, _):
        self.refresh()

    def step(self, d: int):
        self.stop()
        self.slider.setValue(self.slider.value() + d)

    def _toggle_ab(self):
        self.toggle_b = not self.toggle_b
        set_combo(self.mode, "toggle")
        self.refresh()

    def _space(self):
        if self.timer.isActive():
            self.stop()
        else:
            self.play()

    def play(self):
        if self.state.reader is None:
            return
        if not self._confirm_playback():
            return
        fps = float(self.state.source_info.fps)
        self.timer.start(max(1, int(1000 / fps)))
        self.btn_play.setText("❙❙ Playing")

    def stop(self):
        if self.timer.isActive():
            self.timer.stop()
        self.btn_play.setText("▶ Play")

    def _tick(self):
        v = self.slider.value() + 1
        if v > self.slider.maximum():
            self.stop()
            return
        self.slider.setValue(v)

    def _confirm_playback(self) -> bool:
        """Warn before playing a modulated preview; acknowledgement is tied to the exact configuration."""
        prof = self.state.profile
        if not prof.enabled_oscillators() or prof.baseline_only:
            return True
        key = prof.to_json()
        if self._ack_key == key:
            return True
        info = self.state.source_info
        sa = assess_configuration(prof, float(info.fps), info.duration)
        issues = "\n".join(f"• [{i.severity}] {i.text}" for i in sa.issues) or "• No configuration issues detected."
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Warning)
        box.setWindowTitle("Playback safety check")
        box.setText("You are about to play modulated video on this display.")
        box.setInformativeText(f"{SAFETY_NOTICE}\n\n{issues}\n\nPress Esc or STOP at any time to halt playback.")
        if sa.hazardous:
            box.setStandardButtons(QMessageBox.Cancel)
            box.setInformativeText(box.informativeText() + "\n\nPlayback is disabled for configurations classified as hazardous.")
        else:
            box.setStandardButtons(QMessageBox.Ok | QMessageBox.Cancel)
            box.button(QMessageBox.Ok).setText("I understand — play")
        box.setDefaultButton(QMessageBox.Cancel)
        if box.exec() == QMessageBox.Ok:
            self._ack_key = key
            return True
        return False
