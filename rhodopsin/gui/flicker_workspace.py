"""Flicker Designer workspace: design flicker types visually, save them as reusable presets, and apply
them to the loaded video.  A design is converted to the ordinary oscillator set, so it is still processed,
preservation-limited, flash-checked and verified by the rest of RhodopSIN - this is only a creative authoring
front end, it does not bypass any safety or analysis."""

from __future__ import annotations

import copy
import logging

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QFileDialog, QFormLayout, QFrame, QGroupBox,
                               QHBoxLayout, QInputDialog, QLabel, QLineEdit, QListWidget, QListWidgetItem,
                               QMessageBox, QPlainTextEdit, QPushButton, QSlider, QSplitter, QVBoxLayout, QWidget)

from ..core.flicker import (COLOUR_MOODS, PLACEMENTS, WAVE_SHAPES, FlickerLayer, FlickerLibrary, FlickerPreset,
                            depth_word, hz_to_rate, rate_word, suggest_depth)
from . import theme
from .flicker_widgets import EnvelopeEditor, PreviewSwatch, WaveformPicker
from .widgets import combo, heading, muted, set_combo

log = logging.getLogger(__name__)
LEVEL_COLOUR = {"Gentle": theme.OK, "Moderate": theme.ACCENT, "Strong": theme.WARN, "Hazard": theme.BAD}


class FlickerWorkspace(QWidget):
    def __init__(self, state, parent=None):
        super().__init__(parent)
        self.state = state
        self.lib = FlickerLibrary()
        self.preset = FlickerPreset(name="New flicker")
        self.layer_index = 0
        self._loading = False
        self._rebuild = QTimer(self)
        self._rebuild.setSingleShot(True)
        self._rebuild.timeout.connect(self._refresh_preview_and_safety)

        root = QHBoxLayout(self)
        split = QSplitter(Qt.Horizontal)
        root.addWidget(split)
        split.addWidget(self._build_library())
        split.addWidget(self._build_designer())
        split.addWidget(self._build_right())
        split.setStretchFactor(0, 2)
        split.setStretchFactor(1, 5)
        split.setStretchFactor(2, 3)
        split.setSizes([280, 640, 380])

        self.load_preset(self.preset)
        self.refresh_library()

    # ================================================================== library
    def _build_library(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        v.addWidget(heading("Flicker library"))
        self.lib_list = QListWidget()
        self.lib_list.setSelectionMode(QAbstractItemView.SingleSelection)
        self.lib_list.itemDoubleClicked.connect(lambda _: self._open_selected())
        v.addWidget(self.lib_list, 1)
        row1 = QHBoxLayout()
        for text, fn in (("Open", self._open_selected), ("Duplicate", self._duplicate_selected),
                         ("Delete", self._delete_selected)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            row1.addWidget(b)
        v.addLayout(row1)
        row2 = QHBoxLayout()
        b = QPushButton("New flicker")
        b.setObjectName("primary")
        b.clicked.connect(self._new_preset)
        row2.addWidget(b)
        b = QPushButton("Import…")
        b.clicked.connect(self._import)
        row2.addWidget(b)
        v.addLayout(row2)
        v.addWidget(muted("Bundled starter flickers are read-only; your own are saved in "
                          "~/.rhodopsin/flickers and can be edited."))
        return w

    def refresh_library(self):
        self.lib_list.clear()
        for r in self.lib.list():
            it = QListWidgetItem(f"{r['name']}   · {'starter' if r['source']=='bundled' else 'mine'}")
            it.setData(Qt.UserRole, r)
            it.setForeground(QColor(theme.MUTED if r["source"] == "bundled" else theme.TEXT))
            tip = r.get("description", "")
            if r.get("tags"):
                tip += "\nTags: " + ", ".join(r["tags"])
            it.setToolTip(tip)
            self.lib_list.addItem(it)

    def _selected_row(self):
        it = self.lib_list.currentItem()
        return it.data(Qt.UserRole) if it else None

    def _open_selected(self):
        r = self._selected_row()
        if not r:
            return
        try:
            self.load_preset(self.lib.load(r["path"]))
        except Exception as exc:
            QMessageBox.warning(self, "Open flicker", str(exc))

    def _duplicate_selected(self):
        r = self._selected_row()
        src = self.lib.load(r["path"]) if r else self.preset
        dup = src.duplicate()
        self.lib.save(dup)
        self.refresh_library()
        self.load_preset(dup)

    def _delete_selected(self):
        r = self._selected_row()
        if not r or not r.get("editable"):
            QMessageBox.information(self, "Delete", "Starter flickers cannot be deleted.")
            return
        if QMessageBox.question(self, "Delete", f"Delete '{r['name']}'?") == QMessageBox.Yes:
            self.lib.delete(r["path"])
            self.refresh_library()

    def _import(self):
        p, _ = QFileDialog.getOpenFileName(self, "Import flicker", "", "Flicker preset (*.flk)")
        if p:
            try:
                pr = FlickerPreset.load(p)
                pr.id = ""
                pr = FlickerPreset.from_dict(pr.to_dict())
                self.lib.save(pr)
                self.refresh_library()
                self.load_preset(pr)
            except Exception as exc:
                QMessageBox.warning(self, "Import", str(exc))

    def _new_preset(self):
        self.load_preset(FlickerPreset(name="New flicker"))

    # ================================================================== designer
    def _build_designer(self) -> QWidget:
        outer = QWidget()
        v = QVBoxLayout(outer)
        v.setContentsMargins(4, 0, 4, 0)
        # name / description
        head = QHBoxLayout()
        self.name = QLineEdit()
        self.name.textChanged.connect(self._name_changed)
        head.addWidget(QLabel("Name"))
        head.addWidget(self.name, 1)
        v.addLayout(head)

        # layers
        lrow = QHBoxLayout()
        lrow.addWidget(heading("Layers"))
        self.layer_combo = QComboBox()
        self.layer_combo.currentIndexChanged.connect(self._select_layer)
        lrow.addWidget(self.layer_combo, 1)
        for text, fn in (("+", self._add_layer), ("Dup", self._dup_layer), ("−", self._remove_layer)):
            b = QPushButton(text)
            b.setFixedWidth(34 if text in ("+", "−") else 46)
            b.clicked.connect(fn)
            lrow.addWidget(b)
        v.addLayout(lrow)

        # waveform cards
        v.addWidget(muted("Wave shape"))
        self.wave = WaveformPicker()
        self.wave.changed.connect(self._wave_changed)
        v.addWidget(self.wave)

        # feel sliders
        feel = QGroupBox("Feel")
        fg = QFormLayout(feel)
        self.rate = self._slider()
        self.lbl_rate = muted("")
        self.depth = self._slider()
        self.lbl_depth = muted("")
        self.soft = self._slider()
        fg.addRow(self._slabel("Rate", "Slow", "Fast"), self._wrap(self.rate, self.lbl_rate))
        fg.addRow(self._slabel("Depth", "Subtle", "Strong"), self._wrap(self.depth, self.lbl_depth))
        fg.addRow(self._slabel("Softness", "Crisp", "Soft"), self.soft)
        v.addWidget(feel)

        # colour + placement
        cp = QHBoxLayout()
        self.colour = combo([(k, v) for k, v in COLOUR_MOODS.items()])
        self.placement = combo([(k, v) for k, v in PLACEMENTS.items()])
        self.colour.currentIndexChanged.connect(self._param_changed)
        self.placement.currentIndexChanged.connect(self._param_changed)
        cf = QFormLayout()
        cf.addRow("Colour mood", self.colour)
        cp.addLayout(cf)
        pf = QFormLayout()
        pf.addRow("Placement", self.placement)
        cp.addLayout(pf)
        v.addLayout(cp)

        # envelope
        er = QHBoxLayout()
        er.addWidget(heading("Shape over time"))
        er.addStretch(1)
        self.interp = combo([("smooth", "Smooth"), ("linear", "Linear"), ("hold", "Steps")])
        self.interp.currentIndexChanged.connect(self._interp_changed)
        er.addWidget(QLabel("Curve"))
        er.addWidget(self.interp)
        v.addLayout(er)
        self.env_editor = EnvelopeEditor()
        self.env_editor.changed.connect(self._env_changed)
        v.addWidget(self.env_editor, 1)
        v.addWidget(muted("Click to add a point, drag to shape, right-click a point to remove it. "
                          "This is how strongly the flicker pulses from the start to the end of the clip."))
        for s in (self.rate, self.depth, self.soft):
            s.valueChanged.connect(self._param_changed)
        return outer

    def _slider(self) -> QSlider:
        s = QSlider(Qt.Horizontal)
        s.setRange(0, 100)
        return s

    def _slabel(self, title, lo, hi) -> QWidget:
        w = QWidget()
        h = QVBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)
        h.addWidget(QLabel(title))
        sub = QLabel(f"{lo} – {hi}")
        sub.setObjectName("muted")
        h.addWidget(sub)
        return w

    def _wrap(self, slider, label) -> QWidget:
        w = QWidget()
        h = QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(slider, 1)
        label.setMinimumWidth(120)
        h.addWidget(label)
        return w

    # ================================================================== right panel
    def _build_right(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        v.addWidget(heading("Live preview"))
        self.preview = PreviewSwatch()
        self.preview.frame_tick.connect(self.env_editor.set_playhead)
        v.addWidget(self.preview, 1)

        self.safety = QLabel("")
        self.safety.setWordWrap(True)
        self.safety.setFrameShape(QFrame.StyledPanel)
        self.safety.setStyleSheet(f"padding:8px; border:1px solid {theme.LINE}; border-radius:4px;")
        v.addWidget(self.safety)
        self.readout = muted("")
        v.addWidget(self.readout)

        gb = QGroupBox("Use this flicker")
        gl = QVBoxLayout(gb)
        self.btn_apply = QPushButton("Apply to current video →")
        self.btn_apply.setObjectName("primary")
        self.btn_apply.clicked.connect(self._apply_to_video)
        gl.addWidget(self.btn_apply)
        self.btn_blend = QPushButton("Auto-blend depth to video")
        self.btn_blend.setToolTip("Set this layer's depth so the change stays within a barely-visible colour "
                                  "difference on the loaded video (bounded by the safety amplitude cap).")
        self.btn_blend.clicked.connect(self._auto_blend)
        gl.addWidget(self.btn_blend)
        srow = QHBoxLayout()
        b = QPushButton("Save")
        b.clicked.connect(self._save)
        srow.addWidget(b)
        b = QPushButton("Save as…")
        b.clicked.connect(self._save_as)
        srow.addWidget(b)
        b = QPushButton("Export…")
        b.clicked.connect(self._export)
        srow.addWidget(b)
        gl.addLayout(srow)
        v.addWidget(gb)

        v.addWidget(heading("Notes"))
        self.desc = QPlainTextEdit()
        self.desc.setMaximumHeight(70)
        self.desc.textChanged.connect(self._desc_changed)
        v.addWidget(self.desc)
        v.addWidget(muted("Applying a flicker fills the Modulation tab; it is still processed, limited, "
                          "flash-checked and verified like any other configuration. Subtle or low-amplitude "
                          "flicker is not automatically safe."))
        return w

    # ================================================================== state <-> widgets
    def _status(self, msg: str, ms: int = 5000):
        win = self.window()
        if win is not None and hasattr(win, "statusBar"):
            win.statusBar().showMessage(msg, ms)

    @property
    def layer(self) -> FlickerLayer:
        return self.preset.layers[self.layer_index]

    def load_preset(self, preset: FlickerPreset):
        self.preset = preset
        self.layer_index = 0
        self._loading = True
        self.name.setText(preset.name)
        self.desc.setPlainText(preset.description)
        self._reload_layer_combo()
        self._loading = False
        self._load_layer()

    def _reload_layer_combo(self):
        self.layer_combo.blockSignals(True)
        self.layer_combo.clear()
        for i, l in enumerate(self.preset.layers):
            self.layer_combo.addItem(f"Layer {i + 1}  ({WAVE_SHAPES[l.waveform][2]}, {COLOUR_MOODS[l.colour].split(' ')[0]})")
        self.layer_combo.setCurrentIndex(self.layer_index)
        self.layer_combo.blockSignals(True)
        self.layer_combo.blockSignals(False)

    def _load_layer(self):
        self._loading = True
        l = self.layer
        self.wave.set_current(l.waveform)
        self.rate.setValue(int(l.rate * 100))
        self.depth.setValue(int(l.depth * 100))
        self.soft.setValue(int(l.softness * 100))
        set_combo(self.colour, l.colour)
        set_combo(self.placement, l.placement)
        set_combo(self.interp, l.envelope.interpolation)
        self.env_editor.set_envelope(l.envelope)
        self._loading = False
        self._update_feel_labels()
        self._schedule()

    def _select_layer(self, i):
        if 0 <= i < len(self.preset.layers):
            self.layer_index = i
            self._load_layer()

    def _update_feel_labels(self):
        hz = self.layer.hz()
        self.lbl_rate.setText(f"{rate_word(hz)}  ({hz:g} Hz)")
        self.lbl_depth.setText(depth_word(self.layer.depth))

    # -- edits ---------------------------------------------------------------
    def _name_changed(self, t):
        if not self._loading:
            self.preset.name = t or "Untitled flicker"

    def _desc_changed(self):
        if not self._loading:
            self.preset.description = self.desc.toPlainText()

    def _wave_changed(self, wid):
        if self._loading:
            return
        self.layer.waveform = wid
        self._reload_layer_combo()
        self._update_feel_labels()
        self._schedule()

    def _param_changed(self, *_):
        if self._loading:
            return
        l = self.layer
        l.rate = self.rate.value() / 100
        l.depth = self.depth.value() / 100
        l.softness = self.soft.value() / 100
        l.colour = self.colour.currentData()
        l.placement = self.placement.currentData()
        self._reload_layer_combo()
        self._update_feel_labels()
        self._schedule()

    def _interp_changed(self, *_):
        if self._loading:
            return
        self.layer.envelope.interpolation = self.interp.currentData()
        self.env_editor.update()
        self._schedule()

    def _env_changed(self):
        if not self._loading:
            self._schedule()

    def _add_layer(self):
        n = len(self.preset.layers) + 1
        self.preset.layers.append(FlickerLayer(id=f"layer{n}", colour="warm" if n % 2 else "neutral"))
        self.layer_index = n - 1
        self._reload_layer_combo()
        self._load_layer()

    def _dup_layer(self):
        self.preset.layers.insert(self.layer_index + 1, copy.deepcopy(self.layer))
        self.layer_index += 1
        self._reload_layer_combo()
        self._load_layer()

    def _remove_layer(self):
        if len(self.preset.layers) <= 1:
            return
        del self.preset.layers[self.layer_index]
        self.layer_index = max(0, self.layer_index - 1)
        self._reload_layer_combo()
        self._load_layer()

    # ================================================================== preview + safety
    def _cap(self) -> float:
        return float(self.state.profile.safety.amplitude_cap)

    def _fps(self) -> float:
        from ..core.config import parse_fps
        try:
            src = self.state.source_info.fps if self.state.source_info else None
            return float(parse_fps(self.preset.output_fps_hint, src))
        except Exception:
            return 120.0

    def _schedule(self):
        self._rebuild.start(120)

    def _refresh_preview_and_safety(self):
        cap = self._cap()
        self.preview.set_preset(self.preset, cap)
        fps = self._fps()
        try:
            cls = self.preset.classify_safety(fps, 8.0, self.state.profile.safety)
        except Exception as exc:
            self.safety.setText(f"Safety read failed: {exc}")
            return
        col = LEVEL_COLOUR.get(cls["level"], theme.MUTED)
        issues = ("<br>" + "<br>".join("• " + i for i in cls["issues"][:3])) if cls["issues"] else ""
        self.safety.setText(
            f"<b style='color:{col}'>Safety: {cls['level']}</b> &nbsp; "
            f"<span style='color:{theme.MUTED}'>predicted brightness swing "
            f"{cls['predicted_pp_luminance']:.3f}, covers {cls['coverage']:.0%} of the frame</span>{issues}")
        n = sum(len(self.preset.to_oscillators(cap, 8.0)[0]) for _ in (0,))
        self.readout.setText(f"Builds {n} oscillator(s). Max rate {self.preset.max_rate_hz():g} Hz — shows fully "
                             f"only on a display refreshing at ≥ {2*self.preset.max_rate_hz():g} Hz. "
                             f"Amplitude cap {cap:.3f}.")

    # ================================================================== save / apply
    def _save(self):
        self.lib.save(self.preset)
        self.refresh_library()
        self._status(f"Saved flicker '{self.preset.name}'", 4000)

    def _save_as(self):
        name, ok = QInputDialog.getText(self, "Save flicker as", "Name:", text=self.preset.name)
        if ok and name:
            self.preset = self.preset.duplicate(name)
            self.name.setText(name)
            self.lib.save(self.preset)
            self.refresh_library()

    def _export(self):
        p, _ = QFileDialog.getSaveFileName(self, "Export flicker", f"{self.preset.name}.flk", "Flicker preset (*.flk)")
        if p:
            self.preset.save(p)

    def _source_frames(self, k=4):
        r = self.state.reader
        if r is None:
            return []
        import numpy as np
        idx = np.linspace(0, len(r.ts) - 1, k).astype(int)
        out = []
        for i in idx:
            try:
                out.append(r.frame(int(i)))
            except Exception:
                pass
        return out

    def _auto_blend(self):
        frames = self._source_frames()
        if not frames:
            QMessageBox.information(self, "Auto-blend", "Load a source video (Video tab) first.")
            return
        d = suggest_depth(self.layer, self._cap(), frames, target_de=2.0)
        self._loading = True
        self.depth.setValue(int(round(d * 100)))
        self._loading = False
        self.layer.depth = d
        self._update_feel_labels()
        self._schedule()
        self._status(f"Auto-blend set depth to {depth_word(d)} (≈{d*100:.0f}%) for a barely-visible result on this video.", 6000)

    def _apply_to_video(self):
        prof = self.state.profile
        cap = self._cap()
        info = self.state.source_info
        dur = info.duration if info else 8.0
        oscs, regions = self.preset.to_oscillators(cap, dur)
        if not oscs:
            QMessageBox.information(self, "Apply", "This flicker has no enabled layers.")
            return
        prof.oscillators = oscs
        from ..core.config import Region
        merged = {"full": next((r for r in prof.regions if r.id == "full"), Region())}
        for r in regions:
            merged[r.id] = r
        prof.regions = list(merged.values())
        # raise output fps if the design needs it to be representable
        try:
            from ..core.config import parse_fps
            cur = float(parse_fps(prof.timeline.output_fps, info.fps if info else None))
        except Exception:
            cur = 0.0
        need = 3.0 * self.preset.max_rate_hz()
        if need > cur:
            prof.timeline.output_fps = self.preset.output_fps_hint
            prof.timeline.display_refresh_hz = max(prof.timeline.display_refresh_hz, self.preset.max_rate_hz() * 2)
        self.state.profile_changed.emit()
        win = self.window()
        if win is not None and hasattr(win, "tabs") and hasattr(win, "modulation"):
            win.tabs.setCurrentWidget(win.modulation)
        self._status(f"Applied '{self.preset.name}' — {len(oscs)} oscillator(s) in the Modulation tab. "
                     f"Review safety and sampling, then export.", 8000)
