"""Blind Recognition Laboratory: Operator Mode workspace (passphrase protected)."""

from __future__ import annotations

import copy
import json
import logging
import os
import subprocess
import sys
import webbrowser
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QFileDialog, QFormLayout, QGridLayout,
                               QGroupBox, QHBoxLayout, QInputDialog, QLabel, QLineEdit, QListWidget, QMessageBox,
                               QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QSlider, QSplitter,
                               QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)

from ..brl.audio import AUDIO_EXT, SR
from ..brl.background import BG_METHODS, BackgroundRenderer, BackgroundSettings
from ..brl.design import CONDITIONS, PRIMARY_METRICS, PRIMARY_TESTS, Design
from ..brl.encoding import (LAYOUTS, METHODS, NORMALIZE, EncodingProfile, MappingRow, Placement, encode,
                            match_statistics, nonspeech_audio, scramble)
from ..brl.experiment import BRLExperiment, ExperimentError
from ..core.config import TARGETS
from ..core.media import ENCODING_PRESETS
from . import theme
from .widgets import FrameView, check, combo, dspin, fill_table, heading, ispin, line, muted, set_combo
from .workers import Worker, start_worker

log = logging.getLogger(__name__)
MASK = "●●●●●"


def _ask_pass(parent, title: str, twice: bool = False) -> str | None:
    p, ok = QInputDialog.getText(parent, title, "Operator passphrase:", QLineEdit.Password)
    if not ok:
        return None
    if twice:
        p2, ok = QInputDialog.getText(parent, title, "Repeat passphrase:", QLineEdit.Password)
        if not ok or p2 != p:
            QMessageBox.warning(parent, title, "Passphrases do not match.")
            return None
    return p


class BRLWorkspace(QWidget):
    def __init__(self, state=None, parent=None):
        super().__init__(parent)
        self.exp: BRLExperiment | None = None
        self.design: Design | None = None
        self._loading = False
        self._worker = None
        root = QVBoxLayout(self)
        # ---------------------------------------------------------------- bar
        bar = QHBoxLayout()
        for text, fn, obj in (("New experiment…", self.new_experiment, "primary"),
                              ("Open…", self.open_experiment, None), ("Unlock", self.unlock, None),
                              ("Lock (forget passphrase)", self.relock, None)):
            b = QPushButton(text)
            if obj:
                b.setObjectName(obj)
            b.clicked.connect(fn)
            bar.addWidget(b)
        self.lbl = QLabel("No experiment open.")
        self.lbl.setObjectName("value")
        bar.addWidget(self.lbl, 1)
        self.reveal = check("Reveal target words", False)
        self.reveal.setToolTip("Operator only. Make sure no participant can see this screen.")
        self.reveal.toggled.connect(self._refresh_all)
        bar.addWidget(self.reveal)
        b = QPushButton("Launch Participant Mode…")
        b.clicked.connect(self.launch_participant)
        bar.addWidget(b)
        root.addLayout(bar)
        self.tabs = QTabWidget()
        self.tabs.addTab(self._tab_recordings(), "1 Recordings")
        self.tabs.addTab(self._tab_background(), "2 Neutral background")
        self.tabs.addTab(self._tab_encoding(), "3 Encoding")
        self.tabs.addTab(self._tab_design(), "4 Design && stimuli")
        self.tabs.addTab(self._tab_status(), "5 Testing && integrity")
        self.tabs.addTab(self._tab_results(), "6 Evaluation && results")
        root.addWidget(self.tabs, 1)
        self.prog = QProgressBar()
        self.prog.setRange(0, 1000)
        self.prog_lbl = muted("")
        pr = QHBoxLayout()
        pr.addWidget(self.prog, 1)
        pr.addWidget(self.prog_lbl, 2)
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setObjectName("danger")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._cancel)
        pr.addWidget(self.btn_cancel)
        root.addLayout(pr)
        self._update_enabled()

    # ===================================================================== experiment
    def new_experiment(self):
        d = QFileDialog.getExistingDirectory(self, "Folder in which to create the experiment")
        if not d:
            return
        title, ok = QInputDialog.getText(self, "New experiment", "Private title (stored encrypted; never shown to "
                                         "participants):")
        if not ok:
            return
        p = _ask_pass(self, "New experiment", twice=True)
        if not p:
            return
        try:
            self.exp = BRLExperiment.create(d, p, title)
            self.exp.unlock(p)
        except Exception as exc:
            QMessageBox.critical(self, "New experiment", str(exc))
            return
        self._loaded()

    def open_experiment(self):
        d = QFileDialog.getExistingDirectory(self, "Open experiment directory (BRL-...)")
        if not d:
            return
        try:
            self.exp = BRLExperiment(d)
        except Exception as exc:
            QMessageBox.critical(self, "Open", str(exc))
            return
        self.design = None
        self._loaded()
        self.unlock()

    def unlock(self):
        if self.exp is None:
            return
        p = _ask_pass(self, "Unlock experiment")
        if not p:
            return
        try:
            self.exp.unlock(p)
        except ExperimentError as exc:
            QMessageBox.warning(self, "Unlock", str(exc))
            return
        self._loaded()

    def relock(self):
        if self.exp:
            self.exp.lock_session()
            self.reveal.setChecked(False)
            self.design = None
            self._loaded()

    def _loaded(self):
        e = self.exp
        self.design = e.design() if e and e.vault.unlocked else None
        self._refresh_all()

    def _update_enabled(self):
        e = self.exp
        unlocked = bool(e and e.vault.unlocked)
        editable = unlocked and e.state in ("draft", "stimuli_ready")
        for w in (self.rec_box, self.bg_box, self.enc_box, self.des_box):
            w.setEnabled(editable)
        self.btn_generate.setEnabled(editable and self._worker is None)
        self.btn_lock.setEnabled(unlocked and e.state == "stimuli_ready")
        self.btn_complete.setEnabled(unlocked and e.state in ("locked", "testing"))
        self.btn_unblind.setEnabled(unlocked and e.state == "completed")
        for b in (self.btn_analyze, self.btn_packet, self.btn_import_ratings, self.btn_report):
            b.setEnabled(unlocked and e.state == "unblinded")
        self.btn_archive.setEnabled(bool(e) and e.state in ("completed", "unblinded"))
        self.reveal.setEnabled(unlocked)

    def _refresh_all(self):
        e = self.exp
        if e is None:
            self.lbl.setText("No experiment open.")
        else:
            self.lbl.setText(f"{e.id}  ·  state: {e.state.upper()}  ·  "
                             f"{'UNLOCKED (operator)' if e.vault.unlocked else 'locked'}")
        self._update_enabled()
        if e is None:
            return
        self._refresh_recordings()
        self._load_design_widgets()
        self._refresh_stimuli()
        self._refresh_status()

    def _word(self, w: str) -> str:
        return w if self.reveal.isChecked() else MASK

    # ===================================================================== progress / workers
    def _run(self, fn, done, *args):
        self._worker = Worker(fn, *args)
        self._worker.progress.connect(self._progress)
        self._worker.finished.connect(self._worker_done)
        self._worker.failed.connect(self._worker_failed)
        self._done_cb = done
        self.btn_cancel.setEnabled(True)
        self._update_enabled()
        start_worker(self, self._worker)

    def _progress(self, f, m):
        self.prog.setValue(int(f * 1000))
        self.prog_lbl.setText(m[:140])

    def _worker_done(self, res):
        self._worker = None
        self.btn_cancel.setEnabled(False)
        cb = self._done_cb
        self._done_cb = None
        if cb:
            cb(res)
        self._refresh_all()

    def _worker_failed(self, msg, tb):
        self._worker = None
        self.btn_cancel.setEnabled(False)
        log.error(tb)
        QMessageBox.critical(self, "Operation failed", msg)
        self._refresh_all()

    def _cancel(self):
        if self._worker:
            self._worker.cancel()

    # ===================================================================== 1 recordings
    def _tab_recordings(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        self.rec_box = QWidget()
        rb = QVBoxLayout(self.rec_box)
        rb.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        for text, fn in (("Import recordings…", self.import_recordings), ("Edit target / related terms…", self.edit_recording),
                         ("Remove", self.remove_recording), ("Process && extract features", self.process_recordings)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        row.addStretch(1)
        rb.addLayout(row)
        pp = QGroupBox("Preparation (applied to every recording)")
        pf = QHBoxLayout(pp)
        self.pp_trim = check("Trim silence", True)
        self.pp_db = dspin(-90, -5, -40, 1, 1, " dB")
        self.pp_pad = dspin(0, 1, 0.05, 3, 0.01, " s")
        self.pp_norm = combo(["peak", "rms", "none"])
        self.pp_nr = check("Noise reduction (spectral gate)", False)
        self.pp_nrs = dspin(0.1, 4, 1.0, 2, 0.1)
        for x in (self.pp_trim, QLabel("threshold"), self.pp_db, QLabel("pad"), self.pp_pad, QLabel("normalise"),
                  self.pp_norm, self.pp_nr, self.pp_nrs):
            pf.addWidget(x)
        for x in (self.pp_trim, self.pp_nr):
            x.toggled.connect(self._design_from_widgets)
        for x in (self.pp_db, self.pp_pad, self.pp_nrs):
            x.valueChanged.connect(self._design_from_widgets)
        self.pp_norm.currentIndexChanged.connect(self._design_from_widgets)
        pf.addStretch(1)
        rb.addWidget(pp)
        v.addWidget(self.rec_box)
        v.addWidget(muted("Imported audio is stored encrypted inside the experiment and is never played automatically. "
                          "Target words, file names and audio are never shown in Participant Mode. Supported: "
                          + ", ".join(AUDIO_EXT)))
        split = QSplitter(Qt.Vertical)
        self.rec_table = QTableWidget()
        self.rec_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.rec_table.verticalHeader().setVisible(False)
        self.rec_table.itemSelectionChanged.connect(self._plot_features)
        split.addWidget(self.rec_table)
        gw = pg.GraphicsLayoutWidget()
        gw.setBackground(theme.PANEL)
        self.fp_wave = gw.addPlot(title="Short-time energy and envelope")
        self.fp_spec = gw.addPlot(title="Spectrogram (dB)")
        gw.nextRow()
        self.fp_f0 = gw.addPlot(title="F0 (Hz) and spectral centroid (kHz)")
        self.fp_bands = gw.addPlot(title="Multi-band envelopes")
        gw.nextRow()
        self.fp_mod = gw.addPlot(title="Modulation spectrum of the envelope")
        self.fp_ltas = gw.addPlot(title="Long-term spectrum")
        self.fp_spec_img = pg.ImageItem()
        self.fp_spec.addItem(self.fp_spec_img)
        split.addWidget(gw)
        split.setSizes([200, 500])
        v.addWidget(split, 1)
        return w

    def _sel_rec(self) -> str | None:
        r = self.rec_table.currentRow()
        it = self.rec_table.item(r, 0) if r >= 0 else None
        return it.text() if it else None

    def import_recordings(self):
        if not self._check_unlocked():
            return
        paths, _ = QFileDialog.getOpenFileNames(self, "Import one-word recordings", "",
                                                "Audio (" + " ".join("*" + e for e in AUDIO_EXT) + ")")
        for p in paths:
            word, ok = QInputDialog.getText(self, "Target", f"Target word or concept for:\n{Path(p).name}")
            if not ok:
                continue
            rel, _ = QInputDialog.getText(self, "Related terms",
                                          "Prespecified related terms (comma-separated, optional; frozen at lock):")
            try:
                self.exp.import_recording(p, word, [t for t in rel.split(",")])
            except Exception as exc:
                QMessageBox.warning(self, "Import", f"{Path(p).name}: {exc}")
        self._refresh_all()

    def edit_recording(self):
        rid = self._sel_rec()
        if not rid or not self._check_unlocked():
            return
        r = self.exp.recordings()[rid]
        word, ok = QInputDialog.getText(self, "Target", "Target word or concept:", text=r["word"])
        if not ok:
            return
        rel, ok = QInputDialog.getText(self, "Related terms", "Related terms (comma-separated):",
                                       text=", ".join(r["related_terms"]))
        if ok:
            self.exp.update_recording(rid, word, rel.split(","))
            self._refresh_recordings()

    def remove_recording(self):
        rid = self._sel_rec()
        if rid and self._check_unlocked() and QMessageBox.question(self, "Remove", f"Remove {rid}?") == QMessageBox.Yes:
            self.exp.remove_recording(rid)
            self._refresh_all()

    def process_recordings(self):
        if not self._check_unlocked():
            return
        self._save_design()
        self._run(lambda progress, stop: self.exp.prepare_recordings(), lambda r: self._refresh_recordings())

    def _refresh_recordings(self):
        e = self.exp
        if not (e and e.vault.unlocked):
            fill_table(self.rec_table, ["Rec ID"], [])
            return
        recs = e.recordings()
        rows = []
        for rid, r in sorted(recs.items()):
            f = r.get("features", {})
            rows.append([rid, r["format"], round(r.get("preprocess", {}).get("output_duration_s", r["decoded_duration_s"]), 3),
                         self._word(r["word"]), self._word(", ".join(r["related_terms"])) if r["related_terms"] else "",
                         self._word(r["original_name"]), f.get("f0_median_hz"), f.get("voiced_fraction"),
                         f.get("centroid_mean_hz"), "yes" if f else "no"])
        fill_table(self.rec_table, ["Rec ID", "Format", "Duration (s)", "Target", "Related terms", "Original file",
                                    "F0 median", "Voiced frac.", "Centroid (Hz)", "Features"], rows)

    def _plot_features(self):
        rid = self._sel_rec()
        if not rid or not (self.exp and self.exp.vault.unlocked) or not self.exp.vault.has(f"features_{rid}"):
            return
        f = self.exp.features(rid)
        for p in (self.fp_wave, self.fp_f0, self.fp_bands, self.fp_mod, self.fp_ltas):
            p.clear()
        t = f.times
        self.fp_wave.plot(t, f.energy / (f.energy.max() or 1), pen=theme.SERIES["intended"])
        self.fp_wave.plot(t, f.envelope / (f.envelope.max() or 1), pen=theme.SERIES["recovered"])
        self.fp_wave.addItem(pg.InfiniteLine(f.onset_s, pen=pg.mkPen(theme.OK, style=Qt.DashLine)))
        self.fp_wave.addItem(pg.InfiniteLine(f.offset_s, pen=pg.mkPen(theme.BAD, style=Qt.DashLine)))
        S = f.spectrogram_db
        self.fp_spec_img.setImage(S.T, autoLevels=False, levels=(S.max() - 70, S.max()))
        self.fp_spec_img.setLookupTable(pg.colormap.get("inferno").getLookupTable(0, 1, 256))
        from PySide6.QtCore import QRectF
        self.fp_spec_img.setRect(QRectF(0, 0, float(t[-1]) if len(t) else 1, float(f.spec_freqs[-1])))
        self.fp_f0.plot(t, np.nan_to_num(f.f0), pen=None, symbol="o", symbolSize=3, symbolBrush=theme.SERIES["applied"])
        self.fp_f0.plot(t, np.nan_to_num(f.centroid) / 1000 * 100, pen=theme.SERIES["limited"])
        for i in range(f.band_env.shape[0]):
            self.fp_bands.plot(t, f.band_env[i], pen=theme.PALETTE[i % len(theme.PALETTE)])
        self.fp_mod.plot(f.mod_freqs, f.mod_spectrum, pen=theme.SERIES["recovered"])
        self.fp_mod.setXRange(0, 20)
        self.fp_ltas.plot(f.spectrum_freqs, 20 * np.log10(f.spectrum + 1e-9), pen=theme.SERIES["background"])

    # ===================================================================== 2 background
    def _tab_background(self) -> QWidget:
        w = QWidget()
        h = QHBoxLayout(w)
        self.bg_box = QGroupBox("Neutral Visual Stimulus Generator")
        f = QFormLayout(self.bg_box)
        self.bg = {
            "method": combo([(k, v) for k, v in BG_METHODS.items()]),
            "width": ispin(64, 3840, 640, " px"), "height": ispin(36, 2160, 360, " px"),
            "fps": combo(["24", "30", "50", "60", "90", "120"]), "duration": dspin(1, 600, 8, 2, 1, " s"),
            "seed": ispin(0, 2 ** 31 - 1, 1), "luminance": dspin(0.05, 0.95, 0.45, 3, 0.01),
            "contrast": dspin(0, 0.4, 0.06, 3, 0.005), "saturation": dspin(0, 0.3, 0, 3, 0.005),
            "hue_deg": dspin(0, 360, 210, 0, 5, " °"), "color_spread": dspin(0, 2, 0, 2, 0.05),
            "complexity": dspin(0, 1, 0.3, 2, 0.05), "spatial_freq": dspin(0.25, 40, 2, 2, 0.25, " c/width"),
            "motion_speed": dspin(0, 1, 0.01, 3, 0.005, " width/s"), "temporal_variation": dspin(0, 2, 0.05, 3, 0.01, " Hz"),
        }
        labels = {"method": "Method", "width": "Width", "height": "Height", "fps": "Frame rate", "duration": "Duration",
                  "seed": "Random seed", "luminance": "Background luminance (Y')", "contrast": "Contrast (std of Y')",
                  "saturation": "Saturation", "hue_deg": "Hue", "color_spread": "Colour distribution spread",
                  "complexity": "Texture complexity", "spatial_freq": "Spatial frequency", "motion_speed": "Motion speed",
                  "temporal_variation": "Temporal variation"}
        for k, wd in self.bg.items():
            f.addRow(labels[k], wd)
            if hasattr(wd, "valueChanged"):
                wd.valueChanged.connect(self._bg_changed)
            else:
                wd.currentIndexChanged.connect(self._bg_changed)
        f.addRow(muted("The same base video is used for every condition and its selection never depends on the "
                       "targets. Seeds make it exactly reproducible. No background can be guaranteed to be free of "
                       "subjective associations; this generator only avoids representational content."))
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        sc.setWidget(self.bg_box)
        sc.setMaximumWidth(460)
        h.addWidget(sc)
        r = QVBoxLayout()
        self.bg_view = FrameView("BACKGROUND PREVIEW (static frame; no playback needed)")
        r.addWidget(self.bg_view, 1)
        self.bg_t = QSlider(Qt.Horizontal)
        self.bg_t.setRange(0, 1000)
        self.bg_t.valueChanged.connect(self._bg_preview)
        r.addWidget(self.bg_t)
        self.bg_stats = muted("")
        r.addWidget(self.bg_stats)
        rw = QWidget()
        rw.setLayout(r)
        h.addWidget(rw, 1)
        return w

    def _bg_settings(self) -> BackgroundSettings:
        d = {k: (wd.value() if hasattr(wd, "value") else wd.currentData()) for k, wd in self.bg.items()}
        d["fps"] = self.bg["fps"].currentText()
        return BackgroundSettings(**d)

    def _bg_changed(self, *_):
        if self._loading:
            return
        self._design_from_widgets()
        self._bg_preview()

    def _bg_preview(self, *_):
        try:
            bs = self._bg_settings()
            small = copy.deepcopy(bs)
            sc = min(1.0, 480 / bs.width)
            small.width, small.height = max(16, int(bs.width * sc) // 2 * 2), max(16, int(bs.height * sc) // 2 * 2)
            t = self.bg_t.value() / 1000 * bs.duration
            fr = BackgroundRenderer(small).frame(t)
            self.bg_view.set_frame(fr)
            y = fr @ np.array([0.2126, 0.7152, 0.0722], np.float32)
            self.bg_stats.setText(f"t = {t:.2f} s  ·  mean Y' {y.mean():.3f}  ·  spatial std {y.std():.3f}  "
                                  f"·  {bs.n_frames()} frames  ·  settings hash {bs.hash()[:12]}")
        except Exception as exc:
            self.bg_stats.setText(f"Preview error: {exc}")

    # ===================================================================== 3 encoding
    def _tab_encoding(self) -> QWidget:
        w = QWidget()
        h = QHBoxLayout(w)
        self.enc_box = QWidget()
        lv = QVBoxLayout(self.enc_box)
        lv.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        self.enc_list = QListWidget()
        self.enc_list.setMaximumHeight(90)
        self.enc_list.currentRowChanged.connect(self._enc_select)
        row.addWidget(self.enc_list, 1)
        bc = QVBoxLayout()
        for text, fn in (("Add", self._enc_add), ("Duplicate", self._enc_dup), ("Remove", self._enc_remove)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            bc.addWidget(b)
        row.addLayout(bc)
        lv.addLayout(row)
        form = QFormLayout()
        self.ef = {
            "id": line(), "method": combo([(k, f"{k} - {v}") for k, v in METHODS.items()]),
            "strength": dspin(0.001, 0.2, 0.02, 4, 0.002), "cutoff_hz": dspin(0, 100, 0, 2, 0.5, " Hz (0 = 0.2 x fps)"),
            "feature": combo(["envelope", "energy", "energy_db", "centroid", "f0", "flux", "onset"]),
            "smooth_s": dspin(0, 1, 0.02, 3, 0.01, " s"), "normalize": combo(NORMALIZE), "target": combo(TARGETS),
            "region": combo(["full"]), "n_bands": ispin(1, 12, 4), "band_low": dspin(20, 4000, 100, 0, 10, " Hz"),
            "band_high": dspin(200, 8000, 7000, 0, 100, " Hz"), "band_normalization": combo(["joint", "per_band"]),
            "layout": combo(LAYOUTS), "band_targets": line("red, green, blue, luma"), "layout_target": combo(TARGETS),
            "feather": dspin(0, 0.3, 0.04, 3, 0.005), "spec_bins": ispin(2, 16, 8),
            "chroma_from_centroid": check("hue from spectral centroid", True), "chroma_target": combo(TARGETS),
            "chroma_weight": dspin(0, 2, 0.5, 2, 0.05), "texture_from_flux": check("texture contrast from flux", False),
            "texture_weight": dspin(0, 2, 0.5, 2, 0.05),
            "lead_in_s": dspin(0, 60, 1.5, 2, 0.25, " s"), "fixed_span_s": dspin(0, 60, 2.0, 2, 0.25, " s (0 = use stretch)"),
            "time_stretch": dspin(0.1, 20, 2.0, 2, 0.25, " x"), "repetitions": ispin(1, 20, 2), "gap_s": dspin(0, 60, 1.0, 2, 0.25, " s"),
        }
        labels = {"id": "Profile id", "method": "Method", "strength": "Modulation strength", "cutoff_hz": "Anti-alias cutoff",
                  "feature": "A: feature", "smooth_s": "A: smoothing", "normalize": "A: normalisation", "target": "A: target",
                  "region": "A: region", "n_bands": "B: bands", "band_low": "B/C: lowest frequency",
                  "band_high": "B/C: highest frequency", "band_normalization": "B: band normalisation",
                  "layout": "B/C: layout", "band_targets": "B/C: channel targets (channels layout)",
                  "layout_target": "B/C: component (spatial layouts)", "feather": "B/C: region feather",
                  "spec_bins": "C: spectrogram bins", "chroma_from_centroid": "C: chroma", "chroma_target": "C: chroma target",
                  "chroma_weight": "C: chroma weight", "texture_from_flux": "C: texture", "texture_weight": "C: texture weight",
                  "lead_in_s": "Lead-in", "fixed_span_s": "Fixed word span", "time_stretch": "Time stretch",
                  "repetitions": "Repetitions in video", "gap_s": "Gap between repetitions"}
        for k, wd in self.ef.items():
            form.addRow(labels[k], wd)
            for sig in ("valueChanged", "currentIndexChanged", "toggled", "editingFinished"):
                if hasattr(wd, sig):
                    getattr(wd, sig).connect(self._enc_changed)
                    break
        fw = QWidget()
        fw.setLayout(form)
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        sc.setWidget(fw)
        lv.addWidget(sc, 2)
        lv.addWidget(heading("D / E mapping rows"))
        self.rows_table = QTableWidget(0, 10)
        self.rows_table.setHorizontalHeaderLabels(["feature", "weight", "delay s", "smooth s", "normalise", "invert",
                                                   "power", "target", "region", "group"])
        self.rows_table.verticalHeader().setVisible(False)
        self.rows_table.itemChanged.connect(self._enc_changed)
        lv.addWidget(self.rows_table, 1)
        rr = QHBoxLayout()
        for text, fn in (("Add row", self._row_add), ("Remove row", self._row_remove)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            rr.addWidget(b)
        rr.addWidget(muted("Features: envelope, energy, energy_db, centroid, f0, flux, onset, band_0..band_n."))
        lv.addLayout(rr)
        sp = QScrollArea()
        sp.setWidgetResizable(True)
        sp.setWidget(self.enc_box)
        sp.setMinimumWidth(480)
        h.addWidget(sp, 2)
        right = QVBoxLayout()
        pr = QHBoxLayout()
        pr.addWidget(QLabel("Preview recording"))
        self.enc_rec = QComboBox()
        pr.addWidget(self.enc_rec, 1)
        self.enc_ctrl = combo([("encoded", "encoded"), ("scrambled", "scrambled control"), ("nonspeech", "non-speech control")])
        pr.addWidget(self.enc_ctrl)
        b = QPushButton("Compute preview")
        b.clicked.connect(self._enc_preview)
        pr.addWidget(b)
        right.addLayout(pr)
        self.enc_plot = theme.style_plot(pg.PlotWidget(), "Per-frame visual modulation signals (unit, x strength in export)",
                                         "unit signal", "t (s)")
        right.addWidget(self.enc_plot, 2)
        self.enc_fid = QTableWidget()
        self.enc_fid.verticalHeader().setVisible(False)
        right.addWidget(self.enc_fid, 1)
        self.enc_notes = QPlainTextEdit()
        self.enc_notes.setReadOnly(True)
        self.enc_notes.setMaximumHeight(130)
        right.addWidget(self.enc_notes)
        rw = QWidget()
        rw.setLayout(right)
        h.addWidget(rw, 3)
        return w

    def _cur_enc(self) -> EncodingProfile | None:
        i = self.enc_list.currentRow()
        if self.design is None or i < 0 or i >= len(self.design.encodings):
            return None
        return self.design.encodings[i]

    def _enc_select(self, i: int):
        e = self._cur_enc()
        if e is None:
            return
        self._loading = True
        try:
            for k, wd in self.ef.items():
                if k in ("lead_in_s", "fixed_span_s", "time_stretch", "repetitions", "gap_s"):
                    v = getattr(e.placement, k)
                elif k == "band_targets":
                    wd.setText(", ".join(e.band_targets))
                    continue
                else:
                    v = getattr(e, k)
                if isinstance(wd, QLineEdit):
                    wd.setText(str(v))
                elif isinstance(wd, QCheckBox):
                    wd.setChecked(bool(v))
                elif isinstance(wd, QComboBox):
                    if k == "region":
                        wd.clear()
                        wd.addItem("full", "full")
                    set_combo(wd, v)
                else:
                    wd.setValue(v)
            self.rows_table.setRowCount(0)
            for r in e.rows:
                r = r if isinstance(r, MappingRow) else MappingRow(**r)
                self._row_add(r)
        finally:
            self._loading = False

    def _enc_changed(self, *_):
        if self._loading:
            return
        e = self._cur_enc()
        if e is None:
            return
        for k, wd in self.ef.items():
            if isinstance(wd, QLineEdit):
                v = wd.text().strip()
            elif isinstance(wd, QCheckBox):
                v = wd.isChecked()
            elif isinstance(wd, QComboBox):
                v = wd.currentData()
            else:
                v = wd.value()
            if k in ("lead_in_s", "fixed_span_s", "time_stretch", "repetitions", "gap_s"):
                setattr(e.placement, k, int(v) if k == "repetitions" else v)
            elif k == "band_targets":
                e.band_targets = [t.strip() for t in v.split(",") if t.strip() in TARGETS] or ["luma"]
            elif k == "id":
                if v:
                    e.id = v
            else:
                setattr(e, k, v)
        e.rows = self._rows_from_table()
        self.enc_list.blockSignals(True)
        it = self.enc_list.item(self.enc_list.currentRow())
        if it:
            it.setText(e.describe())
        self.enc_list.blockSignals(False)

    def _rows_from_table(self) -> list[MappingRow]:
        rows = []
        for r in range(self.rows_table.rowCount()):
            def txt(c, d=""):
                it = self.rows_table.item(r, c)
                return it.text().strip() if it and it.text().strip() else d
            try:
                rows.append(MappingRow(feature=txt(0, "envelope"), weight=float(txt(1, "1")), delay_s=float(txt(2, "0")),
                                       smooth_s=float(txt(3, "0")), normalize=txt(4, "minmax"),
                                       invert=txt(5, "no").lower() in ("yes", "true", "1"), power=float(txt(6, "1")),
                                       target=txt(7, "luma"), region=txt(8, "full"), group=txt(9, "c1")))
            except ValueError:
                continue
        return rows

    def _row_add(self, r: MappingRow | None = None):
        r = r if isinstance(r, MappingRow) else MappingRow()
        was = self._loading
        self._loading = True
        i = self.rows_table.rowCount()
        self.rows_table.insertRow(i)
        for c, v in enumerate([r.feature, r.weight, r.delay_s, r.smooth_s, r.normalize, "yes" if r.invert else "no",
                               r.power, r.target, r.region, r.group]):
            self.rows_table.setItem(i, c, QTableWidgetItem(str(v)))
        self._loading = was
        self._enc_changed()

    def _row_remove(self):
        r = self.rows_table.currentRow()
        if r >= 0:
            self.rows_table.removeRow(r)
            self._enc_changed()

    def _enc_add(self):
        if self.design is None:
            return
        ids = {e.id for e in self.design.encodings}
        k = 1
        while f"enc{k}" in ids:
            k += 1
        self.design.encodings.append(EncodingProfile(id=f"enc{k}"))
        self._fill_enc_list(len(self.design.encodings) - 1)

    def _enc_dup(self):
        e = self._cur_enc()
        if e is None:
            return
        d = copy.deepcopy(e)
        d.id = e.id + "_b"
        self.design.encodings.append(d)
        self._fill_enc_list(len(self.design.encodings) - 1)

    def _enc_remove(self):
        if self.design is None or len(self.design.encodings) <= 1:
            return
        del self.design.encodings[self.enc_list.currentRow()]
        self._fill_enc_list(0)

    def _fill_enc_list(self, select: int = 0):
        self.enc_list.blockSignals(True)
        self.enc_list.clear()
        for e in (self.design.encodings if self.design else []):
            self.enc_list.addItem(e.describe())
        self.enc_list.blockSignals(False)
        if self.design and self.design.encodings:
            self.enc_list.setCurrentRow(min(select, len(self.design.encodings) - 1))
            self._enc_select(self.enc_list.currentRow())

    def _enc_preview(self):
        e = self._cur_enc()
        rid = self.enc_rec.currentData()
        if e is None or not rid or not self._check_unlocked():
            return
        try:
            bs = self._bg_settings()
            fps = float(bs.fps)
            n = bs.n_frames()
            x = self.exp.prepared_audio(rid)
            md = self.exp.dir / "operator" / "preview_masks" / e.id
            sig = encode(x, e, fps, n, bs.width, bs.height, SR, mask_dir=md)
            mode = self.enc_ctrl.currentData()
            if mode == "scrambled":
                sig = scramble(sig, 12345)
            elif mode == "nonspeech":
                sig = match_statistics(encode(nonspeech_audio(x, SR, 12345), e, fps, n, bs.width, bs.height, SR,
                                              mask_dir=md), sig)
        except Exception as exc:
            QMessageBox.warning(self, "Preview", str(exc))
            return
        self.enc_plot.clear()
        t = np.arange(sig.n_frames) / sig.fps
        for k, c in enumerate(sig.channels):
            self.enc_plot.plot(t, c.values * c.weight, pen=pg.mkPen(theme.PALETTE[k % len(theme.PALETTE)], width=1.3),
                               name=f"{c.name} -> {c.target}@{c.region}")
        for a, b in sig.word_windows:
            self.enc_plot.addItem(pg.LinearRegionItem((a, b), movable=False, brush=pg.mkBrush(79, 195, 247, 20)))
        fill_table(self.enc_fid, ["Channel", "Source feature", "Target", "Region", "Status", "Preserved energy",
                                  "Reconstruction r", "BW95 video Hz", "BW95 source Hz", "Clipped"],
                   [[c.name, c.description, c.target, c.region, c.fidelity["classification"],
                     c.fidelity["preserved_energy_fraction"], c.fidelity["reconstruction_correlation"],
                     c.fidelity["bandwidth_95_hz_video_time"], c.fidelity["bandwidth_95_hz_source_time"],
                     c.fidelity["clipped_fraction"]] for c in sig.channels])
        rep = sig.report
        self.enc_notes.setPlainText("\n".join(rep["notes"]) + f"\n\nCutoff {rep['cutoff_hz']:.3g} Hz, Nyquist "
                                    f"{rep['nyquist_hz']:g} Hz, time stretch x{rep['time_stretch']:.3g}. "
                                    f"Mean preserved energy {rep['mean_preserved_energy_fraction']:.3f}.")

    # ===================================================================== 4 design & stimuli
    def _tab_design(self) -> QWidget:
        w = QWidget()
        h = QHBoxLayout(w)
        self.des_box = QWidget()
        f = QFormLayout(self.des_box)
        self.cond_cb = {k: check(v, True) for k, v in CONDITIONS.items()}
        cw = QWidget()
        cl = QVBoxLayout(cw)
        cl.setContentsMargins(0, 0, 0, 0)
        for cb in self.cond_cb.values():
            cl.addWidget(cb)
            cb.toggled.connect(self._design_from_widgets)
        f.addRow("Conditions", cw)
        self.dz = {
            "repetitions": ispin(1, 50, 2), "max_trials": ispin(0, 10000, 0), "randomization_seed": ispin(0, 2 ** 31 - 1, 0),
            "avoid_consecutive_target": check("avoid the same target twice in a row", True),
            "rest_interval_s": dspin(0, 600, 10, 1, 1, " s"), "max_session_minutes": dspin(1, 240, 30, 0, 5, " min"),
            "break_every": ispin(0, 500, 8), "preservation_strength": dspin(0, 1, 0.3, 2, 0.05),
            "amplitude_cap": dspin(0.001, 0.2, 0.04, 4, 0.005), "min_fade_s": dspin(0, 10, 1.0, 2, 0.25, " s"),
            "block_hazardous_export": check("block hazardous output", True),
            "encoding_preset": combo([k for k in ENCODING_PRESETS if "NVENC" not in k]),
            "primary_test": combo([(k, v) for k, v in PRIMARY_TESTS.items()]),
            "primary_metric": combo([(k, f"{k}: {v}") for k, v in PRIMARY_METRICS.items()]),
            "alpha": dspin(0.0001, 0.2, 0.05, 4, 0.005), "n_permutations": ispin(100, 1000000, 10000),
            "candidates_k": ispin(2, 20, 4), "confirmatory": check("confirmatory (prespecified)", True),
            "orthographic_threshold": dspin(0.1, 1, 0.6, 2, 0.05), "use_related_terms": check("score related terms", True),
            "semantic_backend": line("none"),
        }
        labels = {"repetitions": "Repetitions per target per condition", "max_trials": "Max trials (0 = all)",
                  "randomization_seed": "Randomisation seed (0 = random)", "avoid_consecutive_target": "Ordering",
                  "rest_interval_s": "Rest interval", "max_session_minutes": "Max session duration",
                  "break_every": "Break every N trials", "preservation_strength": "Visual preservation strength",
                  "amplitude_cap": "Safety amplitude cap", "min_fade_s": "Minimum fade",
                  "block_hazardous_export": "Safety", "encoding_preset": "Stimulus encoding",
                  "primary_test": "Primary (confirmatory) test", "primary_metric": "Primary metric", "alpha": "alpha",
                  "n_permutations": "Permutations", "candidates_k": "Judge candidates k", "confirmatory": "Status",
                  "orthographic_threshold": "Orthographic match threshold", "use_related_terms": "Related terms",
                  "semantic_backend": "Semantic backend (none | sentence-transformers:<model>)"}
        for k, wd in self.dz.items():
            f.addRow(labels[k], wd)
            for sig in ("valueChanged", "currentIndexChanged", "toggled", "editingFinished"):
                if hasattr(wd, sig):
                    getattr(wd, sig).connect(self._design_from_widgets)
                    break
        self.instr = QPlainTextEdit()
        self.instr.setMaximumHeight(90)
        self.instr.textChanged.connect(self._design_from_widgets)
        f.addRow("Participant instructions", self.instr)
        self.lbl_trials = muted("")
        f.addRow(self.lbl_trials)
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        sc.setWidget(self.des_box)
        sc.setMinimumWidth(480)
        h.addWidget(sc, 2)
        right = QVBoxLayout()
        br = QHBoxLayout()
        b = QPushButton("Save design")
        b.clicked.connect(self._save_design)
        self.btn_generate = QPushButton("▶ Generate && verify stimuli")
        self.btn_generate.setObjectName("primary")
        self.btn_generate.clicked.connect(self.generate)
        self.btn_lock = QPushButton("\U0001F512 Lock experiment")
        self.btn_lock.clicked.connect(self.lock)
        b2 = QPushButton("Leak check")
        b2.clicked.connect(self.leak_check)
        for x in (b, self.btn_generate, self.btn_lock, b2):
            br.addWidget(x)
        br.addStretch(1)
        right.addLayout(br)
        self.problems = muted("")
        right.addWidget(self.problems)
        self.stim_table = QTableWidget()
        self.stim_table.verticalHeader().setVisible(False)
        right.addWidget(self.stim_table, 2)
        self.spec_plot = pg.PlotWidget(title="Physical target specificity: correlation of recovered pixels with each target")
        self.spec_img = pg.ImageItem()
        self.spec_plot.addItem(self.spec_img)
        self.spec_plot.invertY(True)
        right.addWidget(self.spec_plot, 2)
        self.phys_lbl = muted("")
        right.addWidget(self.phys_lbl)
        rw = QWidget()
        rw.setLayout(right)
        h.addWidget(rw, 3)
        return w

    def _load_design_widgets(self):
        d = self.design
        if d is None:
            return
        self._loading = True
        try:
            pp = d.preprocess
            self.pp_trim.setChecked(pp.trim_silence)
            self.pp_db.setValue(pp.silence_db)
            self.pp_pad.setValue(pp.pad_s)
            set_combo(self.pp_norm, pp.normalize)
            self.pp_nr.setChecked(pp.noise_reduction)
            self.pp_nrs.setValue(pp.nr_strength)
            for k, wd in self.bg.items():
                v = getattr(d.background, k)
                if k == "fps":
                    wd.setCurrentText(str(v))
                elif isinstance(wd, QComboBox):
                    set_combo(wd, v)
                else:
                    wd.setValue(v)
            for k, cb in self.cond_cb.items():
                cb.setChecked(k in d.conditions)
            src = {"preservation_strength": d, "amplitude_cap": d.safety, "min_fade_s": d.safety,
                   "block_hazardous_export": d.safety, "primary_test": d.analysis, "primary_metric": d.analysis,
                   "alpha": d.analysis, "n_permutations": d.analysis, "candidates_k": d.analysis,
                   "confirmatory": d.analysis, "orthographic_threshold": d.scoring, "use_related_terms": d.scoring,
                   "semantic_backend": d.scoring}
            for k, wd in self.dz.items():
                v = getattr(src.get(k, d), k)
                if isinstance(wd, QCheckBox):
                    wd.setChecked(bool(v))
                elif isinstance(wd, QComboBox):
                    set_combo(wd, v)
                elif isinstance(wd, QLineEdit):
                    wd.setText(str(v))
                else:
                    wd.setValue(v)
            self.instr.setPlainText(d.participant_instructions)
        finally:
            self._loading = False
        self._fill_enc_list(0)
        self.enc_rec.clear()
        if self.exp and self.exp.vault.unlocked:
            for rid, r in sorted(self.exp.recordings().items()):
                self.enc_rec.addItem(f"{rid} ({self._word(r['word'])})", rid)
        self._bg_preview()
        self._update_trial_count()

    def _design_from_widgets(self, *_):
        if self._loading or self.design is None:
            return
        d = self.design
        pp = d.preprocess
        pp.trim_silence, pp.silence_db, pp.pad_s = self.pp_trim.isChecked(), self.pp_db.value(), self.pp_pad.value()
        pp.normalize, pp.noise_reduction, pp.nr_strength = self.pp_norm.currentData(), self.pp_nr.isChecked(), self.pp_nrs.value()
        d.background = self._bg_settings()
        d.conditions = [k for k, cb in self.cond_cb.items() if cb.isChecked()]
        for k, wd in self.dz.items():
            v = wd.isChecked() if isinstance(wd, QCheckBox) else wd.currentData() if isinstance(wd, QComboBox) else \
                wd.text().strip() if isinstance(wd, QLineEdit) else wd.value()
            if k in ("repetitions", "max_trials", "randomization_seed", "break_every", "n_permutations", "candidates_k"):
                v = int(v)
            if k in ("amplitude_cap", "min_fade_s", "block_hazardous_export"):
                setattr(d.safety, k, v)
            elif k in ("primary_test", "primary_metric", "alpha", "n_permutations", "candidates_k", "confirmatory"):
                setattr(d.analysis, k, v)
            elif k in ("orthographic_threshold", "use_related_terms", "semantic_backend"):
                setattr(d.scoring, k, v or "none")
            elif k == "encoding_preset":
                d.encoding_preset = self.dz[k].currentText()
            else:
                setattr(d, k, v)
        d.participant_instructions = self.instr.toPlainText()
        self._update_trial_count()

    def _update_trial_count(self):
        d = self.design
        if d is None or not self.exp or not self.exp.vault.unlocked:
            return
        nt = len(self.exp.recordings())
        per = sum(len(d.encodings) if c == "encoded" else 1 for c in d.conditions)
        n = nt * per * d.repetitions
        if d.max_trials:
            n = min(n, d.max_trials)
        dur = n * (d.background.duration + d.rest_interval_s + 20) / 60
        self.lbl_trials.setText(f"{nt} targets x {per} condition cells x {d.repetitions} repetitions = {n} trials; "
                                f"estimated session time ~{dur:.0f} min (incl. ~20 s per response).")
        probs = d.validate()
        self.problems.setText("<br>".join(f"<span style='color:{theme.WARN}'>{p}</span>" for p in probs) or
                              f"<span style='color:{theme.OK}'>Design is valid.</span>")

    def _save_design(self):
        if self.design is None or not self._check_unlocked():
            return
        try:
            self.exp.set_design(self.design)
        except ExperimentError as exc:
            QMessageBox.warning(self, "Design", str(exc))
        self._refresh_status()

    def generate(self):
        if not self._check_unlocked():
            return
        self._save_design()
        probs = self.design.validate()
        if probs:
            QMessageBox.warning(self, "Design", "\n".join(probs))
            return
        self._run(self.exp.generate_stimuli, lambda r: QMessageBox.information(
            self, "Stimuli", f"Generated and verified {r['stimuli']} stimuli; {r['trials']} randomised trials. "
                             "Review the verification table, then lock the experiment."))

    def lock(self):
        if not self._check_unlocked():
            return
        if QMessageBox.question(self, "Lock experiment",
                                "Locking freezes the design, analysis plan, scoring rules, stimuli and answer key, "
                                "encrypts operator materials and enables Participant Mode. This cannot be undone.\n\n"
                                "Lock now?") != QMessageBox.Yes:
            return
        try:
            r = self.exp.lock()
        except ExperimentError as exc:
            QMessageBox.warning(self, "Lock", str(exc))
            return
        QMessageBox.information(self, "Locked", f"Experiment locked. Design hash {r['design_hash'][:16]}…\n"
                                                f"{r['trials']} trials ready for Participant Mode.")
        self._refresh_all()

    def leak_check(self):
        if not self._check_unlocked():
            return
        hits = self.exp.leak_scan()
        if hits:
            QMessageBox.warning(self, "Leak check", "Possible leaks found:\n" + "\n".join(
                f"{h['file']}: {h.get('where', h.get('issue'))}" for h in hits[:20]))
        else:
            QMessageBox.information(self, "Leak check", "No target words, related terms, original file names or audio "
                                                        "streams found outside the encrypted vault.")

    def _refresh_stimuli(self):
        e = self.exp
        if not (e and e.vault.unlocked and e.vault.has("stimuli")):
            fill_table(self.stim_table, ["Stimulus"], [])
            self.spec_img.clear()
            self.phys_lbl.setText("")
            return
        st = e.vault.get_json("stimuli")
        recs = e.recordings()
        rows = []
        for sid, v in sorted(st.items(), key=lambda kv: (kv[1]["condition"], kv[1]["rec_id"] or "")):
            ver = v["verification"]
            rows.append([sid, v["condition"], self._word(recs[v["rec_id"]]["word"]) if v["rec_id"] in recs else "",
                         v["encoding_id"], ver["overall_status"], ver["mean_gain_recovered_vs_intended"],
                         ver["mean_abs_timing_lag_frames"], ver["mean_spectral_correlation"], ver["psnr_db_mean"],
                         ver["ssim_mean"], "YES" if ver["flash_hazard"] else "no"])
        fill_table(self.stim_table, ["Stimulus", "Condition", "Target", "Encoding", "Verification", "Gain rec/int",
                                     "|lag| frames", "Spectral r", "PSNR dB", "SSIM", "Flash hazard"], rows,
                   {**theme.STATUS_COLORS, "CONTROL - NO MODULATION DETECTED": theme.OK})
        if e.vault.has("physical_checks"):
            ph = e.vault.get_json("physical_checks")
            sids = [r[0] for r in rows]
            rids = sorted(recs)
            M = np.array([[ph["specificity"].get(s, {}).get(r) or 0.0 for r in rids] for s in sids])
            # row-major image: rows (y) = stimuli, columns (x) = targets
            self.spec_img.setImage(M, levels=(-1, 1), autoLevels=False)
            self.spec_img.setLookupTable(pg.colormap.get("CET-D1").getLookupTable(0, 1, 256)
                                         if "CET-D1" in pg.colormap.listMaps() else None)
            ax = self.spec_plot.getAxis("left")
            ax.setTicks([[(i + 0.5, f"{s} {st[s]['condition'][:4]}") for i, s in enumerate(sids)]])
            self.spec_plot.getAxis("bottom").setTicks([[(i + 0.5, f"{r} {self._word(recs[r]['word'])}")
                                                       for i, r in enumerate(rids)]])
            io_ = ph.get("ideal_observer_identification", {})
            self.phys_lbl.setText(f"Ideal-observer identification from decoded pixels: {io_.get('correct')}/"
                                  f"{io_.get('encoded_stimuli')} (chance {io_.get('chance', 0):.2f}). Rows: stimuli; "
                                  f"columns: targets; colour: correlation (-1 blue .. +1 red). Controls should show "
                                  f"no target-specific pattern.")

    # ===================================================================== 5 testing & integrity
    def _tab_status(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        row = QHBoxLayout()
        b = QPushButton("Run integrity check")
        b.clicked.connect(self._refresh_status)
        self.btn_complete = QPushButton("Complete experiment (lock responses)")
        self.btn_complete.setObjectName("primary")
        self.btn_complete.clicked.connect(self.complete)
        self.btn_archive = QPushButton("Export experiment archive…")
        self.btn_archive.clicked.connect(self.archive)
        for x in (b, self.btn_complete, self.btn_archive):
            row.addWidget(x)
        row.addStretch(1)
        v.addLayout(row)
        v.addWidget(muted("During testing only response counts are shown. Responses and the answer key are joined only "
                          "after the experiment is completed and unblinded."))
        split = QSplitter(Qt.Horizontal)
        self.manifest_view = QPlainTextEdit()
        self.manifest_view.setReadOnly(True)
        split.addWidget(self.manifest_view)
        rv = QWidget()
        rl = QVBoxLayout(rv)
        rl.addWidget(heading("Sessions"))
        self.sess_table = QTableWidget()
        self.sess_table.verticalHeader().setVisible(False)
        rl.addWidget(self.sess_table, 1)
        rl.addWidget(heading("Integrity"))
        self.int_table = QTableWidget()
        self.int_table.verticalHeader().setVisible(False)
        rl.addWidget(self.int_table, 2)
        split.addWidget(rv)
        v.addWidget(split, 1)
        return w

    def _refresh_status(self):
        e = self.exp
        if e is None:
            return
        m = dict(e.manifest)
        m.pop("vault_commitments", None)
        self.manifest_view.setPlainText(json.dumps(m, indent=2))
        from ..brl.responses import ResponseLog, all_sessions
        rows = []
        rd = e.dir / "responses"
        for sid in all_sessions(rd):
            lg = ResponseLog(rd, sid)
            recs = lg.records()
            rows.append([sid, len(lg.responses()), len(recs), recs[0]["recorded_at"] if recs else "",
                         recs[-1]["recorded_at"] if recs else ""])
        fill_table(self.sess_table, ["Session", "Responses", "Records", "Started", "Last record"], rows)
        try:
            checks = e.integrity_check()
        except Exception as exc:
            checks = [{"check": "integrity check", "ok": False, "detail": str(exc)}]
        fill_table(self.int_table, ["Check", "Result", "Detail"],
                   [[c["check"], "OK" if c["ok"] else "FAILED", c["detail"]] for c in checks],
                   {"OK": theme.OK, "FAILED": theme.BAD})

    def complete(self):
        if not self._check_unlocked():
            return
        if QMessageBox.question(self, "Complete", "Lock all responses permanently and end testing?") != QMessageBox.Yes:
            return
        try:
            self.exp.complete()
        except ExperimentError as exc:
            QMessageBox.warning(self, "Complete", str(exc))
        self._refresh_all()

    def archive(self):
        inc = self.exp.vault.unlocked and QMessageBox.question(
            self, "Archive", "Include the decrypted answer key, recordings and design for independent review?") == QMessageBox.Yes
        try:
            p = self.exp.export_archive(include_secrets=bool(inc))
            QMessageBox.information(self, "Archive", f"Archive written:\n{p}")
        except ExperimentError as exc:
            QMessageBox.warning(self, "Archive", str(exc))

    # ===================================================================== 6 results
    def _tab_results(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        row = QHBoxLayout()
        self.btn_unblind = QPushButton("Unblind (reveal answer key)")
        self.btn_unblind.clicked.connect(self.unblind)
        self.btn_analyze = QPushButton("Run analysis")
        self.btn_analyze.setObjectName("primary")
        self.btn_analyze.clicked.connect(self.analyze)
        self.btn_packet = QPushButton("Export judging packet…")
        self.btn_packet.clicked.connect(self.packet)
        self.btn_import_ratings = QPushButton("Import judge ratings…")
        self.btn_import_ratings.clicked.connect(self.import_ratings)
        self.btn_report = QPushButton("Open HTML report")
        self.btn_report.clicked.connect(self.open_report)
        b = QPushButton("Open judging tool…")
        b.clicked.connect(self.open_judge)
        for x in (self.btn_unblind, self.btn_analyze, self.btn_packet, b, self.btn_import_ratings, self.btn_report):
            row.addWidget(x)
        row.addStretch(1)
        v.addLayout(row)
        self.conf_lbl = QLabel("")
        self.conf_lbl.setWordWrap(True)
        v.addWidget(self.conf_lbl)
        split = QSplitter(Qt.Horizontal)
        left = QTabWidget()
        self.res_cond = QTableWidget()
        self.res_trials = QTableWidget()
        self.res_expl = QPlainTextEdit()
        self.res_expl.setReadOnly(True)
        for t in (self.res_cond, self.res_trials):
            t.verticalHeader().setVisible(False)
        left.addTab(self.res_cond, "By condition")
        left.addTab(self.res_trials, "Scored trials")
        left.addTab(self.res_expl, "Exploratory / details")
        split.addWidget(left)
        gw = pg.GraphicsLayoutWidget()
        gw.setBackground(theme.PANEL)
        self.rp_bar = gw.addPlot(title="Exact-or-stem match rate by condition (95% CI)")
        gw.nextRow()
        self.rp_conf = gw.addPlot(title="Confidence distribution by condition")
        gw.nextRow()
        self.rp_order = gw.addPlot(title="Primary metric by trial block (learning / familiarity)")
        split.addWidget(gw)
        split.setSizes([700, 600])
        v.addWidget(split, 1)
        self.last_results = None
        return w

    def unblind(self):
        if not self._check_unlocked():
            return
        if QMessageBox.question(self, "Unblind", "Reveal the answer key now? Only do this after all testing is "
                                                 "finished.") != QMessageBox.Yes:
            return
        try:
            r = self.exp.unblind()
            QMessageBox.information(self, "Unblinded", f"Answer key verified against its lock-time commitment.\n{r['answer_key']}")
        except ExperimentError as exc:
            QMessageBox.warning(self, "Unblind", str(exc))
        self._refresh_all()

    def analyze(self):
        self._run(lambda progress, stop: self.exp.analyze(), self._show_results)

    def _show_results(self, r: dict):
        self.last_results = r
        c = r["confirmatory"]
        col = theme.WARN if c.get("p_value") is not None and c["p_value"] < c["alpha"] else theme.MUTED
        self.conf_lbl.setText(f"<b>{c['status'].upper()} test</b> — {c.get('test_description')}<br>"
                              f"<span style='color:{col}'>{c['decision']}</span>")
        rows = []
        for k, v in r["by_condition"].items():
            def rr(x):
                return f"{x['rate']:.3f} [{x['ci95'][0]:.2f}, {x['ci95'][1]:.2f}]" if x["rate"] is not None else "NA"
            rows.append([v["label"], v["n"], rr(v["exact"]), rr(v["exact_or_stem"]), rr(v["related_any"]),
                         rr(v["phonetic"]), rr(v["orthographic_match"]), v["mean_level"], rr(v["nothing_specific"]),
                         v["confidence"]["mean"]])
        fm = r["false_match_rate"]
        rows.append(["Mismatched pairs (false-match baseline)", fm["n"], "", f"{fm['rate']:.3f}" if fm["rate"] is not None else "NA",
                     "", "", "", "", "", ""])
        fill_table(self.res_cond, ["Condition", "n", "Exact", "Exact/stem", "Related (any)", "Phonetic", "Orthographic",
                                   "Mean level", "Nothing specific", "Mean confidence"], rows)
        tr = r["trial_rows"]
        if tr:
            keys = list(tr[0])
            fill_table(self.res_trials, keys, [[x.get(k) for k in keys] for x in tr])
        self.res_expl.setPlainText(json.dumps({k: r[k] for k in ("counts", "exploratory", "sample_size", "physical_signal",
                                                                 "control_nominal_rate", "cautions")}, indent=2, default=str))
        self.rp_bar.clear()
        conds = list(r["by_condition"])
        x = np.arange(len(conds))
        ys = [r["by_condition"][c]["exact_or_stem"]["rate"] or 0 for c in conds]
        self.rp_bar.addItem(pg.BarGraphItem(x=x, height=ys, width=0.6, brush=theme.ACCENT))
        lo = [ys[i] - (r["by_condition"][c]["exact_or_stem"]["ci95"][0] or 0) for i, c in enumerate(conds)]
        hi = [(r["by_condition"][c]["exact_or_stem"]["ci95"][1] or 0) - ys[i] for i, c in enumerate(conds)]
        self.rp_bar.addItem(pg.ErrorBarItem(x=x, y=np.array(ys), bottom=np.array(lo), top=np.array(hi), beam=0.2))
        if fm["rate"] is not None:
            self.rp_bar.addItem(pg.InfiniteLine(fm["rate"], angle=0, pen=pg.mkPen(theme.BAD, style=Qt.DashLine)))
        self.rp_bar.getAxis("bottom").setTicks([[(i, c) for i, c in enumerate(conds)]])
        self.rp_bar.setYRange(0, 1)
        self.rp_conf.clear()
        for i, c in enumerate(conds):
            hgram = r["by_condition"][c]["confidence"]["histogram"]
            if hgram:
                self.rp_conf.plot(np.arange(5, 100, 10), hgram, pen=theme.PALETTE[i % len(theme.PALETTE)], name=c,
                                  symbol="o", symbolSize=5)
        self.rp_order.clear()
        bl = r["exploratory"].get("by_block", [])
        self.rp_order.plot(np.arange(1, len(bl) + 1), [b["rate"] or 0 for b in bl], pen=theme.SERIES["applied"],
                           symbol="o")
        files = r.get("files", {})
        if files:
            self.prog_lbl.setText(f"Results written: {Path(files.get('html', '')).name}")

    def packet(self):
        try:
            r = self.exp.export_judging_packet()
            QMessageBox.information(self, "Judging packet", f"{r['items']} items, k = {r['k']} candidates each.\n{r['packet']}\n\n"
                                    "Give this file to an independent reviewer. It contains no condition or target identity.")
        except ExperimentError as exc:
            QMessageBox.warning(self, "Judging packet", str(exc))

    def import_ratings(self):
        p, _ = QFileDialog.getOpenFileName(self, "Judge ratings", str(self.exp.dir / "results"), "JSON (*.json)")
        if p:
            try:
                r = self.exp.import_judge_ratings(p)
                QMessageBox.information(self, "Ratings", f"Imported {len(r['results'])} rated items from {r['judge']}.")
            except Exception as exc:
                QMessageBox.warning(self, "Ratings", str(exc))

    def open_report(self):
        files = sorted((self.exp.dir / "results").glob("results_*.html"))
        if files:
            webbrowser.open(files[-1].as_uri())

    def open_judge(self):
        from .judge_window import JudgeWindow
        self._judge = JudgeWindow()
        self._judge.show()

    # ===================================================================== misc
    def _check_unlocked(self) -> bool:
        if not (self.exp and self.exp.vault.unlocked):
            QMessageBox.information(self, "Operator Mode", "Open and unlock an experiment first.")
            return False
        return True

    def launch_participant(self):
        if self.exp is None:
            return
        if self.exp.state not in ("locked", "testing"):
            QMessageBox.information(self, "Participant Mode", "Lock the experiment before participant testing.")
            return
        r = QMessageBox.question(self, "Participant Mode",
                                 "Participant Mode opens in a separate full-screen process with no access to operator "
                                 "functions. The operator passphrase is forgotten in this window first.\n\nContinue?")
        if r != QMessageBox.Yes:
            return
        self.relock()
        exe = sys.executable
        subprocess.Popen([exe, "-m", "rhodopsin", "participant", str(self.exp.dir)],
                         cwd=str(Path(__file__).resolve().parents[2]))
