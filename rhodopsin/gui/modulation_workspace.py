"""Modulation workspace: presets, oscillator matrix, regions, colour/preservation and safety settings."""

from __future__ import annotations

import copy
import logging

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QFileDialog, QFormLayout, QGridLayout, QGroupBox,
                               QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMessageBox, QPushButton,
                               QScrollArea, QSlider, QSplitter, QTableWidget, QTabWidget, QVBoxLayout, QWidget)

from ..core.config import (COMBINE_MODES, FADE_SHAPES, FREQUENCY_MODES, FREQUENCY_PRESETS, PHASE_REFERENCES,
                           PRESET_DISCLAIMER, REGION_SHAPES, TARGET_GROUPS, TARGETS, WAVEFORMS, Oscillator, Region,
                           parse_fps)
from ..core.safety import SAFETY_NOTICE, assess_configuration
from ..core.sampling import analyze as analyze_sampling
from ..core.signals import evaluate
from ..core.spatial import region_mask
from . import theme
from .widgets import FrameView, check, combo, dspin, heading, hrow, line, muted, set_combo

log = logging.getLogger(__name__)

TARGET_ITEMS = [(t, f"{t}  —  {g.split('. ')[1]}") for g, ts in TARGET_GROUPS.items() for t in ts]
FPS_CHOICES = ["source", "24", "25", "30", "48", "50", "60", "90", "100", "120", "144", "240", "30000/1001", "60000/1001"]


def _parse_pairs(text: str, n: int = 2) -> list:
    out = []
    for chunk in text.replace(";", ",").split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        parts = [float(x) for x in chunk.split(":")]
        if len(parts) != n:
            raise ValueError(f"'{chunk}' must have {n} ':'-separated numbers")
        out.append(parts)
    return out


def _fmt_pairs(rows) -> str:
    return ", ".join(":".join(f"{v:g}" for v in r) for r in rows)


class ModulationWorkspace(QWidget):
    COLS = ["On", "ID", "Preset", "Waveform", "Mode", "Freq (Hz)", "Amplitude", "Phase °", "Target", "Region", "Combine"]

    def __init__(self, state, parent=None):
        super().__init__(parent)
        self.state = state
        self._loading = False
        self._plot_timer = QTimer(self)
        self._plot_timer.setSingleShot(True)
        self._plot_timer.timeout.connect(self._update_analysis)

        root = QHBoxLayout(self)
        split = QSplitter(Qt.Horizontal)
        root.addWidget(split)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_osc_tab(), "Oscillators")
        self.tabs.addTab(self._build_region_tab(), "Spatial regions")
        self.tabs.addTab(self._build_color_tab(), "Colour && preservation")
        self.tabs.addTab(self._build_safety_tab(), "Safety")
        split.addWidget(self.tabs)
        split.addWidget(self._build_analysis_panel())
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)

        state.profile_changed.connect(self.load_profile)
        state.config_edited.connect(self._schedule)
        state.source_changed.connect(self._schedule)
        self.load_profile()

    # ====================================================================== oscillators
    def _build_osc_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        # presets
        pg_box = QGroupBox("Frequency presets")
        pl = QGridLayout(pg_box)
        self.preset_checks = {}
        for i, (key, pr) in enumerate(FREQUENCY_PRESETS.items()):
            cb = QCheckBox(f"{pr.name}")
            cb.toggled.connect(self._presets_changed)
            rng = f"{pr.low:g}–{pr.high:g} Hz" if key != "custom" else "user-defined"
            btn = QPushButton("+ oscillator")
            btn.clicked.connect(lambda _=False, k=key: self.add_oscillator(preset=k))
            pl.addWidget(cb, i // 3, (i % 3) * 3)
            pl.addWidget(muted(rng), i // 3, (i % 3) * 3 + 1)
            pl.addWidget(btn, i // 3, (i % 3) * 3 + 2)
            self.preset_checks[key] = cb
        pl.addWidget(muted(PRESET_DISCLAIMER), 2, 0, 1, 9)
        lay.addWidget(pg_box)

        # matrix
        mbox = QGroupBox("Oscillator matrix")
        ml = QVBoxLayout(mbox)
        self.table = QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels(self.COLS)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.verticalHeader().setVisible(False)
        self.table.itemSelectionChanged.connect(self._select_row)
        ml.addWidget(self.table)
        bl = QHBoxLayout()
        for text, fn in (("Add", lambda: self.add_oscillator()), ("Duplicate", self.duplicate_oscillator),
                         ("Remove", self.remove_oscillator)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            bl.addWidget(b)
        bl.addSpacing(16)
        self.rgb_linked = check("Linked", True)
        b = QPushButton("Add RGB channel set")
        b.setToolTip("Adds red, green and blue oscillators. Linked: identical frequency/phase/amplitude; "
                     "independent: 7, 9 and 11 Hz.")
        b.clicked.connect(self.add_rgb_set)
        bl.addWidget(b)
        bl.addWidget(self.rgb_linked)
        b2 = QPushButton("Sync selected → RGB set")
        b2.setToolTip("Copy frequency, phase, waveform and amplitude of the selected oscillator to every "
                      "red/green/blue oscillator (linked operation).")
        b2.clicked.connect(self.link_rgb)
        bl.addWidget(b2)
        bl.addStretch(1)
        ml.addLayout(bl)
        lay.addWidget(mbox, 2)

        # detail editor
        dbox = QGroupBox("Selected oscillator")
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QWidget()
        g = QGridLayout(inner)
        g.setColumnStretch(1, 1)
        g.setColumnStretch(3, 1)
        g.setColumnStretch(5, 1)
        self.f = {}

        def add(r, c, label, widget, key):
            g.addWidget(QLabel(label), r, c * 2)
            g.addWidget(widget, r, c * 2 + 1)
            self.f[key] = widget
            if hasattr(widget, "valueChanged"):
                widget.valueChanged.connect(self._detail_changed)
            elif hasattr(widget, "currentIndexChanged"):
                widget.currentIndexChanged.connect(self._detail_changed)
            elif hasattr(widget, "toggled"):
                widget.toggled.connect(self._detail_changed)
            elif hasattr(widget, "editingFinished"):
                widget.editingFinished.connect(self._detail_changed)

        add(0, 0, "Label", line(), "label")
        add(0, 1, "Segment", line(placeholder="segment tag"), "segment")
        add(0, 2, "Preset", combo(list(FREQUENCY_PRESETS)), "preset")
        add(1, 0, "Waveform", combo(WAVEFORMS), "waveform")
        add(1, 1, "Duty", dspin(0.01, 0.99, 0.5, 2, 0.05), "duty")
        add(1, 2, "Band-limited", check("anti-alias harmonics", True), "bandlimited")
        add(2, 0, "Harmonics", line(placeholder="n:amp:phase, …"), "harmonics")
        add(2, 1, "Freq. mode", combo(FREQUENCY_MODES), "frequency_mode")
        add(2, 2, "Frequency", dspin(0.001, 1000, 10, 3, 0.1, " Hz"), "frequency")
        add(3, 0, "Sweep f₀", dspin(0.001, 1000, 1, 3, 0.1, " Hz"), "sweep_start_freq")
        add(3, 1, "Sweep f₁", dspin(0.001, 1000, 10, 3, 0.1, " Hz"), "sweep_end_freq")
        add(3, 2, "Glide", dspin(0, 60, 0, 3, 0.1, " s"), "glide")
        add(4, 0, "Sweep t₀", dspin(0, 1e5, 0, 3, 0.5, " s"), "sweep_start_time")
        add(4, 1, "Sweep t₁", dspin(0, 1e5, 10, 3, 0.5, " s"), "sweep_end_time")
        add(4, 2, "Steps", line(placeholder="t:f, t:f"), "steps")
        add(5, 0, "Amplitude", dspin(0, 1, 0.01, 5, 0.001), "amplitude")
        add(5, 1, "Phase", dspin(-360, 360, 0, 3, 5, " °"), "phase_deg")
        add(5, 2, "Phase ref.", combo(PHASE_REFERENCES), "phase_reference")
        add(6, 0, "Clock offset", dspin(-1e4, 1e4, 0, 4, 0.01, " s"), "clock_offset")
        add(6, 1, "Clock rate", dspin(0.5, 2, 1, 6, 0.0001), "clock_rate")
        add(6, 2, "Combine", combo(COMBINE_MODES), "combine")
        add(7, 0, "Target", combo(TARGET_ITEMS), "target")
        add(7, 1, "Region", combo([]), "region")
        add(7, 2, "Fade shape", combo(FADE_SHAPES), "fade_shape")
        add(8, 0, "Start", dspin(0, 1e5, 0, 3, 0.5, " s"), "start_time")
        add(8, 1, "End", dspin(0, 1e5, 0, 3, 0.5, " s"), "end_time")
        add(8, 2, "Until end", check("", True), "until_end")
        add(9, 0, "Fade in", dspin(0, 1e4, 0, 3, 0.5, " s"), "fade_in")
        add(9, 1, "Fade out", dspin(0, 1e4, 0, 3, 0.5, " s"), "fade_out")
        add(9, 2, "Amp. keyframes", line(placeholder="t:gain, …"), "amplitude_keyframes")
        g.addWidget(muted("Amplitude is in target units (fraction of full scale; Lab: /100). Times are on the "
                          "output timeline. Frequency precision: 0.001 Hz. Phase is continuous across sweeps "
                          "and steps."), 10, 0, 1, 6)
        scroll.setWidget(inner)
        dl = QVBoxLayout(dbox)
        dl.addWidget(scroll)
        lay.addWidget(dbox, 3)
        return w

    # ====================================================================== regions
    def _build_region_tab(self) -> QWidget:
        w = QWidget()
        lay = QHBoxLayout(w)
        left = QVBoxLayout()
        self.region_list = QListWidget()
        self.region_list.currentRowChanged.connect(self._select_region)
        left.addWidget(self.region_list)
        bl = QHBoxLayout()
        for text, fn in (("Add", self.add_region), ("Duplicate", self.duplicate_region), ("Remove", self.remove_region)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            bl.addWidget(b)
        left.addLayout(bl)
        lw = QWidget()
        lw.setLayout(left)
        lw.setMaximumWidth(280)
        lay.addWidget(lw)
        form = QFormLayout()
        self.r = {}

        def add(label, widget, key):
            form.addRow(label, widget)
            self.r[key] = widget
            if hasattr(widget, "valueChanged"):
                widget.valueChanged.connect(self._region_changed)
            elif hasattr(widget, "currentIndexChanged"):
                widget.currentIndexChanged.connect(self._region_changed)
            elif hasattr(widget, "toggled"):
                widget.toggled.connect(self._region_changed)
            elif hasattr(widget, "editingFinished"):
                widget.editingFinished.connect(self._region_changed)

        add("ID", line(), "id")
        add("Shape", combo(REGION_SHAPES), "shape")
        add("Rect/ellipse x, y", hrow(dspin(0, 1, 0, 3, 0.01), dspin(0, 1, 0, 3, 0.01), stretch=False), "xy")
        add("Rect/ellipse w, h", hrow(dspin(0, 1, 1, 3, 0.01), dspin(0, 1, 1, 3, 0.01), stretch=False), "wh")
        add("Centre cx, cy", hrow(dspin(0, 1, 0.5, 3, 0.01), dspin(0, 1, 0.5, 3, 0.01), stretch=False), "cxy")
        add("Radius (× min dim)", dspin(0, 2, 0.25, 3, 0.01), "radius")
        add("Edge border", dspin(0, 0.5, 0.1, 3, 0.01), "border")
        add("Centre fraction", dspin(0, 1, 0.5, 3, 0.05), "center_fraction")
        add("Gradient type", combo(["linear", "radial"]), "gradient_type")
        add("Gradient angle", dspin(-360, 360, 0, 1, 15, " °"), "gradient_angle_deg")
        add("Gradient 0 → 1", hrow(dspin(-1, 2, 0, 3, 0.05), dspin(-1, 2, 1, 3, 0.05), stretch=False), "grad")
        mrow = QWidget()
        ml = QHBoxLayout(mrow)
        ml.setContentsMargins(0, 0, 0, 0)
        self.mask_path = line(placeholder="greyscale image or .npy")
        self.mask_path.editingFinished.connect(self._region_changed)
        bb = QPushButton("…")
        bb.clicked.connect(self._browse_mask)
        ml.addWidget(self.mask_path)
        ml.addWidget(bb)
        form.addRow("Custom mask", mrow)
        add("Feather (× min dim)", dspin(0, 0.5, 0, 3, 0.005), "feather")
        add("Invert", check(""), "invert")
        add("Weight", dspin(0, 1, 1, 3, 0.05), "weight")
        # hook the paired spinboxes
        for key in ("xy", "wh", "cxy", "grad"):
            for sb in self._pair(key):
                sb.valueChanged.connect(self._region_changed)
        fw = QWidget()
        fw.setLayout(form)
        lay.addWidget(fw)
        right = QVBoxLayout()
        self.mask_view = FrameView("MASK PREVIEW")
        right.addWidget(self.mask_view, 1)
        self.lbl_cov = muted("")
        right.addWidget(self.lbl_cov)
        right.addWidget(muted("Multiple regions can be defined; each oscillator is assigned to one region. "
                              "Coordinates are normalised to the frame (0–1)."))
        rw = QWidget()
        rw.setLayout(right)
        lay.addWidget(rw, 1)
        return w

    # ====================================================================== colour / preservation
    def _build_color_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        mb = QGroupBox("Colour and pixel modulation")
        mf = QFormLayout(mb)
        self.domain = combo([("gamma", "Encoded (gamma) code values"), ("linear", "Linear light")])
        self.application = combo([("additive", "Additive offset"), ("proportional", "Proportional to pixel value")])
        self.domain.currentIndexChanged.connect(self._color_changed)
        self.application.currentIndexChanged.connect(self._color_changed)
        mf.addRow("RGB/luma domain", self.domain)
        mf.addRow("Application", self.application)
        mf.addRow(muted("Modes: A. RGB channels (red/green/blue/rgb targets), B. luminance (luma), C. chromatic "
                        "(Cb, Cr, R–G and B–Y opponent axes; luma held constant), D. perceptual "
                        "(OKLab / CIELAB components). Choose the mode per oscillator via its target."))
        lay.addWidget(mb)

        pb = QGroupBox("Visual preservation engine")
        pl = QGridLayout(pb)
        self.strength = QSlider(Qt.Horizontal)
        self.strength.setRange(0, 100)
        self.strength.valueChanged.connect(self._pres_changed)
        self.lbl_strength = QLabel("0.50")
        self.lbl_strength.setObjectName("value")
        pl.addWidget(heading("Visual Preservation Strength"), 0, 0, 1, 2)
        pl.addWidget(self.strength, 0, 2, 1, 3)
        pl.addWidget(self.lbl_strength, 0, 5)
        pl.addWidget(muted("0 = maximum modulation amplitude, 1 = minimum visible difference. Every reduction is "
                           "logged per frame (preservation_log.csv) and reported."), 1, 0, 1, 6)
        self.p = {}
        items = [
            ("adaptive_limit", check("Adaptive amplitude limit"), "limit_at_zero_strength", dspin(0, 1, 0.1, 4, 0.005),
             "limit_at_full_strength", dspin(0, 1, 0.01, 4, 0.001)),
            ("highlight_shadow_protection", check("Highlight / shadow protection"), "protection_knee",
             dspin(0.001, 0.5, 0.08, 3, 0.01), None, None),
            ("perceptual_constraint", check("Perceptual ΔE constraint (OKLab×100)"),
             "delta_e_limit_at_zero_strength", dspin(0, 50, 6, 2, 0.1), "delta_e_limit_at_full_strength",
             dspin(0, 50, 0.8, 2, 0.1)),
            ("texture_masking", check("Texture-dependent modulation"), "texture_floor", dspin(0, 1, 0.3, 2, 0.05),
             "texture_scale", dspin(0.001, 1, 0.05, 3, 0.01)),
            ("scene_change_detection", check("Scene-change detection (duck)"), "scene_change_threshold",
             dspin(0.001, 1, 0.12, 3, 0.01), "scene_change_duck_s", dspin(0, 10, 0.25, 2, 0.05)),
            ("temporal_smoothing", check("Temporal smoothing of gain maps"), "smoothing_alpha",
             dspin(0.01, 1, 0.25, 2, 0.05), None, None),
            ("gamut_protection", check("Colour-gamut protection"), None, None, None, None),
        ]
        labels = {"limit_at_zero_strength": "limit @0", "limit_at_full_strength": "limit @1",
                  "protection_knee": "knee", "delta_e_limit_at_zero_strength": "ΔE @0",
                  "delta_e_limit_at_full_strength": "ΔE @1", "texture_floor": "flat gain",
                  "texture_scale": "σ scale", "scene_change_threshold": "threshold",
                  "scene_change_duck_s": "duck s", "smoothing_alpha": "EMA α"}
        for r, (k, cb, k1, w1, k2, w2) in enumerate(items, start=2):
            pl.addWidget(cb, r, 0, 1, 2)
            cb.toggled.connect(self._pres_changed)
            self.p[k] = cb
            for c, (kk, ww) in enumerate(((k1, w1), (k2, w2))):
                if kk:
                    pl.addWidget(QLabel(labels[kk]), r, 2 + c * 2)
                    pl.addWidget(ww, r, 3 + c * 2)
                    ww.valueChanged.connect(self._pres_changed)
                    self.p[kk] = ww
        pl.addWidget(muted("Temporal smoothing is applied to the adaptive gain maps only — never to the "
                           "modulation signal itself."), r + 1, 0, 1, 6)
        lay.addWidget(pb)
        lay.addStretch(1)
        return w

    # ====================================================================== safety
    def _build_safety_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        box = QGroupBox("Operational safety controls")
        f = QFormLayout(box)
        self.s = {}

        def add(label, widget, key):
            f.addRow(label, widget)
            self.s[key] = widget
            if hasattr(widget, "valueChanged"):
                widget.valueChanged.connect(self._safety_changed)
            else:
                widget.toggled.connect(self._safety_changed)

        add("Amplitude cap (|Δ| per channel)", dspin(0, 1, 0.04, 4, 0.005), "amplitude_cap")
        add("Override amplitude cap", check("(requires confirmation)"), "override_amplitude_cap")
        add("Max brightness change (Δ mean Y')", dspin(0, 1, 0.03, 4, 0.005), "max_brightness_change")
        add("Max contrast change (Δ std Y')", dspin(0, 1, 0.03, 4, 0.005), "max_contrast_change")
        add("Max saturation change (Δ OKLab C)", dspin(0, 1, 0.03, 4, 0.005), "max_saturation_change")
        add("Max spatial coverage", dspin(0, 1, 1.0, 3, 0.05), "max_spatial_coverage")
        add("Gradual amplitude transitions", check("enforce minimum fades", True), "gradual_transitions")
        add("Minimum fade", dspin(0, 60, 1, 2, 0.25, " s"), "min_fade_s")
        add("Flash-pattern analysis", check("analyse processed output", True), "flash_analysis")
        add("Flash area threshold", dspin(0.001, 1, 0.1, 3, 0.01), "flash_area_threshold")
        add("Flash luminance Δ", dspin(0.01, 1, 0.1, 3, 0.01), "flash_luminance_delta")
        add("Max flashes / second", dspin(1, 30, 3, 0, 1), "max_flashes_per_second")
        add("Block hazardous export", check("refuse to export hazardous output", True), "block_hazardous_export")
        lay.addWidget(box)
        lay.addWidget(muted(SAFETY_NOTICE))
        self.safety_list = QListWidget()
        lay.addWidget(heading("Current configuration assessment"))
        lay.addWidget(self.safety_list, 1)
        return w

    # ====================================================================== analysis panel
    def _build_analysis_panel(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        top = QHBoxLayout()
        self.out_fps = combo(FPS_CHOICES)
        self.out_fps.setEditable(True)
        self.out_fps.currentTextChanged.connect(self._fps_changed)
        self.disp_hz = dspin(1, 1000, 60, 2, 1, " Hz")
        self.disp_hz.valueChanged.connect(self._fps_changed)
        self.span = dspin(0.05, 600, 1.0, 2, 0.25, " s")
        self.span.valueChanged.connect(self._schedule)
        self.show_all = check("all oscillators", False)
        self.show_all.toggled.connect(self._schedule)
        top.addWidget(QLabel("Output FPS"))
        top.addWidget(self.out_fps)
        top.addWidget(QLabel("Display"))
        top.addWidget(self.disp_hz)
        top.addWidget(QLabel("Window"))
        top.addWidget(self.span)
        top.addWidget(self.show_all)
        top.addStretch(1)
        lay.addLayout(top)
        self.lbl_nyq = QLabel("--")
        self.lbl_nyq.setObjectName("value")
        lay.addWidget(self.lbl_nyq)
        self.wave_plot = theme.style_plot(pg.PlotWidget(), "Modulation waveform: continuous vs sampled", "M(t)", "t (s)")
        self.spec_plot = theme.style_plot(pg.PlotWidget(), "Spectrum of sampled signal", "amplitude", "f (Hz)")
        self.spec_plot.setLogMode(False, True)
        lay.addWidget(self.wave_plot, 3)
        lay.addWidget(self.spec_plot, 2)
        lay.addWidget(heading("Temporal sampling validation"))
        self.samp_list = QListWidget()
        self.samp_list.setWordWrap(True)
        lay.addWidget(self.samp_list, 2)
        return w

    # ====================================================================== loading
    def load_profile(self):
        self._loading = True
        try:
            p = self.state.profile
            for k, cb in self.preset_checks.items():
                cb.setChecked(k in p.active_presets)
            self._rebuild_table()
            self._reload_region_combo()
            self._rebuild_regions()
            set_combo(self.domain, p.modulation.domain)
            set_combo(self.application, p.modulation.application)
            ps = p.preservation
            self.strength.setValue(int(round(ps.strength * 100)))
            self.lbl_strength.setText(f"{ps.strength:.2f}")
            for k, wdg in self.p.items():
                v = getattr(ps, k)
                wdg.setChecked(v) if isinstance(v, bool) else wdg.setValue(v)
            for k, wdg in self.s.items():
                v = getattr(p.safety, k)
                wdg.setChecked(v) if isinstance(v, bool) else wdg.setValue(v)
            self.out_fps.setCurrentText(str(p.timeline.output_fps))
            self.disp_hz.setValue(p.timeline.display_refresh_hz)
            if self.table.rowCount():
                self.table.selectRow(0)
                self._populate_detail(0)
        finally:
            self._loading = False
        self._schedule()

    def _rebuild_table(self):
        p = self.state.profile
        self.table.blockSignals(True)
        self.table.setRowCount(0)
        self.table.setRowCount(len(p.oscillators))
        for i, o in enumerate(p.oscillators):
            self._make_row(i, o)
        self.table.blockSignals(False)
        self.table.resizeColumnsToContents()

    def _make_row(self, i: int, o: Oscillator):
        from PySide6.QtWidgets import QTableWidgetItem
        on = QCheckBox()
        on.setChecked(o.enabled)
        on.toggled.connect(lambda v, k=i: self._cell(k, "enabled", v))
        self.table.setCellWidget(i, 0, on)
        it = QTableWidgetItem(o.id)
        self.table.setItem(i, 1, it)
        cells = [
            (2, combo(list(FREQUENCY_PRESETS), o.preset), "preset"),
            (3, combo(WAVEFORMS, o.waveform), "waveform"),
            (4, combo(FREQUENCY_MODES, o.frequency_mode), "frequency_mode"),
            (5, dspin(0.001, 1000, o.frequency, 3, 0.1), "frequency"),
            (6, dspin(0, 1, o.amplitude, 5, 0.001), "amplitude"),
            (7, dspin(-360, 360, o.phase_deg, 2, 5), "phase_deg"),
            (8, combo(TARGETS, o.target), "target"),
            (9, combo([r.id for r in self.state.profile.regions], o.region), "region"),
            (10, combo(COMBINE_MODES, o.combine), "combine"),
        ]
        for col, wdg, key in cells:
            if hasattr(wdg, "valueChanged"):
                wdg.valueChanged.connect(lambda v, k=i, kk=key: self._cell(k, kk, v))
            else:
                wdg.currentIndexChanged.connect(lambda _=0, k=i, kk=key, ww=wdg: self._cell(k, kk, ww.currentData()))
            wdg.setFocusPolicy(Qt.StrongFocus)
            self.table.setCellWidget(i, col, wdg)

    def _cell(self, row: int, key: str, value):
        if self._loading:
            return
        p = self.state.profile
        if row >= len(p.oscillators):
            return
        o = p.oscillators[row]
        if key == "preset" and value in FREQUENCY_PRESETS and value != "custom":
            pr = FREQUENCY_PRESETS[value]
            if not pr.contains(o.frequency):
                o.frequency = pr.default
                w = self.table.cellWidget(row, 5)
                w.blockSignals(True)
                w.setValue(o.frequency)
                w.blockSignals(False)
        setattr(o, key, value)
        if self._current_row() == row:
            self._populate_detail(row)
        self._warn_preset_range(o)
        self.state.edited()

    def _warn_preset_range(self, o: Oscillator):
        pr = FREQUENCY_PRESETS.get(o.preset)
        if pr and o.preset != "custom" and o.frequency_mode == "fixed" and not pr.contains(o.frequency):
            win = self.window()
            if hasattr(win, "statusBar"):
                win.statusBar().showMessage(f"{o.id}: {o.frequency:g} Hz is outside the {pr.name} range "
                                            f"({pr.low:g}–{pr.high:g} Hz); preset is only a label.", 6000)

    def _current_row(self) -> int:
        rows = self.table.selectionModel().selectedRows() if self.table.selectionModel() else []
        return rows[0].row() if rows else -1

    def _select_row(self):
        r = self._current_row()
        if r >= 0:
            self._populate_detail(r)
            self._schedule()

    def _populate_detail(self, r: int):
        p = self.state.profile
        if r < 0 or r >= len(p.oscillators):
            return
        o = p.oscillators[r]
        was = self._loading
        self._loading = True
        try:
            f = self.f
            f["label"].setText(o.label)
            f["segment"].setText(o.segment)
            set_combo(f["preset"], o.preset)
            set_combo(f["waveform"], o.waveform)
            f["duty"].setValue(o.duty)
            f["bandlimited"].setChecked(o.bandlimited)
            f["harmonics"].setText(_fmt_pairs(o.harmonics))
            set_combo(f["frequency_mode"], o.frequency_mode)
            for k in ("frequency", "sweep_start_freq", "sweep_end_freq", "glide", "sweep_start_time", "sweep_end_time",
                      "amplitude", "phase_deg", "clock_offset", "clock_rate", "start_time", "fade_in", "fade_out"):
                f[k].setValue(getattr(o, k))
            f["steps"].setText(_fmt_pairs(o.steps))
            set_combo(f["phase_reference"], o.phase_reference)
            set_combo(f["combine"], o.combine)
            set_combo(f["target"], o.target)
            set_combo(f["region"], o.region)
            set_combo(f["fade_shape"], o.fade_shape)
            f["until_end"].setChecked(o.end_time is None)
            f["end_time"].setEnabled(o.end_time is not None)
            f["end_time"].setValue(o.end_time or 0.0)
            f["amplitude_keyframes"].setText(_fmt_pairs(o.amplitude_keyframes))
            self._enable_mode_fields(o)
        finally:
            self._loading = was

    def _enable_mode_fields(self, o: Oscillator):
        sweep = o.frequency_mode in ("linear_sweep", "log_sweep")
        for k in ("sweep_start_freq", "sweep_end_freq", "sweep_start_time", "sweep_end_time"):
            self.f[k].setEnabled(sweep)
        self.f["steps"].setEnabled(o.frequency_mode == "steps")
        self.f["glide"].setEnabled(o.frequency_mode == "steps")
        self.f["frequency"].setEnabled(not sweep)
        self.f["duty"].setEnabled(o.waveform == "square")
        self.f["harmonics"].setEnabled(o.waveform == "composite")

    def _detail_changed(self, *_):
        if self._loading:
            return
        r = self._current_row()
        p = self.state.profile
        if r < 0 or r >= len(p.oscillators):
            return
        o = p.oscillators[r]
        f = self.f
        try:
            o.label = f["label"].text()
            o.segment = f["segment"].text()
            o.preset = f["preset"].currentData()
            o.waveform = f["waveform"].currentData()
            o.duty = f["duty"].value()
            o.bandlimited = f["bandlimited"].isChecked()
            o.harmonics = _parse_pairs(f["harmonics"].text(), 3) or [[1, 1.0, 0.0]]
            o.frequency_mode = f["frequency_mode"].currentData()
            for k in ("frequency", "sweep_start_freq", "sweep_end_freq", "glide", "sweep_start_time", "sweep_end_time",
                      "amplitude", "phase_deg", "clock_offset", "clock_rate", "start_time", "fade_in", "fade_out"):
                setattr(o, k, f[k].value())
            o.steps = _parse_pairs(f["steps"].text(), 2)
            o.phase_reference = f["phase_reference"].currentData()
            o.combine = f["combine"].currentData()
            o.target = f["target"].currentData()
            o.region = f["region"].currentData() or "full"
            o.fade_shape = f["fade_shape"].currentData()
            until = f["until_end"].isChecked()
            f["end_time"].setEnabled(not until)
            o.end_time = None if until else f["end_time"].value()
            o.amplitude_keyframes = _parse_pairs(f["amplitude_keyframes"].text(), 2)
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid value", str(exc))
            return
        self._enable_mode_fields(o)
        self._sync_row(r, o)
        self._warn_preset_range(o)
        self.state.edited()

    def _sync_row(self, r: int, o: Oscillator):
        vals = {2: o.preset, 3: o.waveform, 4: o.frequency_mode, 5: o.frequency, 6: o.amplitude, 7: o.phase_deg,
                8: o.target, 9: o.region, 10: o.combine}
        for col, v in vals.items():
            w = self.table.cellWidget(r, col)
            if w is None:
                continue
            w.blockSignals(True)
            if hasattr(w, "setValue"):
                w.setValue(v)
            else:
                set_combo(w, v)
            w.blockSignals(False)

    # ---------------------------------------------------------------- matrix ops
    def _new_id(self, base="osc") -> str:
        ids = {o.id for o in self.state.profile.oscillators}
        i = 1
        while f"{base}{i}" in ids:
            i += 1
        return f"{base}{i}"

    def add_oscillator(self, preset: str = "custom", **kw):
        pr = FREQUENCY_PRESETS[preset]
        o = Oscillator(id=self._new_id(), preset=preset, frequency=pr.default, **kw)
        self.state.profile.oscillators.append(o)
        if preset != "custom" and preset not in self.state.profile.active_presets:
            self.state.profile.active_presets.append(preset)
            self.preset_checks[preset].blockSignals(True)
            self.preset_checks[preset].setChecked(True)
            self.preset_checks[preset].blockSignals(False)
        self._after_matrix_change(len(self.state.profile.oscillators) - 1)

    def duplicate_oscillator(self):
        r = self._current_row()
        if r < 0:
            return
        o = copy.deepcopy(self.state.profile.oscillators[r])
        o.id = self._new_id()
        self.state.profile.oscillators.insert(r + 1, o)
        self._after_matrix_change(r + 1)

    def remove_oscillator(self):
        r = self._current_row()
        if r < 0:
            return
        del self.state.profile.oscillators[r]
        self._after_matrix_change(min(r, len(self.state.profile.oscillators) - 1))

    def add_rgb_set(self):
        linked = self.rgb_linked.isChecked()
        for ch, f in (("red", 7.0), ("green", 9.0), ("blue", 11.0)):
            o = Oscillator(id=self._new_id(ch[0]), label=f"{ch} channel", preset="alpha",
                           frequency=10.0 if linked else f, amplitude=0.01, target=ch)
            self.state.profile.oscillators.append(o)
        self._after_matrix_change(len(self.state.profile.oscillators) - 1)

    def link_rgb(self):
        r = self._current_row()
        if r < 0:
            return
        src = self.state.profile.oscillators[r]
        for o in self.state.profile.oscillators:
            if o is not src and o.target in ("red", "green", "blue"):
                for k in ("frequency", "frequency_mode", "phase_deg", "waveform", "amplitude", "sweep_start_freq",
                          "sweep_end_freq", "sweep_start_time", "sweep_end_time", "steps", "glide", "start_time",
                          "end_time", "fade_in", "fade_out", "clock_rate", "clock_offset"):
                    setattr(o, k, copy.deepcopy(getattr(src, k)))
        self._after_matrix_change(r)

    def _after_matrix_change(self, select: int):
        self._loading = True
        self._rebuild_table()
        self._loading = False
        if 0 <= select < self.table.rowCount():
            self.table.selectRow(select)
            self._populate_detail(select)
        self.state.edited()

    def _presets_changed(self):
        if self._loading:
            return
        self.state.profile.active_presets = [k for k, cb in self.preset_checks.items() if cb.isChecked()]
        self.state.edited()

    # ---------------------------------------------------------------- regions
    def _reload_region_combo(self):
        c = self.f["region"]
        c.blockSignals(True)
        c.clear()
        for r in self.state.profile.regions:
            c.addItem(r.id, r.id)
        c.blockSignals(False)

    def _rebuild_regions(self):
        self.region_list.blockSignals(True)
        self.region_list.clear()
        for r in self.state.profile.regions:
            self.region_list.addItem(f"{r.id}  ({r.shape})")
        self.region_list.blockSignals(False)
        if self.state.profile.regions:
            self.region_list.setCurrentRow(0)
            self._select_region(0)

    def _pair(self, key):
        from PySide6.QtWidgets import QDoubleSpinBox
        return self.r[key].findChildren(QDoubleSpinBox)

    def _select_region(self, i: int):
        regs = self.state.profile.regions
        if i < 0 or i >= len(regs):
            return
        g = regs[i]
        was = self._loading
        self._loading = True
        try:
            self.r["id"].setText(g.id)
            set_combo(self.r["shape"], g.shape)
            a, b = self._pair("xy")
            a.setValue(g.x), b.setValue(g.y)
            a, b = self._pair("wh")
            a.setValue(g.w), b.setValue(g.h)
            a, b = self._pair("cxy")
            a.setValue(g.cx), b.setValue(g.cy)
            a, b = self._pair("grad")
            a.setValue(g.gradient_start), b.setValue(g.gradient_end)
            for k in ("radius", "border", "center_fraction", "gradient_angle_deg", "feather", "weight"):
                self.r[k].setValue(getattr(g, k))
            set_combo(self.r["gradient_type"], g.gradient_type)
            self.r["invert"].setChecked(g.invert)
            self.mask_path.setText(g.mask_path)
            self.r["id"].setEnabled(g.id != "full")
        finally:
            self._loading = was
        self._update_mask_preview()

    def _region_changed(self, *_):
        if self._loading:
            return
        i = self.region_list.currentRow()
        regs = self.state.profile.regions
        if i < 0 or i >= len(regs):
            return
        g = regs[i]
        new_id = self.r["id"].text().strip() or g.id
        if new_id != g.id:
            if any(r.id == new_id for r in regs):
                QMessageBox.warning(self, "Region", f"Region id '{new_id}' already exists.")
                self.r["id"].setText(g.id)
                return
            for o in self.state.profile.oscillators:
                if o.region == g.id:
                    o.region = new_id
            g.id = new_id
        g.shape = self.r["shape"].currentData()
        g.x, g.y = (s.value() for s in self._pair("xy"))
        g.w, g.h = (s.value() for s in self._pair("wh"))
        g.cx, g.cy = (s.value() for s in self._pair("cxy"))
        g.gradient_start, g.gradient_end = (s.value() for s in self._pair("grad"))
        for k in ("radius", "border", "center_fraction", "gradient_angle_deg", "feather", "weight"):
            setattr(g, k, self.r[k].value())
        g.gradient_type = self.r["gradient_type"].currentData()
        g.invert = self.r["invert"].isChecked()
        g.mask_path = self.mask_path.text().strip()
        self.region_list.item(i).setText(f"{g.id}  ({g.shape})")
        self._refresh_region_refs()
        self._update_mask_preview()
        self.state.edited()

    def _refresh_region_refs(self):
        ids = [r.id for r in self.state.profile.regions]
        self._reload_region_combo()
        r = self._current_row()
        for row in range(self.table.rowCount()):
            w = self.table.cellWidget(row, 9)
            if w is None:
                continue
            w.blockSignals(True)
            w.clear()
            for k in ids:
                w.addItem(k, k)
            set_combo(w, self.state.profile.oscillators[row].region)
            w.blockSignals(False)
        if r >= 0:
            self._populate_detail(r)

    def _browse_mask(self):
        p, _ = QFileDialog.getOpenFileName(self, "Custom mask", "", "Images / arrays (*.png *.jpg *.bmp *.tif *.npy)")
        if p:
            self.mask_path.setText(p)
            self._region_changed()

    def add_region(self):
        regs = self.state.profile.regions
        i = 1
        while any(r.id == f"region{i}" for r in regs):
            i += 1
        regs.append(Region(id=f"region{i}", shape="circle"))
        self._rebuild_regions()
        self.region_list.setCurrentRow(len(regs) - 1)
        self._refresh_region_refs()
        self.state.edited()

    def duplicate_region(self):
        i = self.region_list.currentRow()
        regs = self.state.profile.regions
        if i < 0:
            return
        g = copy.deepcopy(regs[i])
        k = 1
        while any(r.id == f"{g.id}_{k}" for r in regs):
            k += 1
        g.id = f"{g.id}_{k}"
        regs.append(g)
        self._rebuild_regions()
        self.region_list.setCurrentRow(len(regs) - 1)
        self._refresh_region_refs()
        self.state.edited()

    def remove_region(self):
        i = self.region_list.currentRow()
        regs = self.state.profile.regions
        if i < 0 or regs[i].id == "full":
            QMessageBox.information(self, "Region", "The 'full' region cannot be removed.")
            return
        rid = regs[i].id
        used = [o.id for o in self.state.profile.oscillators if o.region == rid]
        if used:
            QMessageBox.warning(self, "Region in use", f"Region '{rid}' is used by: {', '.join(used)}.")
            return
        del regs[i]
        self._rebuild_regions()
        self._refresh_region_refs()
        self.state.edited()

    def _update_mask_preview(self):
        i = self.region_list.currentRow()
        regs = self.state.profile.regions
        if i < 0 or i >= len(regs):
            return
        rd = self.state.reader
        h, w = (rd.h, rd.w) if rd is not None else (180, 320)
        try:
            m = region_mask(regs[i], h, w)
        except Exception as exc:
            self.lbl_cov.setText(f"Mask error: {exc}")
            return
        if rd is not None:
            try:
                base = rd.frame(0) * 0.6
            except Exception:
                base = np.full((h, w, 3), 0.15, np.float32)
        else:
            base = np.full((h, w, 3), 0.15, np.float32)
        self.mask_view.set_frame(base)
        self.mask_view.set_overlay(m)
        self.lbl_cov.setText(f"Weighted coverage: {m.mean():.1%} of the frame "
                             f"(safety limit {self.state.profile.safety.max_spatial_coverage:.0%}).")

    # ---------------------------------------------------------------- colour / preservation / safety
    def _color_changed(self):
        if self._loading:
            return
        self.state.profile.modulation.domain = self.domain.currentData()
        self.state.profile.modulation.application = self.application.currentData()
        self.state.edited()

    def _pres_changed(self, *_):
        if self._loading:
            return
        ps = self.state.profile.preservation
        ps.strength = self.strength.value() / 100.0
        self.lbl_strength.setText(f"{ps.strength:.2f}")
        for k, wdg in self.p.items():
            setattr(ps, k, wdg.isChecked() if isinstance(wdg, QCheckBox) else wdg.value())
        self.state.edited()

    def _safety_changed(self, *_):
        if self._loading:
            return
        sf = self.state.profile.safety
        ov = self.s["override_amplitude_cap"]
        if ov.isChecked() and not sf.override_amplitude_cap:
            r = QMessageBox.warning(self, "Override amplitude cap",
                                    "Overriding the amplitude cap allows larger, potentially visible and hazardous "
                                    "modulation. The override is recorded in every report.\n\nEnable the override?",
                                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if r != QMessageBox.Yes:
                ov.blockSignals(True)
                ov.setChecked(False)
                ov.blockSignals(False)
        for k, wdg in self.s.items():
            v = wdg.isChecked() if isinstance(wdg, QCheckBox) else wdg.value()
            if k == "max_flashes_per_second":
                v = int(v)
            setattr(sf, k, v)
        self.state.edited()

    def _fps_changed(self, *_):
        if self._loading:
            return
        txt = self.out_fps.currentText().strip()
        try:
            if txt.lower() != "source":
                parse_fps(txt)
        except Exception:
            return
        self.state.profile.timeline.output_fps = txt
        self.state.profile.timeline.display_refresh_hz = self.disp_hz.value()
        self.state.edited()

    # ---------------------------------------------------------------- live analysis
    def _schedule(self, *_):
        self._plot_timer.start(120)

    def showEvent(self, e):
        super().showEvent(e)
        self._schedule()
        if self.state.profile.timeline.output_fps != self.out_fps.currentText():
            self._loading = True
            self.out_fps.setCurrentText(str(self.state.profile.timeline.output_fps))
            self._loading = False

    def _fps_duration(self):
        p = self.state.profile
        info = self.state.source_info
        src_fps = info.fps if info else None
        try:
            fps = float(parse_fps(p.timeline.output_fps, src_fps if src_fps else parse_fps("30")))
        except Exception:
            fps = 30.0
        if info:
            end = p.timeline.end if p.timeline.end is not None else info.duration
            dur = max(0.1, end - p.timeline.start)
        else:
            dur = 10.0
        return fps, dur

    def _update_analysis(self):
        if not self.isVisible():
            return
        p = self.state.profile
        fps, dur = self._fps_duration()
        nyq = fps / 2
        self.lbl_nyq.setText(f"fs = {fps:g} FPS   Nyquist = {nyq:g} Hz   duration = {dur:.3f} s   "
                             f"resolution 1/T = {1 / dur:.4g} Hz")
        oscs = p.enabled_oscillators()
        r = self._current_row()
        sel = p.oscillators[r] if 0 <= r < len(p.oscillators) else None
        shown = oscs if self.show_all.isChecked() else ([sel] if sel is not None else [])
        self.wave_plot.clear()
        self.spec_plot.clear()
        self.wave_plot.addItem(pg.InfiniteLine(0, angle=0, pen=pg.mkPen(theme.LINE)))
        span = min(self.span.value(), dur)
        tc = np.linspace(0, span, 4000)
        n = max(2, int(round(dur * fps)))
        ts = np.arange(n) / fps
        for k, o in enumerate(shown):
            col = theme.PALETTE[k % len(theme.PALETTE)]
            try:
                c = evaluate(o, tc, fps, dur, p.safety)
                s = evaluate(o, ts, fps, dur, p.safety)
            except Exception as exc:
                self.wave_plot.setTitle(f"<span style='color:{theme.BAD}'>{exc}</span>")
                continue
            self.wave_plot.plot(tc, c.value, pen=pg.mkPen(col, width=1.2), name=f"{o.id} continuous")
            m = ts <= span
            self.wave_plot.plot(ts[m], s.value[m], pen=None, symbol="o", symbolSize=5, symbolBrush=col,
                                symbolPen=None, name=f"{o.id} @ {fps:g} FPS")
            self.wave_plot.plot(ts[m], s.value[m], pen=pg.mkPen(col, width=1, style=Qt.DashLine), stepMode=None)
            if n >= 8:
                from ..core.spectral import amplitude_spectrum
                sp_ = amplitude_spectrum(s.value, fps, "hann")
                self.spec_plot.plot(sp_.freqs, np.maximum(sp_.amp, 1e-7), pen=pg.mkPen(col, width=1.2), name=o.id)
        self.spec_plot.addItem(pg.InfiniteLine(nyq, angle=90, pen=pg.mkPen(theme.BAD, style=Qt.DashLine),
                                               label="Nyquist", labelOpts={"color": theme.BAD, "position": 0.9}))
        self.wave_plot.setTitle(f"<span style='color:{theme.TEXT};font-size:9pt'>Waveform: continuous (line) vs "
                                f"sampled at {fps:g} FPS (dots)</span>")
        # sampling + safety lists
        self.samp_list.clear()
        try:
            info = self.state.source_info
            rep = analyze_sampling(p, fps, dur, bool(info and info.is_vfr), float(info.fps) if info else None)
            for msg in rep.messages:
                it = QListWidgetItem(f"[{msg.severity}] {msg.oscillator}: {msg.text}")
                it.setForeground(QColor({"error": theme.BAD, "warning": theme.WARN}.get(msg.severity, theme.MUTED)))
                self.samp_list.addItem(it)
            if not rep.messages:
                it = QListWidgetItem("All oscillators are representable at this frame rate.")
                it.setForeground(QColor(theme.OK))
                self.samp_list.addItem(it)
            if rep.recommendations:
                txt = ", ".join(f"{d['fps']} FPS ({d['samples_per_cycle']:g} spc{', display-compatible' if d['display_compatible'] else ''})"
                                for d in rep.recommendations[:4])
                it = QListWidgetItem(f"Recommended output rates: {txt}")
                it.setForeground(QColor(theme.ACCENT))
                self.samp_list.addItem(it)
        except Exception as exc:
            self.samp_list.addItem(f"Validation error: {exc}")
        self.safety_list.clear()
        try:
            sa = assess_configuration(p, fps, dur)
            for i in sa.issues:
                it = QListWidgetItem(f"[{i.severity}] {i.oscillator}: {i.text}")
                it.setForeground(QColor({"hazard": theme.BAD, "warning": theme.WARN}.get(i.severity, theme.MUTED)))
                self.safety_list.addItem(it)
            it = QListWidgetItem(f"Predicted peak-to-peak luminance excursion {sa.predicted_peak_to_peak_luminance:.4f}; "
                                 f"modulated coverage {sa.coverage:.0%}; "
                                 f"{'HAZARDOUS' if sa.hazardous else 'no hazard classification'}.")
            it.setForeground(QColor(theme.BAD if sa.hazardous else theme.OK))
            self.safety_list.addItem(it)
        except Exception as exc:
            self.safety_list.addItem(f"Assessment error: {exc}")
