"""Analysis workspace: verification results, synchronised time/frequency plots, frame inspection."""

from __future__ import annotations

import logging
import os
import webbrowser
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QFileDialog, QGridLayout, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
                               QMessageBox, QProgressBar, QPushButton, QSlider, QSplitter, QTableWidget, QTabWidget,
                               QVBoxLayout, QWidget)

from ..core import spectral as sp
from ..core.config import WINDOWS
from ..core.media import RandomAccessReader, probe
from ..core.pipeline import load_experiment, reverify
from ..core.recovery import pixel_trajectory
from ..core.timeline import plan_output
from . import theme
from .widgets import FrameView, check, combo, dspin, fill_table, heat_lut, muted, set_combo
from .workers import Worker, start_worker

log = logging.getLogger(__name__)
LAYERS = ("intended", "limited", "applied", "recovered", "residual", "background")


class AnalysisWorkspace(QWidget):
    def __init__(self, state, parent=None):
        super().__init__(parent)
        self.state = state
        self.ex: dict | None = None
        self.ver: dict | None = None
        self._export_reader = None
        self._cursor_lock = False

        root = QVBoxLayout(self)
        # ---------------------------------------------------------------- top bar
        top = QHBoxLayout()
        b_open = QPushButton("Open experiment…")
        b_open.setObjectName("primary")
        b_open.clicked.connect(self.open_dialog)
        self.lbl_exp = muted("No experiment loaded. Run one from the Export workspace or open an experiment folder.")
        self.lbl_status = QLabel("")
        self.win = combo(WINDOWS, "hann")
        self.win.currentIndexChanged.connect(self._replot_spectrum)
        self.ref = combo(["source", "control"])
        b_rev = QPushButton("Re-verify export")
        b_rev.clicked.connect(self._reverify)
        b_ext = QPushButton("Import optical measurement…")
        b_ext.clicked.connect(self._external)
        b_rep = QPushButton("Open HTML report")
        b_rep.clicked.connect(self._open_report)
        self.prog = QProgressBar()
        self.prog.setMaximumWidth(160)
        self.prog.setVisible(False)
        top.addWidget(b_open)
        top.addWidget(self.lbl_exp, 1)
        top.addWidget(self.lbl_status)
        for w in (QLabel("Window"), self.win, QLabel("Reference"), self.ref, b_rev, b_ext, b_rep, self.prog):
            top.addWidget(w)
        root.addLayout(top)

        main = QSplitter(Qt.Horizontal)
        root.addWidget(main, 1)

        # ---------------------------------------------------------------- left: tables
        self.tables = QTabWidget()
        self.t_osc = QTableWidget()
        self.t_int = QTableWidget()
        self.t_probe = QTableWidget()
        self.t_vis = QTableWidget()
        self.l_anom = QListWidget()
        self.l_anom.setWordWrap(True)
        self.t_ext = QTableWidget()
        for t in (self.t_osc, self.t_int, self.t_probe, self.t_vis, self.t_ext):
            t.verticalHeader().setVisible(False)
        self.tables.addTab(self.t_osc, "Intended vs recovered")
        self.tables.addTab(self.t_int, "Signal integrity")
        self.tables.addTab(self.t_probe, "Probes")
        self.tables.addTab(self.t_vis, "Visual preservation")
        self.tables.addTab(self.l_anom, "Anomalies")
        self.tables.addTab(self.t_ext, "External")
        self.t_osc.itemSelectionChanged.connect(self._osc_selected)
        main.addWidget(self.tables)

        # ---------------------------------------------------------------- right: plots
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        pr = QHBoxLayout()
        self.probe = combo([])
        self.probe.currentIndexChanged.connect(self._replot)
        pr.addWidget(QLabel("Probe"))
        pr.addWidget(self.probe, 1)
        self.layer_cb = {}
        for k in LAYERS:
            cb = check(k, k in ("intended", "applied", "recovered", "residual"))
            cb.toggled.connect(self._replot)
            pr.addWidget(cb)
            self.layer_cb[k] = cb
        self.chk_zero = check("remove DC", True)
        self.chk_zero.toggled.connect(self._replot)
        pr.addWidget(self.chk_zero)
        rl.addLayout(pr)

        self.time_plot = theme.style_plot(pg.PlotWidget(), "Intended / applied / recovered (drag cursor; shaded = spectrum range)",
                                          "component Δ", "t (s)")
        self.cursor = pg.InfiniteLine(0, angle=90, movable=True, pen=pg.mkPen(theme.ACCENT, width=1.5))
        self.cursor.sigPositionChanged.connect(self._cursor_moved)
        self.range = pg.LinearRegionItem(brush=pg.mkBrush(79, 195, 247, 25))
        self.range.sigRegionChangeFinished.connect(self._replot_spectrum)
        self.spec_plot = theme.style_plot(pg.PlotWidget(), "Amplitude spectrum of the selected range", "amplitude", "f (Hz)")
        self.spec_plot.setLogMode(False, True)
        self.lbl_spec = muted("")
        vs = QSplitter(Qt.Vertical)
        vs.addWidget(self.time_plot)
        sw = QWidget()
        swl = QVBoxLayout(sw)
        swl.setContentsMargins(0, 0, 0, 0)
        swl.addWidget(self.spec_plot)
        swl.addWidget(self.lbl_spec)
        vs.addWidget(sw)

        self.sub = QTabWidget()
        self.chan_plot = theme.style_plot(pg.PlotWidget(), "Per-channel recovered modulation (region of probe)", "Δ", "t (s)")
        self.sgram = pg.PlotWidget()
        theme.style_plot(self.sgram, "Spectrogram of recovered signal (sweep visualisation)", "f (Hz)", "t (s)")
        self.sgram_img = pg.ImageItem()
        self.sgram.addItem(self.sgram_img)
        self.sgram_curve = self.sgram.plot(pen=pg.mkPen(theme.WARN, width=1.2, style=Qt.DashLine), name="intended f(t)")
        self.phase_plot = theme.style_plot(pg.PlotWidget(), "Windowed phase deviation / preservation retention", "", "t (s)")
        self.sub.addTab(self.chan_plot, "Channels")
        self.sub.addTab(self.sgram, "Spectrogram")
        self.sub.addTab(self.phase_plot, "Phase && retention")
        self.sub.addTab(self._build_inspector(), "Frame inspector")
        self.ext_plot = theme.style_plot(pg.PlotWidget(), "Measurement layers (normalised, lag-corrected)", "z-score", "t (s)")
        self.sub.addTab(self.ext_plot, "Optical layers")
        vs.addWidget(self.sub)
        vs.setSizes([300, 220, 300])
        rl.addWidget(vs, 1)
        for p in (self.chan_plot, self.phase_plot):
            p.setXLink(self.time_plot)
        main.addWidget(right)
        main.setStretchFactor(0, 2)
        main.setStretchFactor(1, 3)
        main.setSizes([620, 980])

        state.experiment_loaded.connect(self.load_experiment)
        state.frame_changed.connect(self._frame_from_state)

    # ======================================================================== inspector
    def _build_inspector(self) -> QWidget:
        w = QWidget()
        g = QGridLayout(w)
        self.fv_exp = FrameView("EXPORT")
        self.fv_diff = FrameView("|EXPORT - REFERENCE|")
        self.fv_exp.vb.setXLink(self.fv_diff.vb)
        self.fv_exp.vb.setYLink(self.fv_diff.vb)
        self.fv_diff.clicked.connect(self._pixel_clicked)
        self.fv_exp.clicked.connect(self._pixel_clicked)
        self.frame_slider = QSlider(Qt.Horizontal)
        self.frame_slider.valueChanged.connect(self._slider_frame)
        self.heat_gain = dspin(1, 1000, 60, 0, 10, " ×")
        self.heat_gain.valueChanged.connect(lambda: self._show_frame(self.frame_slider.value()))
        self.lbl_frame = QLabel("--")
        self.lbl_frame.setObjectName("value")
        self.traj_plot = theme.style_plot(pg.PlotWidget(), "Pixel trajectory (click a pixel)", "value", "t (s)")
        self.traj_plot.setXLink(self.time_plot)
        frames = QSplitter(Qt.Horizontal)
        frames.addWidget(self.fv_exp)
        frames.addWidget(self.fv_diff)
        row = QHBoxLayout()
        row.addWidget(self.frame_slider, 1)
        row.addWidget(QLabel("Heatmap gain"))
        row.addWidget(self.heat_gain)
        row.addWidget(self.lbl_frame)
        rw = QWidget()
        rw.setLayout(row)
        top = QWidget()
        tl = QVBoxLayout(top)
        tl.setContentsMargins(0, 0, 0, 0)
        tl.addWidget(frames, 1)
        tl.addWidget(rw)
        vs = QSplitter(Qt.Vertical)
        vs.addWidget(top)
        vs.addWidget(self.traj_plot)
        vs.setSizes([260, 200])
        g.addWidget(vs, 0, 0)
        return w

    # ======================================================================== loading
    def open_dialog(self):
        d = QFileDialog.getExistingDirectory(self, "Open experiment directory")
        if d:
            try:
                self.state.set_experiment(load_experiment(d))
            except Exception as exc:
                QMessageBox.critical(self, "Cannot open experiment", str(exc))

    def load_experiment(self, ex: dict):
        self.ex = ex
        self.ver = ex["summary"]["verification"]
        s = ex["summary"]
        self.lbl_exp.setText(f"{s.get('name')}  ·  {s.get('experiment_id')}  ·  {ex['directory']}")
        self._set_status(self.ver.get("overall_status", "?"))
        sig = ex["signals"]
        self.t = sig["times"]
        self.fs = float(s["sampling"]["fps"])
        set_combo(self.win, self.ver.get("settings", {}).get("window", "hann"))
        set_combo(self.ref, self.ver.get("settings", {}).get("reference", "source"))
        self.probe.blockSignals(True)
        self.probe.clear()
        desc = list(sig.get("probe_desc", sig["probe_ids"]))
        for pid, d in zip(sig["probe_ids"], desc):
            self.probe.addItem(f"{pid}   ({d})", pid)
        self.probe.blockSignals(False)
        if self._export_reader is not None:
            self._export_reader.close()
        try:
            self._export_reader = RandomAccessReader(str(ex["output_video"]), max_width=640)
        except Exception as exc:
            self._export_reader = None
            log.warning("Export preview unavailable: %s", exc)
        self.frame_slider.blockSignals(True)
        self.frame_slider.setRange(0, len(self.t) - 1)
        self.frame_slider.blockSignals(False)
        self._fill_tables()
        self.range.setRegion((float(self.t[0]), float(self.t[-1])))
        self._replot()
        self._show_frame(0)
        self.traj_plot.clear()
        ext = s.get("external_measurement")
        if ext and not ext.get("error"):
            self._fill_external(ext)

    def _set_status(self, st: str):
        col = theme.STATUS_COLORS.get(st.split(" ")[0] if not st.startswith("NOT") else st, theme.MUTED)
        if st.startswith("CONTROL"):
            col = theme.OK if "NO MODULATION" in st else theme.BAD
        self.lbl_status.setText(f"<b style='color:{col}'>&nbsp;{st}&nbsp;</b>")

    def _fill_tables(self):
        ver = self.ver
        rows = []
        for o in ver.get("oscillators", []):
            rows.append([o.get("oscillator"), o.get("probe"), o.get("status"),
                         o.get("requested_frequency_hz"), o.get("recovered_frequency_text") or "NA",
                         o.get("frequency_deviation_hz"), o.get("expected_amplitude"), o.get("recovered_amplitude"),
                         None if o.get("amplitude_error") is None else round(100 * o["amplitude_error"], 3),
                         o.get("phase_deviation_deg"), o.get("phase_track_std_deg"), o.get("gain_limited_vs_intended"),
                         o.get("gain_quantised_vs_limited"), o.get("gain_recovered_vs_applied"), o.get("thd_recovered"),
                         o.get("thd_intended"), o.get("signal_to_background_db"), o.get("z"),
                         "; ".join(o.get("causes", []))])
        fill_table(self.t_osc, ["Osc", "Probe", "Status", "Requested f", "Recovered f", "Δf (Hz)", "Exp. amp",
                                "Rec. amp", "Amp err %", "Δφ °", "σφ °", "Preserv. gain",
                                "Quant. gain", "Codec gain", "THD rec", "THD int", "SBR dB", "z", "Causes"], rows,
                   theme.STATUS_COLORS)
        w = ver.get("integrity_weights", {})
        rows = [[o.get("oscillator")] + [(o.get("integrity") or {}).get(k) for k in w] + [o.get("integrity_aggregate")]
                for o in ver.get("oscillators", [])]
        fill_table(self.t_int, ["Osc"] + [f"{k.replace('_', ' ')} (w={v})" for k, v in w.items()] + ["Aggregate"], rows)
        rows = [[p["id"], p.get("intended_rms"), p.get("applied_rms"), p.get("recovered_rms"),
                 p.get("correlation_intended_recovered"), p.get("residual_rms_normalised"),
                 p.get("compression_deviation_normalised"), p.get("preservation_deviation_normalised"), p.get("snr_db"),
                 p.get("noise_floor_amplitude"), p.get("frequency_resolution_hz"),
                 len(p.get("unexpected_components", [])), len(p.get("crosstalk", [])),
                 (p.get("absence_check") or {}).get("result", "")] for p in ver.get("probes", [])]
        fill_table(self.t_probe, ["Probe", "Int. RMS", "App. RMS", "Rec. RMS", "Corr", "Resid (norm)", "Compr. dev",
                                  "Preserv. dev", "SNR dB", "Noise floor", "Res. Hz", "Unexpected", "Crosstalk",
                                  "Absence check"], rows)
        vm = dict(self.ex["summary"].get("visual_metrics", {}) if self.ex else {})
        vm.update({f"preservation.{k}": v for k, v in (self.ex["summary"].get("preservation", {}) if self.ex else {}).items()})
        fill_table(self.t_vis, ["Metric", "Value"], [[k, v] for k, v in vm.items()])
        self.l_anom.clear()
        for a in ver.get("notes", []):
            self.l_anom.addItem(a)
        for a in ver.get("anomalies", []):
            it = QListWidgetItem(a)
            it.setForeground(QColor(theme.WARN))
            self.l_anom.addItem(it)
        for e in (self.ex["summary"].get("events", []) if self.ex else []):
            self.l_anom.addItem(e)
        for t in (self.t_osc, self.t_int, self.t_probe, self.t_vis):
            t.resizeColumnsToContents()

    def _osc_selected(self):
        rows = self.t_osc.selectionModel().selectedRows()
        if not rows:
            r = self.t_osc.currentRow()
        else:
            r = rows[0].row()
        it = self.t_osc.item(r, 1)
        if it is not None:
            set_combo(self.probe, it.text())

    # ======================================================================== plots
    def _series(self, pid: str) -> dict:
        sig = self.ex["signals"]
        j = list(sig["probe_ids"]).index(pid)
        out = {}
        for k in ("intended", "limited", "applied", "recovered", "background"):
            if k in sig:
                out[k] = np.asarray(sig[k][:, j], float)
        if "recovered" in out:
            off = np.nanmean(out["recovered"] - out["intended"])
            out["residual"] = out["recovered"] - out["intended"] - off
            if self.chk_zero.isChecked():
                out["recovered"] = out["recovered"] - off
        if "background" in out and self.chk_zero.isChecked():
            out["background"] = out["background"] - np.nanmean(out["background"])
        return out

    def _replot(self):
        if self.ex is None or self.probe.currentData() is None:
            return
        pid = self.probe.currentData()
        s = self._series(pid)
        self.time_plot.clear()
        for k in LAYERS:
            if k in s and self.layer_cb[k].isChecked():
                self.time_plot.plot(self.t, s[k], pen=pg.mkPen(theme.SERIES[k], width=1.3,
                                    style=Qt.DashLine if k in ("applied", "limited") else Qt.SolidLine), name=k)
        self.time_plot.addItem(self.cursor)
        self.time_plot.addItem(self.range)
        self._replot_channels(pid)
        self._replot_spectrum()
        self._replot_sgram(pid, s)
        self._replot_phase(pid)

    def _replot_spectrum(self):
        if self.ex is None or self.probe.currentData() is None:
            return
        pid = self.probe.currentData()
        s = self._series(pid)
        lo, hi = self.range.getRegion()
        m = (self.t >= lo) & (self.t <= hi)
        if m.sum() < 8:
            return
        self.spec_plot.clear()
        win = self.win.currentData()
        res = None
        # recovered is drawn last so it stays visible on top of overlapping layers
        for k, col in (("background", theme.SERIES["background"]), ("applied", theme.SERIES["applied"]),
                       ("intended", theme.SERIES["intended"]), ("recovered", theme.SERIES["recovered"])):
            if k not in s or (k != "recovered" and not self.layer_cb[k].isChecked()):
                continue
            x = s[k][m]
            x = np.where(np.isfinite(x), x, np.nanmean(x) if np.isfinite(x).any() else 0)
            spec = sp.amplitude_spectrum(x, self.fs, win)
            res = spec
            floor = max(1e-9, float(np.nanmax(spec.amp)) * 1e-6)
            self.spec_plot.plot(spec.freqs, np.maximum(spec.amp, floor), pen=pg.mkPen(col, width=1.2), name=k)
        for o in self.ver.get("oscillators", []):
            if o.get("probe") == pid and isinstance(o.get("expected_sampled_frequency_hz"), (int, float)):
                f = o["expected_sampled_frequency_hz"]
                self.spec_plot.addItem(pg.InfiniteLine(f, angle=90, pen=pg.mkPen(theme.WARN, style=Qt.DotLine),
                                                       label=f"{o['oscillator']} {f:g} Hz",
                                                       labelOpts={"color": theme.WARN, "position": 0.92}))
        self.spec_plot.addItem(pg.InfiniteLine(self.fs / 2, angle=90, pen=pg.mkPen(theme.BAD, style=Qt.DashLine),
                                               label="Nyquist", labelOpts={"color": theme.BAD, "position": 0.8}))
        if res is not None:
            self.lbl_spec.setText(f"Range {lo:.3f}–{hi:.3f} s ({int(m.sum())} frames): Rayleigh resolution "
                                  f"{res.rayleigh_resolution:.4g} Hz, ENBW {res.enbw_hz:.4g} Hz, window {win}. "
                                  f"Frequencies closer than the resolution cannot be separated.")

    def _replot_channels(self, pid: str):
        self.chan_plot.clear()
        sig = self.ex["signals"]
        region = pid.split("@", 1)[1] if "@" in pid else "full"
        ids = list(sig["probe_ids"])
        for ch in ("red", "green", "blue", "luma"):
            key = f"{ch}@{region}"
            if key in ids:
                j = ids.index(key)
                r = sig["recovered"][:, j]
                self.chan_plot.plot(self.t, r - np.nanmean(r), pen=pg.mkPen(theme.SERIES[ch], width=1.1), name=ch)
        self.chan_plot.addItem(pg.InfiniteLine(self.cursor.value(), angle=90, pen=pg.mkPen(theme.ACCENT)))

    def _replot_sgram(self, pid: str, s: dict):
        x = s.get("recovered")
        if x is None or len(x) < 32:
            return
        x = np.where(np.isfinite(x), x, 0)
        f, tt, S = sp.spectrogram(x, self.fs, seg_seconds=max(0.5, min(2.0, len(x) / self.fs / 8)))
        img = np.log10(np.maximum(S, 1e-9))
        self.sgram_img.setImage(img, autoLevels=True)
        self.sgram_img.setLookupTable(heat_lut())
        dt = tt[1] - tt[0] if len(tt) > 1 else 1
        df = f[1] - f[0] if len(f) > 1 else 1
        from PySide6.QtCore import QRectF
        self.sgram_img.setRect(QRectF(float(tt[0] - dt / 2), float(f[0] - df / 2), float(dt * len(tt)), float(df * len(f))))
        sig = self.ex["signals"]
        if "osc_freq" in sig and sig["osc_freq"].size:
            from ..core.sampling import alias_frequency
            ids = list(sig["osc_ids"])
            for o in self.ver.get("oscillators", []):
                if o.get("probe") == pid and o["oscillator"] in ids:
                    k = ids.index(o["oscillator"])
                    ff = np.array([alias_frequency(v, self.fs) for v in sig["osc_freq"][:, k]])
                    self.sgram_curve.setData(self.t, ff)
                    break
        self.sgram.autoRange()

    def _replot_phase(self, pid: str):
        self.phase_plot.clear()
        for o in self.ver.get("oscillators", []):
            trk = o.get("phase_track")
            if o.get("probe") == pid and trk and trk.get("t"):
                self.phase_plot.plot(trk["t"], trk["deviation_deg"], pen=pg.mkPen(theme.SERIES["limited"], width=1.3),
                                     symbol="o", symbolSize=4, name=f"{o['oscillator']} Δφ (deg)")
        sig = self.ex["signals"]
        if "retention" in sig and len(sig["retention"]):
            r = sig["retention"]
            self.phase_plot.plot(self.t[:len(r)], r * 10, pen=pg.mkPen(theme.SERIES["applied"]), name="retention ×10")
        if "flash_area" in sig and len(sig["flash_area"]):
            fa = sig["flash_area"]
            self.phase_plot.plot(self.t[:len(fa)], fa * 100, pen=pg.mkPen(theme.BAD), name="flash area %")

    # ======================================================================== cursor + frames
    def _cursor_moved(self):
        if self._cursor_lock or self.ex is None:
            return
        i = int(np.clip(np.searchsorted(self.t, self.cursor.value()), 0, len(self.t) - 1))
        self._cursor_lock = True
        self.frame_slider.setValue(i)
        self._cursor_lock = False
        self.state.frame_changed.emit(i)

    def _slider_frame(self, i: int):
        if self.ex is None:
            return
        if not self._cursor_lock:
            self._cursor_lock = True
            self.cursor.setValue(float(self.t[i]))
            self._cursor_lock = False
        self._show_frame(i)

    def _frame_from_state(self, i: int):
        if self.ex is not None and self.frame_slider.value() != i:
            self.frame_slider.setValue(i)

    def _show_frame(self, i: int):
        if self.ex is None or self._export_reader is None:
            return
        try:
            e = self._export_reader.frame(i)
        except Exception as exc:
            self.lbl_frame.setText(f"decode error: {exc}")
            return
        ref = self._reference_frame(i, e.shape)
        self.fv_exp.set_frame(e)
        if ref is not None:
            d = np.abs(e - ref).mean(axis=2) * self.heat_gain.value()
            self.fv_diff.set_frame(np.clip(d, 0, 1), lut=heat_lut())
            self.lbl_frame.setText(f"frame {i}  t={self.t[i]:.3f}s  mean|Δ|={np.abs(e - ref).mean() * 255:.3f} cv  "
                                   f"max|Δ|={np.abs(e - ref).max() * 255:.1f} cv")
        else:
            self.lbl_frame.setText(f"frame {i}  t={self.t[i]:.3f}s  (reference unavailable)")

    def _reference_frame(self, i: int, shape):
        rd = self.state.reader
        prof = self.ex["profile"]
        if rd is None or rd.path != prof.source_path:
            if not Path(prof.source_path).exists():
                return None
            try:
                self.state.load_source(prof.source_path, emit_profile=False)
                rd = self.state.reader
            except Exception:
                return None
        st = self.ex["signals"]["source_times"][i]
        f = rd.frame(rd.index_at(float(st)))
        if f.shape[:2] != shape[:2]:
            yi = (np.arange(shape[0]) * f.shape[0] / shape[0]).astype(int)
            xi = (np.arange(shape[1]) * f.shape[1] / shape[1]).astype(int)
            f = f[yi][:, xi]
        return f

    def _pixel_clicked(self, x: int, y: int):
        if self.ex is None or self._export_reader is None:
            return
        prof = self.ex["profile"]
        plan = self.ex["summary"]["output"]["plan"]
        sx = plan["width"] / self._export_reader.w
        sy = plan["height"] / self._export_reader.h
        px, py = int(x * sx), int(y * sy)
        self.fv_exp.set_marker(x, y)
        self.fv_diff.set_marker(x, y)
        self.traj_plot.setTitle(f"Pixel ({px},{py}) at output resolution — decoding…")
        try:
            info = probe(prof.source_path)
            pl = plan_output(info, prof.timeline, prof.encoding)
        except Exception as exc:
            QMessageBox.warning(self, "Trajectory", str(exc))
            return
        wk = Worker(pixel_trajectory, str(self.ex["output_video"]), pl, info, px, py,
                    ("red", "green", "blue", "luma"), 0, prof.encoding.bit_depth)
        self._traj_px = (px, py)
        # bound methods (not lambdas) so Qt delivers results on the GUI thread
        wk.progress.connect(self._progress)
        wk.finished.connect(self._show_traj)
        wk.failed.connect(self._worker_failed)
        start_worker(self, wk)

    def _worker_failed(self, msg: str, tb: str):
        self.prog.setVisible(False)
        log.error(tb)
        QMessageBox.warning(self, "Background task failed", msg)

    def _show_traj(self, r: dict):
        px, py = self._traj_px
        self.prog.setVisible(False)
        self.traj_plot.clear()
        for k, c in enumerate(r["components"]):
            col = theme.SERIES.get(c, theme.PALETTE[k])
            self.traj_plot.plot(r["times"], r["export"][:, k] * 255, pen=pg.mkPen(col, width=1.2), name=f"{c} export")
            self.traj_plot.plot(r["times"], r["reference"][:, k] * 255, pen=pg.mkPen(col, width=1, style=Qt.DotLine),
                                name=f"{c} reference")
        self.traj_plot.setTitle(f"Pixel ({px},{py}) trajectory, 8-bit code values (solid = export, dotted = reference)")

    def _progress(self, f: float, m: str):
        self.prog.setVisible(True)
        self.prog.setValue(int(f * 100))
        self.prog.setFormat(m[:40])
        if f >= 1:
            self.prog.setVisible(False)

    # ======================================================================== actions
    def _reverify(self):
        if self.ex is None:
            return
        ov = {"window": self.win.currentData(), "reference": self.ref.currentData()}
        wk = Worker(reverify, str(self.ex["directory"]), ov)
        wk.progress.connect(self._progress)
        wk.finished.connect(self._reverified)
        wk.failed.connect(self._worker_failed)
        start_worker(self, wk)

    def _reverified(self, ver: dict):
        self.prog.setVisible(False)
        self.ver = ver
        self._set_status(ver.get("overall_status", "?") + "  (re-verified)")
        self._fill_tables()
        self._replot()

    def _external(self):
        if self.ex is None:
            QMessageBox.information(self, "External measurement", "Open an experiment first.")
            return
        p, _ = QFileDialog.getOpenFileName(self, "Optical measurement CSV (time_s, intensity)", "", "CSV (*.csv *.txt)")
        if not p:
            return
        from ..core.external import compare, load_measurement
        try:
            ext = load_measurement(p)
            pid = self.probe.currentData()
            s = self._series(pid)
            prof = self.ex["profile"]
            freqs = [o.frequency * o.clock_rate for o in prof.enabled_oscillators() if o.frequency_mode == "fixed"]
            res = compare(ext, self.t, s["intended"], s["recovered"], self.fs, freqs, self.win.currentData())
        except Exception as exc:
            QMessageBox.critical(self, "External measurement", str(exc))
            return
        self._fill_external(res)
        ser = res["series"]
        self.ext_plot.clear()
        lag = res["estimated_lag_s"]

        def z(v):
            v = np.asarray(v, float)
            sd = np.nanstd(v)
            return (v - np.nanmean(v)) / sd if sd > 0 else v * 0
        self.ext_plot.plot(ser["t"], z(ser["intended_held"]), pen=pg.mkPen(theme.SERIES["intended"]), name="1 intended")
        self.ext_plot.plot(ser["t"], z(ser["recovered_held"]), pen=pg.mkPen(theme.SERIES["recovered"]), name="2 recovered (frames)")
        self.ext_plot.plot(ser["t"] - lag, z(ser["measured"]), pen=pg.mkPen(theme.SERIES["measured"], width=1),
                           name=f"3 measured (shifted {lag * 1000:.1f} ms)")
        self.sub.setCurrentWidget(self.ext_plot)
        self.tables.setCurrentWidget(self.t_ext)

    def _fill_external(self, res: dict):
        rows = [[k, v] for k, v in res.items() if k not in ("series", "frequency_comparison", "measured_extra_components", "layers")]
        for fc in res.get("frequency_comparison", []):
            for k, v in fc.items():
                rows.append([f"f={fc['target_hz']:g} {k}", v])
        for pk in res.get("measured_extra_components", []):
            rows.append(["extra component", f"{pk['frequency_hz']:.3f} Hz (+{pk['above_floor_db']:.0f} dB)"])
        rows.append(["layers", " | ".join(res.get("layers", []))])
        fill_table(self.t_ext, ["Quantity", "Value"], rows)

    def _open_report(self):
        if self.ex is None:
            return
        p = Path(self.ex["directory"]) / "report.html"
        if p.exists():
            webbrowser.open(p.as_uri())
