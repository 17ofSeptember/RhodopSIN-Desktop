"""Export workspace: encoding, verification settings, run/cancel with progress, reports."""

from __future__ import annotations

import logging
import os
import webbrowser
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QFileDialog, QFormLayout, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QListWidgetItem,
                               QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

from ..core.config import AUDIO_MODES, COMPONENTS, CONTAINERS, WINDOWS, Probe
from ..core.media import CODEC_CONTAINERS, ENCODING_PRESETS, available_encoders, encoder_usable
from ..core.pipeline import ExperimentRunner, load_experiment, run_experiment
from . import theme
from .widgets import check, combo, dspin, heading, hrow, ispin, line, muted, set_combo
from .workers import Worker, start_worker

log = logging.getLogger(__name__)
PIX_FMTS = ["yuv420p", "yuv422p", "yuv444p", "yuv420p10le", "yuv444p10le", "gbrp", "gbrp10le", "gbrp16le", "rgb24"]
FPS_CHOICES = ["source", "24", "25", "30", "48", "50", "60", "90", "100", "120", "144", "240", "30000/1001", "60000/1001"]


class ExportWorkspace(QWidget):
    def __init__(self, state, parent=None):
        super().__init__(parent)
        self.state = state
        self._loading = False
        self._worker: Worker | None = None
        self._encoders = available_encoders()

        root = QHBoxLayout(self)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        form_w = QWidget()
        fl = QVBoxLayout(form_w)
        scroll.setWidget(form_w)
        scroll.setMinimumWidth(520)
        root.addWidget(scroll, 3)

        # ---------------------------------------------------------------- experiment
        eb = QGroupBox("Experiment")
        ef = QFormLayout(eb)
        self.name = line()
        self.name.editingFinished.connect(self._changed)
        self.outdir = line(placeholder="default: <source folder>/rhodopsin_experiments")
        self.outdir.editingFinished.connect(self._changed)
        b = QPushButton("…")
        b.clicked.connect(self._browse_out)
        self.notes = QPlainTextEdit()
        self.notes.setMaximumHeight(70)
        self.notes.textChanged.connect(self._changed)
        self.control = check("Also export an unmodulated control (identical encoding)")
        self.baseline = check("Baseline mode: export with zero modulation")
        self.blind = check("Randomised / blinded file names (key stored separately)")
        self.seed = ispin(0, 2 ** 31 - 1, 0)
        for w in (self.control, self.baseline, self.blind):
            w.toggled.connect(self._changed)
        self.seed.valueChanged.connect(self._changed)
        ef.addRow("Name", self.name)
        ef.addRow("Destination", hrow(self.outdir, b, stretch=False))
        ef.addRow("Notes", self.notes)
        ef.addRow(self.control)
        ef.addRow(self.baseline)
        ef.addRow(self.blind)
        ef.addRow("Random seed", self.seed)
        fl.addWidget(eb)

        # ---------------------------------------------------------------- encoding
        cb = QGroupBox("Video encoding")
        cf = QGridLayout(cb)
        self.preset = combo(["(custom)"] + list(ENCODING_PRESETS))
        self.preset.currentIndexChanged.connect(self._apply_preset)
        self.container = combo(CONTAINERS)
        self.codec = combo(list(CODEC_CONTAINERS))
        self.pix = combo(PIX_FMTS)
        self.lossless = check("lossless")
        self.crf = dspin(0, 51, 18, 1, 1)
        self.bitrate = line(placeholder="e.g. 20M (empty = quality)")
        self.speed = combo(["ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower", "veryslow"])
        self.depth = combo([(8, "8-bit"), (16, "16-bit")])
        self.dither = combo([("none", "none"), ("tpdf", "TPDF (reproducible)")])
        self.width = ispin(0, 16384, 0, " px")
        self.height = ispin(0, 16384, 0, " px")
        self.fps = combo(FPS_CHOICES)
        self.fps.setEditable(True)
        self.selection = combo(["hold", "nearest", "blend"])
        self.disp = dspin(1, 1000, 60, 2, 1, " Hz")
        self.audio = combo(AUDIO_MODES)
        from ..core.hardware import BACKENDS
        self.backend = combo([(k, v) for k, v in BACKENDS.items()])
        rows = [("Export backend", self.backend), ("Preset", self.preset), ("Container", self.container), ("Codec", self.codec), ("Pixel format", self.pix),
                ("Quality (CRF/CQ)", self.crf), ("Bitrate", self.bitrate), ("Encoder speed", self.speed),
                ("Internal depth", self.depth), ("Dither", self.dither), ("Width (0 = source)", self.width),
                ("Height (0 = source)", self.height), ("Output frame rate", self.fps), ("Frame selection", self.selection),
                ("Display refresh", self.disp), ("Audio", self.audio)]
        for i, (lab, w) in enumerate(rows):
            cf.addWidget(QLabel(lab), i, 0)
            cf.addWidget(w, i, 1)
            if hasattr(w, "valueChanged"):
                w.valueChanged.connect(self._changed)
            elif hasattr(w, "currentIndexChanged") and w is not self.preset:
                w.currentIndexChanged.connect(self._changed)
            elif hasattr(w, "editingFinished"):
                w.editingFinished.connect(self._changed)
        self.fps.currentTextChanged.connect(self._changed)
        cf.addWidget(self.lossless, 4, 2)
        self.lossless.toggled.connect(self._changed)
        self.lbl_enc = muted("")
        cf.addWidget(self.lbl_enc, len(rows), 0, 1, 3)
        cf.addWidget(muted("For analysis use a lossless preset. Lossy 4:2:0 codecs subsample chroma and quantise "
                           "small temporal changes; the verification report quantifies the effect. 'GPU NVENC' uses "
                           "the NVIDIA hardware encoder (optional acceleration)."), len(rows) + 1, 0, 1, 3)
        fl.addWidget(cb)

        # ---------------------------------------------------------------- verification
        vb = QGroupBox("Verification (mandatory — always runs after export)")
        vf = QGridLayout(vb)
        self.v_window = combo(WINDOWS)
        self.v_beta = dspin(0, 30, 8, 1, 0.5)
        self.v_ref = combo([("source", "source at identical timestamps"), ("control", "control export")])
        self.v_detrend = check("remove DC + linear trend", True)
        self.v_z = dspin(1, 100, 6, 1, 0.5)
        self.v_amp = dspin(0.001, 1, 0.1, 3, 0.01)
        self.v_phase = dspin(0.1, 180, 15, 1, 1, " °")
        self.v_peak = dspin(1, 60, 12, 1, 1, " dB")
        self.v_width = ispin(32, 4096, 320, " px")
        self.v_stride = ispin(1, 1000, 1)
        self.v_harm = ispin(1, 20, 5)
        self.v_ext = line(placeholder="optional optical measurement CSV")
        bx = QPushButton("…")
        bx.clicked.connect(self._browse_ext)
        vrows = [("Window", self.v_window), ("Kaiser β", self.v_beta), ("Reference", self.v_ref),
                 ("Detrend", self.v_detrend), ("Detection z", self.v_z), ("Amplitude tolerance", self.v_amp),
                 ("Phase tolerance", self.v_phase), ("Unexpected peak threshold", self.v_peak),
                 ("Analysis max width", self.v_width), ("Metrics stride (frames)", self.v_stride),
                 ("Harmonics analysed", self.v_harm), ("External measurement", hrow(self.v_ext, bx, stretch=False))]
        for i, (lab, w) in enumerate(vrows):
            vf.addWidget(QLabel(lab), i, 0)
            vf.addWidget(w, i, 1)
            if hasattr(w, "valueChanged"):
                w.valueChanged.connect(self._changed)
            elif hasattr(w, "currentIndexChanged"):
                w.currentIndexChanged.connect(self._changed)
            elif hasattr(w, "toggled"):
                w.toggled.connect(self._changed)
        self.v_ext.editingFinished.connect(self._changed)
        vf.addWidget(heading("User probes"), len(vrows), 0, 1, 2)
        self.probes = QTableWidget(0, 7)
        self.probes.setHorizontalHeaderLabels(["ID", "Component", "Region", "x", "y", "radius", ""])
        self.probes.verticalHeader().setVisible(False)
        self.probes.setMinimumHeight(110)
        self.probes.itemChanged.connect(self._changed)
        vf.addWidget(self.probes, len(vrows) + 1, 0, 1, 2)
        pb = QPushButton("Add probe")
        pb.clicked.connect(self._add_probe)
        vf.addWidget(pb, len(vrows) + 2, 0)
        vf.addWidget(muted("Automatic probes are created for every oscillator (target component @ region) plus R/G/B/Y' "
                           "per region. Add region or pixel probes for extra read-outs (empty region = pixel)."),
                     len(vrows) + 3, 0, 1, 2)
        fl.addWidget(vb)
        fl.addStretch(1)

        # ---------------------------------------------------------------- run panel
        right = QVBoxLayout()
        self.btn_validate = QPushButton("Validate configuration")
        self.btn_validate.clicked.connect(self.validate)
        self.btn_run = QPushButton("▶  Process, export and verify")
        self.btn_run.setObjectName("primary")
        self.btn_run.clicked.connect(self.run)
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setObjectName("danger")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self.cancel)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.lbl_prog = muted("Idle.")
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.btn_report = QPushButton("Open HTML report")
        self.btn_report.setEnabled(False)
        self.btn_report.clicked.connect(self._open_report)
        self.btn_folder = QPushButton("Open experiment folder")
        self.btn_folder.setEnabled(False)
        self.btn_folder.clicked.connect(self._open_folder)
        right.addWidget(self.btn_validate)
        right.addWidget(self.btn_run)
        right.addWidget(self.btn_cancel)
        right.addWidget(self.progress)
        right.addWidget(self.lbl_prog)
        right.addWidget(heading("Log"))
        right.addWidget(self.log, 1)
        right.addWidget(hrow(self.btn_report, self.btn_folder))
        rw = QWidget()
        rw.setLayout(right)
        root.addWidget(rw, 2)
        self._last_dir: Path | None = None

        state.profile_changed.connect(self.load_profile)
        state.config_edited.connect(self._external_edit)
        self.load_profile()

    # ================================================================== binding
    def load_profile(self):
        self._loading = True
        try:
            p = self.state.profile
            e, v, t = p.encoding, p.verification, p.timeline
            self.name.setText(p.name)
            self.outdir.setText(p.output_dir)
            self.notes.setPlainText(p.notes)
            self.control.setChecked(p.control_export)
            self.baseline.setChecked(p.baseline_only)
            self.blind.setChecked(p.blinded_names)
            self.seed.setValue(int(p.random_seed))
            set_combo(self.container, e.container)
            set_combo(self.codec, e.codec)
            set_combo(self.pix, e.pix_fmt)
            self.lossless.setChecked(e.lossless)
            self.crf.setValue(e.crf)
            self.bitrate.setText(e.bitrate)
            set_combo(self.speed, e.preset)
            set_combo(self.depth, e.bit_depth)
            set_combo(self.dither, e.dither)
            self.width.setValue(e.width)
            self.height.setValue(e.height)
            self.fps.setCurrentText(str(t.output_fps))
            set_combo(self.selection, t.frame_selection)
            self.disp.setValue(t.display_refresh_hz)
            set_combo(self.audio, e.audio)
            set_combo(self.backend, getattr(e, "backend", "cpu"))
            set_combo(self.v_window, v.window)
            self.v_beta.setValue(v.kaiser_beta)
            set_combo(self.v_ref, v.reference)
            self.v_detrend.setChecked(v.detrend)
            self.v_z.setValue(v.detection_z)
            self.v_amp.setValue(v.amplitude_tolerance)
            self.v_phase.setValue(v.phase_tolerance_deg)
            self.v_peak.setValue(v.unexpected_peak_db)
            self.v_width.setValue(v.analysis_max_width)
            self.v_stride.setValue(v.metrics_stride)
            self.v_harm.setValue(v.harmonics)
            self.v_ext.setText(v.external_measurement)
            self._load_probes()
            self.preset.setCurrentIndex(0)
        finally:
            self._loading = False
        self._update_enc_label()

    def _external_edit(self):
        # keep shared fields (fps, audio) in sync when edited elsewhere
        p = self.state.profile
        self._loading = True
        try:
            if self.fps.currentText() != str(p.timeline.output_fps):
                self.fps.setCurrentText(str(p.timeline.output_fps))
            set_combo(self.audio, p.encoding.audio)
            if abs(self.disp.value() - p.timeline.display_refresh_hz) > 1e-9:
                self.disp.setValue(p.timeline.display_refresh_hz)
        finally:
            self._loading = False

    def _changed(self, *_):
        if self._loading:
            return
        p = self.state.profile
        e, v, t = p.encoding, p.verification, p.timeline
        p.name = self.name.text().strip() or "Untitled experiment"
        p.output_dir = self.outdir.text().strip()
        p.notes = self.notes.toPlainText()
        p.control_export = self.control.isChecked()
        p.baseline_only = self.baseline.isChecked()
        p.blinded_names = self.blind.isChecked()
        p.random_seed = self.seed.value()
        e.container = self.container.currentData()
        e.codec = self.codec.currentData()
        e.pix_fmt = self.pix.currentData()
        e.lossless = self.lossless.isChecked()
        e.crf = self.crf.value()
        e.bitrate = self.bitrate.text().strip()
        e.preset = self.speed.currentData()
        e.bit_depth = int(self.depth.currentData())
        e.dither = self.dither.currentData()
        e.width, e.height = self.width.value(), self.height.value()
        e.audio = self.audio.currentData()
        e.backend = self.backend.currentData()
        t.output_fps = self.fps.currentText().strip() or "source"
        t.frame_selection = self.selection.currentData()
        t.display_refresh_hz = self.disp.value()
        v.window = self.v_window.currentData()
        v.kaiser_beta = self.v_beta.value()
        v.reference = self.v_ref.currentData()
        v.detrend = self.v_detrend.isChecked()
        v.detection_z = self.v_z.value()
        v.amplitude_tolerance = self.v_amp.value()
        v.phase_tolerance_deg = self.v_phase.value()
        v.unexpected_peak_db = self.v_peak.value()
        v.analysis_max_width = self.v_width.value()
        v.metrics_stride = self.v_stride.value()
        v.harmonics = self.v_harm.value()
        v.external_measurement = self.v_ext.text().strip()
        self._save_probes()
        self._update_enc_label()
        self.state.edited()

    def _update_enc_label(self):
        e = self.state.profile.encoding
        allowed = CODEC_CONTAINERS.get(e.codec, set())
        msgs = []
        if e.container not in allowed:
            msgs.append(f"<span style='color:{theme.BAD}'>{e.codec} cannot be stored in .{e.container} "
                        f"(use {', '.join(sorted(allowed))})</span>")
        if e.codec not in self._encoders:
            msgs.append(f"<span style='color:{theme.BAD}'>{e.codec} is not available in this FFmpeg build</span>")
        elif "nvenc" in e.codec:
            err = encoder_usable(e.codec)
            if err:
                msgs.append(f"<span style='color:{theme.BAD}'>GPU encoder unusable here: {err}</span>")
        if e.lossless and e.codec in ("libx264", "libx265") and e.pix_fmt.startswith("yuv420"):
            msgs.append("Lossless in YUV 4:2:0 still subsamples chroma; use yuv444p or an RGB codec for exactness.")
        if e.bit_depth == 8 and e.pix_fmt.endswith(("10le", "16le")):
            msgs.append("Internal depth is 8-bit; higher-precision output formats are padded.")
        try:
            from ..core.hardware import resolve_backend
            eff, d = resolve_backend(e)
            col = theme.OK if d["used_backend"] == "nvenc" else theme.MUTED
            line = (f"<span style='color:{col}'>Backend: {d['used_backend'].upper()} → {d['effective_codec']} "
                    f"{d['effective_pix_fmt']}</span>")
            if d.get("auto_reason"):
                line += f" <span style='color:{theme.MUTED}'>({d['auto_reason']})</span>"
            for a in d.get("adjustments", []):
                line += f"<br><span style='color:{theme.WARN}'>• {a}</span>"
            msgs.append(line)
        except Exception as exc:
            msgs.append(f"<span style='color:{theme.BAD}'>Backend: {exc}</span>")
        self.lbl_enc.setText("<br>".join(msgs) or f"<span style='color:{theme.OK}'>Encoding settings are valid.</span>")

    def _apply_preset(self):
        name = self.preset.currentText()
        if self._loading or name not in ENCODING_PRESETS:
            return
        e = self.state.profile.encoding
        for k, v in ENCODING_PRESETS[name].items():
            setattr(e, k, v)
        keep = self.preset.currentIndex()
        self.load_profile()
        self.preset.blockSignals(True)
        self.preset.setCurrentIndex(keep)
        self.preset.blockSignals(False)
        self.state.edited()

    # ---------------------------------------------------------------- probes
    def _load_probes(self):
        self.probes.setRowCount(0)
        for pr in self.state.profile.verification.probes:
            pr = pr if isinstance(pr, Probe) else Probe(**pr)
            self._probe_row(pr)

    def _probe_row(self, pr: Probe):
        r = self.probes.rowCount()
        self.probes.insertRow(r)
        self.probes.setItem(r, 0, QTableWidgetItem(pr.id))
        c = combo(COMPONENTS, pr.component)
        c.currentIndexChanged.connect(self._changed)
        self.probes.setCellWidget(r, 1, c)
        reg = combo([""] + [g.id for g in self.state.profile.regions], pr.region)
        reg.currentIndexChanged.connect(self._changed)
        self.probes.setCellWidget(r, 2, reg)
        for col, val in ((3, pr.px), (4, pr.py), (5, pr.radius)):
            s = ispin(-1, 16384, val)
            s.valueChanged.connect(self._changed)
            self.probes.setCellWidget(r, col, s)
        b = QPushButton("✕")
        b.clicked.connect(lambda _=False, row_id=pr.id: self._del_probe(row_id))
        self.probes.setCellWidget(r, 6, b)

    def _save_probes(self):
        out = []
        for r in range(self.probes.rowCount()):
            it = self.probes.item(r, 0)
            out.append(Probe(id=it.text() if it else f"probe{r + 1}",
                             component=self.probes.cellWidget(r, 1).currentData(),
                             region=self.probes.cellWidget(r, 2).currentData() or "",
                             px=self.probes.cellWidget(r, 3).value(), py=self.probes.cellWidget(r, 4).value(),
                             radius=self.probes.cellWidget(r, 5).value()))
        self.state.profile.verification.probes = out

    def _add_probe(self):
        n = self.probes.rowCount() + 1
        info = self.state.source_info
        px = (info.width // 2) if info else 0
        py = (info.height // 2) if info else 0
        self._probe_row(Probe(id=f"probe{n}", component="luma", region="", px=px, py=py, radius=2))
        self._changed()

    def _del_probe(self, pid: str):
        for r in range(self.probes.rowCount()):
            it = self.probes.item(r, 0)
            if it and it.text() == pid:
                self.probes.removeRow(r)
                break
        self._changed()

    # ---------------------------------------------------------------- browse
    def _browse_out(self):
        d = QFileDialog.getExistingDirectory(self, "Experiment destination")
        if d:
            self.outdir.setText(d)
            self._changed()

    def _browse_ext(self):
        p, _ = QFileDialog.getOpenFileName(self, "Optical measurement CSV", "", "CSV (*.csv *.txt)")
        if p:
            self.v_ext.setText(p)
            self._changed()

    # ---------------------------------------------------------------- run
    def _append(self, text: str, color: str | None = None):
        if color:
            self.log.appendHtml(f"<span style='color:{color}'>{text}</span>")
        else:
            self.log.appendPlainText(text)

    def validate(self) -> bool:
        p = self.state.profile
        self.log.clear()
        try:
            info, plan, sampling, safety, *_ = ExperimentRunner(p).prepare()
        except Exception as exc:
            self._append(f"Validation failed: {exc}", theme.BAD)
            return False
        self._append(f"Output {plan.width}×{plan.height} @ {float(plan.fps):g} FPS, {plan.n_frames} frames "
                     f"({plan.duration:.3f} s); Nyquist {sampling.nyquist:g} Hz; source frames duplicated "
                     f"{plan.duplicated_source_frames}, dropped {plan.dropped_source_frames}.", theme.ACCENT)
        for m in sampling.messages:
            self._append(f"[sampling/{m.severity}] {m.oscillator}: {m.text}",
                         {"error": theme.BAD, "warning": theme.WARN}.get(m.severity))
        for i in safety.issues:
            self._append(f"[safety/{i.severity}] {i.oscillator}: {i.text}",
                         {"hazard": theme.BAD, "warning": theme.WARN}.get(i.severity))
        if sampling.recommendations:
            self._append("Recommended frame rates: " + ", ".join(
                f"{r['fps']} ({r['samples_per_cycle']:g} spc)" for r in sampling.recommendations))
        if safety.hazardous:
            self._append("Configuration is classified as HAZARDOUS." +
                         (" Export will be blocked." if p.safety.block_hazardous_export else ""), theme.BAD)
        return True

    def run(self):
        if self._worker is not None:
            return
        p = self.state.profile
        if not p.source_path:
            QMessageBox.warning(self, "No source", "Import a source video first (Video workspace).")
            return
        if not self.validate():
            return
        if any(m.startswith("[sampling/error]") for m in self.log.toPlainText().splitlines()):
            r = QMessageBox.question(self, "Sampling errors",
                                     "Some modulation cannot be represented at this frame rate and will alias. "
                                     "Continue anyway (the verification report will document it)?")
            if r != QMessageBox.Yes:
                return
        prof = type(p).from_dict(p.to_dict())  # snapshot: later edits do not affect the running job
        self._worker = Worker(run_experiment, prof)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished.connect(self._on_done)
        self._worker.failed.connect(self._on_fail)
        self.btn_run.setEnabled(False)
        self.btn_cancel.setEnabled(True)
        self._append(f"Started experiment {prof.id}.", theme.ACCENT)
        start_worker(self, self._worker)

    def cancel(self):
        if self._worker is not None:
            self._worker.cancel()
            self.lbl_prog.setText("Cancelling…")

    def _on_progress(self, f: float, msg: str):
        self.progress.setValue(int(f * 1000))
        self.lbl_prog.setText(msg)

    def _finish(self):
        self._worker = None
        self.btn_run.setEnabled(True)
        self.btn_cancel.setEnabled(False)

    def _on_done(self, res):
        self._finish()
        self._last_dir = res.directory
        st = res.verification["overall_status"]
        col = theme.STATUS_COLORS.get(st, theme.OK if "NO MODULATION" in st else theme.WARN)
        self._append(f"Completed: {st}", col)
        for o in res.verification["oscillators"]:
            self._append(f"  {o['oscillator']}: {o['status']}  {o.get('recovered_frequency_text') or ''}  "
                         f"amp err {100 * (o.get('amplitude_error') or 0):+.2f}%  "
                         f"Δφ {o.get('phase_deviation_deg') or 0:+.2f}°  {'; '.join(o.get('causes', []))}")
        for a in res.verification.get("anomalies", [])[:12]:
            self._append(f"  ⚠ {a}", theme.WARN)
        self._append(f"Files: {res.directory}")
        self.btn_report.setEnabled(True)
        self.btn_folder.setEnabled(True)
        try:
            self.state.set_experiment(load_experiment(res.directory))
        except Exception as exc:
            self._append(f"Could not load results for analysis: {exc}", theme.BAD)

    def _on_fail(self, msg: str, tb: str):
        self._finish()
        self.progress.setValue(0)
        self.lbl_prog.setText("Failed." if "Cancelled" not in msg else "Cancelled.")
        self._append(msg, theme.BAD)
        log.error(tb)
        if "SafetyBlock" in msg:
            QMessageBox.warning(self, "Export blocked by safety controls", msg.split(":", 1)[1])

    def _open_report(self):
        if self._last_dir:
            webbrowser.open((Path(self._last_dir) / "report.html").as_uri())

    def _open_folder(self):
        if self._last_dir:
            p = str(self._last_dir)
            if os.name == "nt":
                os.startfile(p)  # noqa: S606
            else:
                import subprocess
                subprocess.Popen(["xdg-open", p])
