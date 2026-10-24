"""Tools > Hardware & FFmpeg: executable selection, NVENC capability tests and backend defaults."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import (QDialog, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit,
                               QPushButton, QTableWidget, QVBoxLayout)

from .. import settings
from ..core import hardware, media
from . import theme
from .widgets import combo, fill_table, heading, muted, set_combo


class HardwareDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Hardware & FFmpeg")
        self.resize(980, 720)
        v = QVBoxLayout(self)
        f = QFormLayout()
        s = settings.load()
        self.path = QLineEdit(s.get("ffmpeg_path", ""))
        self.path.setPlaceholderText("empty = RHODOPSIN_FFMPEG environment variable, else ffmpeg on PATH")
        b = QPushButton("Browse…")
        b.clicked.connect(self._browse)
        row = QHBoxLayout()
        row.addWidget(self.path, 1)
        row.addWidget(b)
        f.addRow("FFmpeg executable", row)
        self.backend = combo([(k, v) for k, v in hardware.BACKENDS.items()])
        set_combo(self.backend, s.get("default_backend", "auto"))
        f.addRow("Default export backend for new profiles", self.backend)
        v.addLayout(f)
        br = QHBoxLayout()
        t = QPushButton("Apply && re-test")
        t.setObjectName("primary")
        t.clicked.connect(self.apply)
        br.addWidget(t)
        br.addStretch(1)
        c = QPushButton("Close")
        c.clicked.connect(self.accept)
        br.addWidget(c)
        v.addLayout(br)
        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        v.addWidget(self.summary)
        v.addWidget(heading("NVENC capability (real test encodes with the selected FFmpeg)"))
        self.caps = QTableWidget()
        self.caps.verticalHeader().setVisible(False)
        v.addWidget(self.caps, 1)
        v.addWidget(heading("Details"))
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        v.addWidget(self.details, 1)
        v.addWidget(muted("NVENC accelerates video *encoding* only. Decoding into NumPy, modulation, preservation, "
                          "safety analysis and verification remain CPU operations. Lossless RGB analytical exports "
                          "(FFV1) always use the CPU in Auto mode."))
        self.refresh()

    def _browse(self):
        p, _ = QFileDialog.getOpenFileName(self, "FFmpeg executable", str(Path(self.path.text()).parent or ""),
                                           "ffmpeg (ffmpeg*.exe ffmpeg);;All files (*)")
        if p:
            self.path.setText(p)

    def apply(self):
        p = self.path.text().strip()
        if p and not Path(p).exists():
            self.summary.setText(f"<span style='color:{theme.BAD}'>File not found: {p}</span>")
            return
        settings.save({"ffmpeg_path": p, "ffprobe_path": "", "default_backend": self.backend.currentData()})
        self.refresh()

    def refresh(self):
        st = hardware.hardware_status(full=True)
        gpu = st.gpus[0] if st.gpus else {}
        ok = [c for c, u in st.usable.items() if u]
        col = theme.OK if ok else theme.WARN
        self.summary.setText(
            f"<b>GPU:</b> {gpu.get('name', 'no NVIDIA GPU detected')} &nbsp; driver {gpu.get('driver', '-')} &nbsp; "
            f"CUDA driver API {gpu.get('cuda_driver_api', '-')}<br><b>FFmpeg:</b> {st.ffmpeg_path or 'not found'}<br>"
            f"{st.ffmpeg_version}<br><b>Hardware encoding:</b> <span style='color:{col}'>"
            f"{'available: ' + ', '.join(ok) if ok else 'not available with this FFmpeg'}</span> &nbsp; "
            f"<b>Default backend:</b> {hardware.BACKENDS[settings.get('default_backend')]}")
        cols = [f"{pf} {mode}" for pf in hardware.PROBE_PIX_FMTS for mode in ("lossy", "lossless")]
        rows = []
        for codec in ("h264_nvenc", "hevc_nvenc", "av1_nvenc"):
            if codec not in st.nvenc_listed:
                rows.append([codec, "not compiled in"] + [""] * len(cols))
                continue
            caps = st.capabilities.get(codec, {})
            rows.append([codec, "usable" if st.usable.get(codec) else "FAILED"] +
                        [("OK" if caps.get(f"{pf}|{m}") else "--") if caps else "" for pf in hardware.PROBE_PIX_FMTS
                         for m in ("lossy", "lossless")])
        fill_table(self.caps, ["Encoder", "Init test"] + cols, rows,
                   {"OK": theme.OK, "usable": theme.OK, "FAILED": theme.BAD})
        lines = [f"{c}: {e}" for c, e in st.errors.items()]
        lines.append("")
        lines.append("Operations that remain CPU-bound (possible future GPU-compute targets):")
        lines += [f"  - {x}" for x in hardware.CPU_BOUND_OPERATIONS]
        self.details.setPlainText("\n".join(lines))
        if self.parent() is not None and hasattr(self.parent(), "update_hw_status"):
            self.parent().update_hw_status(st)
