"""Main application window."""

from __future__ import annotations

import webbrowser
from pathlib import Path

from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import QFileDialog, QLabel, QMainWindow, QMessageBox, QPushButton, QTabWidget

from .. import APP_NAME, __version__
from ..core.config import ExperimentProfile
from ..core.media import MediaError, ffmpeg_version
from ..core.pipeline import load_experiment
from ..core.safety import SAFETY_NOTICE
from . import theme
from .analysis_workspace import AnalysisWorkspace
from .export_workspace import ExportWorkspace
from .modulation_workspace import ModulationWorkspace
from .profiles_workspace import ProfilesWorkspace
from .state import AppState, default_profile
from .video_workspace import VideoWorkspace

DOCS = Path(__file__).resolve().parents[2] / "docs" / "TECHNICAL_DOCUMENTATION.md"


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"{APP_NAME} — Spectral Video Modulation and Frequency Analysis")
        self.resize(1600, 960)
        self.state = AppState()
        self.tabs = QTabWidget()
        self.video = VideoWorkspace(self.state)
        self.modulation = ModulationWorkspace(self.state)
        from .flicker_workspace import FlickerWorkspace
        self.flicker = FlickerWorkspace(self.state)
        self.analysis = AnalysisWorkspace(self.state)
        self.export = ExportWorkspace(self.state)
        self.profiles = ProfilesWorkspace(self.state)
        from .brl_workspace import BRLWorkspace
        self.brl = BRLWorkspace(self.state)
        self.tabs.addTab(self.video, "Video")
        self.tabs.addTab(self.modulation, "Modulation")
        self.tabs.addTab(self.flicker, "Flicker Designer")
        self.tabs.addTab(self.analysis, "Analysis")
        self.tabs.addTab(self.export, "Export")
        self.tabs.addTab(self.profiles, "Experiments")
        self.tabs.addTab(self.brl, "Blind Recognition Lab")
        from PySide6.QtWidgets import QVBoxLayout, QWidget
        from .branding import BrandHeader, app_icon
        self.setWindowIcon(app_icon())
        central = QWidget()
        cl = QVBoxLayout(central)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(0)
        self.brand = BrandHeader()
        cl.addWidget(self.brand)
        cl.addWidget(self.tabs, 1)
        self.setCentralWidget(central)
        self._menus()
        self.lbl_profile = QLabel()
        self.statusBar().addPermanentWidget(self.lbl_profile)
        self.lbl_hw = QPushButton("GPU: checking…")
        self.lbl_hw.setFlat(True)
        self.lbl_hw.setToolTip("Hardware encoding status (click for Hardware & FFmpeg settings)")
        self.lbl_hw.clicked.connect(self.open_hardware)
        self.statusBar().addPermanentWidget(self.lbl_hw)
        from .workers import Worker, start_worker
        from ..core.hardware import hardware_status
        self._hw_worker = Worker(lambda progress, stop: hardware_status(full=True))
        self._hw_worker.finished.connect(self.update_hw_status)
        start_worker(self, self._hw_worker)
        self.state.profile_changed.connect(self._update_title)
        self.state.config_edited.connect(self._update_title)
        self.state.experiment_loaded.connect(lambda _: self.tabs.setCurrentWidget(self.analysis))
        self._update_title()
        try:
            self.statusBar().showMessage(ffmpeg_version(), 8000)
        except MediaError as exc:
            QMessageBox.critical(self, "FFmpeg missing", str(exc))

    def _menus(self):
        mb = self.menuBar()
        f = mb.addMenu("&File")
        self._act(f, "New profile", self.new_profile, QKeySequence.New)
        self._act(f, "Open profile…", self.open_profile, QKeySequence.Open)
        self._act(f, "Save profile", self.save_profile, QKeySequence.Save)
        self._act(f, "Save profile as…", self.save_profile_as, QKeySequence.SaveAs)
        f.addSeparator()
        self._act(f, "Import video…", self.video.import_dialog, "Ctrl+I")
        self._act(f, "Open experiment…", self.analysis.open_dialog, "Ctrl+E")
        f.addSeparator()
        self._act(f, "Quit", self.close, QKeySequence.Quit)
        r = mb.addMenu("&Run")
        self._act(r, "Validate configuration", lambda: (self.tabs.setCurrentWidget(self.export), self.export.validate()), "F7")
        self._act(r, "Process, export and verify", lambda: (self.tabs.setCurrentWidget(self.export), self.export.run()), "F5")
        self._act(r, "Cancel", self.export.cancel, "Shift+F5")
        t = mb.addMenu("&Tools")
        self._act(t, "Hardware && FFmpeg…", self.open_hardware)
        self._act(t, "Flicker Designer", lambda: self.tabs.setCurrentWidget(self.flicker))
        b = mb.addMenu("&Blind Recognition")
        self._act(b, "Operator Mode", lambda: self.tabs.setCurrentWidget(self.brl))
        self._act(b, "Launch Participant Mode…", self.brl.launch_participant)
        self._act(b, "Independent judging tool…", self.brl.open_judge)
        h = mb.addMenu("&Help")
        self._act(h, "Technical documentation", self.open_docs, "F1")
        self._act(h, "Safety notice", lambda: QMessageBox.information(self, "Safety", SAFETY_NOTICE))
        self._act(h, "About", self.about)

    def _act(self, menu, text, fn, shortcut=None):
        a = QAction(text, self)
        if shortcut is not None:
            a.setShortcut(QKeySequence(shortcut) if isinstance(shortcut, str) else shortcut)
        a.triggered.connect(fn)
        menu.addAction(a)
        return a

    def open_hardware(self):
        from .hardware_dialog import HardwareDialog
        HardwareDialog(self).exec()
        self.export._update_enc_label()

    def update_hw_status(self, st):
        ok = [c.replace("_nvenc", "").upper() for c, u in st.usable.items() if u]
        gpu = st.gpus[0]["name"].replace("NVIDIA GeForce ", "") if st.gpus else "no NVIDIA GPU"
        self.lbl_hw.setText(f"{gpu} · NVENC {'/'.join(ok) if ok else 'unavailable'}")
        self.lbl_hw.setStyleSheet(f"color: {theme.OK if ok else theme.WARN}; border: 0; padding: 0 6px;")
        self.export._update_enc_label()

    def _update_title(self):
        p = self.state.profile
        src = Path(p.source_path).name if p.source_path else "no source"
        self.lbl_profile.setText(f"<span style='color:{theme.MUTED}'>{p.name} · {p.id} · {src} · "
                                 f"{len(p.enabled_oscillators())} active oscillator(s)</span>")

    # ---------------------------------------------------------------- profiles
    def new_profile(self):
        p = default_profile()
        if self.state.profile.source_path:
            p.source_path = self.state.profile.source_path
        self.state.set_profile(p)

    def open_profile(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open profile", "", "Profile JSON (*.json)")
        if path:
            try:
                self.state.set_profile(ExperimentProfile.load(path), Path(path))
            except Exception as exc:
                QMessageBox.critical(self, "Open failed", str(exc))

    def save_profile(self):
        if self.state.profile_path is None:
            return self.save_profile_as()
        self.state.profile.save(self.state.profile_path)
        self.statusBar().showMessage(f"Saved {self.state.profile_path}", 5000)
        self.profiles.refresh()

    def save_profile_as(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save profile", f"{self.state.profile.name}.json", "Profile JSON (*.json)")
        if path:
            self.state.profile_path = Path(path)
            self.save_profile()

    def open_docs(self):
        if DOCS.exists():
            webbrowser.open(DOCS.as_uri())

    def about(self):
        from .branding import AboutDialog
        AboutDialog(ffmpeg_version(), self).exec()

    def closeEvent(self, e):
        self.video.stop()
        if self.export._worker is not None:
            if QMessageBox.question(self, "Job running", "An experiment is running. Cancel it and quit?") != QMessageBox.Yes:
                e.ignore()
                return
            self.export.cancel()
        super().closeEvent(e)
