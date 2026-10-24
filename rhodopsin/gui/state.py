"""Shared application state (current profile, source, last experiment)."""

from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import QObject, Signal

from ..core.config import ExperimentProfile, Oscillator, Region
from ..core.media import RandomAccessReader, VideoInfo, probe

log = logging.getLogger(__name__)


def default_profile() -> ExperimentProfile:
    p = ExperimentProfile(name="New experiment")
    p.oscillators = [Oscillator(id="osc1", label="Alpha luma", preset="alpha", frequency=10.0,
                                amplitude=0.01, target="luma")]
    p.regions = [Region()]
    from .. import settings
    p.encoding.backend = settings.get("default_backend") or "cpu"
    return p


class AppState(QObject):
    profile_changed = Signal()          # profile object replaced (reload all widgets)
    config_edited = Signal()            # a parameter was edited in place
    source_changed = Signal()
    experiment_loaded = Signal(object)  # dict from pipeline.load_experiment
    frame_changed = Signal(int)         # output-frame cursor shared by plots and previews

    def __init__(self) -> None:
        super().__init__()
        self.profile: ExperimentProfile = default_profile()
        self.source_info: VideoInfo | None = None
        self.reader: RandomAccessReader | None = None
        self.experiment: dict | None = None
        self.profile_path: Path | None = None

    # --------------------------------------------------------------
    def set_profile(self, p: ExperimentProfile, path: Path | None = None) -> None:
        self.profile = p
        self.profile_path = path
        if p.source_path and Path(p.source_path).exists() and (
                self.source_info is None or self.source_info.path != p.source_path):
            self.load_source(p.source_path, emit_profile=False)
        self.profile_changed.emit()

    def edited(self) -> None:
        self.config_edited.emit()

    def load_source(self, path: str, emit_profile: bool = True) -> VideoInfo:
        info = probe(path)
        if self.reader is not None:
            self.reader.close()
        self.reader = RandomAccessReader(path, max_width=640)
        self.source_info = info
        self.profile.source_path = str(path)
        self.profile.source_info = info.to_dict()
        if self.profile.timeline.end is not None and self.profile.timeline.end > info.duration:
            self.profile.timeline.end = None
        self.source_changed.emit()
        if emit_profile:
            self.config_edited.emit()
        return info

    def set_experiment(self, ex: dict) -> None:
        self.experiment = ex
        self.experiment_loaded.emit(ex)
