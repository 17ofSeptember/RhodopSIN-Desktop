"""Persistent experiment-profile management (save / load / duplicate / compare)."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from .config import ExperimentProfile, compare_profiles

log = logging.getLogger(__name__)


def default_profile_dir() -> Path:
    here = Path(__file__).resolve().parents[2] / "profiles"
    return here


class ProfileManager:
    def __init__(self, directory: str | Path | None = None):
        self.dir = Path(directory) if directory else default_profile_dir()
        self.dir.mkdir(parents=True, exist_ok=True)

    def path_for(self, profile: ExperimentProfile) -> Path:
        return self.dir / f"{profile.id}.json"

    def save(self, profile: ExperimentProfile) -> Path:
        p = profile.save(self.path_for(profile))
        log.info("Saved profile %s -> %s", profile.id, p)
        return p

    def load(self, path_or_id: str | Path) -> ExperimentProfile:
        p = Path(path_or_id)
        if not p.exists():
            p = self.dir / f"{path_or_id}.json"
        return ExperimentProfile.load(p)

    def duplicate(self, profile: ExperimentProfile, name: str | None = None, save: bool = True) -> ExperimentProfile:
        dup = profile.duplicate(name)
        if save:
            self.save(dup)
        return dup

    def delete(self, profile_id: str) -> None:
        p = self.dir / f"{profile_id}.json"
        if p.exists():
            p.unlink()

    def list(self) -> list[dict]:
        rows = []
        for p in sorted(self.dir.glob("*.json"), key=lambda q: q.stat().st_mtime, reverse=True):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                rows.append({"id": d.get("id"), "name": d.get("name"), "created": d.get("created"),
                             "oscillators": len(d.get("oscillators", [])), "source": d.get("source_path", ""),
                             "notes": d.get("notes", ""), "path": str(p)})
            except Exception as exc:
                log.warning("Skipping unreadable profile %s: %s", p, exc)
        return rows

    @staticmethod
    def compare(a: ExperimentProfile, b: ExperimentProfile):
        return compare_profiles(a, b)
