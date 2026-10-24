"""Persistent application settings (``~/.rhodopsin/settings.json``).

Keys
----
ffmpeg_path       absolute path of the FFmpeg executable to use ("" = environment variable or PATH)
ffprobe_path      absolute path of ffprobe ("" = next to ffmpeg_path, else PATH)
default_backend   export backend applied to new profiles: auto | nvenc_h264 | nvenc_hevc | cpu

Resolution order for executables: RHODOPSIN_FFMPEG / RHODOPSIN_FFPROBE environment variables, then this
file, then the system PATH.
"""

from __future__ import annotations

import json
from pathlib import Path

DEFAULTS = {"ffmpeg_path": "", "ffprobe_path": "", "default_backend": "auto"}


def settings_path() -> Path:
    return Path.home() / ".rhodopsin" / "settings.json"


def load() -> dict:
    p = settings_path()
    d = dict(DEFAULTS)
    try:
        if p.exists():
            d.update(json.loads(p.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError):
        pass
    return d


def save(d: dict) -> None:
    p = settings_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    cur = load()
    cur.update(d)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(cur, indent=2), encoding="utf-8")
    tmp.replace(p)
    # executable choice affects every cached capability probe
    from .core import media
    media.clear_caches()


def get(key: str):
    return load().get(key, DEFAULTS.get(key))
