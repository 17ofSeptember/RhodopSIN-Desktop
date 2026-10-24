"""Application logging: console + rotating file in the user's home directory."""

from __future__ import annotations

import logging
import logging.handlers
from pathlib import Path


def log_dir() -> Path:
    d = Path.home() / ".rhodopsin" / "logs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def setup_logging(level: int = logging.INFO) -> None:
    root = logging.getLogger("rhodopsin")
    if getattr(root, "_configured", False):
        root.setLevel(level)
        return
    root.setLevel(level)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    try:
        fh = logging.handlers.RotatingFileHandler(log_dir() / "rhodopsin.log", maxBytes=2_000_000,
                                                  backupCount=3, encoding="utf-8")
        fh.setFormatter(fmt)
        root.addHandler(fh)
    except OSError:
        pass
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    sh.setLevel(logging.WARNING)
    root.addHandler(sh)
    root._configured = True
