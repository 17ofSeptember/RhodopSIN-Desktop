"""RhodopSIN brand assets (GUI-independent).

The official logo pack (RGB neon brain emblem + "RhodopSIN" wordmark) is stored in ``rhodopsin/assets``:

    icon_16 ... icon_512.png   brain emblem with genuine alpha (from the pack's Brain_Transparent set;
                               16/48 px taken from the pack's multi-resolution ICO)
    rhodopsin.ico              Windows multi-resolution icon (16-256 px)
    logo_512.png               full logo (emblem above wordmark), transparent
    wordmark.png               wordmark only, transparent (cropped from the full transparent logo)

The transparent artwork has dark, luminous glow in its semi-transparent pixels: it is designed for dark
backgrounds and is only composited on RhodopSIN's dark surfaces.  Participant Mode is deliberately unbranded
(a brain emblem is a semantic cue that the Blind Recognition protocol must avoid).
"""

from __future__ import annotations

import base64
from functools import lru_cache
from pathlib import Path

ASSETS = Path(__file__).resolve().parent / "assets"
ICON_SIZES = (16, 32, 48, 64, 128, 256, 512)


def asset(name: str) -> Path:
    return ASSETS / name


def icon_png(size: int) -> Path:
    """Closest available emblem PNG at or above ``size`` pixels."""
    for s in ICON_SIZES:
        if s >= size:
            return ASSETS / f"icon_{s}.png"
    return ASSETS / "icon_512.png"


@lru_cache(maxsize=8)
def data_uri(name: str) -> str:
    """``data:image/png;base64,...`` for embedding an asset in self-contained HTML reports."""
    p = ASSETS / name
    if not p.exists():
        return ""
    return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode("ascii")


def html_brand(title: str, subtitle_html: str = "") -> str:
    """Report header: emblem + wordmark (transparent PNGs over the report's dark background)."""
    emb, wm = data_uri("icon_128.png"), data_uri("wordmark.png")
    if not emb:
        return f"<h1>{title}</h1>{subtitle_html}"
    return ("<header class='brand'>"
            f"<img class='emblem' src='{emb}' alt='RhodopSIN emblem'>"
            f"<div><img class='wordmark' src='{wm}' alt='RhodopSIN'><h1>{title}</h1>{subtitle_html}</div>"
            "</header>")


BRAND_CSS = """
header.brand{display:flex;align-items:center;gap:16px;margin:0 0 6px}
header.brand .emblem{width:72px;height:72px;flex:none}
header.brand .wordmark{height:30px;display:block;margin:0 0 2px}
header.brand h1{font-size:18px;margin:2px 0 4px;color:#d6dde6}
@media print{header.brand .emblem,header.brand .wordmark{filter:none}}
"""
