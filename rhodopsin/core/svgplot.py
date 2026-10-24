"""Minimal dependency-free SVG line plots for HTML reports."""

from __future__ import annotations

import html
import math

import numpy as np

PALETTE = ["#4fc3f7", "#ffb74d", "#81c784", "#e57373", "#ba68c8", "#fff176", "#90a4ae", "#f06292"]


def _nice_ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    if not (math.isfinite(lo) and math.isfinite(hi)) or hi <= lo:
        return [lo]
    span = hi - lo
    step = 10 ** math.floor(math.log10(span / n))
    for m in (1, 2, 2.5, 5, 10):
        if span / (step * m) <= n:
            step *= m
            break
    start = math.ceil(lo / step) * step
    ticks = []
    v = start
    while v <= hi + 1e-12 * span:
        ticks.append(round(v, 12))
        v += step
    return ticks


def _fmt(v: float) -> str:
    if v == 0:
        return "0"
    a = abs(v)
    if a >= 1e4 or a < 1e-3:
        return f"{v:.2e}"
    return f"{v:.4g}"


def _decimate(x: np.ndarray, y: np.ndarray, max_points: int) -> tuple[np.ndarray, np.ndarray]:
    n = len(x)
    if n <= max_points:
        return x, y
    b = int(math.ceil(n / (max_points // 2)))
    m = (n // b) * b
    xs = x[:m].reshape(-1, b)
    ys = y[:m].reshape(-1, b)
    imin = np.nanargmin(np.where(np.isfinite(ys), ys, np.inf), axis=1)
    imax = np.nanargmax(np.where(np.isfinite(ys), ys, -np.inf), axis=1)
    rows = np.arange(xs.shape[0])
    first = np.minimum(imin, imax)
    second = np.maximum(imin, imax)
    xo = np.empty(2 * len(rows))
    yo = np.empty(2 * len(rows))
    xo[0::2], xo[1::2] = xs[rows, first], xs[rows, second]
    yo[0::2], yo[1::2] = ys[rows, first], ys[rows, second]
    return xo, yo


def line_plot(series: list[dict], title: str = "", xlabel: str = "", ylabel: str = "",
              width: int = 860, height: int = 260, logy: bool = False, xlim=None, ylim=None,
              vlines: list[tuple[float, str]] | None = None, max_points: int = 1600) -> str:
    """series: [{'label', 'x', 'y', 'color'?, 'dash'?}]"""
    ml, mr, mt, mb = 70, 16, 28, 42
    pw, ph = width - ml - mr, height - mt - mb
    xs_all, ys_all = [], []
    prepared = []
    for i, s in enumerate(series):
        x = np.asarray(s["x"], float)
        y = np.asarray(s["y"], float)
        if logy:
            y = np.where(y > 0, y, np.nan)
            y = np.log10(y)
        if xlim:
            m = (x >= xlim[0]) & (x <= xlim[1])
            x, y = x[m], y[m]
        x, y = _decimate(x, y, max_points)
        prepared.append((s, x, y, s.get("color", PALETTE[i % len(PALETTE)])))
        xs_all.append(x[np.isfinite(y)])
        ys_all.append(y[np.isfinite(y)])
    xa = np.concatenate(xs_all) if xs_all else np.array([0, 1])
    ya = np.concatenate(ys_all) if ys_all else np.array([0, 1])
    x0, x1 = (xlim if xlim else (float(xa.min()) if xa.size else 0, float(xa.max()) if xa.size else 1))
    if ylim:
        y0, y1 = (math.log10(ylim[0]), math.log10(ylim[1])) if logy else ylim
    else:
        y0, y1 = (float(ya.min()), float(ya.max())) if ya.size else (0.0, 1.0)
        pad = 0.06 * (y1 - y0 if y1 > y0 else (abs(y0) or 1.0))
        y0, y1 = y0 - pad, y1 + pad
    if x1 <= x0:
        x1 = x0 + 1
    if y1 <= y0:
        y1 = y0 + 1

    def X(v):
        return ml + (v - x0) / (x1 - x0) * pw

    def Y(v):
        return mt + ph - (v - y0) / (y1 - y0) * ph

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" class="plot" role="img">']
    out.append(f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" class="pbg"/>')
    for tv in _nice_ticks(x0, x1, 8):
        px = X(tv)
        out.append(f'<line x1="{px:.1f}" y1="{mt}" x2="{px:.1f}" y2="{mt + ph}" class="grid"/>')
        out.append(f'<text x="{px:.1f}" y="{mt + ph + 14}" class="tick" text-anchor="middle">{_fmt(tv)}</text>')
    if logy:
        yt = [float(v) for v in range(int(math.floor(y0)), int(math.ceil(y1)) + 1)]
    else:
        yt = _nice_ticks(y0, y1, 5)
    for tv in yt:
        if tv < y0 or tv > y1:
            continue
        py = Y(tv)
        lab = f"1e{int(tv)}" if logy else _fmt(tv)
        out.append(f'<line x1="{ml}" y1="{py:.1f}" x2="{ml + pw}" y2="{py:.1f}" class="grid"/>')
        out.append(f'<text x="{ml - 6}" y="{py + 4:.1f}" class="tick" text-anchor="end">{lab}</text>')
    for v, lab in vlines or []:
        if x0 <= v <= x1:
            px = X(v)
            out.append(f'<line x1="{px:.1f}" y1="{mt}" x2="{px:.1f}" y2="{mt + ph}" class="vline"/>')
            out.append(f'<text x="{px + 3:.1f}" y="{mt + 11}" class="vlab">{html.escape(lab)}</text>')
    out.append(f'<clipPath id="c{id(series)}"><rect x="{ml}" y="{mt}" width="{pw}" height="{ph}"/></clipPath>')
    for s, x, y, col in prepared:
        pts = []
        seg = []
        for xv, yv in zip(x, y):
            if np.isfinite(yv):
                seg.append(f"{X(xv):.1f},{Y(yv):.1f}")
            elif seg:
                pts.append(seg)
                seg = []
        if seg:
            pts.append(seg)
        dash = ' stroke-dasharray="5,3"' if s.get("dash") else ""
        for sg in pts:
            out.append(f'<polyline clip-path="url(#c{id(series)})" fill="none" stroke="{col}" stroke-width="1.3"{dash} points="{" ".join(sg)}"/>')
    lx = ml + 8
    for s, _, _, col in prepared:
        lab = html.escape(s.get("label", ""))
        out.append(f'<rect x="{lx}" y="{mt + 6}" width="10" height="3" fill="{col}"/>')
        out.append(f'<text x="{lx + 14}" y="{mt + 11}" class="leg">{lab}</text>')
        lx += 22 + 6.5 * len(lab)
    out.append(f'<text x="{ml}" y="16" class="ptitle">{html.escape(title)}</text>')
    out.append(f'<text x="{ml + pw / 2}" y="{height - 6}" class="axl" text-anchor="middle">{html.escape(xlabel)}</text>')
    out.append(f'<text x="14" y="{mt + ph / 2}" class="axl" text-anchor="middle" transform="rotate(-90 14 {mt + ph / 2})">{html.escape(ylabel)}</text>')
    out.append("</svg>")
    return "".join(out)
