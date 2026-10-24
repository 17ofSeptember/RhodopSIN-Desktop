"""Spatial region masks and image resampling helpers."""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import ndimage

from .config import ExperimentProfile, Region

log = logging.getLogger(__name__)


def _grid(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    ys = (np.arange(h, dtype=np.float32) + 0.5) / h
    xs = (np.arange(w, dtype=np.float32) + 0.5) / w
    return np.meshgrid(xs, ys)


@lru_cache(maxsize=16)
def _load_custom(path: str, h: int, w: int) -> np.ndarray:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Custom mask not found: {path}")
    if p.suffix.lower() == ".npy":
        arr = np.load(p).astype(np.float32)
        if arr.ndim == 3:
            arr = arr.mean(axis=2)
        if arr.max() > 1.0:
            arr = arr / 255.0
        zoom = (h / arr.shape[0], w / arr.shape[1])
        return np.clip(ndimage.zoom(arr, zoom, order=1)[:h, :w], 0, 1)
    import av
    with av.open(str(p)) as c:
        frame = next(c.decode(video=0))
        g = frame.reformat(width=w, height=h, format="gray").to_ndarray()
    return g.astype(np.float32) / 255.0


def region_mask(region: Region, h: int, w: int) -> np.ndarray:
    """Return a float32 (h, w) weighting mask in 0..1 for a region definition."""
    X, Y = _grid(h, w)
    s = region.shape
    m_dim = min(h, w)
    if s == "full":
        m = np.ones((h, w), np.float32)
    elif s == "rect":
        m = ((X >= region.x) & (X < region.x + region.w) & (Y >= region.y) & (Y < region.y + region.h)).astype(np.float32)
    elif s == "ellipse":
        cx, cy = region.x + region.w / 2, region.y + region.h / 2
        rx, ry = max(region.w / 2, 1e-6), max(region.h / 2, 1e-6)
        m = ((((X - cx) / rx) ** 2 + ((Y - cy) / ry) ** 2) <= 1.0).astype(np.float32)
    elif s == "circle":
        dx = (X - region.cx) * w
        dy = (Y - region.cy) * h
        m = ((dx * dx + dy * dy) <= (region.radius * m_dim) ** 2).astype(np.float32)
    elif s == "edges":
        b = region.border * m_dim
        px, py = X * w, Y * h
        m = ((px < b) | (px > w - b) | (py < b) | (py > h - b)).astype(np.float32)
    elif s == "center":
        f = region.center_fraction
        m = ((np.abs(X - 0.5) <= f / 2) & (np.abs(Y - 0.5) <= f / 2)).astype(np.float32)
    elif s == "gradient":
        if region.gradient_type == "radial":
            dx = (X - region.cx) * w / m_dim
            dy = (Y - region.cy) * h / m_dim
            pos = np.sqrt(dx * dx + dy * dy)
        else:
            a = np.deg2rad(region.gradient_angle_deg)
            ca, sa = np.cos(a), np.sin(a)
            # project onto the direction; normalise so the frame spans 0..1
            proj = (X - 0.5) * ca + (Y - 0.5) * sa
            span = 0.5 * (abs(ca) + abs(sa))
            pos = proj / (2 * span) + 0.5
        lo, hi = region.gradient_start, region.gradient_end
        if hi == lo:
            m = (pos >= lo).astype(np.float32)
        else:
            m = np.clip((pos - lo) / (hi - lo), 0, 1).astype(np.float32)
    elif s == "custom":
        m = _load_custom(region.mask_path, h, w).copy()
    else:
        raise ValueError(f"Unknown region shape '{s}'")
    if region.feather > 0:
        m = ndimage.gaussian_filter(m, sigma=region.feather * m_dim).astype(np.float32)
    if region.invert:
        m = 1.0 - m
    return np.clip(m * float(region.weight), 0.0, 1.0).astype(np.float32)


def build_masks(profile: ExperimentProfile, h: int, w: int) -> dict[str, np.ndarray]:
    masks = {r.id: region_mask(r, h, w) for r in profile.regions}
    masks.setdefault("full", np.ones((h, w), np.float32))
    return masks


def coverage(mask: np.ndarray) -> float:
    """Weighted fraction of the frame covered by a mask."""
    return float(mask.mean())


# --------------------------------------------------------------------------
# Resampling helpers
# --------------------------------------------------------------------------

def area_factor(w: int, max_width: int) -> int:
    if max_width <= 0 or w <= max_width:
        return 1
    return int(np.ceil(w / max_width))


def area_downscale(img: np.ndarray, factor: int) -> np.ndarray:
    """Box-filter downscale by an integer factor (crops the remainder)."""
    if factor <= 1:
        return img
    h, w = img.shape[:2]
    h2, w2 = h // factor, w // factor
    v = img[: h2 * factor, : w2 * factor]
    tail = v.shape[2:]
    # two contiguous-friendly reductions (rows, then columns) are much faster than one strided mean
    a = v.reshape((h2, factor, w2 * factor) + tail).sum(axis=1, dtype=np.float32)
    b = a.reshape((h2, w2, factor) + tail).sum(axis=2, dtype=np.float32)
    return b * np.float32(1.0 / (factor * factor))
