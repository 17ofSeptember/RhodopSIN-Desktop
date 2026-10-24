"""Colour-space transforms and component read-outs.

Conventions
-----------
* Frames are float32 arrays (H, W, 3) holding gamma-encoded (sRGB / BT.709
  transfer) RGB in 0..1.
* Y'CbCr uses BT.709 coefficients on the gamma-encoded values (full range).
* "luminance_linear" is relative luminance Y (CIE) from linearised sRGB.
* OKLab follows Ottosson (2020); CIELAB uses the D65 white point.
* Lab components are reported divided by 100 so that all components share
  the "fraction of full scale" convention used by oscillator amplitudes.
"""

from __future__ import annotations

import numpy as np

KR, KG, KB = 0.2126, 0.7152, 0.0722           # BT.709 luma coefficients
LUMA = np.array([KR, KG, KB], dtype=np.float32)

# Unit RGB delta vectors (gamma domain) for the linear chroma targets.
# Each vector changes its own read-out component by exactly 1.0 and leaves
# BT.709 luma Y' unchanged (luma-constant chromatic modulation).
_CB_VEC = np.array([0.0, -2.0 * KB * (1 - KB) / KG, 2.0 * (1 - KB)], dtype=np.float32)
_CR_VEC = np.array([2.0 * (1 - KR), -2.0 * KR * (1 - KR) / KG, 0.0], dtype=np.float32)
_RG_VEC = np.array([2 * KG / (KR + KG), -2 * KR / (KR + KG), 0.0], dtype=np.float32)
_BY_VEC = np.array([-2 * KB, -2 * KB, 2 * (1 - KB)], dtype=np.float32)

LINEAR_TARGET_VECTORS = {
    "red": np.array([1.0, 0.0, 0.0], dtype=np.float32),
    "green": np.array([0.0, 1.0, 0.0], dtype=np.float32),
    "blue": np.array([0.0, 0.0, 1.0], dtype=np.float32),
    "rgb": np.array([1.0, 1.0, 1.0], dtype=np.float32),
    "luma": np.array([1.0, 1.0, 1.0], dtype=np.float32),
    "cb": _CB_VEC,
    "cr": _CR_VEC,
    "rg_opponent": _RG_VEC,
    "by_opponent": _BY_VEC,
}
NONLINEAR_TARGETS = ("oklab_L", "oklab_a", "oklab_b", "lab_L", "lab_a", "lab_b")


def _mat(img: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Apply a 3x3 matrix to the last axis using a single BLAS call."""
    shp = img.shape
    return (np.ascontiguousarray(img, dtype=np.float32).reshape(-1, 3) @ m.T).reshape(shp)


# --------------------------------------------------------------------------
# Transfer functions
# --------------------------------------------------------------------------

def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return np.where(x <= 0.04045, x / 12.92, np.power(np.maximum(x + 0.055, 0) / 1.055, 2.4)).astype(np.float32)


_LUT16 = None


def srgb_to_linear_fast(x: np.ndarray) -> np.ndarray:
    """Table-based linearisation (max abs error ~1.8e-5) for metrics and constraints.

    The modulation path always uses the exact ``srgb_to_linear``.
    """
    global _LUT16
    x = np.asarray(x, dtype=np.float32)
    if x.size < 4096:
        return srgb_to_linear(x)
    if _LUT16 is None:
        _LUT16 = srgb_to_linear(np.arange(65536, dtype=np.float64) / 65535.0)
    idx = np.rint(np.clip(x, 0.0, 1.0) * 65535.0).astype(np.uint16)
    out = _LUT16[idx]
    oob = (x < 0) | (x > 1)
    if oob.any():
        out[oob] = srgb_to_linear(x[oob])
    return out


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return np.where(x <= 0.0031308, 12.92 * x,
                    1.055 * np.power(np.maximum(x, 0), 1 / 2.4) - 0.055).astype(np.float32)


# --------------------------------------------------------------------------
# Y'CbCr (BT.709, full range, gamma domain)
# --------------------------------------------------------------------------

def luma(rgb: np.ndarray) -> np.ndarray:
    return rgb[..., 0] * KR + rgb[..., 1] * KG + rgb[..., 2] * KB


def rgb_to_ycbcr(rgb: np.ndarray) -> np.ndarray:
    y = luma(rgb)
    cb = (rgb[..., 2] - y) / (2 * (1 - KB))
    cr = (rgb[..., 0] - y) / (2 * (1 - KR))
    return np.stack([y, cb, cr], axis=-1)


def ycbcr_to_rgb(ycc: np.ndarray) -> np.ndarray:
    y, cb, cr = ycc[..., 0], ycc[..., 1], ycc[..., 2]
    r = y + 2 * (1 - KR) * cr
    b = y + 2 * (1 - KB) * cb
    g = (y - KR * r - KB * b) / KG
    return np.stack([r, g, b], axis=-1)


# --------------------------------------------------------------------------
# OKLab
# --------------------------------------------------------------------------

_M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                [0.2119034982, 0.6806995451, 0.1073969566],
                [0.0883024619, 0.2817188376, 0.6299787005]], dtype=np.float32)
_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                [1.9779984951, -2.4285922050, 0.4505937099],
                [0.0259040371, 0.7827717662, -0.8086757660]], dtype=np.float32)
_M1_INV = np.linalg.inv(_M1.astype(np.float64)).astype(np.float32)
_M2_INV = np.linalg.inv(_M2.astype(np.float64)).astype(np.float32)


def _cbrt_fast(x: np.ndarray) -> np.ndarray:
    """Cube root via exp/log (rel. error ~2e-7, ~7x faster than np.cbrt for float32); sign-preserving."""
    a = np.abs(x)
    y = np.exp(np.log(np.maximum(a, np.float32(1e-30))) * np.float32(1.0 / 3.0))
    return np.where(x < 0, -y, y).astype(np.float32, copy=False)


def rgb_to_oklab(rgb: np.ndarray, fast: bool = False) -> np.ndarray:
    lin = srgb_to_linear_fast(rgb) if fast else srgb_to_linear(rgb)
    lms_ = _cbrt_fast(_mat(lin, _M1)) if fast else np.cbrt(_mat(lin, _M1))
    return _mat(lms_, _M2).astype(np.float32)


def oklab_to_rgb(lab: np.ndarray) -> np.ndarray:
    lms_ = _mat(lab, _M2_INV)
    lin = _mat(lms_ * lms_ * lms_, _M1_INV)
    return linear_to_srgb(lin)


# --------------------------------------------------------------------------
# CIELAB (D65)
# --------------------------------------------------------------------------

_RGB2XYZ = np.array([[0.4124564, 0.3575761, 0.1804375],
                     [0.2126729, 0.7151522, 0.0721750],
                     [0.0193339, 0.1191920, 0.9503041]], dtype=np.float32)
_XYZ2RGB = np.linalg.inv(_RGB2XYZ.astype(np.float64)).astype(np.float32)
_WHITE = np.array([0.95047, 1.0, 1.08883], dtype=np.float32)
_EPS = 216 / 24389
_KAPPA = 24389 / 27


def rgb_to_lab(rgb: np.ndarray, fast: bool = False) -> np.ndarray:
    """sRGB (gamma) -> CIELAB with L in 0..100."""
    xyz = _mat(srgb_to_linear_fast(rgb) if fast else srgb_to_linear(rgb), _RGB2XYZ) / _WHITE
    f = np.where(xyz > _EPS, np.cbrt(xyz), (_KAPPA * xyz + 16) / 116)
    L = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1).astype(np.float32)


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    fy = (L + 16) / 116
    fx = fy + a / 500
    fz = fy - b / 200
    def finv(f):
        f3 = f ** 3
        return np.where(f3 > _EPS, f3, (116 * f - 16) / _KAPPA)
    xyz = np.stack([finv(fx), np.where(L > _KAPPA * _EPS, fy ** 3, L / _KAPPA), finv(fz)], axis=-1) * _WHITE
    return linear_to_srgb(_mat(xyz, _XYZ2RGB))


# --------------------------------------------------------------------------
# Colour differences
# --------------------------------------------------------------------------

def delta_e_ok(rgb1: np.ndarray, rgb2: np.ndarray) -> np.ndarray:
    """Euclidean OKLab difference x 100 (roughly comparable to dE76 magnitudes)."""
    return 100.0 * np.linalg.norm(rgb_to_oklab(rgb1, True) - rgb_to_oklab(rgb2, True), axis=-1)


def delta_e76(rgb1: np.ndarray, rgb2: np.ndarray) -> np.ndarray:
    return np.linalg.norm(rgb_to_lab(rgb1, True) - rgb_to_lab(rgb2, True), axis=-1)


def delta_e2000(rgb1: np.ndarray, rgb2: np.ndarray) -> np.ndarray:
    """CIEDE2000 (Sharma et al. 2005 formulation), vectorised."""
    return delta_e2000_lab(rgb_to_lab(rgb1, True), rgb_to_lab(rgb2, True))


def delta_e2000_lab(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """CIEDE2000 between CIELAB arrays (..., 3)."""
    lab1 = np.asarray(lab1, dtype=np.float64)
    lab2 = np.asarray(lab2, dtype=np.float64)
    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]
    C1 = np.hypot(a1, b1)
    C2 = np.hypot(a2, b2)
    Cm = 0.5 * (C1 + C2)
    G = 0.5 * (1 - np.sqrt(Cm ** 7 / (Cm ** 7 + 25.0 ** 7)))
    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1p, C2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360
    dLp = L2 - L1
    dCp = C2p - C1p
    dhp = h2p - h1p
    dhp = np.where(dhp > 180, dhp - 360, dhp)
    dhp = np.where(dhp < -180, dhp + 360, dhp)
    dhp = np.where(C1p * C2p == 0, 0, dhp)
    dHp = 2 * np.sqrt(C1p * C2p) * np.sin(np.radians(dhp) / 2)
    Lpm = 0.5 * (L1 + L2)
    Cpm = 0.5 * (C1p + C2p)
    hsum = h1p + h2p
    hpm = np.where(np.abs(h1p - h2p) > 180, np.where(hsum < 360, (hsum + 360) / 2, (hsum - 360) / 2), hsum / 2)
    hpm = np.where(C1p * C2p == 0, hsum, hpm)
    T = (1 - 0.17 * np.cos(np.radians(hpm - 30)) + 0.24 * np.cos(np.radians(2 * hpm))
         + 0.32 * np.cos(np.radians(3 * hpm + 6)) - 0.20 * np.cos(np.radians(4 * hpm - 63)))
    dtheta = 30 * np.exp(-(((hpm - 275) / 25) ** 2))
    Rc = 2 * np.sqrt(Cpm ** 7 / (Cpm ** 7 + 25.0 ** 7))
    Sl = 1 + 0.015 * (Lpm - 50) ** 2 / np.sqrt(20 + (Lpm - 50) ** 2)
    Sc = 1 + 0.045 * Cpm
    Sh = 1 + 0.015 * Cpm * T
    Rt = -np.sin(np.radians(2 * dtheta)) * Rc
    return np.sqrt((dLp / Sl) ** 2 + (dCp / Sc) ** 2 + (dHp / Sh) ** 2 + Rt * (dCp / Sc) * (dHp / Sh))


# --------------------------------------------------------------------------
# Component read-out
# --------------------------------------------------------------------------

def component(rgb: np.ndarray, name: str) -> np.ndarray:
    """Per-pixel value of a named read-out component (see config.COMPONENTS)."""
    if name == "red":
        return rgb[..., 0]
    if name == "green":
        return rgb[..., 1]
    if name == "blue":
        return rgb[..., 2]
    if name in ("luma", "rgb"):
        return luma(rgb)
    if name == "luminance_linear":
        return luma(srgb_to_linear(rgb))
    if name == "cb":
        return (rgb[..., 2] - luma(rgb)) / (2 * (1 - KB))
    if name == "cr":
        return (rgb[..., 0] - luma(rgb)) / (2 * (1 - KR))
    if name == "rg_opponent":
        return 0.5 * (rgb[..., 0] - rgb[..., 1])
    if name == "by_opponent":
        return 0.5 * (rgb[..., 2] - 0.5 * (rgb[..., 0] + rgb[..., 1]))
    if name.startswith("oklab_"):
        return rgb_to_oklab(rgb)[..., "Lab".index(name[-1])]
    if name.startswith("lab_"):
        return rgb_to_lab(rgb)[..., "Lab".index(name[-1])] / 100.0
    raise ValueError(f"Unknown component '{name}'")


def weighted_mean(values: np.ndarray, weights: np.ndarray | None) -> float:
    if weights is None:
        return float(values.mean())
    s = float(weights.sum())
    if s <= 0:
        return float("nan")
    return float((values * weights).sum() / s)


def chroma_oklab(rgb: np.ndarray) -> np.ndarray:
    lab = rgb_to_oklab(rgb, True)
    return np.hypot(lab[..., 1], lab[..., 2])
