"""Neutral Visual Stimulus Generator.

Generates visually neutral, non-representational base videos from a deterministic seed.  No
image content is imported, and the generator contains no text, glyph, object or scene
primitives: every method is built from smooth fields (gradients, band-limited spectral noise,
plane-wave interference, blurred value noise, soft geometric lattices).

Common model
------------
A scalar field v(x, y, t) with zero mean and unit spatial standard deviation is produced by the
selected method.  Colour is composed in BT.709 Y'CbCr (gamma domain):

    Y'  = luminance + contrast * v
    Cb  = saturation * cos(hue) * (1 + color_spread * u)
    Cr  = saturation * sin(hue) * (1 + color_spread * u)

where u is an independent, slowly varying field (zero mean, unit std).  saturation = 0 gives a
grayscale stimulus.

Spectral synthesis (methods filtered_noise, texture, abstract_motion)
--------------------------------------------------------------------
    V(k) = A(|k|) * exp(i * (phi_k + 2*pi*nu_k*t)) * exp(-2*pi*i*k.d(t)),  v = Re(IFFT2(V)) normalised
    A(f) = f^-(1 + 2*complexity) * exp(-(log2(f/spatial_freq))^2 / (2*bw^2))
phi_k ~ U(0, 2pi) and nu_k ~ temporal_variation * N(0, 1) are drawn from the seed, d(t) is a
drift of motion_speed frame-widths/s.  The field is periodic, so drift and evolution are smooth
and exactly reproducible.

No visual background can be guaranteed to be free of subjective associations; the generator
only removes obvious semantic content and makes the background identical across conditions.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy import ndimage

from ..core import colorspace as cs
from ..core.config import EncodingSettings, parse_fps
from ..core.media import VideoEncoder, build_ffmpeg_command

BG_METHODS = {
    "gradient": "Smooth grayscale gradient",
    "texture": "Low-detail procedural texture",
    "filtered_noise": "Spatially filtered noise",
    "abstract_motion": "Low-contrast abstract motion",
    "patterns": "Slowly changing non-representational pattern",
    "geometric": "Controlled geometric texture",
    "static_field": "Static neutral field",
    "luminance_texture": "Pseudorandom luminance texture",
}


@dataclass
class BackgroundSettings:
    method: str = "filtered_noise"
    width: int = 640
    height: int = 360
    fps: str = "60"
    duration: float = 8.0
    seed: int = 1
    luminance: float = 0.45
    contrast: float = 0.06
    saturation: float = 0.0
    hue_deg: float = 210.0
    color_spread: float = 0.0
    complexity: float = 0.3          # 0 smooth .. 1 detailed (spectral slope / octaves)
    spatial_freq: float = 2.0        # cycles per frame width
    motion_speed: float = 0.01       # frame widths per second
    temporal_variation: float = 0.05 # rate of pattern change (Hz scale)

    def to_dict(self) -> dict:
        return asdict(self)

    def n_frames(self) -> int:
        return int(round(self.duration * float(parse_fps(self.fps))))

    def hash(self) -> str:
        import json
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()


def _norm(v: np.ndarray) -> np.ndarray:
    v = v - v.mean()
    s = v.std()
    return (v / s if s > 1e-12 else v).astype(np.float32)


class BackgroundRenderer:
    """Deterministic frame renderer for a BackgroundSettings instance."""

    def __init__(self, bs: BackgroundSettings):
        if bs.method not in BG_METHODS:
            raise ValueError(f"Unknown background method '{bs.method}'")
        self.bs = bs
        h, w = bs.height, bs.width
        self.rng = np.random.default_rng(np.random.SeedSequence([int(bs.seed), 0x52484F44]))
        self.kx = np.fft.rfftfreq(w)[None, :] * w      # cycles per frame width
        self.ky = np.fft.fftfreq(h)[:, None] * h       # cycles per frame height
        fy_w = self.ky * (w / h)                          # convert to cycles per frame width
        self.kr = np.sqrt(self.kx ** 2 + fy_w ** 2)
        shape = self.kr.shape
        self.phase = self.rng.uniform(0, 2 * np.pi, shape)
        self.rate = self.rng.standard_normal(shape)
        self.phase_u = self.rng.uniform(0, 2 * np.pi, shape)
        self.rate_u = self.rng.standard_normal(shape)
        self.drift_dir = self.rng.uniform(0, 2 * np.pi)
        f0 = max(bs.spatial_freq, 0.25)
        beta = 1.0 + 2.0 * float(np.clip(bs.complexity, 0, 1))
        bw = 0.5 + 1.5 * float(np.clip(bs.complexity, 0, 1))      # octaves
        kr = np.where(self.kr > 0, self.kr, 1.0)
        amp = kr ** (-beta) * np.exp(-(np.log2(kr / f0)) ** 2 / (2 * bw ** 2))
        amp[self.kr == 0] = 0.0
        if bs.method == "texture":
            amp = kr ** (-1.0) * np.exp(-(np.log2(kr / f0)) ** 2 / (2 * 0.35 ** 2))
            amp[self.kr == 0] = 0
        self.amp = amp
        amp_u = np.exp(-(kr / 1.0) ** 2)
        amp_u[self.kr == 0] = 0
        self.amp_u = amp_u
        # value noise / lattice / waves
        cell = max(4, int(w / max(bs.spatial_freq * 4, 1)))
        self.value_grid = self.rng.standard_normal((h // cell + 3, w // cell + 3))
        self.value_cell = cell
        self.waves = [(self.rng.uniform(0, np.pi), self.rng.uniform(0.6, 1.4) * f0, self.rng.uniform(0, 2 * np.pi),
                       self.rng.standard_normal() * 0.1) for _ in range(3)]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        self.xn, self.yn = xx / w, yy / w     # both in frame-width units

    def _spectral(self, amp, phase, rate, t, drift=True) -> np.ndarray:
        bs = self.bs
        ph = phase + 2 * np.pi * bs.temporal_variation * rate * t
        if drift and bs.motion_speed:
            dx = bs.motion_speed * t * np.cos(self.drift_dir)
            dy = bs.motion_speed * t * np.sin(self.drift_dir) * (bs.width / bs.height)
            ph = ph - 2 * np.pi * (self.kx * dx + self.ky * dy)
        V = amp * np.exp(1j * ph)
        return np.fft.irfft2(V, s=(bs.height, bs.width))

    def field(self, t: float) -> np.ndarray:
        bs = self.bs
        m = bs.method
        if m == "static_field":
            return np.zeros((bs.height, bs.width), np.float32)
        if m == "gradient":
            ang = self.drift_dir + 2 * np.pi * bs.temporal_variation * 0.1 * t
            p = (self.xn - 0.5) * np.cos(ang) + (self.yn - 0.5 * bs.height / bs.width) * np.sin(ang)
            p = p + bs.motion_speed * t
            return _norm(np.cos(2 * np.pi * p * max(bs.spatial_freq, 0.1) * 0.5))
        if m in ("filtered_noise", "texture", "abstract_motion"):
            f = self._spectral(self.amp, self.phase, self.rate, t)
            if m == "abstract_motion":
                f = np.tanh(1.2 * _norm(f))
            return _norm(f)
        if m == "patterns":
            v = np.zeros((bs.height, bs.width), np.float32)
            for th, fr, ph, dr in self.waves:
                ang = th + 2 * np.pi * bs.temporal_variation * 0.2 * dr * t * 10
                v += np.cos(2 * np.pi * fr * (self.xn * np.cos(ang) + self.yn * np.sin(ang))
                            + ph + 2 * np.pi * bs.motion_speed * 10 * t)
            return _norm(v)
        if m == "geometric":
            per = 1.0 / max(bs.spatial_freq * 2, 0.5)
            ox = bs.motion_speed * t
            gx = np.cos(2 * np.pi * (self.xn + ox) / per)
            gy = np.cos(2 * np.pi * self.yn / per)
            v = np.tanh(2.5 * gx * gy)
            v = ndimage.gaussian_filter(v, sigma=max(1.0, (1 - bs.complexity) * per * bs.width * 0.08))
            return _norm(v)
        if m == "luminance_texture":
            c = self.value_cell
            g = self.value_grid
            shift = bs.motion_speed * t * bs.width / c
            evolve = np.sin(2 * np.pi * bs.temporal_variation * t + g * 3.0) * 0.5
            grid = g * np.cos(2 * np.pi * bs.temporal_variation * t * 0.5) + evolve
            zoom = ndimage.zoom(grid, c, order=3)
            ox = int(shift) % max(1, zoom.shape[1] - bs.width)
            v = zoom[: bs.height, ox: ox + bs.width]
            if v.shape != (bs.height, bs.width):
                v = np.pad(v, ((0, bs.height - v.shape[0]), (0, bs.width - v.shape[1])), mode="edge")
            sig = max(0.0, (1 - bs.complexity) * c * 0.4)
            if sig > 0:
                v = ndimage.gaussian_filter(v, sig)
            return _norm(v)
        raise ValueError(m)

    def frame(self, t: float) -> np.ndarray:
        bs = self.bs
        v = self.field(t)
        y = bs.luminance + bs.contrast * v
        if bs.saturation > 0:
            u = _norm(self._spectral(self.amp_u, self.phase_u, self.rate_u, t, drift=False)) if bs.color_spread else 0.0
            hue = np.deg2rad(bs.hue_deg)
            cb = bs.saturation * np.cos(hue) * (1 + bs.color_spread * u)
            cr = bs.saturation * np.sin(hue) * (1 + bs.color_spread * u)
            ycc = np.stack([y, np.broadcast_to(cb, y.shape), np.broadcast_to(cr, y.shape)], -1)
            rgb = cs.ycbcr_to_rgb(ycc)
        else:
            rgb = np.repeat(y[..., None], 3, axis=2)
        return np.clip(rgb, 0.0, 1.0).astype(np.float32)


def generate_base(bs: BackgroundSettings, path: str | Path, bit_depth: int = 16) -> dict:
    """Render and encode the base video (FFV1, lossless, silent, no descriptive metadata)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fps = parse_fps(bs.fps)
    enc = EncodingSettings(container="mkv", codec="ffv1", pix_fmt="gbrp16le" if bit_depth > 8 else "gbrp",
                           bit_depth=bit_depth, audio="none")
    r = BackgroundRenderer(bs)
    n = bs.n_frames()
    cmd = build_ffmpeg_command(enc, bs.width, bs.height, fps, str(path), metadata={"title": "", "comment": ""})
    # no metadata, and bit-exact muxing (deterministic Matroska UIDs) so the file is reproducible byte for byte
    cmd[-1:-1] = ["-map_metadata", "-1", "-fflags", "+bitexact", "-flags:v", "+bitexact"]
    e = VideoEncoder(cmd, bs.width, bs.height, bit_depth)
    lum = []
    try:
        for i in range(n):
            f = r.frame(i / float(fps))
            lum.append((float(cs.luma(f).mean()), float(cs.luma(f).std())))
            e.write_quantized(e.quantize(f))
        e.close()
    except BaseException:
        e.abort()
        raise
    a = np.array(lum)
    return {
        "path": str(path), "frames": n, "fps": f"{fps.numerator}/{fps.denominator}", "settings": bs.to_dict(),
        "settings_hash": bs.hash(), "file_sha256": file_sha256(path),
        "mean_luma": float(a[:, 0].mean()), "mean_luma_range": [float(a[:, 0].min()), float(a[:, 0].max())],
        "mean_spatial_std": float(a[:, 1].mean()),
    }


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
