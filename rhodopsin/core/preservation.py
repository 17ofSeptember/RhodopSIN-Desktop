"""Visual preservation and frame-level safety limiting.

The engine receives the *requested* delta for a frame and returns the delta
that is actually applied, together with a record of every reduction it made.
Nothing is altered silently: each stage reports the fraction of pixels it
touched and the energy it removed, and frames where the requested modulation
was reduced by more than 1% are logged as constraint events.

Stage order (each stage only ever scales the delta down; it never changes the
direction of the RGB delta vector, so chroma modulation stays luma-neutral):

 1. Scene-change ducking         gain ramp after a detected cut
 2. Adaptive gain maps           highlight/shadow headroom x texture masking,
                                 temporally smoothed (EMA on the gain map only)
 3. Adaptive amplitude limit     per-pixel max |delta| = lerp(L0, L1, strength),
                                 never above the safety amplitude cap
 4. Perceptual constraint        per-pixel dE_OK*100 <= lerp(E0, E1, strength)
 5. Gamut protection             per-pixel scale so src + delta stays in [0, 1]
 6. Frame-level safety limits    brightness / contrast / saturation change caps

Visual Preservation Strength (s, 0..1) interpolates the stage-3 and stage-4
limits and widens the stage-2 highlight/shadow knee by (0.5 + s).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import ndimage

from . import colorspace as cs
from .config import PreservationSettings, SafetySettings
from .parallel import map_rows
from .spatial import area_downscale, area_factor


@dataclass
class FrameConstraintStats:
    frame_index: int
    scene_cut: bool = False
    scene_gain: float = 1.0
    gain_map_mean: float = 1.0
    amp_limited_fraction: float = 0.0
    perceptual_limited_fraction: float = 0.0
    gamut_limited_fraction: float = 0.0
    brightness_scale: float = 1.0
    contrast_scale: float = 1.0
    saturation_scale: float = 1.0
    requested_rms: float = 0.0
    applied_rms: float = 0.0
    retention: float = 1.0          # applied_rms / requested_rms
    max_abs_delta: float = 0.0
    max_delta_e: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)

    def reduced(self) -> bool:
        return self.requested_rms > 0 and self.retention < 0.99


def _rms(d: np.ndarray) -> float:
    v = np.ascontiguousarray(d, dtype=np.float32).ravel()
    return float(np.sqrt(np.dot(v, v) / max(v.size, 1)))


def _chmax_abs(d: np.ndarray) -> np.ndarray:
    """max over the 3 colour channels of |d| (element-wise; much faster than a last-axis reduction)."""
    return np.maximum(np.maximum(np.abs(d[..., 0]), np.abs(d[..., 1])), np.abs(d[..., 2]))


class PreservationEngine:
    def __init__(self, ps: PreservationSettings, safety: SafetySettings, fps: float):
        self.ps, self.safety, self.fps = ps, safety, float(fps)
        s = float(np.clip(ps.strength, 0.0, 1.0))
        self.strength = s
        self.amp_limit = (1 - s) * ps.limit_at_zero_strength + s * ps.limit_at_full_strength
        self.cap = None if safety.override_amplitude_cap else float(safety.amplitude_cap)
        self.de_limit = (1 - s) * ps.delta_e_limit_at_zero_strength + s * ps.delta_e_limit_at_full_strength
        self.knee = max(1e-4, ps.protection_knee * (0.5 + s))
        self._prev_small: np.ndarray | None = None
        self._gain_prev: np.ndarray | None = None
        self._decimate_de = False
        self._frames_since_cut = 10 ** 9
        self.duck_frames = max(1, int(round(ps.scene_change_duck_s * self.fps)))

    @property
    def effective_amplitude_limit(self) -> float:
        lim = self.amp_limit if self.ps.adaptive_limit else np.inf
        if self.cap is not None:
            lim = min(lim, self.cap)
        return float(lim)

    # ------------------------------------------------------------------
    def _scene(self, src: np.ndarray, st: FrameConstraintStats) -> float:
        y = cs.luma(src)
        small = area_downscale(y, area_factor(y.shape[1], 96))
        cut = False
        if self._prev_small is not None and self._prev_small.shape == small.shape:
            diff = float(np.mean(np.abs(small - self._prev_small)))
            cut = diff > self.ps.scene_change_threshold
        self._prev_small = small
        if cut:
            self._frames_since_cut = 0
            st.scene_cut = True
        else:
            self._frames_since_cut += 1
        if self.ps.scene_change_action == "duck" and self._frames_since_cut < self.duck_frames:
            x = self._frames_since_cut / self.duck_frames
            return float(0.5 - 0.5 * np.cos(np.pi * x))
        return 1.0

    def _texture_gain(self, src: np.ndarray) -> np.ndarray | None:
        """Texture-dependent gain (needs neighbourhoods, so it is computed on the whole frame)."""
        if not self.ps.texture_masking:
            return None
        y = cs.luma(src)
        m = ndimage.uniform_filter(y, 7)
        m2 = ndimage.uniform_filter(y * y, 7)
        sd = np.sqrt(np.maximum(m2 - m * m, 0))
        gt = self.ps.texture_floor + (1 - self.ps.texture_floor) * np.clip(sd / max(self.ps.texture_scale, 1e-6), 0, 1)
        return gt.astype(np.float32)

    def _base_gain(self, src: np.ndarray, tex: np.ndarray | None, rs: slice) -> np.ndarray | None:
        g = None
        if self.ps.highlight_shadow_protection:
            y = cs.luma(src)
            g = np.clip(np.minimum(y, 1.0 - y) / np.float32(self.knee), 0.0, 1.0).astype(np.float32)
        if tex is not None:
            g = tex[rs] if g is None else g * tex[rs]
        return g

    def _stripe(self, src: np.ndarray, d: np.ndarray, rs: slice, scene_gain: float,
                tex: np.ndarray | None, smooth: bool) -> tuple:
        """Stages 1-5 for one row stripe (all pixel-local). Returns (d, gain_sum, n_amp, n_de, n_gamut, max_de)."""
        h, w = src.shape[:2]
        if scene_gain < 1.0:
            d = d * np.float32(scene_gain)
        # 2. adaptive gain map (highlight/shadow x texture), EMA-smoothed per pixel
        g = self._base_gain(src, tex, rs)
        gain_sum = float(h * w)
        if g is not None:
            if smooth:
                a = np.float32(np.clip(self.ps.smoothing_alpha, 0.0, 1.0))
                g = a * g + (1 - a) * self._gain_prev[rs]
            self._gain_prev[rs] = g          # each stripe writes only its own rows
            d = d * g[..., None]
            gain_sum = float(g.sum())
        # 3. amplitude limit (per pixel, preserves delta direction)
        n_amp = n_de = n_gam = 0
        max_de = 0.0
        lim = self.effective_amplitude_limit
        if np.isfinite(lim):
            mx = _chmax_abs(d)
            over = mx > lim
            n_amp = int(np.count_nonzero(over))
            if n_amp:
                d = d * np.where(over, lim / np.maximum(mx, 1e-12), 1.0).astype(np.float32)[..., None]
        # 4. perceptual colour-difference constraint
        if self.ps.perceptual_constraint and self.de_limit > 0:
            if self._decimate_de:
                # large frames: dE evaluated on a 2x2-decimated grid, scale applied per 2x2 block
                de_s = cs.delta_e_ok(src[::2, ::2], np.clip(src[::2, ::2] + d[::2, ::2], 0, 1))
                de = np.repeat(np.repeat(de_s, 2, axis=0), 2, axis=1)[:h, :w]
            else:
                de = cs.delta_e_ok(src, np.clip(src + d, 0, 1))
            over = de > self.de_limit
            n_de = int(np.count_nonzero(over))
            if n_de:
                d = d * np.where(over, self.de_limit / np.maximum(de, 1e-12), 1.0).astype(np.float32)[..., None]
                de = np.minimum(de, self.de_limit)
            max_de = float(de.max()) if de.size else 0.0
        # 5. gamut protection: largest s <= 1 such that src + s*d stays inside [0, 1]
        if self.ps.gamut_protection:
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                lm = np.where(d > 0, (1.0 - src) / d, np.where(d < 0, src / -d, np.float32(np.inf)))
            sc = np.minimum(np.minimum(lm[..., 0], lm[..., 1]), lm[..., 2])
            sc = np.clip(np.nan_to_num(sc, nan=1.0, posinf=1.0), 0.0, 1.0).astype(np.float32)
            gm = sc < 1.0
            n_gam = int(np.count_nonzero(gm))
            if n_gam:
                d = d * sc[..., None]
        return d.astype(np.float32, copy=False), gain_sum, n_amp, n_de, n_gam, max_de

    # ------------------------------------------------------------------
    def apply(self, src: np.ndarray, delta: np.ndarray, frame_index: int) -> tuple[np.ndarray, FrameConstraintStats]:
        st = FrameConstraintStats(frame_index)
        req_rms = _rms(delta)
        st.requested_rms = req_rms
        h, w = src.shape[:2]
        # scene detection runs on every frame to keep its state current
        scene_gain = self._scene(src, st) if self.ps.scene_change_detection else 1.0
        st.scene_gain = scene_gain
        uses_gain = self.ps.highlight_shadow_protection or self.ps.texture_masking
        smooth = bool(uses_gain and self.ps.temporal_smoothing and self._gain_prev is not None
                      and self._gain_prev.shape == (h, w))
        if uses_gain and (self._gain_prev is None or self._gain_prev.shape != (h, w)):
            self._gain_prev = np.ones((h, w), np.float32)
        tex = self._texture_gain(src)
        if req_rms == 0.0:
            if uses_gain:
                # keep the smoothed gain map current even when nothing is applied
                g = self._base_gain(src, tex, slice(None))
                if smooth:
                    a = np.float32(np.clip(self.ps.smoothing_alpha, 0.0, 1.0))
                    g = a * g + (1 - a) * self._gain_prev
                self._gain_prev = g
            st.applied_rms = 0.0
            return delta, st
        self._decimate_de = h * w > 1_000_000
        parts = map_rows(lambda rs: self._stripe(src[rs], delta[rs], rs, scene_gain, tex, smooth), h, w, align=2)
        d = parts[0][0] if len(parts) == 1 else np.concatenate([p[0] for p in parts], axis=0)
        npx = float(h * w)
        if uses_gain:
            st.gain_map_mean = float(self._gain_prev.mean())  # full-map mean: independent of stripe order
        st.amp_limited_fraction = sum(p[2] for p in parts) / npx
        st.perceptual_limited_fraction = sum(p[3] for p in parts) / npx
        st.gamut_limited_fraction = sum(p[4] for p in parts) / npx
        st.max_delta_e = max(p[5] for p in parts)

        # 6. frame-level safety limits (evaluated at reduced resolution)
        f = area_factor(src.shape[1], 240)
        s_small = area_downscale(src, f)
        d_small = area_downscale(d, f)
        y0 = cs.luma(s_small)
        y1 = cs.luma(np.clip(s_small + d_small, 0, 1))
        dmean = abs(float(y1.mean() - y0.mean()))
        if dmean > self.safety.max_brightness_change > 0:
            st.brightness_scale = self.safety.max_brightness_change / dmean
        dstd = abs(float(y1.std() - y0.std()))
        if dstd > self.safety.max_contrast_change > 0:
            st.contrast_scale = self.safety.max_contrast_change / dstd
        c0 = cs.chroma_oklab(s_small)
        c1 = cs.chroma_oklab(np.clip(s_small + d_small, 0, 1))
        dsat = float(c1.mean() - c0.mean())
        if dsat > self.safety.max_saturation_change > 0:
            st.saturation_scale = self.safety.max_saturation_change / dsat
        frame_scale = min(st.brightness_scale, st.contrast_scale, st.saturation_scale)
        if frame_scale < 1.0:
            d = d * np.float32(frame_scale)

        st.applied_rms = _rms(d)
        st.retention = st.applied_rms / req_rms if req_rms > 0 else 1.0
        st.max_abs_delta = float(_chmax_abs(d).max())
        return d.astype(np.float32), st
