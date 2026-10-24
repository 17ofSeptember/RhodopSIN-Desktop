"""Visual-difference metrics between reference and processed frames.

All functions take float32 gamma-encoded RGB in 0..1.

* PSNR      - on RGB, peak = 1.0, reported in dB (inf for identical frames).
* SSIM      - Wang et al. (2004) on BT.709 luma, Gaussian window sigma 1.5,
              K1 = 0.01, K2 = 0.03, L = 1.
* dE_OK     - Euclidean OKLab distance x 100.
* dE2000    - CIEDE2000 on CIELAB (D65), evaluated at <= 240 px width.
* deviation - absolute per-channel difference in 8-bit code values.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import ndimage

from . import colorspace as cs
from .spatial import area_downscale, area_factor


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    d = np.ascontiguousarray(a - b, dtype=np.float32).ravel()
    mse = float(np.dot(d, d)) / max(d.size, 1)
    return float("inf") if mse == 0 else 10.0 * np.log10(1.0 / mse)


def ssim(a: np.ndarray, b: np.ndarray, sigma: float = 1.5) -> float:
    x = cs.luma(a).astype(np.float64)
    y = cs.luma(b).astype(np.float64)
    C1, C2 = (0.01) ** 2, (0.03) ** 2
    f = lambda z: ndimage.gaussian_filter(z, sigma, truncate=3.5)
    mx, my = f(x), f(y)
    sxx = f(x * x) - mx * mx
    syy = f(y * y) - my * my
    sxy = f(x * y) - mx * my
    num = (2 * mx * my + C1) * (2 * sxy + C2)
    den = (mx * mx + my * my + C1) * (sxx + syy + C2)
    return float(np.mean(num / den))


@dataclass
class FrameMetrics:
    frame_index: int
    psnr_db: float
    ssim: float
    mean_abs_dev: float        # 8-bit code values
    max_abs_dev: float         # 8-bit code values
    mean_delta_e_ok: float
    max_delta_e_ok: float
    mean_delta_e2000: float
    max_delta_e2000: float
    temporal_diff_ref: float   # mean |frame_t - frame_{t-1}| of the reference (code values)
    temporal_diff_out: float   # same for the processed video
    added_temporal_energy: float  # temporal_diff_out - temporal_diff_ref

    def to_dict(self) -> dict:
        return asdict(self)


class VisualMetricsAccumulator:
    """Computes per-frame metrics and running summaries."""

    def __init__(self) -> None:
        self.rows: list[FrameMetrics] = []
        self._prev_ref: np.ndarray | None = None
        self._prev_out: np.ndarray | None = None

    def update(self, index: int, ref: np.ndarray, out: np.ndarray, compute: bool = True) -> FrameMetrics | None:
        td_ref = float(np.mean(np.abs(ref - self._prev_ref)) * 255) if self._prev_ref is not None else 0.0
        td_out = float(np.mean(np.abs(out - self._prev_out)) * 255) if self._prev_out is not None else 0.0
        self._prev_ref, self._prev_out = ref, out
        if not compute:
            return None
        diff = np.abs(out - ref) * 255.0
        de = cs.delta_e_ok(ref, out)
        # CIEDE2000 is expensive; evaluate it at <= 240 px width (documented)
        f2k = area_factor(ref.shape[1], 240)
        de2k = cs.delta_e2000(area_downscale(ref, f2k), area_downscale(out, f2k))
        m = FrameMetrics(
            frame_index=index,
            psnr_db=psnr(ref, out),
            ssim=ssim(ref, out),
            mean_abs_dev=float(diff.mean()),
            max_abs_dev=float(diff.max()),
            mean_delta_e_ok=float(de.mean()),
            max_delta_e_ok=float(de.max()),
            mean_delta_e2000=float(de2k.mean()),
            max_delta_e2000=float(de2k.max()),
            temporal_diff_ref=td_ref,
            temporal_diff_out=td_out,
            added_temporal_energy=td_out - td_ref,
        )
        self.rows.append(m)
        return m

    def summary(self) -> dict:
        if not self.rows:
            return {}
        def col(name):
            return np.array([getattr(r, name) for r in self.rows], dtype=np.float64)
        ps = col("psnr_db")
        finite = ps[np.isfinite(ps)]
        return {
            "frames_measured": len(self.rows),
            "psnr_db_mean": float(finite.mean()) if finite.size else float("inf"),
            "psnr_db_min": float(finite.min()) if finite.size else float("inf"),
            "identical_frames": int(np.sum(~np.isfinite(ps))),
            "ssim_mean": float(col("ssim").mean()),
            "ssim_min": float(col("ssim").min()),
            "mean_abs_dev": float(col("mean_abs_dev").mean()),
            "max_abs_dev": float(col("max_abs_dev").max()),
            "mean_delta_e_ok": float(col("mean_delta_e_ok").mean()),
            "max_delta_e_ok": float(col("max_delta_e_ok").max()),
            "mean_delta_e2000": float(col("mean_delta_e2000").mean()),
            "max_delta_e2000": float(col("max_delta_e2000").max()),
            "mean_temporal_diff_ref": float(col("temporal_diff_ref").mean()),
            "mean_temporal_diff_out": float(col("temporal_diff_out").mean()),
            "mean_added_temporal_energy": float(col("added_temporal_energy").mean()),
        }
