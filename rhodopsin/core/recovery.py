"""Post-export signal recovery.

After encoding, the exported file is reopened and decoded.  For every output
frame the decoded pixels are compared with the *reference* decoded at the same
output timestamp:

* reference = "source"  - the source video re-sampled with the identical
                          output plan (same frame selection, same scaling)
* reference = "control" - a baseline export made with identical encoding
                          settings but zero modulation

A probe reads one colour component as a weighted spatial mean over a region
(or a small pixel neighbourhood).  The recovered modulation for a probe is

    r_P(t) = readout_P(export(t)) - readout_P(reference(t))

which removes scene content that is common to both, rather than assuming a
constant background.  The reference read-out itself is kept as the
"background" signal for signal-to-background analysis.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from typing import Callable

import av
import numpy as np

from . import colorspace as cs
from .config import ExperimentProfile, Probe, target_to_component
from .media import VideoInfo, frame_to_rgb, probe as probe_media, timing_report
from .metrics import VisualMetricsAccumulator
from .spatial import area_downscale, area_factor
from .timeline import OutputPlan, SourceSampler

log = logging.getLogger(__name__)

CHANNELS = ("red", "green", "blue", "luma")


@dataclass
class ProbeSpec:
    id: str
    component: str
    region: str = ""
    px: int = -1
    py: int = -1
    radius: int = 2
    weights: np.ndarray | None = None     # analysis-resolution weights for region probes
    auto: bool = True

    @property
    def is_pixel(self) -> bool:
        return not self.region

    def describe(self) -> str:
        if self.is_pixel:
            return f"{self.component} @ pixel ({self.px},{self.py}) r={self.radius}"
        return f"{self.component} @ region '{self.region}'"


def build_probes(profile: ExperimentProfile, masks_small: dict[str, np.ndarray],
                 include_channels: bool = True) -> list[ProbeSpec]:
    probes: list[ProbeSpec] = []
    seen: set[str] = set()

    def add(p: ProbeSpec) -> None:
        if p.id not in seen:
            seen.add(p.id)
            probes.append(p)

    oscs = [] if profile.baseline_only else profile.enabled_oscillators()
    regions_used: list[str] = []
    for o in oscs:
        if o.combine != "add":
            continue
        comp = target_to_component(o.target)
        add(ProbeSpec(f"{comp}@{o.region}", comp, o.region, weights=masks_small[o.region]))
        if o.region not in regions_used:
            regions_used.append(o.region)
    if not regions_used:
        regions_used = ["full"]
        add(ProbeSpec("luma@full", "luma", "full", weights=masks_small["full"]))
    if include_channels:
        for r in regions_used:
            for ch in CHANNELS:
                add(ProbeSpec(f"{ch}@{r}", ch, r, weights=masks_small[r]))
    for up in profile.verification.probes:
        up = up if isinstance(up, Probe) else Probe(**up)
        if up.region:
            if up.region not in masks_small:
                raise KeyError(f"Probe {up.id} references unknown region '{up.region}'")
            add(ProbeSpec(up.id, up.component, up.region, weights=masks_small[up.region], auto=False))
        else:
            add(ProbeSpec(up.id, up.component, "", up.px, up.py, up.radius, auto=False))
    return probes


# Components that are linear in gamma-encoded RGB: value = coeff . (R, G, B)
_KR, _KG, _KB = cs.KR, cs.KG, cs.KB
LINEAR_COMPONENT_COEFFS = {
    "red": (1.0, 0.0, 0.0),
    "green": (0.0, 1.0, 0.0),
    "blue": (0.0, 0.0, 1.0),
    "luma": (_KR, _KG, _KB),
    "cb": (-_KR / (2 * (1 - _KB)), -_KG / (2 * (1 - _KB)), (1 - _KB) / (2 * (1 - _KB))),
    "cr": ((1 - _KR) / (2 * (1 - _KR)), -_KG / (2 * (1 - _KR)), -_KB / (2 * (1 - _KR))),
    "rg_opponent": (0.5, -0.5, 0.0),
    "by_opponent": (-0.25, -0.25, 0.5),
}


class ProbeReader:
    """Computes probe read-outs for full-resolution frames.

    Region probes on components that are linear in RGB are evaluated exactly at full
    resolution with a single matrix product (normalised region weights x frame pixels).
    Non-linear components (OKLab, CIELAB, linear-light luminance) are evaluated per pixel
    on an area-downscaled frame.  Pixel probes read a small full-resolution neighbourhood.
    """

    def __init__(self, probes: list[ProbeSpec], factor: int, full_masks: dict[str, np.ndarray] | None = None):
        self.probes = probes
        self.factor = factor
        self._lin_rows: dict[str, int] = {}
        self._W = None
        if full_masks:
            regions = []
            for p in probes:
                if (not p.is_pixel and p.component in LINEAR_COMPONENT_COEFFS and p.region in full_masks
                        and p.region not in self._lin_rows):
                    self._lin_rows[p.region] = len(regions)
                    regions.append(p.region)
            if regions:
                rows = []
                for r in regions:
                    m = full_masks[r].astype(np.float32).ravel()
                    s = float(m.sum())
                    rows.append(m / s if s > 0 else m)
                self._W = np.ascontiguousarray(np.stack(rows))
        self._coef = {k: np.array(v, np.float64) for k, v in LINEAR_COMPONENT_COEFFS.items()}
        self._needs_small = any(not p.is_pixel and (p.region not in self._lin_rows or
                                                    p.component not in LINEAR_COMPONENT_COEFFS) for p in probes)

    def read_delta(self, base: np.ndarray, delta: np.ndarray) -> np.ndarray:
        """readout(base + delta) - readout(base) without catastrophic cancellation.

        Components that are linear in RGB are evaluated on the delta itself (exact, and far
        more precise in float32 than differencing two large sums); others fall back to the
        difference of two read-outs.
        """
        lin_idx = [i for i, p in enumerate(self.probes) if p.component in self._coef]
        out = np.empty(len(self.probes))
        if len(lin_idx) < len(self.probes):
            full = self.read(base + delta) - self.read(base)
            out[:] = full
        if lin_idx:
            dl = self.read(delta, linear_only=True)
            out[lin_idx] = dl[lin_idx]
        return out

    def read(self, frame: np.ndarray, small: np.ndarray | None = None, linear_only: bool = False) -> np.ndarray:
        means = None
        if self._W is not None:
            if self._W.shape[1] == frame.shape[0] * frame.shape[1]:
                means = (self._W @ np.ascontiguousarray(frame, dtype=np.float32).reshape(-1, 3)).astype(np.float64)
        if small is None and ((self._needs_small and not linear_only) or means is None):
            small = area_downscale(frame, self.factor)
        comp_cache: dict[str, np.ndarray] = {}
        out = np.empty(len(self.probes))
        h, w = frame.shape[:2]
        for i, p in enumerate(self.probes):
            if means is not None and not p.is_pixel and p.region in self._lin_rows and p.component in self._coef:
                out[i] = float(means[self._lin_rows[p.region]] @ self._coef[p.component])
                continue
            if linear_only and p.component not in self._coef:
                out[i] = np.nan
                continue
            if p.is_pixel:
                r = max(0, p.radius)
                x0, x1 = max(0, p.px - r), min(w, p.px + r + 1)
                y0, y1 = max(0, p.py - r), min(h, p.py + r + 1)
                if x1 <= x0 or y1 <= y0:
                    out[i] = np.nan
                    continue
                out[i] = float(cs.component(frame[y0:y1, x0:x1], p.component).mean())
            else:
                c = comp_cache.get(p.component)
                if c is None:
                    c = cs.component(small, p.component)
                    comp_cache[p.component] = c
                wts = p.weights
                if wts.shape != c.shape:
                    wts = wts[: c.shape[0], : c.shape[1]]
                out[i] = cs.weighted_mean(c, wts)
        return out


@dataclass
class RecoveryData:
    probe_ids: list
    recovered: np.ndarray          # (n_frames, n_probes) export - reference
    background: np.ndarray         # (n_frames, n_probes) reference read-out
    export_readout: np.ndarray     # (n_frames, n_probes)
    frame_present: np.ndarray      # (n_frames,) bool
    visual_rows: list = field(default_factory=list)
    visual_summary: dict = field(default_factory=dict)
    timing: dict = field(default_factory=dict)
    export_info: dict = field(default_factory=dict)
    reference_mode: str = "source"
    notes: list = field(default_factory=list)


def _decode_indexed(path: str, plan: OutputPlan, bit_depth: int, stop: threading.Event | None):
    """Yield (output_index, frame) for an exported file, indexed by its timestamps."""
    with av.open(path) as c:
        vs = c.streams.video[0]
        vs.thread_type = "AUTO"
        tb = vs.time_base
        t0 = None
        period = plan.fps.denominator / plan.fps.numerator
        for fr in c.decode(vs):
            if stop is not None and stop.is_set():
                return
            if fr.pts is None:
                continue
            t = float(fr.pts * tb)
            if t0 is None:
                t0 = t
            idx = int(round((t - t0) / period))
            yield idx, frame_to_rgb(fr, plan.width, plan.height, bit_depth)


def recover(export_path: str, plan: OutputPlan, source_info: VideoInfo, probes: list[ProbeSpec],
            factor: int, bit_depth: int = 8, reference: str = "source", control_path: str | None = None,
            metrics_stride: int = 1, metrics_max_width: int = 960,
            progress: Callable[[float, str], None] | None = None,
            stop: threading.Event | None = None, full_masks: dict | None = None) -> RecoveryData:
    n = plan.n_frames
    k = len(probes)
    rec = np.full((n, k), np.nan)
    bg = np.full((n, k), np.nan)
    ex = np.full((n, k), np.nan)
    present = np.zeros(n, bool)
    reader = ProbeReader(probes, factor, full_masks)
    vis = VisualMetricsAccumulator()
    mfac = area_factor(plan.width, metrics_max_width)
    notes = []

    if reference == "control":
        if not control_path:
            raise ValueError("Reference 'control' requested but no control export exists")
        ref_iter = _decode_indexed(control_path, plan, bit_depth, stop)
        notes.append("Reference: decoded control export (identical encoding, zero modulation).")
    else:
        ref_iter = iter(SourceSampler(source_info, plan, bit_depth))
        notes.append("Reference: source decoded at identical output timestamps (same plan and scaling).")

    exp_iter = _decode_indexed(export_path, plan, bit_depth, stop)
    pending_exp: tuple[int, np.ndarray] | None = None
    pending_ref: tuple[int, np.ndarray] | None = None
    stride = max(1, int(metrics_stride))
    for i in range(n):
        if stop is not None and stop.is_set():
            raise InterruptedError("Verification cancelled")
        # advance reference to index i
        ref_frame = None
        while True:
            if pending_ref is None:
                try:
                    pending_ref = next(ref_iter)
                except StopIteration:
                    break
            if pending_ref[0] < i:
                pending_ref = None
                continue
            if pending_ref[0] == i:
                ref_frame = pending_ref[1]
                pending_ref = None
            break
        exp_frame = None
        while True:
            if pending_exp is None:
                try:
                    pending_exp = next(exp_iter)
                except StopIteration:
                    break
            if pending_exp[0] < i:
                pending_exp = None
                continue
            if pending_exp[0] == i:
                exp_frame = pending_exp[1]
                pending_exp = None
            break
        if ref_frame is None or exp_frame is None:
            continue
        present[i] = True
        r_ref = reader.read(ref_frame)
        r_d = reader.read_delta(ref_frame, exp_frame - ref_frame)
        bg[i] = r_ref
        ex[i] = r_ref + r_d
        rec[i] = r_d
        a = area_downscale(ref_frame, mfac) if mfac > 1 else ref_frame
        b = area_downscale(exp_frame, mfac) if mfac > 1 else exp_frame
        row = vis.update(i, a, b, compute=(i % stride == 0))
        if row is not None and mfac > 1:
            # pixel-deviation metrics and PSNR always at full resolution
            from .metrics import psnr
            dev = np.abs(exp_frame - ref_frame) * 255.0
            row.mean_abs_dev, row.max_abs_dev = float(dev.mean()), float(dev.max())
            row.psnr_db = psnr(ref_frame, exp_frame)
        if progress and (i % 10 == 0 or i == n - 1):
            progress((i + 1) / n, f"Recovering signal from export: frame {i + 1}/{n}")
    missing = int(n - present.sum())
    if missing:
        notes.append(f"{missing} output frame(s) could not be matched between export and reference; "
                     f"they are recorded as unavailable (NaN).")
    try:
        einfo = probe_media(export_path).to_dict()
    except Exception as exc:  # pragma: no cover
        einfo = {"error": str(exc)}
    timing = timing_report(export_path, plan.fps, n)
    return RecoveryData([p.id for p in probes], rec, bg, ex, present, vis.rows, vis.summary(), timing, einfo,
                        reference, notes)


def pixel_trajectory(export_path: str, plan: OutputPlan, source_info: VideoInfo, x: int, y: int,
                     components: tuple = CHANNELS, radius: int = 0, bit_depth: int = 8,
                     progress: Callable[[float, str], None] | None = None,
                     stop: threading.Event | None = None) -> dict:
    """Per-frame component values at a pixel for the export and the source reference."""
    probes = [ProbeSpec(f"{c}@px", c, "", x, y, radius) for c in components]
    data = recover(export_path, plan, source_info, probes, 1, bit_depth, "source", None,
                   metrics_stride=10 ** 9, progress=progress, stop=stop)
    return {
        "times": plan.times,
        "components": list(components),
        "export": data.export_readout,
        "reference": data.background,
        "difference": data.recovered,
    }
