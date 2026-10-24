"""Pixel-level modulation engine.

For each output frame the engine converts the oscillator values M_i(t) into a
per-pixel RGB delta (gamma-encoded code values) *before* any visual
preservation limits are applied ("requested delta").

Signal combination per target component T
-----------------------------------------
    field_T(x, t) = [ sum_{i in add(T)} M_i(t) * mask_i(x) ]
                    * prod_{j in mul(T)} (1 + M_j(t) * mask_j(x))

Multiplicative oscillators therefore act as amplitude modulators (depth A_j)
of the additive signal on the same target.  This produces spectral sidebands
at f_add +/- f_mul in the *pixel values*; it does not imply that a
difference frequency exists as an independent optical component.

Target mapping
--------------
* red/green/blue/rgb/luma/cb/cr/rg_opponent/by_opponent are linear in
  gamma-encoded RGB: delta = field_T * v_T, where v_T is a fixed unit vector
  (see colorspace.LINEAR_TARGET_VECTORS).  The chroma vectors keep BT.709
  luma exactly constant.
* With ModulationSettings.domain == "linear", red/green/blue/rgb/luma deltas
  are applied in linear light and converted back.
* With application == "proportional", the delta for RGB/luma targets is
  scaled by the pixel value (relative modulation).
* oklab_* and lab_* targets are applied by converting the frame to the
  perceptual space, offsetting the component and converting back.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from . import colorspace as cs
from .config import ExperimentProfile, Oscillator
from .signals import OscillatorSignal, evaluate
from .parallel import map_rows
from .spatial import build_masks

_RGB_LIKE = ("red", "green", "blue", "rgb", "luma")


@dataclass
class TargetPlan:
    target: str
    add: list          # list[Oscillator]
    mul: list          # list[Oscillator]


class ModulationEngine:
    def __init__(self, profile: ExperimentProfile, height: int, width: int,
                 fps: float, duration: float, masks: dict[str, np.ndarray] | None = None):
        self.profile = profile
        self.h, self.w = height, width
        self.fps, self.duration = float(fps), float(duration)
        self.oscillators: list[Oscillator] = [] if profile.baseline_only else profile.enabled_oscillators()
        self.masks = masks if masks is not None else build_masks(profile, height, width)
        for o in self.oscillators:
            if o.region not in self.masks:
                raise KeyError(f"Oscillator {o.id} references unknown region '{o.region}'")
        plans: dict[str, TargetPlan] = {}
        for o in self.oscillators:
            p = plans.setdefault(o.target, TargetPlan(o.target, [], []))
            (p.mul if o.combine == "multiply" else p.add).append(o)
        self.plans = [p for p in plans.values() if p.add]   # multiply-only targets have nothing to modulate
        self.domain = profile.modulation.domain
        self.application = profile.modulation.application

    # ------------------------------------------------------------------
    def signals(self, times: np.ndarray) -> dict[str, OscillatorSignal]:
        """Evaluate all oscillators at the given output timestamps (vectorised)."""
        return {o.id: evaluate(o, times, self.fps, self.duration, self.profile.safety) for o in self.oscillators}

    def target_fields(self, values: dict[str, float], rows: slice = slice(None)) -> dict[str, np.ndarray]:
        fields: dict[str, np.ndarray] = {}
        for p in self.plans:
            f = None
            for o in p.add:
                v = values.get(o.id, 0.0)
                if v != 0.0:
                    term = np.float32(v) * self.masks[o.region][rows]
                    f = term if f is None else f + term
            if f is None or not f.any():
                continue
            for o in p.mul:
                v = values.get(o.id, 0.0)
                if v != 0.0:
                    f = f * (1.0 + np.float32(v) * self.masks[o.region][rows])
            fields[p.target] = f
        return fields

    def frame_delta(self, src: np.ndarray, values: dict[str, float]) -> np.ndarray:
        """Requested RGB delta (H, W, 3) for one frame, before preservation limits.

        Pixel-local, so it is evaluated on row stripes in parallel (bit-identical result).
        """
        if not any(values.get(o.id, 0.0) != 0.0 for p in self.plans for o in p.add):
            return np.zeros_like(src, dtype=np.float32)
        h, w = src.shape[:2]
        parts = map_rows(lambda rs: self._delta_rows(src[rs], values, rs), h, w)
        return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)

    def _delta_rows(self, src: np.ndarray, values: dict[str, float], rows: slice) -> np.ndarray:
        fields = self.target_fields(values, rows)
        delta = np.zeros_like(src, dtype=np.float32)
        if not fields:
            return delta
        lin_mode = self.domain == "linear"
        prop = self.application == "proportional"
        lin_delta = None
        ok_off = None
        lab_off = None
        for target, f in fields.items():
            if target in cs.LINEAR_TARGET_VECTORS:
                vec = cs.LINEAR_TARGET_VECTORS[target]
                if lin_mode and target in _RGB_LIKE:
                    if lin_delta is None:
                        lin_delta = np.zeros_like(src, dtype=np.float32)
                    d = f[..., None] * vec
                    lin_delta += d
                else:
                    d = f[..., None] * vec
                    if prop and target in _RGB_LIKE:
                        d = d * src
                    delta += d
            elif target.startswith("oklab_"):
                if ok_off is None:
                    ok_off = np.zeros_like(src, dtype=np.float32)
                ok_off[..., "Lab".index(target[-1])] += f
            elif target.startswith("lab_"):
                if lab_off is None:
                    lab_off = np.zeros_like(src, dtype=np.float32)
                lab_off[..., "Lab".index(target[-1])] += f * 100.0
        if lin_delta is not None:
            lin = cs.srgb_to_linear(src)
            if prop:
                lin_delta = lin_delta * lin
            delta += cs.linear_to_srgb(np.maximum(lin + lin_delta, 0.0)) - src
        if ok_off is not None:
            delta += cs.oklab_to_rgb(cs.rgb_to_oklab(src) + ok_off) - src
        if lab_off is not None:
            delta += cs.lab_to_rgb(cs.rgb_to_lab(src) + lab_off) - src
        return delta.astype(np.float32)

    # ------------------------------------------------------------------
    def coverage(self) -> float:
        """Weighted fraction of the frame touched by any additive oscillator."""
        if not self.oscillators:
            return 0.0
        m = np.zeros((self.h, self.w), np.float32)
        for o in self.oscillators:
            if o.combine == "add":
                m = np.maximum(m, self.masks[o.region])
        return float(m.mean())

    def oscillator_groups(self) -> dict[str, list[str]]:
        g: dict[str, list[str]] = defaultdict(list)
        for o in self.oscillators:
            g[o.target].append(o.id)
        return dict(g)
